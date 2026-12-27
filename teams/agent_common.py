"""Общее ядро для LLM-команд (react_agent, deep_agent).

Слои:
1. Детерминированные примитивы оптимизации (ES, greedy, 2-opt, relocate, ДП).
2. «Среды» (ContinuousEnv / TSPEnv / KnapsackEnv) — отслеживают лучшее решение,
   дедлайн и бюджет, безопасно к бюджету чёрного ящика.
3. Фабрики langchain-инструментов поверх сред — то, чем управляет LLM.
4. Fallback-политики: если LLM недоступна/зависла/ошиблась, контрактные
   функции добивают инстанс теми же примитивами напрямую. Агент поэтому
   «боеспособен» и на машине приёмки без сети.

Настройка через env:
    HACKATHON_LLM=off      — выключить LLM (чистый fallback, быстрый прогон)
    HACKATHON_MODEL=...    — имя модели Ollama (по умолчанию muse-glimmer-1.5:30b)
    OLLAMA_BASE_URL=...    — адрес сервера Ollama
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

MODEL_NAME = os.environ.get("HACKATHON_MODEL", "muse-glimmer-1.5:30b")
OLLAMA_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_ENABLED = os.environ.get("HACKATHON_LLM", "on").lower() not in ("off", "0", "no")


def _ollama_alive() -> bool:
    try:
        import httpx
        r = httpx.get(OLLAMA_URL.rstrip("/") + "/api/tags", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def make_llm(timeout: float):
    """ChatOllama, если сервер жив; иначе None (работаем без LLM)."""
    if not LLM_ENABLED or not _ollama_alive():
        return None
    try:
        from langchain_ollama import ChatOllama
        return ChatOllama(model=MODEL_NAME, base_url=OLLAMA_URL,
                          temperature=0.2, num_predict=512, reasoning=False,
                          client_kwargs={"timeout": timeout})
    except Exception:
        return None


def make_text_llm(timeout: float):
    """Сырой completion-клиент Ollama для текстового ReAct — работает
    с любой моделью, включая те, чей чат-шаблон не поддерживает tools."""
    if not LLM_ENABLED or not _ollama_alive():
        return None
    try:
        from langchain_ollama import OllamaLLM
        # reasoning=False: у thinking-моделей иначе весь бюджет токенов
        # съедает «размышление», а ответ пустой
        return OllamaLLM(model=MODEL_NAME, base_url=OLLAMA_URL,
                         temperature=0.2, num_predict=512, reasoning=False,
                         client_kwargs={"timeout": timeout})
    except Exception:
        return None


def run_text_react(llm, tools, system_prompt: str, task: str,
                   max_steps: int = 6, deadline: float | None = None) -> str:
    """Классический текстовый ReAct-цикл (без нативного tool calling):
    модель пишет Thought/Action/Action Input, мы исполняем инструмент
    и подставляем Observation. Возвращает финальный текст."""
    import re

    tool_map = {t.name: t for t in tools}
    descr = []
    for t in tools:
        args = ", ".join(f"{k}: {v.get('type', 'any')}"
                         for k, v in (t.args or {}).items())
        short = (t.description or "").strip().splitlines()[0]
        descr.append(f"- {t.name}({args}): {short}")

    prompt = (
        f"{system_prompt}\n\n"
        "You have access to these tools:\n" + "\n".join(descr) + "\n\n"
        "Reply EXACTLY in this format:\n"
        "Thought: <brief reasoning>\n"
        "Action: <tool_name>\n"
        "Action Input: <json object with arguments, e.g. {\"n_points\": 100}>\n\n"
        "The tool result will appear as Observation. When you are done:\n"
        "Thought: <summary>\n"
        "Final Answer: <one line>\n\n"
        f"Task: {task}\n\n"
        "Thought:"
    )
    final = ""
    for _ in range(max_steps):
        if deadline is not None and time.perf_counter() >= deadline:
            break
        out = llm.invoke(prompt, stop=["\nObservation:"])
        prompt += out
        m_final = re.search(r"Final Answer:\s*(.*)", out)
        if m_final:
            final = m_final.group(1).strip()
            break
        m_act = re.search(r"Action:\s*([\w_]+)\s*\n\s*Action Input:\s*(\{.*?\})",
                          out, re.S)
        if not m_act:
            prompt += "\nObservation: format error - reply with Action and Action Input.\nThought:"
            continue
        name, raw_args = m_act.group(1), m_act.group(2)
        tool = tool_map.get(name)
        if tool is None:
            prompt += f"\nObservation: unknown tool {name!r}. Available: {sorted(tool_map)}.\nThought:"
            continue
        try:
            obs = tool.invoke(json.loads(raw_args))
        except Exception as e:
            obs = f"tool error: {type(e).__name__}: {e}"
        prompt += f"\nObservation: {obs}\nThought:"
    return final


# ------------------------------------------------------------------ Непрерывное
class ContinuousEnv:
    """Обертка над BlackBox: помнит лучшую точку, следит за дедлайном."""

    def __init__(self, blackbox, dim, bounds, deadline: float):
        self.bb = blackbox
        self.dim = dim
        self.lo, self.hi = float(bounds[0]), float(bounds[1])
        self.span = self.hi - self.lo
        self.deadline = deadline
        self.rng = np.random.default_rng(0)
        self.best_x: np.ndarray | None = None
        self.best_v = np.inf
        # потолок расхода бюджета на LLM-фазу (None — без ограничений);
        # гарантирует fallback'у остаток бюджета, если LLM играет плохо
        self.spend_cap: int | None = None
        # архив зондов (значение, точка) — стартовые точки для рестартов ES
        self.archive: list[tuple[float, np.ndarray]] = []

    @property
    def time_left(self) -> float:
        return self.deadline - time.perf_counter()

    def evaluate(self, x) -> float:
        v = self.bb(x)
        if v < self.best_v:
            self.best_v = v
            self.best_x = np.asarray(x, dtype=float).copy()
        return v

    def status(self) -> str:
        msg = {
            "best_value": self.best_v if np.isfinite(self.best_v) else None,
            "budget_used": self.bb.calls,
            "budget_remaining": self.bb.remaining,
            "time_left_sec": round(self.time_left, 1),
        }
        if self.bb.remaining <= 0 or self.time_left <= 0:
            msg["instruction"] = "FINISH NOW: no more tool calls, give final summary."
        elif self.spend_cap is not None and self.bb.calls >= self.spend_cap:
            msg["instruction"] = ("Your evaluation share is exhausted. "
                                  "FINISH NOW: no more tool calls.")
        return json.dumps(msg)

    def _cap(self, n: int) -> int:
        if self.spend_cap is not None:
            n = min(n, max(self.spend_cap - self.bb.calls, 0))
        return n

    def random_probe(self, n: int) -> str:
        n = self._cap(max(1, min(int(n), self.bb.remaining)))
        if n <= 0:
            return self.status()
        for _ in range(n):
            if self.bb.remaining <= 0 or self.time_left <= 0:
                break
            x = self.rng.uniform(self.lo, self.hi, size=self.dim)
            v = self.evaluate(x)
            self.archive.append((v, x.copy()))
        self.archive.sort(key=lambda t: t[0])
        del self.archive[50:]
        return self.status()

    def local_search(self, n_calls: int, sigma_scale: float = 0.05,
                     start: tuple[float, np.ndarray] | None = None) -> str:
        """(1+1)-ES с правилом 1/5. Без start — из лучшей найденной точки,
        иначе из точки start=(значение, x)."""
        if start is None:
            if self.best_x is None:
                self.random_probe(min(10, self.bb.remaining))
                if self.best_x is None:
                    return self.status()
            x, fx = self.best_x.copy(), self.best_v
        else:
            x, fx = start[1].copy(), float(start[0])
        sigma = max(1e-12, float(sigma_scale)) * self.span
        target = self.bb.calls + self._cap(
            max(1, min(int(n_calls), self.bb.remaining)))
        succ, window = 0, 0
        while (self.bb.calls < target and self.bb.remaining > 0
               and self.time_left > 0):
            y = np.clip(x + sigma * self.rng.standard_normal(self.dim),
                        self.lo, self.hi)
            fy = self.evaluate(y)
            window += 1
            if fy < fx:
                x, fx = y, fy
                succ += 1
            if window >= 20:
                sigma *= 1.22 if succ / window > 0.2 else 0.82
                succ, window = 0, 0
                if sigma < 1e-11 * self.span:
                    break
        return self.status()


def continuous_tools(env: ContinuousEnv):
    from langchain_core.tools import tool

    @tool
    def task_status() -> str:
        """Current status: best value found, evaluation budget used/remaining,
        time left. Call this first and whenever you plan the next move."""
        return env.status()

    @tool
    def random_probe(n_points: int) -> str:
        """Evaluate n_points uniformly random points of the search box.
        Use for global exploration. Spends n_points evaluations."""
        return env.random_probe(n_points)

    @tool
    def local_search(n_calls: int, step_scale: float = 0.05) -> str:
        """Local evolutionary search ((1+1)-ES with 1/5 success rule) starting
        from the best point found so far. n_calls: evaluations to spend.
        step_scale: initial step size as a fraction of the box (0.01..0.3)."""
        return env.local_search(n_calls, step_scale)

    return [task_status, random_probe, local_search]


def fallback_continuous(env: ContinuousEnv) -> None:
    """Детерминированная политика: разведка + серия ES с рестартами."""
    bb = env.bb
    if bb.remaining > 0 and env.time_left > 0.2:
        env.random_probe(max(20, bb.budget // 10))
    # рестарты ES из лучших зондов — важно для мультимодальных функций
    starts = list(env.archive[:4]) or [None]
    i = 0
    while bb.remaining > 0 and env.time_left > 0.2:
        if i < len(starts):
            # лучший старт получает наибольшую долю (геометрический сплит)
            share = max(bb.remaining // 2, 1)
            env.local_search(share, start=starts[i])
            i += 1
        else:
            # добивка: дожимаем из глобального лучшего, разбавляя разведкой
            before = bb.calls
            env.local_search(max(bb.remaining // 2, 1))
            if bb.calls - before < 100:
                env.random_probe(min(bb.remaining, max(20, bb.budget // 20)))


# ------------------------------------------------------------------ TSP
class TSPEnv:
    def __init__(self, instance: dict, deadline: float):
        self.inst = instance
        self.n = int(instance["n"])
        m = np.asarray(instance["matrix"], dtype=float)
        self.m = np.where(np.isinf(m), 1e12, m)  # inf только для эвристик
        self.asym = bool(instance.get("asymmetric"))
        self.deadline = deadline
        self.best_route: list[int] | None = None
        self.best_cost = np.inf
        self.submitted: list[int] | None = None
        self.rng = np.random.default_rng(0)

    @property
    def time_left(self) -> float:
        return self.deadline - time.perf_counter()

    def cost(self, route) -> float:
        r = list(route)
        return float(sum(self.m[r[i], r[(i + 1) % len(r)]] for i in range(len(r))))

    def _note(self, route) -> None:
        c = self.cost(route)
        if c < self.best_cost:
            self.best_cost = c
            self.best_route = list(route)

    def status(self) -> str:
        msg = {
            "cities": self.n,
            "asymmetric": self.asym,
            "best_cost": self.best_cost if np.isfinite(self.best_cost) else None,
            "time_left_sec": round(self.time_left, 1),
            "submitted": self.submitted is not None,
        }
        if self.time_left <= 0:
            msg["instruction"] = "FINISH NOW: call submit_best immediately."
        return json.dumps(msg)

    def greedy(self, start: int) -> list[int]:
        unvisited = set(range(self.n)) - {start}
        route = [start]
        while unvisited:
            nxt = min(unvisited, key=lambda j: self.m[route[-1], j])
            route.append(nxt)
            unvisited.discard(nxt)
        return route

    def _two_opt(self, route):
        n = len(route)
        m = self.m
        improved = True
        while improved and self.time_left > 0:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    a, b = route[i - 1], route[i]
                    c, d = route[j], route[(j + 1) % n]
                    if m[a, b] + m[c, d] > m[a, c] + m[b, d] + 1e-9:
                        route[i:j + 1] = route[i:j + 1][::-1]
                        improved = True
                if self.time_left <= 0:
                    break
        return route

    def _relocate(self, route):
        """Вставка вершины в лучшую позицию; корректна и для асимметричного TSP."""
        n = len(route)
        m = self.m
        improved = True
        while improved and self.time_left > 0:
            improved = False
            for i in range(n):
                node = route[i]
                prev, nxt = route[(i - 1) % n], route[(i + 1) % n]
                rest = route[:i] + route[i + 1:]
                for j in range(n - 1):
                    a, b = rest[j], rest[(j + 1) % (n - 1)]
                    delta = (m[a, node] + m[node, b] + m[prev, nxt]
                             - m[a, b] - m[prev, node] - m[node, nxt])
                    if delta < -1e-9:
                        route = rest[:j + 1] + [node] + rest[j + 1:]
                        improved = True
                        break
                if improved or self.time_left <= 0:
                    break
        return route

    def improve(self, route):
        route = list(route)
        if not self.asym:
            route = self._two_opt(route)
        return self._relocate(route)

    # --- операции уровня инструментов ---
    def build_greedy_routes(self, n_starts: int) -> str:
        k = max(1, min(int(n_starts), self.n))
        starts = self.rng.permutation(self.n)[:k]
        for s in starts:
            if self.time_left <= 0:
                break
            self._note(self.greedy(int(s)))
        return self.status()

    def random_route(self) -> str:
        self._note(self.rng.permutation(self.n).tolist())
        return self.status()

    def improve_best(self) -> str:
        if self.best_route is None:
            self.build_greedy_routes(min(5, self.n))
        if self.best_route is not None and self.time_left > 0:
            self._note(self.improve(self.best_route))
        return self.status()

    def submit_best(self) -> str:
        if self.best_route is not None:
            self.submitted = list(self.best_route)
        return self.status()

    def final_route(self) -> list[int] | None:
        return self.submitted or self.best_route


def tsp_tools(env: TSPEnv):
    from langchain_core.tools import tool

    @tool
    def task_status() -> str:
        """Current status: instance size, best tour cost, time left,
        whether a solution was submitted."""
        return env.status()

    @tool
    def build_greedy_routes(n_starts: int) -> str:
        """Build nearest-neighbour greedy tours from n_starts different
        starting cities and keep the best one."""
        return env.build_greedy_routes(n_starts)

    @tool
    def improve_best() -> str:
        """Improve the current best tour with local search
        (2-opt for symmetric instances, node relocation always)."""
        return env.improve_best()

    @tool
    def random_route() -> str:
        """Evaluate a random permutation as a quality baseline."""
        return env.random_route()

    @tool
    def submit_best() -> str:
        """Submit the best tour found so far as the final answer.
        MUST be called before finishing."""
        return env.submit_best()

    return [task_status, build_greedy_routes, improve_best, random_route,
            submit_best]


def fallback_tsp(env: TSPEnv) -> None:
    s = 0
    while env.time_left > 0.5 and s < env.n:
        env._note(env.improve(env.greedy(s % env.n)))
        s += 1
    env.submit_best()


# ------------------------------------------------------------------ Рюкзак
class KnapsackEnv:
    def __init__(self, instance: dict, deadline: float):
        self.inst = instance
        self.n = int(instance["n"])
        self.w = np.asarray(instance["weights"], dtype=np.int64)
        self.v = np.asarray(instance["values"], dtype=np.int64)
        self.cap = int(instance["capacity"])
        self.deadline = deadline
        self.best_items: list[int] = []
        self.best_value = 0
        self.submitted: list[int] | None = None

    @property
    def time_left(self) -> float:
        return self.deadline - time.perf_counter()

    def _note(self, items, value) -> None:
        if int(value) > self.best_value:
            self.best_value = int(value)
            self.best_items = [int(i) for i in items]

    def status(self) -> str:
        msg = {
            "items": self.n,
            "capacity": self.cap,
            "best_value": self.best_value,
            "time_left_sec": round(self.time_left, 1),
            "submitted": self.submitted is not None,
        }
        if self.time_left <= 0:
            msg["instruction"] = "FINISH NOW: call submit_best immediately."
        return json.dumps(msg)

    def solve_exact(self) -> str:
        """Точное ДП по ёмкости с восстановлением набора."""
        n, cap, w, v = self.n, self.cap, self.w, self.v
        dp = np.zeros(cap + 1, dtype=np.int64)
        keep = np.zeros((n, cap + 1), dtype=bool)
        for i in range(n):
            wi, vi = int(w[i]), int(v[i])
            if wi > cap or self.time_left <= 0:
                continue
            cand = dp[:-wi] + vi
            better = cand > dp[wi:]
            dp[wi:][better] = cand[better]
            keep[i, wi:][better] = True
        items, c = [], int(np.argmax(dp))
        for i in range(n - 1, -1, -1):
            if c >= 0 and keep[i, c]:
                items.append(i)
                c -= int(w[i])
        items.reverse()
        self._note(items, int(dp.max()))
        return self.status()

    def solve_greedy(self) -> str:
        order = np.argsort(-self.v / np.maximum(self.w, 1))
        total, chosen = 0, []
        for i in order:
            if total + int(self.w[i]) <= self.cap:
                chosen.append(int(i))
                total += int(self.w[i])
        self._note(chosen, sum(int(self.v[i]) for i in chosen))
        return self.status()

    def submit_best(self) -> str:
        self.submitted = list(self.best_items)
        return self.status()

    def final_items(self) -> list[int]:
        return self.submitted if self.submitted is not None else self.best_items


def knapsack_tools(env: KnapsackEnv):
    from langchain_core.tools import tool

    @tool
    def task_status() -> str:
        """Current status: instance size, capacity, best value, time left,
        whether a solution was submitted."""
        return env.status()

    @tool
    def solve_exact() -> str:
        """Solve the knapsack optimally with dynamic programming
        over the capacity. Fast enough for this instance size."""
        return env.solve_exact()

    @tool
    def solve_greedy() -> str:
        """Fast greedy by value/weight ratio (not optimal, use as baseline
        or when time is nearly up)."""
        return env.solve_greedy()

    @tool
    def submit_best() -> str:
        """Submit the best item set found so far as the final answer.
        MUST be called before finishing."""
        return env.submit_best()

    return [task_status, solve_exact, solve_greedy, submit_best]


def fallback_knapsack(env: KnapsackEnv) -> None:
    env.solve_exact()
    env.submit_best()
