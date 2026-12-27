"""Команда «ReAct-агент».

Каскад стратегий на каждый инстанс:
1. Нативный tool calling через langchain `create_agent` (если модель умеет
   tools — результат кэшируется на процесс);
2. Классический текстовый ReAct (Thought/Action/Observation) через сырой
   completion-эндпоинт Ollama — работает с любой моделью;
3. Детерминированный fallback на тех же примитивах (agent_common).

Поэтому команда боеспособна и на машине приёмки без сети/модели.
Управление: HACKATHON_LLM=off отключает LLM; HACKATHON_MODEL — имя модели.
"""
from __future__ import annotations

import time

from teams.agent_common import (
    ContinuousEnv, TSPEnv,
    continuous_tools, tsp_tools,
    fallback_continuous, fallback_tsp,
    make_llm, make_text_llm, run_text_react,
)

_RECURSION_LIMIT = 14  # ~6-7 обращений к инструментам за инстанс
_NATIVE_OK: bool | None = None  # кэш: умеет ли модель в нативные tools

_CONT_SYSTEM = """You are a black-box optimization agent minimizing f(x) in {dim} \
dimensions, search box [{lo}, {hi}]. Every probe spends limited function \
evaluations; the best value ever evaluated is the result.
Strategy:
1. Call task_status to learn the budget.
2. Explore globally with random_probe using ~10-15% of the total budget.
3. Refine with local_search in chunks of ~20% of the budget. If the best value \
stops improving between chunks, alternate with random_probe or try a different \
step_scale (0.02..0.2).
4. When a tool result says budget/time is low or FINISH NOW, stop calling tools \
and reply with a one-line summary. Never exceed the budget (tools enforce it)."""

_TSP_SYSTEM = """You solve a {kind} travelling salesman instance with {n} cities.
Available tools: build_greedy_routes (nearest-neighbour tours from many starts), \
improve_best (local search on the best tour), random_route (baseline), \
submit_best (finalizes the answer).
Plan: build greedy routes from a good number of starts, call improve_best a few \
times while time remains, then ALWAYS call submit_best before finishing. When \
time is low, submit immediately."""


def _run_react(make_tools, system_prompt, task: str, deadline: float,
               llm_timeout: float) -> None:
    """make_tools — фабрика инструментов (ленивая): инструменты требуют
    langchain_core, поэтому строим их только когда LLM точно доступна."""
    global _NATIVE_OK
    llm = make_llm(timeout=llm_timeout)
    text_llm = None
    if llm is None or _NATIVE_OK is False:
        text_llm = make_text_llm(timeout=llm_timeout)
    if llm is None and text_llm is None:
        return  # нет LLM — чистый fallback, langchain не нужен
    try:
        tools = make_tools()
    except ImportError:
        return  # нет langchain_core — чистый fallback
    if llm is not None and _NATIVE_OK is not False:
        try:
            from langchain.agents import create_agent
            agent = create_agent(model=llm, tools=tools,
                                 system_prompt=system_prompt)
            agent.invoke({"messages": [{"role": "user", "content": task}]},
                         config={"recursion_limit": _RECURSION_LIMIT})
            _NATIVE_OK = True
            return
        except Exception:
            _NATIVE_OK = False  # модель без нативных tools — дальше текстовый ReAct
    if text_llm is not None:
        try:
            run_text_react(text_llm, tools, system_prompt, task,
                           max_steps=6, deadline=deadline)
        except Exception:
            pass


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    env = ContinuousEnv(blackbox, dim, bounds,
                        deadline=time.perf_counter() + time_budget_sec - 2.0)
    env.spend_cap = int(blackbox.budget * 0.4)  # LLM-фазе — не больше 40% бюджета
    _run_react(
        lambda: continuous_tools(env),
        _CONT_SYSTEM.format(dim=dim, lo=bounds[0], hi=bounds[1]),
        f"Minimize the black-box function now. Total evaluation budget is "
        f"{blackbox.budget}. Start with task_status.",
        deadline=env.deadline,
        llm_timeout=max(4.0, min(10.0, time_budget_sec * 0.3)))
    env.spend_cap = None
    fallback_continuous(env)


def solve_tsp(instance, time_budget_sec):
    env = TSPEnv(instance, deadline=time.perf_counter() + time_budget_sec - 1.0)
    _run_react(
        lambda: tsp_tools(env),
        _TSP_SYSTEM.format(
            kind="an ASYMMETRIC" if instance.get("asymmetric") else "a symmetric",
            n=instance["n"]),
        "Solve the instance now. Keep an eye on the time budget.",
        deadline=env.deadline, llm_timeout=6.0)
    fallback_tsp(env)  # дожимает остаток времени; лучшее из двух фаз сохраняется
    return env.final_route()
