"""Раннер приёмки: прогоняет команды по набору инстансов, считает метрики
(результат, время, вызовы функции), формирует таблицу.

Контракт команды — модуль teams/<name>.py с функциями:

    def solve_continuous(blackbox, dim, bounds, time_budget_sec) -> None
        # вызывает blackbox(x), ничего не обязана возвращать;
        # результат — blackbox.best

    def solve_tsp(instance, time_budget_sec) -> route: list[int]

    def solve_knapsack(instance, time_budget_sec) -> items: list[int]

Команда может не реализовывать часть функций — за эти инстансы получит 0.
"""
from __future__ import annotations

import importlib
import json
import math
import signal
import sys
import time
import traceback

import numpy as np

from harness.blackbox import BlackBox, BudgetExceeded
from harness.combinatorial import (
    gen_tsp, gen_knapsack, tsp_cost, validate_tsp,
    knapsack_value, validate_knapsack, reference_tsp, reference_knapsack,
)
from harness.scoring import continuous_score, anytime_score, combinatorial_score, rank_table


class Timeout(Exception):
    pass


def _alarm_handler(signum, frame):
    raise Timeout()


if hasattr(signal, "SIGALRM"):
    # Unix: жёсткий лимит через SIGALRM, прерывает солвер на месте.
    def _run_with_time_limit(fn, seconds):
        signal.signal(signal.SIGALRM, _alarm_handler)
        signal.alarm(seconds)
        try:
            return fn()
        finally:
            signal.alarm(0)
else:
    # Windows: SIGALRM нет — солвер работает в потоке, по истечении лимита
    # прогон идёт дальше (зависший поток остаётся в фоне и умрёт с процессом).
    import threading

    def _run_with_time_limit(fn, seconds):
        box = {}

        def target():
            try:
                box["result"] = fn()
            except BaseException as e:
                box["error"] = e

        t = threading.Thread(target=target, daemon=True)
        t.start()
        t.join(seconds)
        if t.is_alive():
            raise Timeout()
        if "error" in box:
            raise box["error"]
        return box.get("result")


def build_continuous_tasks(seed: int) -> list[dict]:
    """Скрытый набор: семейства знакомы по примерам, но сдвиги/повороты/шум/размерность новые."""
    rng = np.random.default_rng(seed)
    cfg = [
        ("sphere", 10, 5_000, 0.0),        # разминка
        ("rosenbrock", 10, 20_000, 0.0),
        ("ackley", 10, 20_000, 0.0),
        ("levy", 10, 20_000, 0.0),
        ("rastrigin", 5, 20_000, 0.0),
        ("griewank", 10, 10_000, 0.0),
        ("rastrigin", 5, 20_000, 0.1),     # зашумлённый
        ("step_plateau", 10, 10_000, 0.0),
    ]
    return [{"base": b, "dim": d, "budget": bud, "noise": nz,
             "seed": int(rng.integers(2**31))} for b, d, bud, nz in cfg]


def build_combinatorial_tasks(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    tasks = []
    for i, (n, asym) in enumerate([(30, False), (60, False), (40, True)]):
        inst = gen_tsp(n, int(rng.integers(2**31)), asymmetric=asym)
        tasks.append({"kind": "tsp", "name": f"tsp_{n}{'_asym' if asym else ''}",
                      "instance": inst, "time_budget": 20.0})
    inst = gen_knapsack(200, int(rng.integers(2**31)))
    tasks.append({"kind": "knapsack", "name": "knapsack_200",
                  "instance": inst, "time_budget": 10.0})
    return tasks


def run_team(team_name: str, seed: int, verbose: bool = True) -> dict:
    """Полный прогон одной команды. Возвращает метрики по инстансам."""
    try:
        team = importlib.import_module(f"teams.{team_name}")
        importlib.reload(team)
    except Exception as e:
        return {"error": f"import failed: {e}"}

    results = {}

    # ---- непрерывные ----
    for i, cfg in enumerate(build_continuous_tasks(seed)):
        name = f"{cfg['base']}_{cfg['dim']}d" + ("_noisy" if cfg["noise"] > 0 else "")
        bb = BlackBox(cfg["base"], cfg["dim"], cfg["seed"],
                      budget=cfg["budget"], noise_sigma=cfg["noise"])
        solver = getattr(team, "solve_continuous", None)
        t0, status = time.perf_counter(), "ok"
        if solver is None:
            status = "not implemented"
        else:
            try:
                _run_with_time_limit(
                    lambda: solver(bb, cfg["dim"], bb.bounds, time_budget_sec=25.0), 30)
            except BudgetExceeded:
                status = "budget exceeded (truncated)"
            except Timeout:
                status = "timeout (truncated)"
            except Exception:
                status = "exception: " + traceback.format_exc(limit=1).splitlines()[-1]
        elapsed = time.perf_counter() - t0
        gap = bb.gap()
        results[name] = {
            "score": 0.85 * continuous_score(gap) + 0.15 * anytime_score(
                bb.history, bb.f_opt, cfg["budget"]),
            "gap": gap, "calls": bb.calls, "time_sec": round(elapsed, 2),
            "status": status,
        }
        if verbose:
            print(f"  [{team_name}] {name}: score={results[name]['score']:.4f} "
                  f"gap={gap:.3e} calls={bb.calls} t={elapsed:.1f}s ({status})")

    # ---- комбинаторные ----
    for task in build_combinatorial_tasks(seed):
        name, inst = task["name"], task["instance"]
        kind = task["kind"]
        solver = getattr(team, f"solve_{kind}", None)
        t0, status = time.perf_counter(), "ok"
        sol = None
        if solver is None:
            status = "not implemented"
        else:
            try:
                sol = _run_with_time_limit(
                    lambda: solver(inst, time_budget_sec=task["time_budget"]),
                    int(task["time_budget"]) + 5)
            except Timeout:
                status = "timeout"
            except Exception:
                status = "exception: " + traceback.format_exc(limit=1).splitlines()[-1]
        elapsed = time.perf_counter() - t0

        if kind == "tsp":
            ok, msg = validate_tsp(inst, sol)
            ref = reference_tsp(inst, restarts=30)
            n = inst["n"]
            rng = np.random.default_rng(0)
            worst = max(tsp_cost(inst, rng.permutation(n)) for _ in range(20))
            value = tsp_cost(inst, sol) if ok else math.inf
        else:
            ok, msg = validate_knapsack(inst, sol)
            ref = reference_knapsack(inst)
            value = knapsack_value(inst, list(sol)) if ok else 0.0
            worst = 0.0  # пустой рюкзак — нижняя планка

        if not ok:
            status = f"{status}; invalid solution: {msg}" if status != "ok" \
                else f"invalid solution: {msg}"
        # для максимизации (рюкзак) переворачиваем шкалу
        if kind == "knapsack":
            score = combinatorial_score(-value, -ref, -worst) if ok else 0.0
            rel = value / ref if ref > 0 else 0.0
        else:
            score = combinatorial_score(value, ref, worst) if ok else 0.0
            rel = value / ref if ref > 0 else math.inf
        results[name] = {"score": score, "rel_to_ref": round(rel, 4),
                         "time_sec": round(elapsed, 2), "status": status}
        if verbose:
            print(f"  [{team_name}] {name}: score={score:.4f} "
                  f"rel={rel:.4f} t={elapsed:.1f}s ({status})")

    return results


def acceptance(team_names: list[str], seed: int) -> None:
    """Полная приёмка: прогон всех команд, общая таблица рангов."""
    per_instance: dict[str, dict[str, float]] = {}
    all_metrics = {}
    for t in team_names:
        print(f"=== team {t} ===")
        res = run_team(t, seed)
        all_metrics[t] = res
        if "error" in res:
            print(f"  {res['error']}")
            continue
        for inst, r in res.items():
            per_instance.setdefault(inst, {})[t] = r["score"]

    table = rank_table(per_instance)
    print("\n===== ИТОГ (ранг 1 = лучший) =====")
    for row in table:
        print(f"  #{row['mean_rank']:>4.1f}  {row['team']:<20} "
              f"mean_score={row['mean_score']:.4f}  instances={row['instances']}")

    with open("acceptance_report.json", "w") as f:
        json.dump({"table": table, "metrics": all_metrics}, f,
                  ensure_ascii=False, indent=2, default=str)
    print("\nПолный отчёт: acceptance_report.json")


if __name__ == "__main__":
    teams = sys.argv[1:] or ["mock_random", "mock_scipy", "mock_smart"]
    acceptance(teams, seed=20261206)
