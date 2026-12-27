"""Команда «DeepAgent» (deepagents create_deep_agent поверх LangGraph).

Тот же набор инструментов, что и у react_agent, но агент — полноценный
deep agent: встроенное планирование (write_todos), файловая память в стейте
графа и возможность подключать саб-агентов. Модель — локальная через Ollama.
При недоступности/ошибке LLM — детерминированный fallback, как у react_agent.

Управление: HACKATHON_LLM=off отключает LLM; HACKATHON_MODEL — имя модели.
"""
from __future__ import annotations

import time

from teams.agent_common import (
    ContinuousEnv, TSPEnv, KnapsackEnv,
    continuous_tools, tsp_tools, knapsack_tools,
    fallback_continuous, fallback_tsp, fallback_knapsack,
    make_llm,
)

_RECURSION_LIMIT = 25  # deep agent тратит шаги ещё и на планирование
_NATIVE_OK: bool | None = None  # кэш: умеет ли модель в нативные tools

_CONT_SYSTEM = """You are a deep optimization agent minimizing a black-box \
function f(x) in {dim} dimensions, search box [{lo}, {hi}]. Every probe spends \
limited function evaluations; the best value ever evaluated is the result.
First write a short plan (write_todos), then execute it:
1. task_status to learn the budget.
2. Global exploration: random_probe with ~10-15% of the total budget.
3. Exploitation: local_search in chunks of ~20% of the budget; adapt step_scale \
(0.02..0.2) and re-explore with random_probe when progress stalls.
4. When a tool result says budget/time is low or FINISH NOW, finish immediately \
with a one-line summary. Never exceed the budget (tools enforce it)."""

_TSP_SYSTEM = """You are a deep agent solving a {kind} travelling salesman \
instance with {n} cities. First write a short plan (write_todos), then execute:
build_greedy_routes from many starts, improve_best repeatedly while time \
remains, and ALWAYS call submit_best before finishing. When time is low, \
submit immediately."""

_KNAP_SYSTEM = """You are a deep agent solving a 0/1 knapsack instance: \
{n} items, capacity {cap}. Prefer solve_exact (exact dynamic programming), \
then ALWAYS call submit_best before finishing. Keep the plan minimal - \
this task is a single computation."""


def _run_deep(llm, tools, system_prompt, task: str) -> None:
    global _NATIVE_OK
    if llm is None or _NATIVE_OK is False:
        return
    try:
        from deepagents import create_deep_agent
        agent = create_deep_agent(model=llm, tools=tools,
                                  system_prompt=system_prompt)
        agent.invoke({"messages": [{"role": "user", "content": task}]},
                     config={"recursion_limit": _RECURSION_LIMIT})
        _NATIVE_OK = True
    except Exception:
        _NATIVE_OK = False  # модель без нативных tools — дальше только fallback


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    env = ContinuousEnv(blackbox, dim, bounds,
                        deadline=time.perf_counter() + time_budget_sec - 2.0)
    env.spend_cap = int(blackbox.budget * 0.4)  # LLM-фазе — не больше 40% бюджета
    llm = make_llm(timeout=max(4.0, min(10.0, time_budget_sec * 0.3)))
    if llm is not None:
        try:
            _run_deep(
                llm, continuous_tools(env),
                _CONT_SYSTEM.format(dim=dim, lo=bounds[0], hi=bounds[1]),
                "Minimize the black-box function now. Total evaluation budget "
                f"is {blackbox.budget}. Plan briefly, then execute.")
        except Exception:
            pass  # LLM подвела — добираем детерминированно
    env.spend_cap = None
    fallback_continuous(env)


def solve_tsp(instance, time_budget_sec):
    env = TSPEnv(instance, deadline=time.perf_counter() + time_budget_sec - 1.0)
    llm = make_llm(timeout=6.0)
    if llm is not None:
        try:
            _run_deep(
                llm, tsp_tools(env),
                _TSP_SYSTEM.format(
                    kind="an ASYMMETRIC" if instance.get("asymmetric") else "a symmetric",
                    n=instance["n"]),
                "Solve the instance now. Keep the plan short; watch the time.")
        except Exception:
            pass
    fallback_tsp(env)  # дожимает остаток времени; лучшее из двух фаз сохраняется
    return env.final_route()


def solve_knapsack(instance, time_budget_sec):
    env = KnapsackEnv(instance, deadline=time.perf_counter() + time_budget_sec - 1.0)
    llm = make_llm(timeout=6.0)
    if llm is not None:
        try:
            _run_deep(
                llm, knapsack_tools(env),
                _KNAP_SYSTEM.format(n=instance["n"], cap=instance["capacity"]),
                "Solve the instance now, then submit.")
        except Exception:
            pass
    fallback_knapsack(env)  # точное ДП дёшево — гарантирует оптимум
    return env.final_items()
