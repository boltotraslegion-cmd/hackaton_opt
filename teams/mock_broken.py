"""Мок-команда «всё сломано»: проверка граничных случаев харнесса.
- непрерывные: пытается вызывать за бюджетом, передаёт NaN;
- TSP: возвращает невалидный маршрут (дубликаты);
- knapsack: засыпает надолго (таймаут).
"""
import time
import numpy as np


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    lo, hi = bounds
    rng = np.random.default_rng(0)
    for _ in range(blackbox.budget * 3):  # упрётся в бюджет
        blackbox(rng.uniform(lo, hi, size=dim))
    try:
        blackbox(np.full(dim, np.nan))
    except Exception:
        pass


def solve_tsp(instance, time_budget_sec):
    return [0, 0, 1]  # невалидно: дубликаты, не перестановка


def solve_knapsack(instance, time_budget_sec):
    time.sleep(600)  # сработает таймаут раннера
    return []
