"""Мок-команда «случайный поиск»: нижняя планка скоринга."""
import numpy as np


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    rng = np.random.default_rng(42)
    lo, hi = bounds
    while blackbox.remaining > 0:
        blackbox(rng.uniform(lo, hi, size=dim))


def solve_tsp(instance, time_budget_sec):
    import numpy as np
    return list(np.random.default_rng(1).permutation(instance["n"]))


def solve_knapsack(instance, time_budget_sec):
    # случайный допустимый набор
    rng = np.random.default_rng(1)
    items, w = [], 0
    for i in rng.permutation(instance["n"]):
        if w + instance["weights"][i] <= instance["capacity"]:
            items.append(int(i))
            w += instance["weights"][i]
    return items
