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
