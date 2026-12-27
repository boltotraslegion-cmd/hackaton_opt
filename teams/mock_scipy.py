"""Мок-команда «просто scipy»: типичное решение новичка.
Намеренно НЕ следит за бюджетом — харнесс обрежет по BudgetExceeded."""
import numpy as np
from scipy.optimize import differential_evolution


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    lo, hi = bounds
    try:
        differential_evolution(blackbox, bounds=[(lo, hi)] * dim,
                               maxiter=200, popsize=20, tol=0, seed=7,
                               polish=False)
    except Exception:
        pass  # бюджет кончился — что успели, то успели


def solve_tsp(instance, time_budget_sec):
    n = instance["n"]
    m = np.asarray(instance["matrix"], dtype=float)
    m = np.where(np.isinf(m), 1e9, m)
    route = [0]
    unvisited = set(range(1, n))
    while unvisited:
        nxt = min(unvisited, key=lambda j: m[route[-1], j])
        route.append(nxt)
        unvisited.discard(nxt)
    return route
