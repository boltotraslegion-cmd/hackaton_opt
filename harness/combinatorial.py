"""Комбинаторные задачи: генерация инстансов TSP (в т.ч. асимметричного),
валидация решений, эталонные решения для скоринга."""
from __future__ import annotations

import itertools
import numpy as np


# ------------------------------------------------------------------ TSP
def gen_tsp(n: int, seed: int, asymmetric: bool = False) -> dict:
    """Эвклидов TSP на плоскости или асимметричная матрица стоимостей."""
    rng = np.random.default_rng(seed)
    if asymmetric:
        m = rng.uniform(1.0, 100.0, size=(n, n))
        np.fill_diagonal(m, np.inf)
        return {"type": "tsp", "n": n, "asymmetric": True,
                "matrix": m.tolist()}
    pts = rng.uniform(0.0, 100.0, size=(n, 2))
    diff = pts[:, None, :] - pts[None, :, :]
    m = np.sqrt((diff ** 2).sum(axis=-1))
    np.fill_diagonal(m, 0.0)
    return {"type": "tsp", "n": n, "asymmetric": False,
            "points": pts.tolist(), "matrix": m.tolist()}


def tsp_cost(inst: dict, route) -> float:
    m = np.asarray(inst["matrix"], dtype=float)
    r = list(route)
    return float(sum(m[r[i], r[(i + 1) % len(r)]] for i in range(len(r))))


def validate_tsp(inst: dict, route) -> tuple[bool, str]:
    r = list(route) if route is not None else []
    if len(r) != inst["n"]:
        return False, f"route length {len(r)} != {inst['n']}"
    if sorted(r) != list(range(inst["n"])):
        return False, "route is not a permutation of 0..n-1"
    return True, "ok"


def reference_tsp(inst: dict, restarts: int = 30, seed: int = 0) -> float:
    """Сильный эталон: жадный + 2-opt с рестартами. Для маленьких n — точный перебор."""
    n = inst["n"]
    if n <= 9:
        m = np.asarray(inst["matrix"], dtype=float)
        best = np.inf
        for perm in itertools.permutations(range(1, n)):
            r = (0,) + perm
            best = min(best, tsp_cost(inst, r))
        return float(best)

    m = np.asarray(inst["matrix"], dtype=float)
    rng = np.random.default_rng(seed)
    best_cost, best_route = np.inf, None
    starts = list(range(n)) + [int(rng.integers(n)) for _ in range(restarts - n)]
    for s in starts:
        route = _greedy(m, s)
        # 2-opt корректен только для симметричного TSP (дельта при развороте
        # сегмента считается через 4 ребра); для асимметричного — только жадный
        if not inst.get("asymmetric"):
            route = _two_opt(m, route)
        c = tsp_cost(inst, route)
        if c < best_cost:
            best_cost, best_route = c, route
    return float(best_cost)


def _greedy(m: np.ndarray, start: int):
    n = m.shape[0]
    unvisited = set(range(n))
    route = [start]
    unvisited.discard(start)
    while unvisited:
        cur = route[-1]
        nxt = min(unvisited, key=lambda j: m[cur, j])
        route.append(nxt)
        unvisited.discard(nxt)
    return route


def _two_opt(m: np.ndarray, route, max_rounds: int = 200):
    n = len(route)
    route = list(route)
    improved = True
    rounds = 0
    while improved and rounds < max_rounds:
        improved = False
        rounds += 1
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = route[i - 1], route[i]
                c, d = route[j], route[(j + 1) % n]
                if m[a, b] + m[c, d] > m[a, c] + m[b, d] + 1e-12:
                    route[i:j + 1] = route[i:j + 1][::-1]
                    improved = True
    return route
