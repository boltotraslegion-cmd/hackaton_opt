"""Мок-команда «осмысленная»: бюджет-aware стратегия.
- Непрерывные: (1+1)-ES с правилом 1/5 и рестартами, доля бюджета на разведку.
- TSP: жадный + 2-opt в отведённое время.
- Рюкзак: жадный по удельной ценности + локальные улучшения.
"""
import time
import numpy as np


def solve_continuous(blackbox, dim, bounds, time_budget_sec):
    rng = np.random.default_rng(0)
    lo, hi = bounds
    span = hi - lo

    def es_one_run(x0, sigma0, budget_share):
        x = x0.copy()
        fx = blackbox(x)
        sigma = sigma0
        succ, window = 0, 0
        target = blackbox.calls + budget_share
        while blackbox.calls < target and blackbox.remaining > 0:
            y = x + sigma * rng.standard_normal(dim)
            y = np.clip(y, lo, hi)
            fy = blackbox(y)
            window += 1
            if fy < fx:
                x, fx = y, fy
                succ += 1
            if window >= 20:
                sigma *= 1.22 if succ / window > 0.2 else 0.82
                succ, window = 0, 0
                if sigma < 1e-10 * span:
                    break
        return x, fx

    # 10% бюджета — разведка, дальше ES из лучших точек
    n_probe = max(20, blackbox.budget // 10)
    probes = []
    for _ in range(min(n_probe, blackbox.remaining)):
        x = rng.uniform(lo, hi, size=dim)
        probes.append((blackbox(x), x))
    probes.sort(key=lambda t: t[0])

    rest = blackbox.remaining
    n_runs = min(4, max(1, len(probes)))
    for k in range(n_runs):
        share = (blackbox.budget - blackbox.calls) // (n_runs - k)
        if share <= 0:
            break
        es_one_run(probes[k][1], 0.05 * span, share)


def solve_tsp(instance, time_budget_sec):
    n = instance["n"]
    m = np.asarray(instance["matrix"], dtype=float)
    m = np.where(np.isinf(m), 1e12, m)
    t_end = time.perf_counter() + time_budget_sec - 1.0

    best_route, best_cost = None, np.inf
    starts = list(range(n))[:20]
    for s in starts:
        route = [s]
        unvisited = set(range(n)) - {s}
        while unvisited:
            nxt = min(unvisited, key=lambda j: m[route[-1], j])
            route.append(nxt)
            unvisited.discard(nxt)
        # 2-opt
        improved = True
        while improved and time.perf_counter() < t_end:
            improved = False
            for i in range(1, n - 1):
                for j in range(i + 1, n):
                    a, b = route[i - 1], route[i]
                    c, d = route[j], route[(j + 1) % n]
                    if m[a, b] + m[c, d] > m[a, c] + m[b, d] + 1e-12:
                        route[i:j + 1] = route[i:j + 1][::-1]
                        improved = True
                if time.perf_counter() >= t_end:
                    break
        cost = sum(m[route[i], route[(i + 1) % n]] for i in range(n))
        if cost < best_cost:
            best_route, best_cost = route, cost
        if time.perf_counter() >= t_end:
            break
    return best_route


def solve_knapsack(instance, time_budget_sec):
    n = instance["n"]
    w = np.asarray(instance["weights"])
    v = np.asarray(instance["values"], dtype=float)
    cap = instance["capacity"]
    order = np.argsort(-v / w)
    chosen, total = [], 0
    for i in order:
        if total + w[i] <= cap:
            chosen.append(int(i))
            total += w[i]
    # локальное улучшение: пробуем добавить/заменить
    improved = True
    chosen_set = set(chosen)
    while improved:
        improved = False
        for i in range(n):
            if i in chosen_set:
                continue
            if total + w[i] <= cap:
                chosen_set.add(i)
                total += w[i]
                improved = True
    return sorted(chosen_set)
