"""Тесты ядра харнесса: корректность преобразований, бюджет, валидация, скоринг.
Запуск: python3 test_harness.py
"""
import sys
import numpy as np

sys.path.insert(0, ".")
from harness.blackbox import BlackBox, BudgetExceeded, BASE_FUNCTIONS
from harness.combinatorial import (
    gen_tsp, gen_knapsack, tsp_cost, validate_tsp,
    knapsack_value, validate_knapsack, reference_tsp, reference_knapsack)
from harness.scoring import continuous_score, anytime_score, combinatorial_score, rank_table

passed = failed = 0


def check(name, cond):
    global passed, failed
    if cond:
        passed += 1
        print(f"  PASS {name}")
    else:
        failed += 1
        print(f"  FAIL {name}")


print("== blackbox ==")
rng_t = np.random.default_rng(0)
for name in BASE_FUNCTIONS:
    bb = BlackBox(name, dim=5, seed=123, budget=100)
    # оптимум в точке shift: f(shift) == base(0) == 0
    check(f"{name}: f(x_opt)==f_opt", abs(bb(bb.x_opt) - bb.f_opt) < 1e-9)
    # базовая функция неотрицательна на широкой сетке (вкл. выход за границы),
    # иначе зазор до оптимума не имеет смысла
    fn, (lo, hi) = BASE_FUNCTIONS[name]
    pts = rng_t.uniform(lo - 0.2 * abs(lo), hi + 0.2 * abs(hi), size=(2000, 5))
    vals = np.array([fn(p) for p in pts])
    check(f"{name}: non-negative on wide grid", vals.min() > -1e-9)

bb = BlackBox("sphere", dim=8, seed=1, budget=50)
check("rotation orthogonal", np.allclose(bb.rotation @ bb.rotation.T, np.eye(8), atol=1e-10))
check("shift within bounds", np.all(bb.x_opt >= bb.bounds[0]) and np.all(bb.x_opt <= bb.bounds[1]))

bb = BlackBox("sphere", dim=3, seed=1, budget=5)
for i in range(5):
    bb(np.zeros(3))
try:
    bb(np.zeros(3))
    check("budget raises", False)
except BudgetExceeded:
    check("budget raises", True)
check("calls counted", bb.calls == 5 and bb.remaining == 0)
check("history logged", len(bb.history) == 5 and bb.history[-1][0] == 5)

try:
    BlackBox("sphere", 3, 1, 10)(np.array([np.nan, 0, 0]))
    check("NaN rejected", False)
except ValueError:
    check("NaN rejected", True)

try:
    BlackBox("sphere", 3, 1, 10)(np.zeros(4))
    check("wrong shape rejected", False)
except ValueError:
    check("wrong shape rejected", True)

bb1, bb2 = BlackBox("rastrigin", 6, seed=77, budget=10), BlackBox("rastrigin", 6, seed=77, budget=10)
check("determinism by seed", np.allclose(bb1.x_opt, bb2.x_opt) and np.allclose(bb1.rotation, bb2.rotation))
bb3 = BlackBox("rastrigin", 6, seed=78, budget=10)
check("different seed -> different shift", not np.allclose(bb1.x_opt, bb3.x_opt))

# шум детерминирован точкой: повторный вызов в той же точке даёт то же значение
bbn = BlackBox("rastrigin", 4, seed=5, budget=100, noise_sigma=0.5)
x_probe = np.array([0.3, -1.2, 0.7, 2.2])
v1, v2 = bbn(x_probe), bbn(x_probe)
check("deterministic point-noise", v1 == v2)
bbn2 = BlackBox("rastrigin", 4, seed=5, budget=100, noise_sigma=0.5)
check("noise reproducible across instances", bbn2(x_probe) == v1)

print("== combinatorial ==")
inst = gen_tsp(10, seed=5)
route = list(range(10))
ok, _ = validate_tsp(inst, route)
check("valid route accepted", ok)
ok, _ = validate_tsp(inst, [0, 0, 1])
check("duplicate route rejected", not ok)
ok, _ = validate_tsp(inst, list(range(9)))
check("short route rejected", not ok)
check("tsp symmetric cost>0", tsp_cost(inst, route) > 0)

small = gen_tsp(8, seed=9)
ref = reference_tsp(small)
# точный эталон не хуже любой перестановки
check("exact ref <= arbitrary route", ref <= tsp_cost(small, list(range(8))) + 1e-9)

asym = gen_tsp(12, seed=3, asymmetric=True)
ref_a = reference_tsp(asym)
check("asym ref finite", np.isfinite(ref_a) and ref_a > 0)

ks = gen_knapsack(50, seed=11)
ok, _ = validate_knapsack(ks, [0, 1, 2])
ref_k = reference_knapsack(ks)
check("knapsack ref >= greedy-solvable", ref_k >= knapsack_value(ks, [0]))
over = [i for i in range(50)]
ok, msg = validate_knapsack(ks, over)
check("over-capacity rejected", not ok)
ok, _ = validate_knapsack(ks, [1, 1])
check("duplicate items rejected", not ok)

print("== scoring ==")
check("score(0)=1", abs(continuous_score(0.0) - 1.0) < 1e-6)
check("score(100)=0", continuous_score(100.0) == 0.0)
check("score(inf)=0", continuous_score(np.inf) == 0.0)
check("score(1) mid-low", abs(continuous_score(1.0) - 0.2) < 1e-6)
check("monotonic", continuous_score(1e-4) > continuous_score(1e-2))
h = [(i, 1.0 / (i + 1)) for i in range(1, 101)]
a1 = anytime_score(h, 0.0, 100)
h_fast = [(i, 1e-9) for i in range(1, 101)]
a2 = anytime_score(h_fast, 0.0, 100)
check("anytime rewards fast convergence", a2 > a1)
check("anytime empty=0", anytime_score([], 0.0, 100) == 0.0)
check("comb best=1", combinatorial_score(90, 90, 200) == 1.0)
check("comb worst=0", combinatorial_score(200, 90, 200) == 0.0)
check("comb mid", 0.0 < combinatorial_score(145, 90, 200) < 1.0)

per = {"i1": {"a": 0.9, "b": 0.5}, "i2": {"a": 0.4, "b": 0.8}}
t = rank_table(per)
check("rank table sorted", t[0]["team"] == "a")  # a: ranks 1,2 -> 1.5; b: 2,1 -> 1.5; tie -> mean_score
per2 = {"i1": {"a": 0.9, "b": 0.9}, "i2": {"a": 0.4, "b": 0.8}}
t2 = rank_table(per2)
check("tie gives 1.5 ranks", abs(t2[0]["mean_rank"] - 1.25) < 1e-9 or abs(t2[1]["mean_rank"] - 1.75) < 1e-9)

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
