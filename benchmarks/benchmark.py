"""Benchmark tables for spnas-lab.  Run: python3 benchmarks/benchmark.py"""
import sys
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spnas.core import (Task, bias_total, census, continuous_optimum,
                        dp_optimal, equal_split, greedy_marginal,
                        joint_unweighted, latency_cost_table, menu_greedy,
                        menu_optimal, optimal, proportional, rmse_gain,
                        single_task_latency_optimum, weighted_mse)


def tasks(w, a=(1, 1, 1), **kw):
    return [Task(wi, ai, **kw) for wi, ai in zip(w, a)]


def show(title):
    print(f"\n== {title} ==")


# 1. Allocators on the headline scenario w=(1,2,9), a=(1,1,1)
show("1. Allocators, w=(1,2,9), a=(1,1,1), b=1")
t = tasks((1, 2, 9))
for budget in (6, 12, 30, 60, 120, 300):
    opt_val, opt_alloc = optimal(t, budget)
    joint = joint_unweighted(t, budget)
    prop = proportional([1, 2, 9], budget)
    equal = equal_split(3, budget)
    print(f"B={budget:4d} opt {opt_alloc} MSE={float(opt_val):.4f} | "
          f"joint {joint} {float(weighted_mse(t, joint)):.4f} | "
          f"prop-w {prop} {float(weighted_mse(t, prop)):.4f} | "
          f"equal {equal} {float(weighted_mse(t, equal)):.4f} | "
          f"RMSE gain vs joint {rmse_gain(opt_val, weighted_mse(t, joint)):.1%} "
          f"vs equal {rmse_gain(opt_val, weighted_mse(t, equal)):.1%}")

# 2. Exponent on sensitivity: alpha=0 equal, 1/2 ~ optimal, 1 prop, 2 worse
show("2. Allocation proportional to w**alpha, B=60, w=(1,2,9)")
for name, weights in [("alpha=0 (equal)", [1, 1, 1]),
                      ("alpha=1/2 (sqrt w, approx)", [F(1), F(14142135623730951, 10**16), F(3)]),
                      ("alpha=1 (prop-w)", [1, 2, 9]),
                      ("alpha=2 (w^2)", [1, 4, 81])]:
    alloc = proportional(weights, 60)
    print(f"{name:28s} {alloc} MSE={float(weighted_mse(t, alloc)):.4f}")
print(f"{'optimal (DP)':28s} {optimal(t, 60)[1]} MSE={float(optimal(t, 60)[0]):.4f}")

# 3. Census over sensitivity/accuracy grids
show("3. Census w in {1,2,4,9}^3, a in {1,4}^3, B in {12,30,60}")
stats = census([F(1), F(2), F(4), F(9)], [F(1), F(4)], [12, 30, 60])
n = stats["cases"]
print(f"cases={n} prop-w beats equal {stats['prop_w_beats_equal']} "
      f"({stats['prop_w_beats_equal']/n:.1%}), worse than equal "
      f"{stats['prop_w_worse_than_equal']} ({stats['prop_w_worse_than_equal']/n:.1%}), "
      f"beats joint {stats['prop_w_beats_joint']} ({stats['prop_w_beats_joint']/n:.1%})")
gains = sorted(g[0] for g in stats["gains"])
print(f"optimal RMSE gain vs joint: median {gains[n//2]:.1%}, max {gains[-1]:.1%}, "
      f">10% in {stats['opt_beats_joint_10pct_rmse']} cases")

# 4. How skewed must sensitivity be to reach the abstract's gains?
show("4. Skew needed for abstract-scale RMSE gains (13.6-25.1% vs joint)")
for w, a in [((1, 2, 9), (1, 1, 1)), ((1, 1, 100), (1, 1, 1)),
             ((1, 1, 100), (4, 1, 1)), ((1, 2, 50), (4, 2, 1))]:
    tt = tasks(w, a)
    for budget in (12, 60, 120):
        ov, oa = optimal(tt, budget)
        j = joint_unweighted(tt, budget)
        print(f"w={w} a={a} B={budget:4d} opt {oa} "
              f"gain vs joint {rmse_gain(ov, weighted_mse(tt, j)):.1%} "
              f"vs equal {rmse_gain(ov, weighted_mse(tt, equal_split(3, budget))):.1%}")

# 5. Error floors dilute the gain, allocation unchanged
show("5. Error floor c (same for all tasks), w=(1,2,9), B=60")
for c in (F(0), F(1, 100), F(1, 20), F(1, 5)):
    tt = tasks((1, 2, 9), c=c)
    ov, oa = optimal(tt, 60)
    print(f"c={str(c):6s} opt {oa} MSE={float(ov):.4f} "
          f"RMSE gain vs equal {rmse_gain(ov, weighted_mse(tt, (20, 20, 20))):.2%}")

# 6. Latency/staleness: bigger network, staler estimate
show("6. Latency delay d=1/1000 per parameter, w=(1,2,9)")
print("single-task optimum n* (a=1,b=1):",
      {str(d): single_task_latency_optimum(1, 1, d)
       for d in (F(1, 100), F(1, 400), F(1, 1000), F(1, 10000))})
for budget in (60, 120, 300):
    tables = [latency_cost_table(task, budget, F(1, 1000)) for task in t]
    forced = dp_optimal(tables, budget, exact_spend=True)
    free = dp_optimal(tables, budget, exact_spend=False)
    print(f"B={budget:4d} forced-spend {forced[1]} MSE={float(forced[0]):.4f} | "
          f"spend<=B {free[1]} (spent {sum(free[1])}) MSE={float(free[0]):.4f}")

# 7. Sensitivity estimation error (heading weight off by factor f)
show("7. Estimated heading sensitivity off by factor f, B=60, w=(1,2,9)")
ov, oa = optimal(t, 60)
for f in (F(1, 4), F(1, 2), F(2), F(4), F(9)):
    est = tasks((1, 2, 9 * f))
    alloc = optimal(est, 60)[1]
    true = weighted_mse(t, alloc)
    print(f"f={str(f):4s} alloc {alloc} true MSE={float(true):.4f} "
          f"regret {float((true - ov) / ov):.2%}")

# 8. Discrete architecture menus: density greedy can fail
show("8. Discrete menus, budget 10")
menus = [[(0, F(10)), (6, F(4))],
         [(0, F(10)), (5, F(51, 10))],
         [(0, F(10)), (5, F(51, 10))]]
print("menu optimal (cost, bytes):", menu_optimal(menus, 10))
print("density greedy (cost, idx, spent):", menu_greedy(menus, 10))
print("greedy_marginal == DP on smooth convex curves (48-case census in tests)")

# 9. Coherent bias: equal split cancels, variance-optimum does not
show("9. Signed biases beta_i = g_i/(n_i+1), g=(6,-6,0), B=60")
ov, oa = optimal(t, 60)
print("variance-optimal", oa, "total", bias_total(t, oa, (6, -6, 0)))
print("equal           ", (20, 20, 20), "total", bias_total(t, (20, 20, 20), (6, -6, 0)))
from spnas.core import allocations
best = min((bias_total(t, al, (6, -6, 0))[0], al) for al in allocations(60, 3))
print("bias-aware optimal", best)

# 10. Quantization: budget in bytes, bits/param (8,4,2)
show("10. Byte budget 240, bits per parameter (8,4,2), w=(1,2,9)")
tables = []
for task, bits in zip(t, (8, 4, 2)):
    row = [None] * 241
    for n in range(240 // bits + 1):
        row[n * bits] = task.cost(n)
    tables.append(row)
cost, byte_alloc = dp_optimal(tables, 240, exact_spend=False)
print(f"byte-optimal spend {byte_alloc} -> params "
      f"{tuple(b // bits for b, bits in zip(byte_alloc, (8, 4, 2)))} MSE={float(cost):.4f}")

# 11. Minimum viable network vs starvation; continuous relaxation
show("11. Starvation and minimum allocation, w=(1,1,100), B=30")
tt = tasks((1, 1, 100))
for nmin in (0, 2, 5, 8):
    print(f"nmin={nmin} optimal {optimal(tt, 30, nmin)}")
print("continuous optimum w=(1,4,9) B=60:", continuous_optimum(tasks((1, 4, 9)), 60),
      "integer:", optimal(tasks((1, 4, 9)), 60))
print("continuous optimum w=(1,1,100) B=10:", continuous_optimum(tt, 10),
      "integer:", optimal(tt, 10))
