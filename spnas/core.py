"""Exact small-scale simulation of sensitivity-driven budget allocation.

Reconstruction (abstract only) of SP-NAS: three perception quantities
(distance to the left wall, road width, heading) each get a network whose
parameter count n_i is drawn from one shared integer budget.  Task i has
closed-loop sensitivity weight w_i and estimation-error curve

    e_i(n) = a_i / (n + b_i) ** p_i + c_i          (variance part)

so the weighted closed-loop mean squared error is sum_i w_i e_i(n_i).
Everything is exact rational arithmetic (fractions.Fraction); floats are
used only for printing and for square roots in RMSE ratios, which are
always reported alongside the exact MSE ratio they came from.

Allocators compared:
  * optimal          -- exact DP over separable cost tables (oracle)
  * joint_unweighted -- DP minimising sum e_i, ignoring sensitivities
                        (the "joint search constrained only by total
                        budget" baseline of the abstract)
  * proportional     -- n_i proportional to given weights, largest
                        remainder rounding (sensitivity-proportional
                        SP-NAS-style heuristic, and variants)
  * equal            -- hand-designed equal split
  * greedy_marginal  -- unit increments by largest marginal gain
  * menu_greedy      -- density greedy over discrete architecture menus
"""

from fractions import Fraction
from itertools import product
from math import isqrt

F = Fraction


def frac(x):
    """Coerce int/Fraction to Fraction; reject floats to stay exact."""
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    raise TypeError(f"exact arithmetic only, got {type(x).__name__}")


def sqrt_fraction(x):
    """Exact sqrt of a Fraction, or None if it is not a rational square."""
    x = frac(x)
    if x < 0:
        return None
    rn, rd = isqrt(x.numerator), isqrt(x.denominator)
    if rn * rn == x.numerator and rd * rd == x.denominator:
        return Fraction(rn, rd)
    return None


# ---------------------------------------------------------------- tasks

class Task:
    """One perception quantity: sensitivity w, error a/(n+b)**p + c."""

    def __init__(self, w, a, b=1, p=1, c=0, name=""):
        self.w, self.a, self.b = frac(w), frac(a), frac(b)
        self.p, self.c, self.name = int(p), frac(c), name
        if self.w < 0 or self.a <= 0 or self.b < 0 or self.p < 1 or self.c < 0:
            raise ValueError("need w>=0, a>0, b>=0, p>=1, c>=0")

    def error(self, n):
        """Unweighted estimation MSE at parameter count n (exact)."""
        if n < 0 or (n == 0 and self.b == 0):
            raise ValueError("n must be >= 0, and >= 1 when b == 0")
        return self.a / (n + self.b) ** self.p + self.c

    def cost(self, n):
        """Sensitivity-weighted contribution w * e(n)."""
        return self.w * self.error(n)

    def marginal_gain(self, n):
        """Weighted MSE removed by growing n -> n+1 (exact)."""
        return self.cost(n) - self.cost(n + 1)


def weighted_mse(tasks, alloc):
    if len(tasks) != len(alloc):
        raise ValueError("allocation length mismatch")
    return sum(t.cost(n) for t, n in zip(tasks, alloc))


def unweighted_mse(tasks, alloc):
    return sum(t.error(n) for t, n in zip(tasks, alloc))


# ------------------------------------------------------------ allocators

def allocations(budget, k, nmin=0):
    """All k-tuples of ints >= nmin summing to budget."""
    if k == 1:
        if budget >= nmin:
            yield (budget,)
        return
    for first in range(nmin, budget - nmin * (k - 1) + 1):
        for rest in allocations(budget - first, k - 1, nmin):
            yield (first,) + rest


def brute_optimal(tasks, budget, nmin=0, objective=None):
    """Exhaustive optimum; objective(tasks, alloc) defaults to weighted."""
    obj = objective or weighted_mse
    best_val, best_alloc = None, None
    for alloc in allocations(budget, len(tasks), nmin):
        val = obj(tasks, alloc)
        if best_val is None or val < best_val:
            best_val, best_alloc = val, alloc
    return best_val, best_alloc


def dp_optimal(cost_tables, budget, exact_spend=True):
    """Exact DP for separable costs.

    cost_tables[i][n] = cost of giving task i exactly n units
    (n = 0..budget, entries may be None for infeasible sizes).
    Returns (min_cost, allocation).  With exact_spend=False the total
    may be <= budget (useful when spending more can hurt, e.g. latency).
    """
    k = len(cost_tables)
    # dp[i][s] = (cost, alloc tuple) using first i tasks spending s
    dp = {0: (Fraction(0), ())}
    for i in range(k):
        nxt = {}
        for spent, (cost, alloc) in dp.items():
            for n, c in enumerate(cost_tables[i]):
                if c is None or spent + n > budget:
                    continue
                key = spent + n
                val = (cost + c, alloc + (n,))
                if key not in nxt or val[0] < nxt[key][0]:
                    nxt[key] = val
        dp = nxt
        if not dp:
            raise ValueError("no feasible allocation")
    if exact_spend:
        if budget not in dp:
            raise ValueError("budget cannot be spent exactly")
        return dp[budget]
    return min(dp.values(), key=lambda v: v[0])


def task_cost_tables(tasks, budget, nmin=0, weighted=True):
    tables = []
    for t in tasks:
        row = []
        for n in range(budget + 1):
            if n < nmin or (n == 0 and t.b == 0):
                row.append(None)
            else:
                row.append(t.cost(n) if weighted else t.error(n))
        tables.append(row)
    return tables


def optimal(tasks, budget, nmin=0):
    return dp_optimal(task_cost_tables(tasks, budget, nmin), budget)


def joint_unweighted(tasks, budget, nmin=0):
    """Allocate minimising total unweighted error (ignores sensitivity)."""
    _, alloc = dp_optimal(
        task_cost_tables(tasks, budget, nmin, weighted=False), budget)
    return alloc


def proportional(weights, budget, nmin=0):
    """Largest-remainder proportional split of budget over weights."""
    weights = [frac(x) for x in weights]
    k = len(weights)
    if budget < k * nmin:
        raise ValueError("budget below minimum allocation")
    if any(x < 0 for x in weights) or sum(weights) <= 0:
        raise ValueError("weights must be nonnegative with positive sum")
    rest = budget - k * nmin
    total = sum(weights)
    raw = [rest * x / total for x in weights]
    base = [r.numerator // r.denominator for r in raw]
    leftover = rest - sum(base)
    order = sorted(range(k), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:leftover]:
        base[i] += 1
    return tuple(nmin + x for x in base)


def equal_split(k, budget, nmin=0):
    return proportional([Fraction(1)] * k, budget, nmin)


def greedy_marginal(tasks, budget, nmin=0):
    """Start at nmin everywhere; add units by largest marginal gain."""
    alloc = [nmin] * len(tasks)
    if sum(alloc) > budget:
        raise ValueError("budget below minimum allocation")
    while sum(alloc) < budget:
        gains = [t.marginal_gain(n) for t, n in zip(tasks, alloc)]
        alloc[max(range(len(tasks)), key=lambda i: gains[i])] += 1
    return tuple(alloc)


# ------------------------------------------------- continuous relaxation

def continuous_optimum(tasks, budget):
    """Closed-form optimum of sum w_i a_i/(n_i+b_i) (p=1, c=0), n real >= 0.

    KKT: n_i + b_i is proportional to sqrt(w_i a_i) over the active set;
    tasks whose share would be negative are clipped to n_i = 0 and the
    water-filling repeats.  Returns (mse, alloc) with exact Fractions
    when every sqrt(w_i a_i) is rational, else (None, None).
    """
    roots = [sqrt_fraction(t.w * t.a) for t in tasks]
    if any(r is None for r in roots) or any(t.p != 1 or t.c != 0
                                           for t in tasks):
        return None, None
    active = list(range(len(tasks)))
    alloc = [Fraction(0)] * len(tasks)
    while active:
        s = sum(roots[i] for i in active)
        level = (budget + sum(tasks[i].b for i in active)) / s
        clipped = [i for i in active if roots[i] * level < tasks[i].b]
        if not clipped:
            for i in active:
                alloc[i] = roots[i] * level - tasks[i].b
            break
        for i in clipped:
            alloc[i] = Fraction(0)
            active.remove(i)
    mse = sum(t.cost_fraction(n) if hasattr(t, "cost_fraction")
              else t.w * t.a / (n + t.b) for t, n in zip(tasks, alloc))
    return mse, tuple(alloc)


def rmse_gain(mse_new, mse_old):
    """Relative RMSE reduction 1 - sqrt(new/old), as a float."""
    return 1.0 - (float(mse_new) / float(mse_old)) ** 0.5


# ------------------------------------------------------- discrete menus

def menu_optimal(menus, budget):
    """menus[i] = list of (params, weighted_cost); pick <= 1 per task
    (the first entry is the empty choice), total params <= budget."""
    tables = []
    for menu in menus:
        row = [None] * (budget + 1)
        for params, cost in menu:
            if params <= budget and (row[params] is None
                                     or cost < row[params]):
                row[params] = frac(cost)
        tables.append(row)
    return dp_optimal(tables, budget, exact_spend=False)


def menu_greedy(menus, budget):
    """Density greedy: repeatedly take the upgrade with the largest
    cost reduction per extra parameter that still fits."""
    idx = [0] * len(menus)
    spent = sum(menus[i][0][0] for i in range(len(menus)))
    while True:
        best = None
        for i, menu in enumerate(menus):
            if idx[i] + 1 >= len(menu):
                continue
            dp = menu[idx[i] + 1][0] - menu[idx[i]][0]
            gain = menu[idx[i]][1] - menu[idx[i] + 1][1]
            if dp <= 0 or spent + dp > budget:
                continue
            density = frac(gain) / dp
            if best is None or density > best[0]:
                best = (density, i, dp)
        if best is None:
            break
        _, i, dp = best
        idx[i] += 1
        spent += dp
    cost = sum(frac(menus[i][idx[i]][1]) for i in range(len(menus)))
    return cost, tuple(idx), spent


# ------------------------------------------------------------- latency

def latency_cost_table(task, budget, delay, nmin=0):
    """w * (a/(n+b) + delay*n): bigger networks are staler.

    delay is the per-parameter staleness MSE coefficient (exact)."""
    delay = frac(delay)
    row = []
    for n in range(budget + 1):
        if n < nmin or (n == 0 and task.b == 0):
            row.append(None)
        else:
            row.append(task.w * (task.a / (n + task.b) + delay * n))
    return row


def single_task_latency_optimum(a, b, delay):
    """Smallest n >= 0 minimising a/(n+b) + delay*n, found exactly by
    the marginal condition a/((n+b)(n+b+1)) <= delay."""
    a, b, delay = frac(a), frac(b), frac(delay)
    if delay <= 0:
        raise ValueError("delay must be positive")
    n = 0
    while a / ((n + b) * (n + b + 1)) > delay:
        n += 1
    return n


# ------------------------------------------------------------ bias term

def bias_total(tasks, alloc, bias_coeffs):
    """Deterministic signed biases beta_i(n) = g_i/(n+b_i) add coherently:
    total MSE = sum w_i e_i(n_i) + (sum_i beta_i(n_i))^2.  Exact."""
    beta = sum(frac(g) / (n + t.b)
               for t, n, g in zip(tasks, alloc, bias_coeffs))
    return weighted_mse(tasks, alloc) + beta * beta, beta


# --------------------------------------------------------------- census

def census(w_grid, a_grid, budgets, b=1):
    """Sweep sensitivity/accuracy triples; count allocator wins.

    Returns dict of exact counts and the list of (rmse_gain_vs_joint,
    rmse_gain_vs_equal) floats for the sensitivity-optimal allocation.
    """
    stats = {"cases": 0, "prop_w_beats_equal": 0, "prop_w_beats_joint": 0,
             "prop_w_worse_than_equal": 0, "opt_beats_joint_10pct_rmse": 0,
             "gains": []}
    for w in product(w_grid, repeat=3):
        for a in product(a_grid, repeat=3):
            tasks = [Task(wi, ai, b) for wi, ai in zip(w, a)]
            for budget in budgets:
                opt_val, _ = optimal(tasks, budget)
                joint = joint_unweighted(tasks, budget)
                prop = proportional(list(w), budget)
                equal = equal_split(3, budget)
                mse_joint = weighted_mse(tasks, joint)
                mse_prop = weighted_mse(tasks, prop)
                mse_equal = weighted_mse(tasks, equal)
                stats["cases"] += 1
                stats["prop_w_beats_equal"] += mse_prop < mse_equal
                stats["prop_w_worse_than_equal"] += mse_prop > mse_equal
                stats["prop_w_beats_joint"] += mse_prop < mse_joint
                gain_joint = rmse_gain(opt_val, mse_joint)
                stats["opt_beats_joint_10pct_rmse"] += gain_joint > 0.10
                stats["gains"].append((gain_joint,
                                       rmse_gain(opt_val, mse_equal)))
    return stats
