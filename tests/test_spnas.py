import sys
import unittest
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from spnas.core import (Task, allocations, bias_total, brute_optimal, census,
                        continuous_optimum, dp_optimal, equal_split,
                        greedy_marginal, joint_unweighted, latency_cost_table,
                        menu_greedy, menu_optimal, optimal, proportional,
                        rmse_gain, single_task_latency_optimum, sqrt_fraction,
                        weighted_mse)


def tasks(w, a=(1, 1, 1), **kw):
    return [Task(wi, ai, **kw) for wi, ai in zip(w, a)]


class TestAllocators(unittest.TestCase):
    def test_headline_optimum(self):
        t = tasks((1, 2, 9))
        self.assertEqual(optimal(t, 60), (F(391, 840), (11, 15, 34)))
        self.assertEqual(optimal(t, 6), (F(33, 10), (1, 1, 4)))

    def test_dp_matches_brute_force(self):
        for w, a in [((1, 2, 9), (1, 1, 1)), ((4, 1, 1), (1, 4, 1)),
                     ((1, 1, 100), (4, 1, 1))]:
            t = tasks(w, a)
            for budget in (6, 12, 20):
                self.assertEqual(optimal(t, budget)[0],
                                 brute_optimal(t, budget)[0])

    def test_joint_unweighted_ignores_sensitivity(self):
        t = tasks((1, 2, 9))
        self.assertEqual(joint_unweighted(t, 60), (20, 20, 20))
        # skewed accuracy pulls joint search away from the sensitive task
        t2 = tasks((9, 1, 1), (1, 1, 16))
        joint = joint_unweighted(t2, 60)
        self.assertEqual(joint, (9, 10, 41))
        self.assertGreater(weighted_mse(t2, joint),
                           weighted_mse(t2, (20, 20, 20)))  # worse than equal

    def test_proportional_largest_remainder(self):
        self.assertEqual(proportional([1, 2, 9], 60), (5, 10, 45))
        self.assertEqual(proportional([1, 1, 1], 10), (4, 3, 3))
        self.assertEqual(equal_split(3, 60), (20, 20, 20))
        self.assertEqual(proportional([1, 2, 9], 60, nmin=5), (9, 12, 39))

    def test_prop_w_overshoots_sqrt_rule(self):
        t = tasks((1, 2, 9))
        prop = weighted_mse(t, proportional([1, 2, 9], 60))
        equal = weighted_mse(t, (20, 20, 20))
        opt = optimal(t, 60)[0]
        self.assertLess(opt, prop)
        self.assertLess(prop, equal)
        # alpha=2 is worse than equal
        self.assertGreater(weighted_mse(t, proportional([1, 4, 81], 60)),
                           equal)

    def test_greedy_marginal_equals_dp_on_convex_curves(self):
        for w in [(1, 2, 9), (1, 1, 100), (4, 1, 1), (1, 3, 16)]:
            for a in [(1, 1, 1), (4, 1, 1), (1, 4, 9)]:
                t = tasks(w, a)
                for budget in (6, 12, 30, 60):
                    self.assertEqual(
                        weighted_mse(t, greedy_marginal(t, budget)),
                        optimal(t, budget)[0])

    def test_gain_scale_invariant_in_budget(self):
        t = tasks((1, 1, 100))
        gains = [rmse_gain(optimal(t, b)[0],
                           weighted_mse(t, equal_split(3, b)))
                 for b in (30, 60, 120)]
        self.assertTrue(all(0.31 < g < 0.32 for g in gains))


class TestContinuous(unittest.TestCase):
    def test_sqrt_fraction(self):
        self.assertEqual(sqrt_fraction(F(9, 4)), F(3, 2))
        self.assertIsNone(sqrt_fraction(F(2)))
        self.assertIsNone(sqrt_fraction(F(-1)))

    def test_continuous_optimum_closed_form(self):
        mse, alloc = continuous_optimum(tasks((1, 4, 9)), 60)
        self.assertEqual(alloc, (F(19, 2), F(20), F(61, 2)))
        self.assertEqual(mse, F(4, 7))  # (1+2+3)^2 / (60+3)
        # integer optimum is worse but close
        self.assertGreater(optimal(tasks((1, 4, 9)), 60)[0], mse)

    def test_continuous_irrational_returns_none(self):
        self.assertEqual(continuous_optimum(tasks((1, 2, 9)), 60),
                         (None, None))

    def test_starvation_integer_vs_continuous(self):
        t = tasks((1, 1, 100))
        self.assertEqual(optimal(t, 10), (F(122, 11), (0, 0, 10)))
        mse, alloc = continuous_optimum(t, 10)
        self.assertEqual(alloc, (F(1, 12), F(1, 12), F(59, 6)))
        self.assertEqual(mse, F(144, 13))

    def test_minimum_allocation_cost(self):
        t = tasks((1, 1, 100))
        self.assertEqual(optimal(t, 30, nmin=5), (F(107, 21), (5, 5, 20)))
        self.assertGreater(optimal(t, 30, nmin=8)[0],
                           optimal(t, 30, nmin=5)[0])


class TestMechanisms(unittest.TestCase):
    def test_error_floor_dilutes_gain_not_allocation(self):
        allocs = set()
        gains = []
        for c in (F(0), F(1, 100), F(1, 20), F(1, 5)):
            t = tasks((1, 2, 9), c=c)
            ov, oa = optimal(t, 60)
            allocs.add(oa)
            gains.append(rmse_gain(ov, weighted_mse(t, (20, 20, 20))))
        self.assertEqual(allocs, {(11, 15, 34)})
        self.assertEqual(gains, sorted(gains, reverse=True))
        self.assertLess(gains[-1], 0.02)

    def test_latency_caps_network_size(self):
        self.assertEqual(single_task_latency_optimum(1, 1, F(1, 1000)), 31)
        self.assertEqual(single_task_latency_optimum(1, 1, F(1, 100)), 9)
        self.assertEqual(single_task_latency_optimum(1, 1, F(1, 10000)), 99)

    def test_forced_spend_hurts_under_latency(self):
        t = tasks((1, 2, 9))
        results = {}
        for budget in (60, 120, 300):
            tables = [latency_cost_table(task, budget, F(1, 1000))
                      for task in t]
            results[budget] = (dp_optimal(tables, budget, True),
                               dp_optimal(tables, budget, False))
        # spend<=B saturates at (31,31,31), 93 of any larger budget
        self.assertEqual(results[300][1][1], (31, 31, 31))
        self.assertEqual(results[300][1][0], F(747, 1000))
        # forced spend dumps the excess into the least sensitive task
        self.assertEqual(results[300][0][1], (224, 43, 33))
        # and a bigger forced budget is worse than a smaller one
        self.assertGreater(results[300][0][0], results[60][0][0])

    def test_sensitivity_estimation_regret_log_symmetric(self):
        t = tasks((1, 2, 9))
        ov = optimal(t, 60)[0]
        regrets = {}
        for f in (F(1, 4), F(1, 2), F(2), F(4), F(9)):
            alloc = optimal(tasks((1, 2, 9 * f)), 60)[1]
            regrets[f] = (weighted_mse(t, alloc) - ov) / ov
        self.assertAlmostEqual(float(regrets[F(1, 4)]),
                               float(regrets[F(4)]), places=2)
        self.assertLess(regrets[F(2)], regrets[F(1, 2)])
        # 9x overestimate is worse than the equal split
        alloc9 = optimal(tasks((1, 2, 81)), 60)[1]
        self.assertGreater(weighted_mse(t, alloc9),
                           weighted_mse(t, (20, 20, 20)))

    def test_menu_density_greedy_fails(self):
        menus = [[(0, F(10)), (6, F(4))],
                 [(0, F(10)), (5, F(51, 10))],
                 [(0, F(10)), (5, F(51, 10))]]
        self.assertEqual(menu_optimal(menus, 10), (F(101, 5), (0, 5, 5)))
        cost, idx, spent = menu_greedy(menus, 10)
        self.assertEqual((cost, idx, spent), (F(24), (1, 0, 0), 6))

    def test_bias_cancellation(self):
        t = tasks((1, 2, 9))
        total_eq, beta_eq = bias_total(t, (20, 20, 20), (6, -6, 0))
        self.assertEqual(beta_eq, 0)
        self.assertEqual(total_eq, F(4, 7))
        total_opt, beta_opt = bias_total(t, (11, 15, 34), (6, -6, 0))
        self.assertEqual(beta_opt, F(1, 8))
        best = min((bias_total(t, al, (6, -6, 0))[0], al)
                   for al in allocations(60, 3))
        self.assertEqual(best, (F(29381, 62475), (13, 14, 33)))
        self.assertLess(best[0], total_opt)

    def test_quantization_byte_budget(self):
        t = tasks((1, 2, 9))
        tables = []
        for task, bits in zip(t, (8, 4, 2)):
            row = [None] * 241
            for n in range(240 // bits + 1):
                row[n * bits] = task.cost(n)
            tables.append(row)
        cost, byte_alloc = dp_optimal(tables, 240, exact_spend=False)
        self.assertEqual(byte_alloc, (64, 68, 108))
        self.assertEqual(cost, F(191, 495))
        # params (8,17,54): the 2-bit heading network is the largest

    def test_exponent_p_shifts_allocation(self):
        base = [Task(wi, 1, 1, 1) for wi in (1, 2, 9)]
        fast_heading = [Task(wi, 1, 1, pi)
                        for wi, pi in zip((1, 2, 9), (1, 1, 2))]
        self.assertEqual(optimal(base, 90)[1], (16, 23, 51))
        self.assertEqual(optimal(fast_heading, 90)[1], (28, 39, 23))


class TestCensus(unittest.TestCase):
    def test_census_counts(self):
        stats = census([F(1), F(2), F(4), F(9)], [F(1), F(4)], [12, 30, 60])
        self.assertEqual(stats["cases"], 1536)
        self.assertEqual(stats["prop_w_beats_equal"], 894)
        self.assertEqual(stats["prop_w_worse_than_equal"], 532)
        self.assertEqual(stats["prop_w_beats_joint"], 671)
        self.assertEqual(stats["opt_beats_joint_10pct_rmse"], 114)


if __name__ == "__main__":
    unittest.main()
