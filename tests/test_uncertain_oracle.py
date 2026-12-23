"""Unit tests for the uncertainty-theoretic oracle (Wei et al. 2025).

Verifies:
1. Exact reproduction of the published numerical example from Wei et al. (2025).
2. The root-bound value 0.8488 on the Pharmaceutical benchmark that certifies
   its categorical infeasibility under Arm U.
"""

import unittest
from fuzzy_wkon.benchmarks import BENCHMARKS
from fuzzy_wkon.uncertain_oracle import (
    evaluate_design_uncertain,
    optimistic_bound_uncertain,
    verify_example,
)


class TestUncertainOracle(unittest.TestCase):
    def test_reproduces_wei_et_al_example(self):
        """Verify published numerical sums, 1.4*(1-nu) relation, and 153/256 bisection midpoint."""
        res = verify_example()
        self.assertAlmostEqual(res["published_RM_traverse"], 0.6, places=4)
        self.assertAlmostEqual(res["computed_RM"], 0.6, places=5)
        self.assertAlmostEqual(res["traverse_RM_at_step_0.1"], 0.6, places=4)
        self.assertEqual(res["computed_sums"], {0.9: 8.3, 0.8: 15.12, 0.7: 21.22, 0.6: 24.16})
        self.assertEqual(res["sum_differences"], {0.9: 0.0, 0.8: 0.28, 0.7: 0.42, 0.6: 0.56})
        for nu in (0.8, 0.7, 0.6):
            self.assertAlmostEqual(res["sum_differences"][nu], 1.4 * (1.0 - nu), places=12)
        self.assertAlmostEqual(res["right_limit_at_0.6"], 21.96, places=12)
        self.assertEqual(res["subset_hits_prescribed_level"][0.7], 0)
        self.assertEqual(res["subset_hits_prescribed_level"][0.6], 0)
        for key in ("b_7=5.4", "b_10=6.0"):
            chk = res["modified_upper_bound_check"][key]
            self.assertTrue(chk["matches_published_sums"])
            self.assertAlmostEqual(chk["right_limit_at_0.6"], 22.52, places=12)
            self.assertAlmostEqual(chk["computed_RM"], 0.6, places=5)
        bis = res["bisection_tol_0.01"]
        self.assertEqual(bis["steps"], 7)
        self.assertEqual(bis["midpoint_exact"], "153/256")
        self.assertEqual(bis["midpoint_round4"], 0.5977)

    def test_pharma_root_bound_certifies_infeasibility(self):
        """Assert root bound on Pharmaceutical catalog is ~0.8488, below target 0.85."""
        benchmark = BENCHMARKS["pharma_adapted"]
        threshold = float(benchmark["K_tfn"][1])  # 40.0
        target = benchmark["R_target"]  # 0.85

        root_bound = optimistic_bound_uncertain(benchmark, [], threshold, 0.1, 0.1)

        # Manuscript §5.6 cites 0.8488
        self.assertAlmostEqual(root_bound, 0.8488, places=4)
        self.assertLess(
            root_bound,
            target,
            f"Root bound {root_bound:.4f} must be strictly below target {target} to prove infeasibility at root",
        )

    def test_single_component_evaluation(self):
        """Evaluating an all-maximum design on pharma should match the root bound."""
        benchmark = BENCHMARKS["pharma_adapted"]
        threshold = float(benchmark["K_tfn"][1])
        # Choice that maximizes reliability for each subsystem:
        best_design = []
        for choices in benchmark["choices"]:
            best_j = max(range(len(choices)), key=lambda j: choices[j][0])
            best_design.append(best_j)

        _, rm = evaluate_design_uncertain(benchmark, best_design, threshold, 0.1, 0.1)
        self.assertAlmostEqual(rm, 0.8488, places=4)

    def test_bisection_tolerance_and_output_rule_matrix(self):
        """Verify 4 tolerances x 2 output rules, strict vs weak equivalence, overshoot, and reversed indicator."""
        res = verify_example()
        comp = res["bisection_comparison"]
        self.assertTrue(comp["strict_vs_weak_identical"])
        self.assertEqual(comp["reversed_indicator_sum_at_1"], 24.0)
        self.assertEqual(comp["reversed_indicator_returns"], 1.0)
        expected = {
            "1e-2": (7, "19/32", "77/128", "153/256", "0.5938", "0.5977", True),
            "1e-3": (10, "307/512", "615/1024", "1229/2048", "0.5996", "0.6001", False),
            "1e-5": (17, "78643/131072", "19661/32768", "157287/262144", "0.6000", "0.6000", False),
            "1e-9": (30, "322122547/536870912", "644245095/1073741824", "1288490189/2147483648", "0.6000", "0.6000", False),
        }
        for key, (steps, low_f, high_f, mid_f, low_4, mid_4, mid_feas) in expected.items():
            row = comp["rows"][key]
            self.assertEqual(row["steps"], steps)
            self.assertEqual(row["low_exact"], low_f)
            self.assertEqual(row["high_exact"], high_f)
            self.assertEqual(row["midpoint_exact"], mid_f)
            self.assertEqual(row["low_round4"], low_4)
            self.assertEqual(row["midpoint_round4"], mid_4)
            self.assertEqual(row["midpoint_feasible"], mid_feas)
            self.assertAlmostEqual(row["solver_float_low"], row["low_float"], places=15)
            self.assertLessEqual(abs(row["midpoint_float"] - 0.6), 0.5 * row["width_float"] + 1e-16)
            self.assertTrue(row["low_float"] <= 0.6 < row["high_float"])
        trace = comp["trace_tol_0.01"]
        self.assertEqual(len(trace), 7)
        self.assertAlmostEqual(trace[0]["mid"], 0.5, places=12)
        self.assertAlmostEqual(trace[0]["sum"], 29.05, places=12)
        self.assertAlmostEqual(trace[-1]["mid"], 0.6015625, places=12)
        self.assertAlmostEqual(trace[-1]["sum"], 21.9484375, places=12)
        self.assertAlmostEqual(trace[-1]["low"], 0.59375, places=12)
        self.assertAlmostEqual(trace[-1]["high"], 0.6015625, places=12)

    def test_dyadic_boundary_stopping_rule(self):
        """At eps = 1/128, U - L <= eps stops after 7 halvings (not 8)."""
        from fuzzy_wkon.uncertain_oracle import UncertainWeight, bisection_bracket_trace, reliability_measure
        a = [1.0, 2.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0, 3.0, 3.0]
        b = [2.2, 2.5, 2.8, 3.0, 3.4, 3.6, 4.0, 4.0, 4.0, 4.6]
        v = [0.5, 0.6, 0.7, 0.5, 0.9, 0.9, 0.8, 0.9, 0.7, 0.8]
        w = [UncertainWeight("linear", (ai, bi)) for ai, bi in zip(a, b)]
        tr = bisection_bracket_trace(w, v, 24.0, tolerance=1.0 / 128.0)
        self.assertEqual(tr["steps"], 7)
        self.assertEqual(tr["low"], 0.59375)
        self.assertEqual(tr["midpoint"], 0.59765625)
        self.assertEqual(reliability_measure(w, v, 24.0, tolerance=1.0 / 128.0), 0.59375)

    def test_arm_u_invariance_under_output_rule(self):
        """At working tolerance 1e-9, lower-endpoint and midpoint agree on Arm U benchmarks."""
        from fuzzy_wkon.uncertain_oracle import bisection_bracket_trace, design_weights_and_states
        ph = BENCHMARKS["pharma_adapted"]
        best_ph = [max(range(len(c)), key=lambda j: c[j][0]) for c in ph["choices"]]
        w_ph, s_ph = design_weights_and_states(ph, best_ph, 0.1, 0.1)
        for strict in (False, True):
            tr_ph = bisection_bracket_trace(w_ph, s_ph, 40.0, 1e-9, strict=strict)
            self.assertLess(tr_ph["high"], 0.85)
            self.assertEqual(f"{tr_ph['low']:.4f}", "0.8488")
            self.assertEqual(f"{tr_ph['midpoint']:.4f}", "0.8488")
        fy = BENCHMARKS["fyffe_adapted"]
        fy_design = [2, 2, 0, 0, 1, 1, 2, 0, 1, 0, 1, 0, 1, 2]
        w_fy, s_fy = design_weights_and_states(fy, fy_design, 0.1, 0.1)
        for strict in (False, True):
            tr_fy = bisection_bracket_trace(w_fy, s_fy, 50.0, 1e-9, strict=strict)
            self.assertEqual(f"{tr_fy['low']:.4f}", "0.9200")
            self.assertEqual(f"{tr_fy['midpoint']:.4f}", "0.9200")


if __name__ == "__main__":
    unittest.main()
