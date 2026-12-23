"""Unit tests for the R1.4 membership-shape and FOR sensitivity artifact."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "generated" / "rts_membership_for_sensitivity_v14.json"
TABLE_PATH = ROOT / "manuscript" / "table_rts_mf_for_v14.tex"
MENU_V8_PATH = ROOT / "results" / "generated" / "policy_menu_v8.json"


class TestMembershipAndForSensitivityV14(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        cls.tex = TABLE_PATH.read_text(encoding="utf-8") if TABLE_PATH.exists() else None
        cls.menu_v8 = json.loads(MENU_V8_PATH.read_text(encoding="utf-8"))["menu"]

    def test_shape_invariance_holds_across_all_five_shapes(self) -> None:
        shapes = self.data["shapes"]
        self.assertEqual(len(shapes), 5)
        for s in shapes:
            self.assertEqual(s["T_range"], [148, 220])
            self.assertEqual(s["num_thresholds"], 73)
            self.assertEqual(s["menu_size"], 7)
            self.assertTrue(s["same_menu_as_tfn"])
            area_sum = sum(d["area_share"] for d in s["designs"])
            self.assertAlmostEqual(area_sum, 1.0, places=5)
            # D7 (226 MW >= 220 MW) keeps identical R_N across all shapes with fixed supports
            d7 = next(d for d in s["designs"] if d["label"] == "D7")
            self.assertAlmostEqual(d7["R_N"], self.menu_v8[-1]["R_N"], places=3)

    def test_trapezoidal_alpha1_not_crisp_whereas_point_core_is(self) -> None:
        by_code = {s["shape"]: s for s in self.data["shapes"]}
        for code in ("tfn", "power_05", "power_20"):
            self.assertTrue(by_code[code]["alpha_1_is_crisp"])
        for code in ("trfn_03", "trfn_05"):
            self.assertFalse(by_code[code]["alpha_1_is_crisp"])
            self.assertGreater(len(by_code[code]["alpha_1_thresholds"]), 1)

    def test_tfn_baseline_matches_archived_v8_menu(self) -> None:
        tfn = next(s for s in self.data["shapes"] if s["shape"] == "tfn")
        self.assertEqual(tfn["designs_missed_by_grid"], 2)
        self.assertEqual(tfn["missed_design_labels"], ["D2", "D6"])
        for d_new, d_old in zip(tfn["designs"], self.menu_v8):
            self.assertEqual(d_new["cost"], d_old["cost"])
            self.assertEqual(d_new["grid_cells"], d_old["grid_cells"])
            self.assertAlmostEqual(d_new["R_N"], d_old["R_N"], places=3)
            self.assertAlmostEqual(d_new["R_Pi"], d_old["R_Pi"], places=3)

    def test_for_multipliers_monotone_in_cost_and_present_in_table(self) -> None:
        rows = self.data["for_multipliers"]
        self.assertEqual([r["for_multiplier"] for r in rows], [0.5, 1.0, 1.5, 2.0])
        for r in rows:
            self.assertEqual(r["feasible_thresholds"], 73)
            self.assertGreaterEqual(r["cost_max"], r["cost_min"])
        # Modal cost at T=180 is non-decreasing in FOR multiplier
        modal_costs = [r["modal_cost_T180"] for r in rows]
        self.assertEqual(modal_costs, sorted(modal_costs))
        if self.tex is not None:
            self.assertIn(r"\label{tab:rts_mf_for}", self.tex)


if __name__ == "__main__":
    unittest.main()
