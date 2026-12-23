"""Unit tests for the R1.2 capital-cost sensitivity artifact (C0, C1 EIA 2024, C2 1,000 draws)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "generated" / "rts_cost_sensitivity_v14.json"
SUMMARY_TEX = ROOT / "manuscript" / "table_rts_cost_v14.tex"
C1_MENU_TEX = ROOT / "manuscript" / "table_rts_cost_c1_menu_v14.tex"
BASELINES_V11 = ROOT / "results" / "generated" / "baselines_v11.json"


class TestCostSensitivityV14(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        # The LaTeX tables are not distributed before publication; the JSON checks always run.
        cls.summary_tex = SUMMARY_TEX.read_text(encoding="utf-8") if SUMMARY_TEX.exists() else None
        cls.c1_tex = C1_MENU_TEX.read_text(encoding="utf-8") if C1_MENU_TEX.exists() else None
        cls.base_v11 = json.loads(BASELINES_V11.read_text(encoding="utf-8"))

    def test_c0_matches_archived_v11_baselines(self) -> None:
        c0 = self.data["C0_baseline"]
        self.assertEqual(c0["menu_size"], 7)
        self.assertEqual(c0["cost_min"], 130.0)
        self.assertEqual(c0["cost_max"], 203.0)
        self.assertEqual(c0["designs_missed_by_grid"], 2)
        rts_v11 = self.base_v11["decision"]["rts"]
        for mname in ("crisp", "w_only", "k_only"):
            self.assertAlmostEqual(
                c0["baselines"][mname]["fail_share"],
                rts_v11[mname]["fails_target"],
                places=5,
            )
            self.assertAlmostEqual(
                c0["baselines"][mname]["overpay_share"],
                rts_v11[mname]["meets_at_higher_cost"],
                places=5,
            )

    def test_c1_eia_2024_source_and_menu(self) -> None:
        src = self.data["c1_source"]
        self.assertEqual(src["usd_per_kw"]["20"], 1606)
        self.assertEqual(src["usd_per_kw"]["50"], 7073)
        self.assertEqual(src["usd_per_kw"]["76"], 4103)
        self.assertEqual(src["usd_per_kw"]["155"], 4103)
        c1 = self.data["C1_eia_2024"]
        self.assertEqual(c1["menu_size"], 11)
        self.assertEqual(c1["designs_missed_by_grid"], 3)
        self.assertAlmostEqual(sum(d["area_share"] for d in c1["menu"]), 1.0, places=5)
        self.assertEqual(sum(d["grid_cells"] for d in c1["menu"]), 30)
        if self.c1_tex is not None:
            self.assertIn(r"\label{tab:rts_cost_c1_menu}", self.c1_tex)

    def test_c2_perturbation_summary_and_table(self) -> None:
        c2 = self.data["C2_perturbation_1000"]
        self.assertEqual(c2["n_draws"], 1000)
        self.assertEqual(c2["seed"], 42)
        self.assertEqual(c2["share_with_crisp_fail_gt_0"], 1.0)
        self.assertGreater(c2["share_with_grid_misses_gt_0"], 0.5)
        if self.summary_tex is not None:
            self.assertIn(r"\label{tab:rts_cost_sensitivity}", self.summary_tex)
            self.assertIn("C1 (EIA 2024)", self.summary_tex)


if __name__ == "__main__":
    unittest.main()
