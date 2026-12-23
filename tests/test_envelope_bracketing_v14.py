"""Unit tests for the R1.3 envelope bracketing artifact (rts_envelope_bracketing_v14.json)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JSON_PATH = ROOT / "results" / "generated" / "rts_envelope_bracketing_v14.json"
TABLE_PATH = ROOT / "manuscript" / "table_rts_envelope_v14.tex"


class TestEnvelopeBracketingV14(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(JSON_PATH.read_text(encoding="utf-8"))
        cls.tex = TABLE_PATH.read_text(encoding="utf-8") if TABLE_PATH.exists() else None

    def test_all_30_cells_bracket_heterogeneous_optimum(self) -> None:
        cells = self.data["cells"]
        self.assertEqual(len(cells), 30)
        for c in cells:
            z_het = c["heterogeneous_optimum"]["cost"]
            se = c["spread_envelope"]
            me = c["multiplier_envelope"]
            self.assertLessEqual(se["Z_low"], z_het)
            self.assertLessEqual(z_het, se["Z_high"])
            self.assertLessEqual(me["Z_low"], z_het)
            self.assertLessEqual(z_het, me["Z_high"])
            if me["cost_certified"]:
                self.assertEqual(me["Z_low"], z_het)
                self.assertTrue(me["phase2_recovers_exact"])

    def test_summary_counts_and_equal_cost_witness(self) -> None:
        s = self.data["summary"]
        self.assertEqual(s["total_cells"], 30)
        self.assertEqual(s["cost_certified_global_spread_envelope"], 22)
        self.assertEqual(s["cost_certified_cellwise_multiplier_envelope"], 23)
        self.assertEqual(s["open_cells_requiring_unreduced_phase1"], 7)
        self.assertLess(s["archived_unreduced_open_cells_only_s"], s["archived_unreduced_total_s"])
        witnesses = s["design_changes_at_equal_certified_cost"]
        self.assertGreaterEqual(len(witnesses), 1)
        self.assertTrue(any(w["alpha"] == 0.5 and w["gamma"] == 0.0 and w["certified_cost"] == 180 for w in witnesses))

    def test_latex_table_lists_all_7_open_cells(self) -> None:
        if self.tex is None:
            self.skipTest("LaTeX tables are not distributed in the public repository before publication")
        self.assertIn(r"\label{tab:rts_envelope}", self.tex)
        for oc in self.data["open_cells"]:
            self.assertIn(f"[{oc['T_low']}, {oc['T_high']}]", self.tex)
            self.assertIn(f"\\${oc['Z_het']}\\,M", self.tex)


if __name__ == "__main__":
    unittest.main()
