"""Statements of the supplement that are derived from archived artifacts or from the code."""
import unittest as _unittest
from pathlib import Path as _Path
_ARTICLE = _Path(__file__).resolve().parents[1] / "manuscript"
if not ((_ARTICLE / "manuscript.tex").exists() and (_ARTICLE / "supplementary.tex").exists()):
    raise _unittest.SkipTest("article text is not distributed in the public repository before publication")
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fuzzy_wkon.benchmarks import BENCHMARKS  # noqa: E402
from fuzzy_wkon.uncertain_oracle import _attained, design_weights_and_states  # noqa: E402

SUPP = (ROOT / "manuscript" / "supplementary.tex").read_text(encoding="utf-8")
GEN = ROOT / "results" / "generated"


class ArmUInfeasibilityCause(unittest.TestCase):
    def test_units_credited_at_the_target_level(self):
        bench = BENCHMARKS["pharma_adapted"]
        # per subsystem, the largest unit whose state measure reaches the target level 0.85
        x = []
        for row in bench["choices"]:
            ok = [j for j, (p, _c, w) in enumerate(row) if p >= 0.85 and w > 0]
            x.append(max(ok, key=lambda j: row[j][2]) if ok else 0)
        self.assertEqual([i + 1 for i, c in enumerate(x) if c], [2, 3, 4, 6, 10])
        weights, states = design_weights_and_states(bench, x, 0.1, 0.1)
        credited = _attained(0.85, weights, states)
        self.assertLess(credited, 40.0)
        self.assertEqual(f"{credited:.2f}", "39.99")
        audit = json.loads((GEN / "audits_v6.json").read_text())["audits"]["uncertain_all_designs"]
        self.assertEqual(audit["best_chromosome"], x)
        self.assertIn("units of five subsystems (2, 3, 4, 6 and 10)", SUPP)
        self.assertIn("$39.99$ against the threshold $40$", SUPP)


class ArtifactStatements(unittest.TestCase):
    def test_unit_specific_solver_time(self):
        d = json.loads((GEN / "rts_unit_specific_v7.json").read_text())
        times = [c["unit_specific"]["runtime_seconds"] for c in d["cells"]]
        self.assertEqual(len(times), 30)
        self.assertEqual(f"{sum(times):,.0f}", "1,363")
        self.assertEqual(round(max(times)), 234)
        self.assertIn("take $1{,}363$~s of solver time in total, the slowest $234$~s", SUPP)

    def test_published_bisection_value(self):
        v = json.loads((GEN / "uncertainty_baseline_v6.json").read_text())["oracle_verification"]
        self.assertEqual(v["published_RM_bisection"], 0.5977)
        self.assertIn("as $0.5977$ by bisection", SUPP)
        self.assertNotIn("under any evaluation level", SUPP)
        self.assertIn("$1.4(1-\\nu)$", SUPP)
        self.assertIn("$153/256 = 0.59765625$", SUPP)
        self.assertIn("$21.96$", SUPP)
        self.assertIn("$22.52$", SUPP)
        from fuzzy_wkon.uncertain_oracle import verify_example
        ex = verify_example()
        for row in ex["component_terms"]:
            for nu in (0.9, 0.8, 0.7, 0.6):
                val_str = f"{row['inv_at_1_minus_nu'][nu]:.2f}"
                token = f"\\mathbf{{{val_str}}}" if row["active"][nu] else f"${val_str}$"
                self.assertIn(token, SUPP)

    def test_interpreted_scaling_sizes(self):
        d = json.loads((GEN / "scaling_campaign.json").read_text())
        self.assertEqual(d["sizes"], [8, 10, 12, 16, 20, 24, 28, 32])
        solved = {r["n"] for r in d["rows"] if r["status"] == "completed"}
        self.assertEqual(max(solved), 12)
        self.assertIn(r"$n \in \{8, 10, 12, 16, 20, 24, 28, 32\}$ with a $12$~s budget", SUPP)

    def test_reduction_check_record(self):
        d = json.loads((GEN / "scaling_campaign_v4.json").read_text())
        rows = [r for r in d["rows"] if r["n"] <= 14]
        self.assertEqual(sum(1 for r in rows if r["reduction_check"]["agrees"]), 12)
        self.assertIn("(12 instances,", d["reduction_verification"])

    def test_bisection_comparison_table_and_crossref(self):
        """R2: Table S2 matches wei_bisection_verification_r2.json and manuscript cites Table S15."""
        data = json.loads((GEN / "wei_bisection_verification_r2.json").read_text(encoding="utf-8"))
        comp = data["bisection_comparison"]
        self.assertIn(r"\label{tab:supp_oracle_bisection}", SUPP)
        self.assertIn("Example~3", SUPP)
        self.assertIn(r"verify\_wei\_bisection\_r2.py", SUPP)
        tex_tols = {"1e-2": "10^{-2}", "1e-3": "10^{-3}", "1e-5": "10^{-5}", "1e-9": "10^{-9}"}
        for key, tex_tol in tex_tols.items():
            row = comp["rows"][key]
            self.assertIn(tex_tol, SUPP)
            self.assertIn(f"& {row['steps']} &", SUPP)
            self.assertIn(f"${row['low_round8']}$", SUPP)
            self.assertIn(f"${row['midpoint_round8']}$", SUPP)
            self.assertIn(row["low_round4"], SUPP)
            self.assertIn(row["midpoint_round4"], SUPP)
        main_tex = (ROOT / "manuscript" / "manuscript.tex").read_text(encoding="utf-8")
        self.assertIn("Supplementary Table~S15", main_tex)
        self.assertNotIn("Supplementary Table~S14", main_tex)
        aux_path = ROOT / "manuscript" / "supplementary.aux"
        if aux_path.exists():
            import re
            aux = aux_path.read_text(encoding="utf-8", errors="ignore")
            labels_map = {
                m.group(1): m.group(2)
                for m in re.finditer(r"\\newlabel\{([^}]+)\}\{\{([^}]*)\}\{", aux)
            }
            self.assertEqual(labels_map.get("tab:supp_oracle_sums"), "S1")
            self.assertEqual(labels_map.get("tab:supp_oracle_bisection"), "S2")
            self.assertEqual(labels_map.get("tab:rts_cost_c1_menu"), "S15")


if __name__ == "__main__":
    unittest.main()
