"""Standalone reproducibility script for Wei et al. (2025a), Examples 2 and 3 (R2).

Compares the feasible lower-endpoint rule of ``reliability_measure()`` against
the midpoint rule of Algorithm 2 (Steps 4-5) of Wei et al. (2025a, Symmetry 17:908)
across stopping tolerances {1e-2, 1e-3, 1e-5, 1e-9} in exact rational arithmetic
and IEEE-754 floating-point arithmetic. Also prints the jump-discontinuity check
at nu = 0.6, the reversed-indicator check of Theorem 4, the full seven-step trace
at tolerance 0.01, and the Arm U invariance check at working tolerance 1e-9.

Run from the repository root:
    PYTHONPATH=src python experiments/verify_wei_bisection_r2.py

Writes:
    results/generated/wei_bisection_verification_r2.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuzzy_wkon.benchmarks import BENCHMARKS  # noqa: E402
from fuzzy_wkon.uncertain_oracle import (  # noqa: E402
    bisection_bracket_trace,
    design_weights_and_states,
    verify_example,
)

GEN = ROOT / "results" / "generated"
OUT = GEN / "wei_bisection_verification_r2.json"
UB_PATH = GEN / "uncertainty_baseline_v6.json"


def check_arm_u_invariance() -> dict[str, dict[str, object]]:
    """Check whether lower-endpoint and midpoint agree on Arm U benchmarks at 1e-9."""
    ub = json.loads(UB_PATH.read_text(encoding="utf-8"))
    ph = BENCHMARKS["pharma_adapted"]
    best_ph = [max(range(len(row)), key=lambda j: row[j][0]) for row in ph["choices"]]
    fy = BENCHMARKS["fyffe_adapted"]
    fy_row = next(r for r in ub["rows"] if r["benchmark"] == "fyffe_adapted")
    fy_design = list(fy_row["uncertain"]["design"])

    results: dict[str, dict[str, object]] = {}
    for label, bench, design, thr in (
        ("pharma_max_design", ph, best_ph, float(ph["K_tfn"][1])),
        ("fyffe_optimal_design", fy, fy_design, float(fy["K_tfn"][1])),
    ):
        w, s = design_weights_and_states(bench, design, 0.1, 0.1)
        tr_weak = bisection_bracket_trace(w, s, thr, tolerance=1e-9, strict=False)
        tr_strict = bisection_bracket_trace(w, s, thr, tolerance=1e-9, strict=True)
        results[label] = {
            "threshold": thr,
            "steps": tr_weak["steps"],
            "low": tr_weak["low"],
            "high": tr_weak["high"],
            "midpoint": tr_weak["midpoint"],
            "low_round4": f"{tr_weak['low']:.4f}",
            "midpoint_round4": f"{tr_weak['midpoint']:.4f}",
            "strict_equals_weak": (
                tr_weak["low"] == tr_strict["low"] and tr_weak["high"] == tr_strict["high"]
            ),
            "abs_diff_mid_minus_low": abs(float(tr_weak["midpoint"]) - float(tr_weak["low"])),
        }
    return results


def main() -> None:
    ex = verify_example()
    comp = ex["bisection_comparison"]
    arm_u = check_arm_u_invariance()

    print("=== Exact jump boundary and indicator orientation (Wei et al. 2025a, Example 2) ===")
    print(f"Active sum S(0.6)                 = {ex['computed_sums'][0.6]:.2f} (>= 24)")
    print(f"Right-hand limit lim_{{nu->0.6+}}   = {ex['right_limit_at_0.6']:.2f} (< 24)")
    print(f"Traverse RM (step 0.1)            = {ex['traverse_RM_at_step_0.1']:.1f}")
    print(f"Exact supremum RM                 = 0.6")
    print(f"Reversed indicator S_rev(1.0)     = {comp['reversed_indicator_sum_at_1']:.2f} "
          f"(Alg. 2 returns {comp['reversed_indicator_returns']:.1f})")
    print(f"Strict (>) vs weak (>=) identical = {comp['strict_vs_weak_identical']}")

    print("\n=== Bisection comparison: stopping rule U - L <= eps ===")
    header = (
        f"{'eps':>6s} {'n':>3s} {'Lower L (R1)':>14s} {'Upper U':>14s} "
        f"{'Midpoint M (Alg2)':>18s} {'L(4dp)':>7s} {'M(4dp)':>7s} {'M feas?':>8s}"
    )
    print(header)
    print("-" * len(header))
    for key in ("1e-2", "1e-3", "1e-5", "1e-9"):
        r = comp["rows"][key]
        print(
            f"{key:>6s} {r['steps']:3d} {r['low_float']:14.8f} {r['high_float']:14.8f} "
            f"{r['midpoint_float']:18.8f} {r['low_round4']:>7s} {r['midpoint_round4']:>7s} "
            f"{str(r['midpoint_feasible']):>8s}"
        )

    print("\n=== Seven-step trace at eps = 1e-2 (exact printed inputs) ===")
    print(f"{'step':>4s} {'mid m':>12s} {'S(m)':>14s} {'new L':>12s} {'new U':>12s}")
    for row in comp["trace_tol_0.01"]:
        print(
            f"{row['step']:4d} {row['mid']:12.7f} {row['sum']:14.7f} "
            f"{row['low']:12.7f} {row['high']:12.7f}"
        )

    print("\n=== Arm U invariance check (eps = 1e-9) ===")
    for name, info in arm_u.items():
        print(
            f"{name}: L={info['low']:.10f} ({info['low_round4']}), "
            f"M={info['midpoint']:.10f} ({info['midpoint_round4']}), "
            f"strict==weak: {info['strict_equals_weak']}"
        )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Wei, Shi & Zhang (2025a), Symmetry 17(6), 908, Examples 2-3, Algorithm 2, Tables 3-5",
        "exact_RM": 0.6,
        "S_at_0.6": ex["computed_sums"][0.6],
        "right_limit_at_0.6": ex["right_limit_at_0.6"],
        "traverse_RM_at_step_0.1": ex["traverse_RM_at_step_0.1"],
        "published_RM_traverse": ex["published_RM_traverse"],
        "published_RM_bisection": ex["published_RM_bisection"],
        "bisection_comparison": comp,
        "arm_u_invariance_1e-9": arm_u,
    }
    OUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Refresh only oracle_verification inside uncertainty_baseline_v6.json (rows untouched)
    ub = json.loads(UB_PATH.read_text(encoding="utf-8"))
    ub["oracle_verification"] = ex
    UB_PATH.write_text(json.dumps(ub, indent=2) + "\n", encoding="utf-8")
    print(f"\nwritten: {OUT}")


if __name__ == "__main__":
    main()
