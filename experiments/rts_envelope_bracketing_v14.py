"""Envelope bracketing of unit-specific capacity spreads on the IEEE RTS-79 fleet (R1.3).

Under component-specific proportional spreads (delta_{i,l}, delta_{i,r}), Theorem 1 no
longer reduces a policy cell (alpha, gamma) to a single scalar threshold because the
capacity multiplier

    m_i(alpha, gamma) = (1 - gamma) * (1 - delta_{i,l} * (1 - alpha))
                        + gamma * (1 + delta_{i,r} * (1 - alpha))

depends on the unit class.  Monotonicity of the weighted k-out-of-n:G structure in
component capacities nevertheless yields two single-threshold bounds at every cell:

  1. Global spread envelope:
       m_pes(alpha, gamma) from (max_i delta_{i,l}, min_i delta_{i,r})
       m_opt(alpha, gamma) from (min_i delta_{i,l}, max_i delta_{i,r})
  2. Tighter cell-wise multiplier envelope:
       m_min(alpha, gamma) = min_i m_i(alpha, gamma)
       m_max(alpha, gamma) = max_i m_i(alpha, gamma)

Since m_pes <= m_min <= m_i <= m_max <= m_opt and modal capacities w_i are integers,
setting T_high = ceil(k^alpha(gamma) / m_min) and T_low = ceil(k^alpha(gamma) / m_max)
brackets the heterogeneous minimum cost:

    Z*(T_low) <= Z*_het(alpha, gamma) <= Z*(T_high).

Whenever Z*(T_low) == Z*(T_high), the minimum cost Z*_het is certified by two scalar
crisp solves without running Phase 1 of the unreduced search; Phase 2 then evaluates
only candidate fleets of that certified cost under the heterogeneous capacities.
Only the remaining cells with Z*(T_low) < Z*(T_high) require the full unreduced search.

Writes:
  results/generated/rts_envelope_bracketing_v14.json
  manuscript/table_rts_envelope_v14.tex
"""

from __future__ import annotations

import csv
import itertools
import json
import sys
from fractions import Fraction
from math import ceil
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuzzy_wkon.benchmarks import BENCHMARKS                        # noqa: E402
from fuzzy_wkon.cpp_backend import solve_exact_cpp                  # noqa: E402
from fuzzy_wkon.solver import evaluate_design, prepare_options      # noqa: E402
from fuzzy_wkon.reliability import capped_distribution              # noqa: E402

RES = ROOT / "results" / "generated"
MS = ROOT / "manuscript"
ALPHAS = ("0.0", "0.3", "0.5", "0.7", "0.9", "1.0")
GAMMAS = ("0.0", "0.3", "0.5", "0.7", "1.0")


def load_unit_spread_fracs() -> dict[int, tuple[Fraction, Fraction]]:
    with open(ROOT / "data" / "original" / "ieee_rts79_units.csv", encoding="utf-8") as f:
        return {
            int(r["capacity_mw"]): (Fraction(r["derate_low"]), Fraction(r["derate_high"]))
            for r in csv.DictReader(f)
        }


def k_hurwicz_frac(k_tfn: tuple[float, float, float], a: Fraction, g: Fraction) -> Fraction:
    k1, k2, k3 = (Fraction(str(v)) for v in k_tfn)
    lo = k1 + a * (k2 - k1)
    up = k3 - a * (k3 - k2)
    return up - g * (up - lo)


def mult_frac(dl: Fraction, dr: Fraction, a: Fraction, g: Fraction) -> Fraction:
    return (1 - g) * (1 - dl * (1 - a)) + g * (1 + dr * (1 - a))


def ceil_frac(x: Fraction) -> int:
    return -(-x.numerator // x.denominator)


def solve_crisp_threshold(bench: dict, T: int, cache: dict[int, dict]) -> dict:
    if T not in cache:
        b_crisp = {**bench, "K_tfn": (float(T), float(T), float(T))}
        res = solve_exact_cpp(b_crisp, 1.0, 0.5, left_spread=0.0, right_spread=0.0)
        cache[T] = res
    return cache[T]


def evaluate_heterogeneous(options, threshold: int, r_target: float, chrom: list[int]) -> tuple[int, float, bool]:
    from math import gcd
    selected = []
    total_cost = 0
    div = threshold
    for row, choice_idx in zip(options, chrom):
        opt = next(o for o in row if o.choice_index == choice_idx)
        total_cost += opt.cost
        if opt.choice_index != 0:
            selected.append((opt.reliability, opt.weight_scaled))
            div = gcd(div, opt.weight_scaled)
    div = div or 1
    reduced = [(p, w // div) for p, w in selected]
    pmf = capped_distribution(reduced, threshold // div)
    rel = pmf[-1]
    return total_cost, rel, (rel + 1e-12 >= r_target)


def main() -> None:
    bench = BENCHMARKS["power_rts_adapted"]
    unit_fracs = load_unit_spread_fracs()
    unit_floats = {mw: (float(dl), float(dr)) for mw, (dl, dr) in unit_fracs.items()}
    unit_struct = [
        [(0.0, 0.0)] + [unit_floats[w] for _p, _c, w in bay[1:]]
        for bay in bench["choices"]
    ]

    archived = json.loads((RES / "rts_unit_specific_v7.json").read_text(encoding="utf-8"))
    archived_by_cell = {(round(c["alpha"], 2), round(c["gamma"], 2)): c for c in archived["cells"]}

    max_dl = max(dl for dl, _ in unit_fracs.values())
    min_dl = min(dl for dl, _ in unit_fracs.values())
    max_dr = max(dr for _, dr in unit_fracs.values())
    min_dr = min(dr for _, dr in unit_fracs.values())

    # Pre-index designs by modal cost for iso-cost Phase 2 check
    designs_by_cost: dict[int, list[list[int]]] = {}
    for comb in itertools.product(range(3), repeat=bench["N"]):
        c = sum(bench["choices"][i][j][1] for i, j in enumerate(comb))
        designs_by_cost.setdefault(c, []).append(list(comb))

    crisp_cache: dict[int, dict] = {}
    t_start = perf_counter()

    cells_out = []
    closed_spread_env = 0
    closed_mult_env = 0
    design_diff_when_cost_closed = []

    for a_str in ALPHAS:
        for g_str in GAMMAS:
            a, g = Fraction(a_str), Fraction(g_str)
            af, gf = float(a), float(g)
            kh = k_hurwicz_frac(bench["K_tfn"], a, g)

            # 1. Global spread envelope: (max dl, min dr) vs (min dl, max dr)
            m_pes = mult_frac(max_dl, min_dr, a, g)
            m_opt = mult_frac(min_dl, max_dr, a, g)
            T_high_spread = ceil_frac(kh / m_pes)
            T_low_spread = ceil_frac(kh / m_opt)
            z_high_spread = solve_crisp_threshold(bench, T_high_spread, crisp_cache)["best_cost"]
            z_low_spread = solve_crisp_threshold(bench, T_low_spread, crisp_cache)["best_cost"]

            # 2. Cell-wise multiplier envelope: min_i m_i vs max_i m_i
            m_vals = [mult_frac(dl, dr, a, g) for dl, dr in unit_fracs.values()]
            m_min, m_max = min(m_vals), max(m_vals)
            T_high_mult = ceil_frac(kh / m_min)
            T_low_mult = ceil_frac(kh / m_max)
            sol_high = solve_crisp_threshold(bench, T_high_mult, crisp_cache)
            sol_low = solve_crisp_threshold(bench, T_low_mult, crisp_cache)
            z_high_mult = sol_high["best_cost"]
            z_low_mult = sol_low["best_cost"]

            ref = archived_by_cell[(round(af, 2), round(gf, 2))]
            z_het = ref["unit_specific"]["cost"]
            chrom_het = ref["unit_specific"]["chromosome"]
            chrom_common = ref["common"]["chromosome"]

            assert z_low_spread <= z_het <= z_high_spread, f"Spread envelope violated at {(af, gf)}"
            assert z_low_mult <= z_het <= z_high_mult, f"Multiplier envelope violated at {(af, gf)}"

            spread_closed = (z_low_spread == z_high_spread)
            mult_closed = (z_low_mult == z_high_mult)
            if spread_closed:
                closed_spread_env += 1
            if mult_closed:
                closed_mult_env += 1

            # Iso-cost Phase 2 verification when cost is certified by multiplier envelope
            iso_cost_candidates = 0
            phase2_recovers_exact = None
            if mult_closed:
                cands = designs_by_cost.get(z_low_mult, [])
                iso_cost_candidates = len(cands)
                options_het, thr_het, _sc = prepare_options(bench, af, gf, unit_spreads=unit_struct)
                best_rel = -1.0
                best_chrom = None
                for cand in cands:
                    _c, rel, feas = evaluate_heterogeneous(options_het, thr_het, bench["R_target"], cand)
                    if feas and rel > best_rel + 1e-12:
                        best_rel = rel
                        best_chrom = cand
                assert best_chrom == chrom_het, (
                    f"Iso-cost Phase 2 mismatch at {(af, gf)}: {best_chrom} vs {chrom_het}"
                )
                phase2_recovers_exact = True
                if sol_low["best_chromosome"] != chrom_het or sol_high["best_chromosome"] != chrom_het:
                    design_diff_when_cost_closed.append({
                        "alpha": af,
                        "gamma": gf,
                        "certified_cost": z_het,
                        "T_low": T_low_mult,
                        "T_high": T_high_mult,
                        "envelope_low_design": sol_low["best_chromosome"],
                        "envelope_high_design": sol_high["best_chromosome"],
                        "heterogeneous_design": chrom_het,
                        "common_spread_design": chrom_common,
                        "iso_cost_designs_checked": iso_cost_candidates,
                    })

            cells_out.append({
                "alpha": af,
                "gamma": gf,
                "spread_envelope": {
                    "T_low": T_low_spread,
                    "T_high": T_high_spread,
                    "Z_low": z_low_spread,
                    "Z_high": z_high_spread,
                    "cost_certified": spread_closed,
                },
                "multiplier_envelope": {
                    "m_min": float(m_min),
                    "m_max": float(m_max),
                    "T_low": T_low_mult,
                    "T_high": T_high_mult,
                    "Z_low": z_low_mult,
                    "Z_high": z_high_mult,
                    "cost_certified": mult_closed,
                    "iso_cost_candidates": iso_cost_candidates,
                    "phase2_recovers_exact": phase2_recovers_exact,
                },
                "heterogeneous_optimum": {
                    "cost": z_het,
                    "chromosome": chrom_het,
                    "unreduced_runtime_s": ref["unit_specific"]["runtime_seconds"],
                },
            })

    elapsed = perf_counter() - t_start
    open_cells = [c for c in cells_out if not c["multiplier_envelope"]["cost_certified"]]
    saved_unreduced_s = sum(
        c["heterogeneous_optimum"]["unreduced_runtime_s"]
        for c in cells_out if c["multiplier_envelope"]["cost_certified"]
    )
    remaining_unreduced_s = sum(
        c["heterogeneous_optimum"]["unreduced_runtime_s"]
        for c in open_cells
    )

    payload = {
        "description": "Envelope bracketing for unit-specific spreads on IEEE RTS-79 (30-cell grid)",
        "unit_spreads": {str(k): [float(dl), float(dr)] for k, (dl, dr) in unit_fracs.items()},
        "global_spread_bounds": {
            "pessimistic_dl_dr": [float(max_dl), float(min_dr)],
            "optimistic_dl_dr": [float(min_dl), float(max_dr)],
        },
        "summary": {
            "total_cells": len(cells_out),
            "cost_certified_global_spread_envelope": closed_spread_env,
            "cost_certified_cellwise_multiplier_envelope": closed_mult_env,
            "open_cells_requiring_unreduced_phase1": len(open_cells),
            "unique_scalar_thresholds_solved": len(crisp_cache),
            "envelope_and_isocost_phase2_wall_s": round(elapsed, 4),
            "archived_unreduced_total_s": round(saved_unreduced_s + remaining_unreduced_s, 2),
            "archived_unreduced_open_cells_only_s": round(remaining_unreduced_s, 2),
            "design_changes_at_equal_certified_cost": design_diff_when_cost_closed,
        },
        "open_cells": [
            {
                "alpha": c["alpha"],
                "gamma": c["gamma"],
                "T_low": c["multiplier_envelope"]["T_low"],
                "T_high": c["multiplier_envelope"]["T_high"],
                "Z_low": c["multiplier_envelope"]["Z_low"],
                "Z_high": c["multiplier_envelope"]["Z_high"],
                "Z_het": c["heterogeneous_optimum"]["cost"],
                "unreduced_runtime_s": round(c["heterogeneous_optimum"]["unreduced_runtime_s"], 3),
            }
            for c in open_cells
        ],
        "cells": cells_out,
    }
    (RES / "rts_envelope_bracketing_v14.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Write concise supplementary table of open cells + equal-cost design witness
    rows_tex = []
    for oc in payload["open_cells"]:
        rows_tex.append(
            f"{oc['alpha']:.1f} & {oc['gamma']:.1f} & "
            f"[{oc['T_low']}, {oc['T_high']}] & "
            f"[\\${oc['Z_low']}\\,M, \\${oc['Z_high']}\\,M] & "
            f"\\${oc['Z_het']}\\,M & {oc['unreduced_runtime_s']:.2f} \\\\"
        )
    tex = (
        "\\begin{table}[!htbp]\n"
        "\\ifmarked\\color{blue}\\fi\n"
        "\\centering\n"
        "\\caption{\\rev{Policy cells of the IEEE RTS-79 unit-specific spread experiment in which the "
        "cell-wise multiplier envelope $[Z^*(T_{\\mathrm{low}}), Z^*(T_{\\mathrm{high}})]$ leaves a "
        "strict cost gap and therefore invokes the unreduced Phase~1 search (7 of 30 cells; in the "
        f"remaining {closed_mult_env} cells the two scalar bounds coincide and certify $Z^*_{{\\mathrm{{het}}}}$ directly).}}}}\n"
        "\\label{tab:rts_envelope}\n"
        "\\footnotesize\n"
        "\\begin{tabular}{cccccc}\n"
        "\\hline\n"
        "$\\alpha$ & $\\gamma$ & $[T_{\\mathrm{low}}, T_{\\mathrm{high}}]$ (MW) & "
        "Cost bracket & Certified $Z^*_{\\mathrm{het}}$ & Unreduced time (s)\\\\\n"
        "\\hline\n"
        + "\n".join(rows_tex)
        + "\n\\hline\n\\end{tabular}\n\\end{table}\n"
    )
    (MS / "table_rts_envelope_v14.tex").write_text(tex, encoding="utf-8")

    print(json.dumps(payload["summary"], indent=2))
    print("Open cells:", json.dumps(payload["open_cells"], indent=2))


if __name__ == "__main__":
    main()
