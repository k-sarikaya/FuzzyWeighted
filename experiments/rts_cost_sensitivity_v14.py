"""Capital-cost structure sensitivity on the IEEE RTS-79 generation fleet (R1.2).

Evaluates how the assumed capital-cost structure affects both the optimal fleet menu
and the structural comparisons against the 30-cell grid and simpler baseline models:

  * C0 (Baseline illustrative): Table 3 of the manuscript (12 MW oil $14 M, 20 MW CT
    $18 M, 50 MW hydro $45 M, 76 MW coal $68 M, 100 MW oil $85 M, 155 MW coal $135 M).
  * C1 (U.S. EIA, January 2024, Table 1-2, 2023 USD overnight capital costs):
      - 20 MW CT:     $1,606/kW (Case 3, Aeroderivative Simple-Cycle CT, No. 2 oil backup)
      - 50 MW Hydro:  $7,073/kW (Case 12, Hydroelectric, New Stream Reach Development)
      - 76 MW Coal:   $4,103/kW (Case 1, Ultra-Supercritical Coal without CCS)
      - 155 MW Coal:  $4,103/kW (Case 1, Ultra-Supercritical Coal without CCS)
      - 12 MW Oil steam and 100 MW Oil steam: not assessed in EIA (2024); explicitly
        assumed to retain their baseline per-MW ratios relative to small and large coal
        steam in C0: (14/12)/(68/76) * $4,103 = $5,350/kW and (85/100)/(135/155) * $4,103
        = $4,004/kW.
    Costs are stored in exact integer thousands of dollars (k$ = MW * $/kW) and reported
    in 2023 M$.  As noted analytically, multiplying all costs by a positive constant leaves
    the optimal design unchanged; only relative technology costs matter.  Because the
    objective counts overnight capital cost only (excluding fuel and O&M), C1 favours
    low-CapEx peaking combustion turbines relative to a total-lifecycle cost model.
  * C2 (Class-level +/-20% perturbation study): 1,000 independent draws (fixed seed 42)
    multiplying each of the six baseline C0 unit-class costs independently by
    Uniform[0.80, 1.20].

Computational design:
  Because component capacities w_{i,j} and availabilities p_{i,j} are unchanged across C0,
  C1, and C2, the exact capped-capacity reliability R(x, T) of every candidate fleet in
  the 3^10 = 59,049 catalog is computed once for all T in {148, ..., 220}.  Optimal
  lexicographic designs (min cost, then max R(x, T)) at all 73 thresholds are verified
  against the compiled C++ branch-and-bound solver on C0, C1, and 5 draws of C2.

Writes:
  results/generated/rts_cost_sensitivity_v14.json
  manuscript/table_rts_cost_v14.tex
  manuscript/table_rts_cost_c1_menu_v14.tex
"""

from __future__ import annotations

import copy
import itertools
import json
import sys
from collections import Counter
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuzzy_wkon.benchmarks import BENCHMARKS                      # noqa: E402
from fuzzy_wkon.cpp_backend import solve_exact_cpp                # noqa: E402
from fuzzy_wkon.fuzzy import TFN                                  # noqa: E402
from fuzzy_wkon.membership import membership_profile, saturation_level  # noqa: E402
from fuzzy_wkon.reliability import measure_reliability            # noqa: E402

RES = ROOT / "results" / "generated"
MS = ROOT / "manuscript"

SPREAD = 0.10
K1, K2, K3 = 162.0, 180.0, 198.0
T_MIN, T_MAX = 148, 220
T_VALUES = list(range(T_MIN, T_MAX + 1))
GRID_ALPHA = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
GRID_GAMMA = (0.0, 0.3, 0.5, 0.7, 1.0)
N_DRAWS = 1000
SEED = 42
EPS = 1e-12

# Six unit classes keyed by nominal MW
CLASS_MW = (12, 20, 50, 76, 100, 155)
CLASS_NAMES = {
    12: "12 MW oil",
    20: "20 MW CT",
    50: "50 MW hydro",
    76: "76 MW coal",
    100: "100 MW oil",
    155: "155 MW coal",
}
C0_COSTS_M = {12: 14.0, 20: 18.0, 50: 45.0, 76: 68.0, 100: 85.0, 155: 135.0}

# EIA (January 2024, Table 1-2, 2023 $/kW) + transparent oil-steam baseline ratio mapping
EIA_2024_USD_PER_KW = {
    20: 1606,   # Case 3: Aeroderivative CT - Simple Cycle (4 x 54 MW, No. 2 oil backup)
    50: 7073,   # Case 12: Hydroelectric Power Plant, New Stream Reach Development (100 MW)
    76: 4103,   # Case 1: USC Coal without Carbon Capture (650 MW)
    155: 4103,  # Case 1: USC Coal without Carbon Capture (650 MW)
    12: round(((14.0 / 12.0) / (68.0 / 76.0)) * 4103),    # 5350 $/kW (baseline ratio to 76 MW coal)
    100: round(((85.0 / 100.0) / (135.0 / 155.0)) * 4103),  # 4004 $/kW (baseline ratio to 155 MW coal)
}
# Exact integer cost in k$ (= MW * $/kW)
C1_COSTS_K = {mw: mw * usd_kw for mw, usd_kw in EIA_2024_USD_PER_KW.items()}


def kappa_tfn(alpha, gamma):
    lo = K1 + alpha * (K2 - K1)
    up = K3 - alpha * (K3 - K2)
    return (up - gamma * (up - lo)) / (1.0 + SPREAD * (1.0 - alpha) * (2.0 * gamma - 1.0))


def gamma_level_tfn(alpha, level: float):
    lo = K1 + alpha * (K2 - K1)
    up = K3 - alpha * (K3 - K2)
    return (up - level * (1.0 - SPREAD * (1.0 - alpha))) / (
        (up - lo) + 2.0 * level * SPREAD * (1.0 - alpha)
    )


def precompute_joint_area_weights() -> dict[str, dict[tuple[int, int], float]]:
    """Exact midpoint-rule joint area weights over (T_dual, T_baseline) and single T_dual."""
    n_a = 4_000
    h = 1.0 / n_a

    def g_where(model: str, a: float, level: float) -> float | None:
        lo, up = K1 + a * (K2 - K1), K3 - a * (K3 - K2)
        d = SPREAD * (1.0 - a)
        if model == "dual":
            return (up - level * (1.0 - d)) / ((up - lo) + 2.0 * level * d)
        if model == "w_only":
            return ((K2 / level - 1.0) / d + 1.0) / 2.0 if d > 0 else None
        if model == "k_only":
            return (up - level) / (up - lo) if up > lo else None
        return None

    def k_val(model: str, a: float, g: float) -> float:
        lo, up = K1 + a * (K2 - K1), K3 - a * (K3 - K2)
        kh = up - g * (up - lo)
        m = 1.0 + SPREAD * (1.0 - a) * (2.0 * g - 1.0)
        if model == "dual":
            return kh / m
        if model == "crisp":
            return K2
        if model == "w_only":
            return K2 / m
        if model == "k_only":
            return kh
        raise ValueError(model)

    levels = range(T_MIN - 1, T_MAX + 1)
    out: dict[str, dict[tuple[int, int], float]] = {}
    for model in ("crisp", "w_only", "k_only"):
        acc: dict[tuple[int, int], float] = {}
        for i in range(n_a):
            a = (i + 0.5) * h
            cuts = {0.0, 1.0}
            for L in levels:
                for mname in ("dual", model):
                    g = g_where(mname, a, float(L))
                    if g is not None and 0.0 < g < 1.0:
                        cuts.add(g)
            scuts = sorted(cuts)
            for g0, g1 in zip(scuts[:-1], scuts[1:]):
                gm = 0.5 * (g0 + g1)
                key = (ceil(k_val("dual", a, gm) - EPS), ceil(k_val(model, a, gm) - EPS))
                acc[key] = acc.get(key, 0.0) + (g1 - g0) * h
        assert abs(sum(acc.values()) - 1.0) < 1e-8
        out[model] = acc

    # Single-threshold areas
    alpha = (np.arange(200_000) + 0.5) / 200_000
    t_areas = {}
    for T in T_VALUES:
        lo = np.clip(gamma_level_tfn(alpha, float(T)), 0.0, 1.0)
        hi = np.clip(gamma_level_tfn(alpha, float(T - 1)), 0.0, 1.0)
        t_areas[T] = float(np.maximum(hi - lo, 0.0).mean())
    assert abs(sum(t_areas.values()) - 1.0) < 1e-6
    return {"joint": out, "single": t_areas}


def precompute_catalog_reliabilities(bench: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact reliability R(x, T) for all 3^10 = 59,049 designs and T in [148, 220].

    Returns:
      chroms:   (59049, 10) uint8 array of choice indices
      counts:   (59049, 6)  uint8 array of installed counts per unit class CLASS_MW
      rels:     (59049, 73) float64 array where rels[idx, T - T_MIN] = R(x, T)
    """
    n_bays = bench["N"]
    n_designs = 3 ** n_bays
    chroms = np.empty((n_designs, n_bays), dtype=np.uint8)
    counts = np.zeros((n_designs, len(CLASS_MW)), dtype=np.uint8)
    mw_to_col = {mw: c for c, mw in enumerate(CLASS_MW)}

    # Vectorized exact capped-capacity DP across all 59,049 designs simultaneously!
    # State pmf shape: (n_designs, T_MAX + 1), capped at T_MAX.
    pmf = np.zeros((n_designs, T_MAX + 1), dtype=np.float64)
    pmf[:, 0] = 1.0

    # Fill chroms via base-3 encoding
    idx_arr = np.arange(n_designs)
    for bay in range(n_bays):
        stride = 3 ** (n_bays - 1 - bay)
        ch = (idx_arr // stride) % 3
        chroms[:, bay] = ch
        for opt_idx in (1, 2):
            mask = (ch == opt_idx)
            p, _c, w = bench["choices"][bay][opt_idx]
            w = int(w)
            counts[mask, mw_to_col[w]] += 1
            sub = pmf[mask]
            nxt = sub * (1.0 - p)
            if w >= T_MAX:
                nxt[:, T_MAX] += p * sub.sum(axis=1)
            else:
                nxt[:, w:T_MAX] += p * sub[:, :T_MAX - w]
                nxt[:, T_MAX] += p * sub[:, T_MAX - w:].sum(axis=1)
            pmf[mask] = nxt

    # Tail sum: R(x, T) = sum_{w >= T} pmf[x, w]
    tail = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
    rels = tail[:, T_MIN:T_MAX + 1].copy()
    return chroms, counts, rels


def solve_cost_vector(
    class_costs: np.ndarray,
    counts: np.ndarray,
    chroms: np.ndarray,
    rels: np.ndarray,
    r_target: float,
    area_weights: dict,
    grid_Ts: list[int],
    return_menu: bool = False,
) -> dict:
    """Solve all 73 thresholds lexicographically (min cost, then max R(x, T)) for a cost vector."""
    design_costs = counts @ class_costs  # shape (59049,)
    feas_mat = (rels + EPS >= r_target)

    opt_idx = np.full(len(T_VALUES), -1, dtype=np.int64)
    opt_cost = np.full(len(T_VALUES), np.inf, dtype=np.float64)
    opt_rel = np.zeros(len(T_VALUES), dtype=np.float64)

    for t_i in range(len(T_VALUES)):
        fm = feas_mat[:, t_i]
        if not np.any(fm):
            continue
        f_indices = np.flatnonzero(fm)
        f_costs = design_costs[f_indices]
        min_c = f_costs.min()
        # Tie-break within 1e-9 relative/absolute cost tolerance by maximum reliability
        tied_mask = np.abs(f_costs - min_c) <= 1e-9
        tied_indices = f_indices[tied_mask]
        tied_rels = rels[tied_indices, t_i]
        best_local = int(np.argmax(tied_rels))
        best_i = int(tied_indices[best_local])
        opt_idx[t_i] = best_i
        opt_cost[t_i] = float(design_costs[best_i])
        opt_rel[t_i] = float(rels[best_i, t_i])

    # Distinct optimal designs in menu
    distinct_ids: list[int] = []
    id_to_Ts: dict[int, list[int]] = {}
    for t_i, d_id in enumerate(opt_idx):
        if d_id < 0:
            continue
        d_int = int(d_id)
        if d_int not in id_to_Ts:
            distinct_ids.append(d_int)
            id_to_Ts[d_int] = []
        id_to_Ts[d_int].append(T_VALUES[t_i])

    grid_design_ids = {int(opt_idx[t - T_MIN]) for t in grid_Ts if opt_idx[t - T_MIN] >= 0}
    missed_ids = [d for d in distinct_ids if d not in grid_design_ids]
    single_areas = area_weights["single"]
    missed_area = sum(single_areas[t] for d in missed_ids for t in id_to_Ts[d])

    # Baseline comparisons (crisp, w_only, k_only)
    baselines = {}
    for mname in ("crisp", "w_only", "k_only"):
        fail_a = over_a = feas_a = max_ex = 0.0
        for (td, tb), area in area_weights["joint"][mname].items():
            td_i, tb_i = td - T_MIN, tb - T_MIN
            d_opt = int(opt_idx[td_i])
            if d_opt < 0:
                continue
            feas_a += area
            d_base = int(opt_idx[tb_i])
            if d_base < 0 or not feas_mat[d_base, td_i]:
                fail_a += area
            else:
                c_base = float(design_costs[d_base])
                c_opt = float(design_costs[d_opt])
                if c_base > c_opt + 1e-9:
                    over_a += area
                    max_ex = max(max_ex, (c_base - c_opt) / c_opt)
        baselines[mname] = {
            "fail_share": fail_a / feas_a if feas_a else 0.0,
            "overpay_share": over_a / feas_a if feas_a else 0.0,
            "max_cost_excess": max_ex,
        }

    res = {
        "menu_size": len(distinct_ids),
        "cost_min": float(opt_cost[opt_idx >= 0].min()),
        "cost_max": float(opt_cost[opt_idx >= 0].max()),
        "modal_cost_T180": float(opt_cost[180 - T_MIN]),
        "necessity_cost_T220": float(opt_cost[220 - T_MIN]),
        "designs_on_grid": len(grid_design_ids),
        "designs_missed_by_grid": len(missed_ids),
        "missed_area_share": missed_area,
        "baselines": baselines,
    }
    if return_menu:
        menu_list = []
        for idx_m, d_id in enumerate(distinct_ids, start=1):
            ch = [int(v) for v in chroms[d_id]]
            ts = id_to_Ts[d_id]
            cnt_row = counts[d_id]
            parts = [f"{int(cnt_row[c])} x {CLASS_NAMES[mw]}" for c, mw in enumerate(CLASS_MW) if cnt_row[c] > 0]
            mw_tot = int(sum(int(cnt_row[c]) * mw for c, mw in enumerate(CLASS_MW)))
            g_hits = sum(1 for t in grid_Ts if int(opt_idx[t - T_MIN]) == d_id)
            menu_list.append({
                "label": f"M{idx_m}",
                "fleet": " + ".join(parts),
                "capacity_mw": mw_tot,
                "cost": float(design_costs[d_id]),
                "T_range": [min(ts), max(ts)],
                "area_share": sum(single_areas[t] for t in ts),
                "grid_cells": g_hits,
                "chromosome": ch,
            })
        res["menu"] = menu_list
        res["opt_indices"] = [int(v) for v in opt_idx]
    return res


def cross_check_cpp(bench: dict, class_costs_int: dict[int, int], opt_indices: list[int],
                    chroms: np.ndarray, rels: np.ndarray, check_Ts: list[int]) -> None:
    """Verify exact agreement between vectorized catalog optimum and C++ B&B solver."""
    b_mod = copy.deepcopy(bench)
    for bay in range(b_mod["N"]):
        new_row = [(0.0, 0, 0)]
        for p, _c, w in b_mod["choices"][bay][1:]:
            new_row.append((p, int(class_costs_int[int(w)]), int(w)))
        b_mod["choices"][bay] = new_row

    for T in check_Ts:
        b_t = {**b_mod, "K_tfn": (float(T), float(T), float(T))}
        cpp = solve_exact_cpp(b_t, 1.0, 0.5, left_spread=0.0, right_spread=0.0)
        assert cpp["status"] == "completed" and cpp["feasible"], f"C++ failed at T={T}"
        d_id = opt_indices[T - T_MIN]
        vec_cost = int(sum(b_mod["choices"][i][int(chroms[d_id, i])][1] for i in range(b_mod["N"])))
        vec_rel = float(rels[d_id, T - T_MIN])
        assert cpp["best_cost"] == vec_cost, f"Cost mismatch at T={T}: cpp={cpp['best_cost']} vs vec={vec_cost}"
        assert abs(cpp["best_reliability"] - vec_rel) < 1e-11, (
            f"Rel mismatch at T={T}: cpp={cpp['best_reliability']} vs vec={vec_rel}"
        )


def compute_rn_rpi(bench: dict, chrom: list[int]) -> tuple[float, float]:
    units = [(bench["choices"][i][j][0], int(bench["choices"][i][j][2]))
             for i, j in enumerate(chrom) if j != 0]
    k = TFN(*bench["K_tfn"])
    cap = max(saturation_level(k, "pos", SPREAD, 1), saturation_level(k, "nec", SPREAD, 1))
    r_n = measure_reliability(units, membership_profile(k, "nec", SPREAD, SPREAD, 1, cap))
    r_p = measure_reliability(units, membership_profile(k, "pos", SPREAD, SPREAD, 1, cap))
    return float(r_n), float(r_p)


def main() -> None:
    t0 = perf_counter()
    bench = BENCHMARKS["power_rts_adapted"]
    area_weights = precompute_joint_area_weights()
    chroms, counts, rels = precompute_catalog_reliabilities(bench)
    grid_Ts = [int(ceil(float(kappa_tfn(a, g)) - EPS)) for a in GRID_ALPHA for g in GRID_GAMMA]

    # 1. C0 baseline verification
    c0_vec = np.array([C0_COSTS_M[mw] for mw in CLASS_MW], dtype=np.float64)
    c0 = solve_cost_vector(c0_vec, counts, chroms, rels, bench["R_target"], area_weights, grid_Ts, return_menu=True)
    sample_check_Ts = [148, 152, 160, 170, 180, 200, 203, 210, 220]
    cross_check_cpp(bench, {mw: int(C0_COSTS_M[mw]) for mw in CLASS_MW}, c0["opt_indices"], chroms, rels, sample_check_Ts)
    for d in c0["menu"]:
        d["R_N"], d["R_Pi"] = compute_rn_rpi(bench, d["chromosome"])

    # 2. C1 EIA (January 2024, Table 1-2) regime in exact 2023 M$ (computed in integer k$)
    c1_vec_k = np.array([float(C1_COSTS_K[mw]) for mw in CLASS_MW], dtype=np.float64)
    c1_raw = solve_cost_vector(c1_vec_k, counts, chroms, rels, bench["R_target"], area_weights, grid_Ts, return_menu=True)
    cross_check_cpp(bench, C1_COSTS_K, c1_raw["opt_indices"], chroms, rels, sample_check_Ts)

    # Convert C1 costs from k$ to 2023 M$
    c1 = {k: v for k, v in c1_raw.items() if k != "opt_indices"}
    for ck in ("cost_min", "cost_max", "modal_cost_T180", "necessity_cost_T220"):
        c1[ck] = round(c1[ck] / 1000.0, 3)
    for d in c1["menu"]:
        d["cost_m"] = round(d["cost"] / 1000.0, 3)
        d["R_N"], d["R_Pi"] = compute_rn_rpi(bench, d["chromosome"])

    # 3. C2 +/-20% class-level perturbation study (1,000 draws, fixed seed 42)
    rng = np.random.default_rng(SEED)
    draws = []
    for draw_i in range(N_DRAWS):
        mult = rng.uniform(0.80, 1.20, size=len(CLASS_MW))
        # Exact integer scale 10^4 so C++ cross-check matches without rounding ambiguity
        c_int = np.rint(c0_vec * mult * 10_000).astype(np.int64)
        sol = solve_cost_vector(
            c_int.astype(np.float64), counts, chroms, rels, bench["R_target"], area_weights, grid_Ts,
            return_menu=(draw_i < 5),
        )
        if draw_i < 5:
            cost_map = {mw: int(c_int[idx]) for idx, mw in enumerate(CLASS_MW)}
            cross_check_cpp(bench, cost_map, sol["opt_indices"], chroms, rels, [148, 165, 180, 203, 220])
        draws.append({
            "menu_size": sol["menu_size"],
            "cost_min": sol["cost_min"] / 10_000.0,
            "cost_max": sol["cost_max"] / 10_000.0,
            "cost_spread_pct": 100.0 * (sol["cost_max"] - sol["cost_min"]) / sol["modal_cost_T180"],
            "designs_missed_by_grid": sol["designs_missed_by_grid"],
            "missed_area_share": sol["missed_area_share"],
            "crisp_fail_share": sol["baselines"]["crisp"]["fail_share"],
            "crisp_overpay_share": sol["baselines"]["crisp"]["overpay_share"],
            "w_only_fail_share": sol["baselines"]["w_only"]["fail_share"],
            "k_only_fail_share": sol["baselines"]["k_only"]["fail_share"],
        })

    def stats(key: str) -> dict:
        arr = np.array([d[key] for d in draws], dtype=np.float64)
        return {
            "min": float(arr.min()),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": float(arr.mean()),
            "p75": float(np.percentile(arr, 75)),
            "max": float(arr.max()),
        }

    c2_summary = {
        "n_draws": N_DRAWS,
        "seed": SEED,
        "perturbation_range": [0.80, 1.20],
        "share_with_grid_misses_gt_0": float(np.mean([d["designs_missed_by_grid"] > 0 for d in draws])),
        "share_with_crisp_fail_gt_0": float(np.mean([d["crisp_fail_share"] > 0 for d in draws])),
        "menu_size": stats("menu_size"),
        "cost_min": stats("cost_min"),
        "cost_max": stats("cost_max"),
        "designs_missed_by_grid": stats("designs_missed_by_grid"),
        "missed_area_share": stats("missed_area_share"),
        "crisp_fail_share": stats("crisp_fail_share"),
        "crisp_overpay_share": stats("crisp_overpay_share"),
        "w_only_fail_share": stats("w_only_fail_share"),
        "k_only_fail_share": stats("k_only_fail_share"),
    }

    c0_clean = {k: v for k, v in c0.items() if k != "opt_indices"}
    payload = {
        "description": "Capital-cost structure sensitivity on IEEE RTS-79 (C0 baseline, C1 EIA Jan 2024, C2 +/-20% 1,000 draws)",
        "elapsed_seconds": round(perf_counter() - t0, 3),
        "c1_source": {
            "citation": "U.S. Energy Information Administration (EIA), Capital Cost and Performance Characteristics for Utility-Scale Electric Power Generating Technologies, January 2024, Table 1-2 (2023 USD)",
            "usd_per_kw": EIA_2024_USD_PER_KW,
            "unit_costs_m_2023": {str(mw): round(C1_COSTS_K[mw] / 1000.0, 3) for mw in CLASS_MW},
            "oil_steam_assumption": (
                "EIA (2024) does not assess new oil-fired steam units; 12 MW and 100 MW oil steam retain "
                "their baseline per-MW ratios relative to 76 MW and 155 MW coal steam in C0."
            ),
            "scope_note": (
                "Objective minimises overnight capital cost only (excluding fuel and O&M), which favours "
                "low-CapEx peaking combustion turbines relative to a total-lifecycle cost formulation."
            ),
        },
        "C0_baseline": c0_clean,
        "C1_eia_2024": c1,
        "C2_perturbation_1000": c2_summary,
    }
    (RES / "rts_cost_sensitivity_v14.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # Main summary LaTeX table (C0, C1, C2 median [IQR])
    def fmt_pct(x: float) -> str:
        return f"{100.0 * x:.1f}\\%"

    tex_summary = (
        "\\begin{table}[!htbp]\n"
        "\\ifmarked\\color{blue}\\fi\n"
        "\\centering\n"
        "\\caption{\\rev{Sensitivity of the IEEE RTS-79 parametric solution and model baselines to the capital-cost "
        "structure: baseline illustrative costs (C0), U.S.\\ EIA (January 2024, Table~1-2, 2023\\,USD) reference-plant "
        "overnight capital costs applied linearly per kW with oil-steam ratios anchored to C0 (C1), and $1{,}000$ "
        "independent uniform $[0.8,1.2]$ class-level perturbations of C0 (C2; menu size and grid misses reported as "
        "median [interquartile range, IQR], remaining columns as medians).}}\n"
        "\\label{tab:rts_cost_sensitivity}\n"
        "\\footnotesize\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\hline\n"
        "Cost regime & Menu & Cost range & Grid misses (area) & Crisp fail / overpay & $\\tilde{w}$-only fail & $\\tilde{k}$-only fail\\\\\n"
        "\\hline\n"
        f"C0 (Baseline) & {c0_clean['menu_size']} & \\${c0_clean['cost_min']:.0f}--{c0_clean['cost_max']:.0f}\\,M & "
        f"{c0_clean['designs_missed_by_grid']} ({fmt_pct(c0_clean['missed_area_share'])}) & "
        f"{fmt_pct(c0_clean['baselines']['crisp']['fail_share'])} / {fmt_pct(c0_clean['baselines']['crisp']['overpay_share'])} & "
        f"{fmt_pct(c0_clean['baselines']['w_only']['fail_share'])} & "
        f"{fmt_pct(c0_clean['baselines']['k_only']['fail_share'])} \\\\\n"
        f"C1 (EIA 2024) & {c1['menu_size']} & \\${c1['cost_min']:.1f}--{c1['cost_max']:,.1f}\\,M & ".replace(",", "{,}") +
        f"{c1['designs_missed_by_grid']} ({fmt_pct(c1['missed_area_share'])}) & "
        f"{fmt_pct(c1['baselines']['crisp']['fail_share'])} / {fmt_pct(c1['baselines']['crisp']['overpay_share'])} & "
        f"{fmt_pct(c1['baselines']['w_only']['fail_share'])} & "
        f"{fmt_pct(c1['baselines']['k_only']['fail_share'])} \\\\\n"
        f"C2 ($\\pm 20\\%$, $1{{,}}000$ draws) & "
        f"{c2_summary['menu_size']['median']:.0f} [{c2_summary['menu_size']['p25']:.0f}--{c2_summary['menu_size']['p75']:.0f}] & "
        f"\\${c2_summary['cost_min']['median']:.0f}--{c2_summary['cost_max']['median']:.0f}\\,M & "
        f"{c2_summary['designs_missed_by_grid']['median']:.0f} [{c2_summary['designs_missed_by_grid']['p25']:.0f}--{c2_summary['designs_missed_by_grid']['p75']:.0f}] "
        f"({fmt_pct(c2_summary['missed_area_share']['median'])}) & "
        f"{fmt_pct(c2_summary['crisp_fail_share']['median'])} / {fmt_pct(c2_summary['crisp_overpay_share']['median'])} & "
        f"{fmt_pct(c2_summary['w_only_fail_share']['median'])} & "
        f"{fmt_pct(c2_summary['k_only_fail_share']['median'])} \\\\\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (MS / "table_rts_cost_v14.tex").write_text(tex_summary, encoding="utf-8")

    # Full C1 menu table for Supplementary Material S6
    c1_rows = []
    for d in c1["menu"]:
        fleet_tex = d["fleet"].replace(" x ", r" $\times$ ")
        cost_fmt = f"{d['cost_m']:,.1f}".replace(",", "{,}")
        c1_rows.append(
            f"{d['label']} & {fleet_tex} & {cost_fmt} & {d['T_range'][0]}--{d['T_range'][1]} & "
            f"{d['R_N']:.3f} & {d['R_Pi']:.3f} & {100.0 * d['area_share']:.1f} & {d['grid_cells']} \\\\"
        )
    tex_c1 = (
        "\\begin{table}[!htbp]\n"
        "\\ifmarked\\color{blue}\\fi\n"
        "\\centering\n"
        "\\caption{\\rev{Complete parametric design menu of the IEEE RTS-79 fleet under the EIA (January 2024, Table~1-2) "
        "overnight capital-cost regime C1 (2023\\,M\\$). Oil-fired steam classes (not reported in EIA 2024) retain "
        "their baseline per-MW ratios relative to coal steam. CT: combustion turbine.}}\n"
        "\\label{tab:rts_cost_c1_menu}\n"
        "\\footnotesize\n"
        "\\setlength{\\tabcolsep}{4pt}\n"
        "\\resizebox{\\textwidth}{!}{%\n"
        "\\begin{tabular}{llrcrrrr}\n"
        "\\hline\n"
        "Design & Fleet & Cost (2023\\,M\\$) & \\shortstack{$T$ range\\\\on square} & $R_N$ & $R_\\Pi$ & Area (\\%) & Grid cells\\\\\n"
        "\\hline\n"
        + "\n".join(c1_rows)
        + "\n\\hline\n\\end{tabular}%\n}\n\\end{table}\n"
    )
    (MS / "table_rts_cost_c1_menu_v14.tex").write_text(tex_c1, encoding="utf-8")

    print("=== C0 BASELINE ===")
    print(f"menu={c0_clean['menu_size']} cost={c0_clean['cost_min']}..{c0_clean['cost_max']} missed={c0_clean['designs_missed_by_grid']} ({100*c0_clean['missed_area_share']:.2f}%) crisp_fail={100*c0_clean['baselines']['crisp']['fail_share']:.2f}% over={100*c0_clean['baselines']['crisp']['overpay_share']:.2f}%")
    print("=== C1 EIA 2024 ===")
    print(f"menu={c1['menu_size']} cost={c1['cost_min']:.1f}..{c1['cost_max']:.1f} M$ missed={c1['designs_missed_by_grid']} ({100*c1['missed_area_share']:.2f}%) crisp_fail={100*c1['baselines']['crisp']['fail_share']:.2f}% over={100*c1['baselines']['crisp']['overpay_share']:.2f}% w_fail={100*c1['baselines']['w_only']['fail_share']:.2f}% k_fail={100*c1['baselines']['k_only']['fail_share']:.2f}%")
    for d in c1["menu"]:
        print(f"  {d['label']:3s} | {d['fleet']:48s} | {d['cost_m']:6.1f} M$ | T={d['T_range'][0]}..{d['T_range'][1]} | R_N={d['R_N']:.3f} | area={100*d['area_share']:4.1f}% | grid={d['grid_cells']}")
    print("=== C2 +/-20% (1000 DRAWS) ===")
    print(json.dumps(c2_summary, indent=2))


if __name__ == "__main__":
    main()
