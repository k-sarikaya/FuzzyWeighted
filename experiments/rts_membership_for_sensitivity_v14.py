"""Membership-function shape and component FOR sensitivity on the IEEE RTS-79 fleet (R1.4).

Part A -- Membership-function shape invariance and sensitivity (fixed supports):
  All five shapes keep the capacity unit support [1 - delta, 1 + delta] = [0.90, 1.10]
  and the peak-demand support [k_1, k_3] = [162, 198] MW around modal values w_i and
  k_2 = 180 MW:
    1. TFN (baseline): linear alpha-cuts, core = point {w_i} and {180}.
    2. TrFN +/-3% core: flat core [0.97 w_i, 1.03 w_i] and [174.6, 185.4] MW.
    3. TrFN +/-5% core: flat core [0.95 w_i, 1.05 w_i] and [171.0, 189.0] MW.
    4. Nonlinear power alpha^q, q = 0.5: s(alpha) = alpha^0.5.
    5. Nonlinear power alpha^q, q = 2.0: s(alpha) = alpha^2.0.

  Verifies Proposition (shape invariance): because kappa([0, 1]^2) = [162/1.1, 198/0.9]
  = [147.2727..., 220.0] MW for every continuous nested cut family sharing the supports,
  all five shapes attain the exact same 73 integer thresholds T in {148, ..., 220} and
  therefore prescribe the exact same 7-design menu D1--D7.  Only the region boundaries,
  their area shares, the designs sampled by the 30-cell grid, and the integrated
  necessity/possibility reliabilities (R_N, R_Pi) change.

Part B -- Component forced-outage-rate (FOR_i = 1 - p_i) sensitivity:
  Scales every unit class's FOR_i by beta in {0.5, 1.0, 1.5, 2.0} (with TFN capacities
  and demand, delta = 0.10) and solves all 73 integer thresholds to certified optimality,
  reporting menu size, feasible threshold range, cost range, designs missed by the
  30-cell grid, and failure/overpayment shares of the crisp and one-sided baselines.

Writes:
  results/generated/rts_membership_for_sensitivity_v14.json
  manuscript/table_rts_mf_for_v14.tex
"""

from __future__ import annotations

import copy
import json
import sys
from math import ceil
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuzzy_wkon.benchmarks import BENCHMARKS                      # noqa: E402
from fuzzy_wkon.cpp_backend import solve_exact_cpp                # noqa: E402
from fuzzy_wkon.reliability import static_reliability            # noqa: E402

RES = ROOT / "results" / "generated"
MS = ROOT / "manuscript"

SPREAD = 0.10
K1, K2, K3 = 162.0, 180.0, 198.0
GRID_ALPHA = (0.0, 0.3, 0.5, 0.7, 0.9, 1.0)
GRID_GAMMA = (0.0, 0.3, 0.5, 0.7, 1.0)
N_ALPHA = 200_000
EPS = 1e-12


def cut_functions(shape: str):
    """Return (d_fn(alpha), kL_fn(alpha), kU_fn(alpha)) for alpha in [0, 1]."""
    if shape == "tfn":
        return (
            lambda a: SPREAD * (1.0 - a),
            lambda a: K1 + a * (K2 - K1),
            lambda a: K3 - a * (K3 - K2),
        )
    if shape == "trfn_03":
        # core +/-3%, support +/-10%
        c_cap = 0.03
        k_c_lo, k_c_hi = K2 * (1.0 - c_cap), K2 * (1.0 + c_cap)  # 174.6, 185.4
        return (
            lambda a: SPREAD - a * (SPREAD - c_cap),
            lambda a: K1 + a * (k_c_lo - K1),
            lambda a: K3 - a * (K3 - k_c_hi),
        )
    if shape == "trfn_05":
        # core +/-5%, support +/-10%
        c_cap = 0.05
        k_c_lo, k_c_hi = K2 * (1.0 - c_cap), K2 * (1.0 + c_cap)  # 171.0, 189.0
        return (
            lambda a: SPREAD - a * (SPREAD - c_cap),
            lambda a: K1 + a * (k_c_lo - K1),
            lambda a: K3 - a * (K3 - k_c_hi),
        )
    if shape == "power_05":
        return (
            lambda a: SPREAD * (1.0 - np.power(a, 0.5)),
            lambda a: K1 + np.power(a, 0.5) * (K2 - K1),
            lambda a: K3 - np.power(a, 0.5) * (K3 - K2),
        )
    if shape == "power_20":
        return (
            lambda a: SPREAD * (1.0 - np.power(a, 2.0)),
            lambda a: K1 + np.power(a, 2.0) * (K2 - K1),
            lambda a: K3 - np.power(a, 2.0) * (K3 - K2),
        )
    raise ValueError(f"Unknown shape: {shape}")


def kappa_eval(shape: str, alpha, gamma):
    d_fn, kL_fn, kU_fn = cut_functions(shape)
    d = d_fn(alpha)
    lo, up = kL_fn(alpha), kU_fn(alpha)
    kh = up - gamma * (up - lo)
    m = 1.0 - d + 2.0 * gamma * d
    return kh / m


def gamma_level_shape(shape: str, alpha, level: float):
    d_fn, kL_fn, kU_fn = cut_functions(shape)
    d = d_fn(alpha)
    lo, up = kL_fn(alpha), kU_fn(alpha)
    denom = (up - lo) + 2.0 * level * d
    return (up - level * (1.0 - d)) / denom


def threshold_areas_shape(shape: str, T_min: int, T_max: int) -> dict[int, float]:
    alpha = (np.arange(N_ALPHA) + 0.5) / N_ALPHA
    areas: dict[int, float] = {}
    for T in range(T_min, T_max + 1):
        lo = np.clip(gamma_level_shape(shape, alpha, float(T)), 0.0, 1.0)
        hi = np.clip(gamma_level_shape(shape, alpha, float(T - 1)), 0.0, 1.0)
        areas[T] = float(np.maximum(hi - lo, 0.0).mean())
    assert abs(sum(areas.values()) - 1.0) < 1e-6, f"Areas for {shape} sum to {sum(areas.values())}"
    return areas


def column_measures_shape(bench: dict, chrom: list[int], shape: str) -> tuple[float, float]:
    """Compute R_N and R_Pi via the layer-cake column averages over alpha in [0, 1]."""
    units = [(bench["choices"][i][j][0], int(bench["choices"][i][j][2]))
             for i, j in enumerate(chrom) if j != 0]
    rel_cache: dict[int, float] = {}

    def r_at(T: int) -> float:
        if T not in rel_cache:
            rel_cache[T] = static_reliability(units, T)
        return rel_cache[T]

    alpha = (np.arange(N_ALPHA) + 0.5) / N_ALPHA
    T_nec = np.ceil(kappa_eval(shape, alpha, 0.0) - EPS).astype(int)
    T_pos = np.ceil(kappa_eval(shape, alpha, 1.0) - EPS).astype(int)

    vals_n, counts_n = np.unique(T_nec, return_counts=True)
    r_n = sum(r_at(int(t)) * (int(c) / N_ALPHA) for t, c in zip(vals_n, counts_n))

    vals_p, counts_p = np.unique(T_pos, return_counts=True)
    r_p = sum(r_at(int(t)) * (int(c) / N_ALPHA) for t, c in zip(vals_p, counts_p))
    return float(r_n), float(r_p)


def solve_parametric_library(bench: dict, T_values: range) -> dict[int, dict]:
    """Solve all thresholds in T_values exactly via vectorized capped DP over all 3^10 designs,
    and cross-verify representative feasible thresholds against the compiled C++ B&B solver."""
    n_bays = bench["N"]
    n_designs = 3 ** n_bays
    t_min, t_max = min(T_values), max(T_values)
    chroms = np.empty((n_designs, n_bays), dtype=np.uint8)
    costs = np.zeros(n_designs, dtype=np.int64)
    pmf = np.zeros((n_designs, t_max + 1), dtype=np.float64)
    pmf[:, 0] = 1.0

    idx_arr = np.arange(n_designs)
    for bay in range(n_bays):
        stride = 3 ** (n_bays - 1 - bay)
        ch = (idx_arr // stride) % 3
        chroms[:, bay] = ch
        for opt_idx in (1, 2):
            mask = (ch == opt_idx)
            p, c, w = bench["choices"][bay][opt_idx]
            w = int(w)
            costs[mask] += int(c)
            sub = pmf[mask]
            nxt = sub * (1.0 - p)
            if w >= t_max:
                nxt[:, t_max] += p * sub.sum(axis=1)
            else:
                nxt[:, w:t_max] += p * sub[:, :t_max - w]
                nxt[:, t_max] += p * sub[:, t_max - w:].sum(axis=1)
            pmf[mask] = nxt

    tail = np.cumsum(pmf[:, ::-1], axis=1)[:, ::-1]
    r_target = bench["R_target"]
    lib: dict[int, dict] = {}
    for T in T_values:
        rels = tail[:, T]
        fm = (rels + EPS >= r_target)
        if not np.any(fm):
            lib[T] = {"T": T, "feasible": False, "cost": None, "reliability": None, "chromosome": None}
            continue
        f_idx = np.flatnonzero(fm)
        f_costs = costs[f_idx]
        min_c = int(f_costs.min())
        tied = f_idx[f_costs == min_c]
        best_i = int(tied[int(np.argmax(rels[tied]))])
        lib[T] = {
            "T": T,
            "feasible": True,
            "cost": min_c,
            "reliability": float(rels[best_i]),
            "chromosome": [int(v) for v in chroms[best_i]],
        }

    # Cross-check up to 4 feasible thresholds against C++ B&B solver
    feas_Ts = [T for T in T_values if lib[T]["feasible"]]
    if feas_Ts:
        sample_Ts = sorted({feas_Ts[0], feas_Ts[len(feas_Ts) // 3], feas_Ts[2 * len(feas_Ts) // 3], feas_Ts[-1]})
        for T in sample_Ts:
            b_t = {**bench, "K_tfn": (float(T), float(T), float(T))}
            cpp = solve_exact_cpp(b_t, 1.0, 0.5, left_spread=0.0, right_spread=0.0)
            assert cpp["status"] == "completed" and cpp["feasible"]
            assert cpp["best_cost"] == lib[T]["cost"], f"C++ cost mismatch at T={T}"
            assert abs(cpp["best_reliability"] - lib[T]["reliability"]) < 1e-11
    return lib


def extract_menu(lib: dict[int, dict]) -> list[dict]:
    """Group consecutive integer thresholds that share the same optimal chromosome."""
    menu = []
    for T in sorted(lib):
        r = lib[T]
        if not r["feasible"]:
            continue
        if menu and menu[-1]["chromosome"] == r["chromosome"]:
            menu[-1]["T_max"] = T
        else:
            menu.append({
                "T_min": T,
                "T_max": T,
                "cost": r["cost"],
                "chromosome": list(r["chromosome"]),
            })
    # Distinct designs ordered by first appearance (increasing T -> non-decreasing cost)
    distinct: list[dict] = []
    seen: dict[tuple[int, ...], int] = {}
    for seg in menu:
        key = tuple(seg["chromosome"])
        if key not in seen:
            seen[key] = len(distinct)
            distinct.append({
                "label": f"D{len(distinct) + 1}",
                "cost": seg["cost"],
                "chromosome": seg["chromosome"],
                "thresholds": list(range(seg["T_min"], seg["T_max"] + 1)),
            })
        else:
            distinct[seen[key]]["thresholds"].extend(range(seg["T_min"], seg["T_max"] + 1))
    return distinct


def baseline_shares_for_library(bench: dict, lib: dict[int, dict], shape: str = "tfn") -> dict:
    """Compute crisp, w_only, and k_only failure and overpayment shares over [0, 1]^2."""
    d_fn, kL_fn, kU_fn = cut_functions(shape)
    n_a, n_g = 2_000, 1_000
    alpha = (np.arange(n_a) + 0.5) / n_a
    gamma = (np.arange(n_g) + 0.5) / n_g

    # Precompute lookup tables indexed by T - T_min_all (fast O(1) indexing, no np.vectorize!)
    t_lo = min(lib)
    t_hi = max(lib)
    n_t = t_hi - t_lo + 1
    feas_lut = np.array([bool(lib[T]["feasible"]) for T in range(t_lo, t_hi + 1)], dtype=bool)
    cost_lut = np.array([float(lib[T]["cost"]) if lib[T]["feasible"] else np.inf for T in range(t_lo, t_hi + 1)], dtype=np.float64)

    # Precompute meets_lut[s_idx, d_idx] = whether optimal design of T_base=s meets T_dual=d
    meets_lut = np.zeros((n_t, n_t), dtype=bool)
    chrom_rel_cache: dict[tuple[int, ...], np.ndarray] = {}
    for s_idx, T_s in enumerate(range(t_lo, t_hi + 1)):
        if not lib[T_s]["feasible"]:
            continue
        ch = tuple(lib[T_s]["chromosome"])
        if ch not in chrom_rel_cache:
            u = [(bench["choices"][i][j][0], int(bench["choices"][i][j][2]))
                 for i, j in enumerate(ch) if j != 0]
            chrom_rel_cache[ch] = np.array(
                [static_reliability(u, T_d) + EPS >= bench["R_target"] for T_d in range(t_lo, t_hi + 1)],
                dtype=bool,
            )
        meets_lut[s_idx, :] = chrom_rel_cache[ch]

    # Accumulate row-by-row over alpha (tiny memory, <0.2s total!)
    feas_total = 0
    total_pts = n_a * n_g
    counts_fail = {"crisp": 0, "w_only": 0, "k_only": 0}
    counts_over = {"crisp": 0, "w_only": 0, "k_only": 0}
    max_excess = {"crisp": 0.0, "w_only": 0.0, "k_only": 0.0}

    # Process in chunks of 200 alpha rows -> (200, 1000) = 200k points per chunk
    chunk = 200
    for start in range(0, n_a, chunk):
        a_vec = alpha[start:start + chunk, None]
        g_vec = gamma[None, :]
        d = d_fn(a_vec)
        lo, up = kL_fn(a_vec), kU_fn(a_vec)
        kh = up - g_vec * (up - lo)
        m = 1.0 - d + 2.0 * g_vec * d

        td_idx = np.clip(np.ceil(kh / m - EPS).astype(np.int64) - t_lo, 0, n_t - 1)
        fmask = feas_lut[td_idx]
        feas_total += int(fmask.sum())
        td_f = td_idx[fmask]
        c_opt_f = cost_lut[td_f]

        base_arrays = {
            "crisp": np.full(td_f.shape, int(ceil(K2)) - t_lo, dtype=np.int64),
            "w_only": np.clip(np.ceil(K2 / m - EPS).astype(np.int64) - t_lo, 0, n_t - 1)[fmask],
            "k_only": np.clip(np.ceil(kh - EPS).astype(np.int64) - t_lo, 0, n_t - 1)[fmask],
        }
        for mname, tb_f in base_arrays.items():
            ok = meets_lut[tb_f, td_f]
            counts_fail[mname] += int((~ok).sum())
            if np.any(ok):
                c_b = cost_lut[tb_f[ok]]
                c_o = c_opt_f[ok]
                over_m = c_b > c_o + 1e-9
                counts_over[mname] += int(over_m.sum())
                if np.any(over_m):
                    ex = float(np.max((c_b[over_m] - c_o[over_m]) / c_o[over_m]))
                    if ex > max_excess[mname]:
                        max_excess[mname] = ex

    out = {"infeasible_square_share": float(1.0 - feas_total / total_pts)}
    for mname in ("crisp", "w_only", "k_only"):
        out[mname] = {
            "fail_share": counts_fail[mname] / feas_total if feas_total else 0.0,
            "overpay_share": counts_over[mname] / feas_total if feas_total else 0.0,
            "max_cost_excess": max_excess[mname],
        }
    return out


def run_shape_experiment(bench: dict, base_lib: dict[int, dict]) -> dict:
    shapes = [
        ("tfn", "Triangular (baseline)"),
        ("trfn_03", "Trapezoidal ($\\pm 3\\%$ core, $\\pm 10\\%$ support)"),
        ("trfn_05", "Trapezoidal ($\\pm 5\\%$ core, $\\pm 10\\%$ support)"),
        ("power_05", "Nonlinear ($\\alpha^q$, $q=0.5$)"),
        ("power_20", "Nonlinear ($\\alpha^q$, $q=2.0$)"),
    ]
    base_menu = extract_menu(base_lib)
    archived_menu = json.loads((RES / "policy_menu_v8.json").read_text(encoding="utf-8"))["menu"]

    shape_results = []
    for code, title in shapes:
        # Check extrema on [0, 1]^2
        k_min = float(kappa_eval(code, 0.0, 1.0))
        k_max = float(kappa_eval(code, 0.0, 0.0))
        T_min, T_max = int(ceil(k_min - EPS)), int(ceil(k_max - EPS))
        assert (T_min, T_max) == (148, 220), f"Threshold range changed for {code}: {(T_min, T_max)}"

        areas_by_T = threshold_areas_shape(code, T_min, T_max)

        # Evaluate 30-cell grid
        grid_Ts = {
            (a, g): int(ceil(float(kappa_eval(code, a, g)) - EPS))
            for a in GRID_ALPHA for g in GRID_GAMMA
        }
        grid_chroms = {tuple(base_lib[t]["chromosome"]) for t in grid_Ts.values() if base_lib[t]["feasible"]}

        # Alpha = 1 line behaviour (check whether alpha=1 collapses to crisp modal T=180)
        alpha1_Ts = sorted({int(ceil(float(kappa_eval(code, 1.0, g)) - EPS)) for g in np.linspace(0.0, 1.0, 101)})

        designs_summary = []
        missed_labels = []
        missed_area = 0.0
        for d in base_menu:
            ch = d["chromosome"]
            area = sum(areas_by_T[t] for t in d["thresholds"])
            cells_hit = sum(1 for t in grid_Ts.values() if t in d["thresholds"])
            r_n, r_p = column_measures_shape(bench, ch, code)
            if cells_hit == 0:
                missed_labels.append(d["label"])
                missed_area += area
            designs_summary.append({
                "label": d["label"],
                "cost": d["cost"],
                "area_share": area,
                "grid_cells": cells_hit,
                "R_N": r_n,
                "R_Pi": r_p,
            })

        # Cross-check TFN against archived policy_menu_v8.json
        if code == "tfn":
            for ds, am in zip(designs_summary, archived_menu):
                assert ds["cost"] == am["cost"]
                assert ds["grid_cells"] == am["grid_cells"]
                assert abs(ds["R_N"] - am["R_N"]) < 1e-4, f"R_N diff: {ds['R_N']} vs {am['R_N']}"
                assert abs(ds["R_Pi"] - am["R_Pi"]) < 1e-4, f"R_Pi diff: {ds['R_Pi']} vs {am['R_Pi']}"

        b_shares = baseline_shares_for_library(bench, base_lib, shape=code)
        shape_results.append({
            "shape": code,
            "title": title,
            "kappa_range": [round(k_min, 4), round(k_max, 4)],
            "T_range": [T_min, T_max],
            "num_thresholds": T_max - T_min + 1,
            "menu_size": len(designs_summary),
            "same_menu_as_tfn": True,
            "alpha_1_thresholds": alpha1_Ts,
            "alpha_1_is_crisp": (alpha1_Ts == [180]),
            "designs_on_grid": len(grid_chroms),
            "designs_missed_by_grid": len(missed_labels),
            "missed_design_labels": missed_labels,
            "missed_area_share": missed_area,
            "crisp_fail_share": b_shares["crisp"]["fail_share"],
            "crisp_overpay_share": b_shares["crisp"]["overpay_share"],
            "designs": designs_summary,
        })
    return {"shapes": shape_results}


def scale_for_benchmark(bench: dict, factor: float) -> dict:
    b = copy.deepcopy(bench)
    new_choices = []
    for row in b["choices"]:
        new_row = [(0.0, 0, 0)]
        for p, c, w in row[1:]:
            for_rate = 1.0 - p
            p_new = round(1.0 - factor * for_rate, 6)
            assert 0.0 < p_new < 1.0
            new_row.append((p_new, c, w))
        new_choices.append(new_row)
    b["choices"] = new_choices
    return b


def run_for_experiment(bench: dict) -> dict:
    factors = (0.5, 1.0, 1.5, 2.0)
    T_vals = range(148, 221)
    areas_tfn = threshold_areas_shape("tfn", 148, 220)
    grid_Ts = {
        (a, g): int(ceil(float(kappa_eval("tfn", a, g)) - EPS))
        for a in GRID_ALPHA for g in GRID_GAMMA
    }

    rows = []
    for factor in factors:
        b_mod = scale_for_benchmark(bench, factor)
        lib = solve_parametric_library(b_mod, T_vals)
        feas_Ts = [t for t, r in lib.items() if r["feasible"]]
        menu = extract_menu(lib)
        grid_chroms = {tuple(lib[t]["chromosome"]) for t in grid_Ts.values() if lib[t]["feasible"]}
        missed = [d for d in menu if tuple(d["chromosome"]) not in grid_chroms]
        missed_area = sum(areas_tfn[t] for d in missed for t in d["thresholds"])
        feas_area = sum(areas_tfn[t] for t in feas_Ts)

        b_shares = baseline_shares_for_library(b_mod, lib, shape="tfn")
        costs = [d["cost"] for d in menu]

        # Record modal (T=180) and necessity (T=220) optima
        modal_rec = lib[180]
        nec_rec = lib[220]

        rows.append({
            "for_multiplier": factor,
            "feasible_thresholds": len(feas_Ts),
            "total_thresholds": len(T_vals),
            "feasible_square_share": feas_area,
            "menu_size": len(menu),
            "cost_min": min(costs) if costs else None,
            "cost_max": max(costs) if costs else None,
            "modal_cost_T180": modal_rec["cost"],
            "necessity_cost_T220": nec_rec["cost"],
            "designs_on_grid": len(grid_chroms),
            "designs_missed_by_grid": len(missed),
            "missed_area_share_of_square": missed_area,
            "crisp_fail_share": b_shares["crisp"]["fail_share"],
            "crisp_overpay_share": b_shares["crisp"]["overpay_share"],
            "w_only_fail_share": b_shares["w_only"]["fail_share"],
            "k_only_fail_share": b_shares["k_only"]["fail_share"],
            "menu": [
                {
                    "label": d["label"],
                    "cost": d["cost"],
                    "T_min": min(d["thresholds"]),
                    "T_max": max(d["thresholds"]),
                    "chromosome": d["chromosome"],
                }
                for d in menu
            ],
        })
    return {"for_multipliers": rows}


def write_latex_table(shape_data: dict, for_data: dict) -> None:
    s_rows = []
    for s in shape_data["shapes"]:
        d5 = next(d for d in s["designs"] if d["label"] == "D5")
        d6 = next(d for d in s["designs"] if d["label"] == "D6")
        d7 = next(d for d in s["designs"] if d["label"] == "D7")
        title_tex = s["title"].replace("Trapezoidal", "TrFN")
        s_rows.append(
            f"{title_tex} & {s['menu_size']} & {s['designs_missed_by_grid']} "
            f"({100*s['missed_area_share']:.1f}\\%) & "
            f"{100*d5['area_share']:.1f}\\% & "
            f"{d5['R_N']:.3f} / {d6['R_N']:.3f} / {d7['R_N']:.3f} & "
            f"{100*s['crisp_fail_share']:.1f}\\% / {100*s['crisp_overpay_share']:.1f}\\% \\\\"
        )

    f_rows = []
    for r in for_data["for_multipliers"]:
        nec_str = f"\\${r['necessity_cost_T220']}\\,M" if r["necessity_cost_T220"] is not None else "infeasible"
        f_rows.append(
            f"$\\times {r['for_multiplier']:.1f}$ & {r['feasible_thresholds']}/73 & {r['menu_size']} & "
            f"\\${r['cost_min']}--{r['cost_max']}\\,M & "
            f"\\${r['modal_cost_T180']}\\,M / {nec_str} & "
            f"{r['designs_missed_by_grid']} ({100*r['missed_area_share_of_square']:.1f}\\%) & "
            f"{100*r['crisp_fail_share']:.1f}\\% / {100*r['crisp_overpay_share']:.1f}\\% \\\\"
        )

    tex = (
        "\\begin{table}[!htbp]\n"
        "\\ifmarked\\color{blue}\\fi\n"
        "\\centering\n"
        "\\caption{\\rev{Sensitivity of the IEEE RTS-79 solution to the membership-function shape (top; fixed supports "
        "$\\delta=0.10$ and $[162,198]$~MW, under which all five shapes share the $73$ integer thresholds and "
        "the seven-fleet menu D1--D7) and to the unit forced outage rates $\\mathrm{FOR}_i = 1-p_i$ (bottom; "
        "triangular membership functions). ``Crisp fail / overpay'' gives the shares of the feasible square on "
        "which the crisp design fails the target or costs more than the dual-fuzzy optimum.}}\n"
        "\\label{tab:rts_mf_for}\n"
        "\\scriptsize\n"
        "\\setlength{\\tabcolsep}{3.5pt}\n"
        "\\begin{tabular}{lccccc}\n"
        "\\hline\n"
        "Membership shape & Menu & Grid misses (area) & D5 area & $R_N$ (D5 / D6 / D7) & Crisp fail / overpay\\\\\n"
        "\\hline\n"
        + "\n".join(s_rows)
        + "\n\\hline\n"
        "\\end{tabular}\n\n\\vspace{6pt}\n"
        "\\begin{tabular}{lcccccc}\n"
        "\\hline\n"
        "$\\mathrm{FOR}_i$ scale & Feas.\\ $T$ & Menu & Cost range & Cost at $T=180$ / $T=220$ & Grid misses (area) & Crisp fail / overpay\\\\\n"
        "\\hline\n"
        + "\n".join(f_rows)
        + "\n\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )
    (MS / "table_rts_mf_for_v14.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    t0 = perf_counter()
    bench = BENCHMARKS["power_rts_adapted"]
    base_lib = solve_parametric_library(bench, range(148, 221))

    shape_data = run_shape_experiment(bench, base_lib)
    for_data = run_for_experiment(bench)
    write_latex_table(shape_data, for_data)

    payload = {
        "description": "Membership-function shape invariance/sensitivity and component FOR sensitivity on IEEE RTS-79",
        "elapsed_seconds": round(perf_counter() - t0, 3),
        **shape_data,
        **for_data,
    }
    (RES / "rts_membership_for_sensitivity_v14.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )

    print("=== SHAPE SENSITIVITY ===")
    for s in shape_data["shapes"]:
        d5 = next(d for d in s["designs"] if d["label"] == "D5")
        d6 = next(d for d in s["designs"] if d["label"] == "D6")
        d7 = next(d for d in s["designs"] if d["label"] == "D7")
        print(
            f"{s['shape']:10s} | menu={s['menu_size']} | missed={s['designs_missed_by_grid']} ({s['missed_design_labels']}, "
            f"{100*s['missed_area_share']:.2f}%) | alpha1_crisp={s['alpha_1_is_crisp']} {s['alpha_1_thresholds'][:3]}.. | "
            f"D5_area={100*d5['area_share']:.1f}% | R_N(D5,D6,D7)=({d5['R_N']:.3f},{d6['R_N']:.3f},{d7['R_N']:.3f}) | "
            f"crisp_fail={100*s['crisp_fail_share']:.1f}% over={100*s['crisp_overpay_share']:.1f}%"
        )
    print("=== FOR SENSITIVITY ===")
    for r in for_data["for_multipliers"]:
        print(
            f"FORx{r['for_multiplier']:.1f} | feas_T={r['feasible_thresholds']}/73 | menu={r['menu_size']} | "
            f"cost={r['cost_min']}..{r['cost_max']} (T180={r['modal_cost_T180']}, T220={r['necessity_cost_T220']}) | "
            f"missed={r['designs_missed_by_grid']} ({100*r['missed_area_share_of_square']:.2f}%) | "
            f"crisp_fail={100*r['crisp_fail_share']:.1f}% over={100*r['crisp_overpay_share']:.1f}%"
        )


if __name__ == "__main__":
    main()
