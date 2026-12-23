"""Reliability oracle of Wei et al. (2025), Symmetry 17:908, under Liu's uncertainty theory.

This module exists so that the possibilistic framework of the main text can be
compared against a *different epistemic calculus* on identical instances, rather
than against a rhetorical description of one. Wei et al. evaluate a weighted
k-out-of-n system in which the component weights and states are independent
uncertain variables and the threshold is a crisp constant. Their Theorem 4 turns
the reliability measure into the root of a one-dimensional monotone condition,

    RM = sup { nu in [0,1] : sum_i Phi_i^{-1}(1 - nu) * 1_i(nu) >= k },

where ``Phi_i`` is the uncertainty distribution of the weight of component ``i``
and ``1_i(nu)`` indicates whether that component is counted at confidence ``nu``.
For the binary case ``1_i(nu) = 1`` exactly when ``nu <= v_i``, with
``v_i = M{x_i = 1}`` the uncertain reliability measure of the component state.
(The published statement of the step function is written the other way round;
the multi-state companion paper, Symmetry 17:912, states the same object with the
orientation used here, and only this orientation reproduces the worked example.)

Two uncertainty distributions are supported. ``linear`` is Liu's L(a, b), which
Wei et al. use in their example. ``zigzag`` is Liu's Z(a, b, c), which carries the
same three parameters as a triangular fuzzy number and is therefore the natural
image of the capacity TFNs of the main text under a change of calculus. The
mapping is a translation between formalisms, not an identity: an uncertain
measure and a possibility distribution are different objects, and nothing here
asserts otherwise.

Verification against the published example lives in ``verify_example()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

__all__ = ["UncertainWeight", "bisection_bracket_trace", "reliability_measure", "verify_example"]


@dataclass(frozen=True)
class UncertainWeight:
    """An uncertain weight with an invertible distribution.

    ``linear``: L(a, b)      -> Phi^{-1}(p) = a + p (b - a)
    ``zigzag``: Z(a, b, c)   -> Phi^{-1}(p) = a + 2p(b - a)        for p < 1/2
                                            = 2b - c + 2p(c - b)   for p >= 1/2
    """

    kind: Literal["linear", "zigzag"]
    params: tuple[float, ...]

    def __post_init__(self) -> None:
        need = 2 if self.kind == "linear" else 3
        if len(self.params) != need:
            raise ValueError(f"{self.kind} weight needs {need} parameters")
        if list(self.params) != sorted(self.params):
            raise ValueError("distribution parameters must be non-decreasing")

    def inverse(self, p: float) -> float:
        if not 0.0 <= p <= 1.0:
            raise ValueError("inverse distribution takes a probability level")
        if self.kind == "linear":
            a, b = self.params
            return a + p * (b - a)
        a, b, c = self.params
        return a + 2.0 * p * (b - a) if p < 0.5 else 2.0 * b - c + 2.0 * p * (c - b)


def _attained(nu: float, weights: Sequence[UncertainWeight],
              states: Sequence[float]) -> float:
    """Total weight credited at confidence ``nu``: monotone non-increasing in ``nu``."""
    level = 1.0 - nu
    return sum(w.inverse(level) for w, v in zip(weights, states) if nu <= v)


def reliability_measure(weights: Sequence[UncertainWeight], states: Sequence[float],
                        threshold: float, tolerance: float = 1e-9) -> float:
    """Return ``RM`` by bisection on the condition of Theorem 4.

    ``_attained`` is non-increasing in ``nu`` (the inverse distribution falls and
    components drop out as ``nu`` rises), so the condition is a downward-closed
    set and bisection is exact up to ``tolerance``.
    """
    if len(weights) != len(states):
        raise ValueError("weights and states must have equal length")
    if _attained(1.0, weights, states) >= threshold:
        return 1.0
    if _attained(0.0, weights, states) < threshold:
        return 0.0
    low, high = 0.0, 1.0            # attained(low) >= k > attained(high)
    while high - low > tolerance:
        mid = 0.5 * (low + high)
        if _attained(mid, weights, states) >= threshold:
            low = mid
        else:
            high = mid
    return low


def bisection_bracket_trace(
    weights: Sequence[UncertainWeight],
    states: Sequence[float],
    threshold: float,
    tolerance: float = 1e-9,
    *,
    strict: bool = False,
) -> dict[str, object]:
    """Trace bisection on Theorem 4 and return both bracket endpoints and midpoint.

    Uses the stopping rule ``U - L <= tolerance`` (``while high - low > tolerance``),
    matching both ``reliability_measure()`` and Algorithm 2 Step 5 of Wei et al. (2025a).
    When ``strict=True``, updates ``low = mid`` only when ``_attained(mid) > threshold``
    (Algorithm 2 Step 4); when ``strict=False``, uses ``>=``.
    """
    if len(weights) != len(states):
        raise ValueError("weights and states must have equal length")
    if _attained(1.0, weights, states) >= threshold:
        return {"steps": 0, "low": 1.0, "high": 1.0, "width": 0.0, "midpoint": 1.0, "history": []}
    if _attained(0.0, weights, states) < threshold:
        return {"steps": 0, "low": 0.0, "high": 0.0, "width": 0.0, "midpoint": 0.0, "history": []}
    low, high = 0.0, 1.0
    history: list[dict[str, float]] = []
    while high - low > tolerance:
        mid = 0.5 * (low + high)
        val = _attained(mid, weights, states)
        cond = (val > threshold) if strict else (val >= threshold)
        if cond:
            low = mid
        else:
            high = mid
        history.append({"step": float(len(history) + 1), "mid": mid, "sum": val, "low": low, "high": high})
    return {
        "steps": len(history),
        "low": low,
        "high": high,
        "width": high - low,
        "midpoint": 0.5 * (low + high),
        "history": history,
    }


def verify_example() -> dict[str, object]:
    """Reproduce and audit Example 2 of Wei et al. (2025), Symmetry 17:908.

    Computes the component-wise inverse values Phi_i^{-1}(1 - nu) and active
    partial sums in exact rational arithmetic. At nu = 0.9 the active sum matches
    8.30; for nu in {0.8, 0.7, 0.6} the published partial sums exceed the exact
    sums of the tabulated weights by 1.4 * (1 - nu) (reproduced identically if
    either b_7 = 5.4 or b_10 = 6.0), while the reliability measure RM = 0.6 is
    unchanged. Also records the 7-step bisection bracket under tolerance 0.01
    whose midpoint is 153/256 = 0.59765625 (0.5977).
    """
    from fractions import Fraction

    state_fracs = [Fraction(s) for s in
                   ("0.5", "0.6", "0.7", "0.5", "0.9", "0.9", "0.8", "0.9", "0.7", "0.8")]
    param_fracs = [(Fraction(a), Fraction(b)) for a, b in
                   (("1", "2.2"), ("2", "2.5"), ("2", "2.8"), ("2", "3"), ("2", "3.4"),
                    ("3", "3.6"), ("3", "4"), ("3", "4"), ("3", "4"), ("3", "4.6"))]
    nu_fracs = [Fraction("0.9"), Fraction("0.8"), Fraction("0.7"), Fraction("0.6")]
    pub_fracs = {
        Fraction("0.9"): Fraction("8.30"),
        Fraction("0.8"): Fraction("15.40"),
        Fraction("0.7"): Fraction("21.64"),
        Fraction("0.6"): Fraction("24.72"),
    }

    states = [float(v) for v in state_fracs]
    weights = [UncertainWeight("linear", (float(a), float(b))) for a, b in param_fracs]
    published_sums = {float(k): float(v) for k, v in pub_fracs.items()}

    computed_exact = {
        nu: sum(a + (1 - nu) * (b - a)
                for (a, b), v in zip(param_fracs, state_fracs) if nu <= v)
        for nu in nu_fracs
    }
    computed = {float(nu): float(val) for nu, val in computed_exact.items()}
    sum_differences = {float(nu): float(pub_fracs[nu] - computed_exact[nu]) for nu in nu_fracs}

    component_terms = []
    for idx, ((a, b), v) in enumerate(zip(param_fracs, state_fracs), start=1):
        component_terms.append({
            "component": idx,
            "a": float(a),
            "b": float(b),
            "v": float(v),
            "inv_at_1_minus_nu": {float(nu): float(a + (1 - nu) * (b - a)) for nu in nu_fracs},
            "active": {float(nu): bool(nu <= v) for nu in nu_fracs},
        })

    # Right-hand limit as nu -> 0.6+ (component 2 with v_2 = 0.6 drops out)
    nu_jump = Fraction("0.6")
    right_limit_06 = sum(
        a + (1 - nu_jump) * (b - a)
        for (a, b), v in zip(param_fracs, state_fracs) if v > nu_jump
    )

    # Single upper-endpoint shift (+1.4 on component 7 or component 10)
    modified_checks = {}
    for comp_idx, new_b in ((7, Fraction("5.4")), (10, Fraction("6.0"))):
        mod_params = list(param_fracs)
        mod_params[comp_idx - 1] = (mod_params[comp_idx - 1][0], new_b)
        mod_sums = {
            float(nu): float(sum(a + (1 - nu) * (b - a)
                                 for (a, b), v in zip(mod_params, state_fracs) if nu <= v))
            for nu in nu_fracs
        }
        mod_right_limit = sum(
            a + (1 - nu_jump) * (b - a)
            for (a, b), v in zip(mod_params, state_fracs) if v > nu_jump
        )
        mod_weights = [UncertainWeight("linear", (float(a), float(b))) for a, b in mod_params]
        modified_checks[f"b_{comp_idx}={float(new_b)}"] = {
            "sums": mod_sums,
            "matches_published_sums": mod_sums == published_sums,
            "right_limit_at_0.6": float(mod_right_limit),
            "computed_RM": round(reliability_measure(mod_weights, states, 24.0), 6),
        }

    # Subset hits over all 2^10 subsets at the prescribed level p = 1 - nu
    subset_hits_prescribed: dict[float, int] = {}
    for nu in nu_fracs:
        p_level = 1 - nu
        target = pub_fracs[nu]
        hits = 0
        for mask in range(1, 1 << len(param_fracs)):
            val = sum(
                param_fracs[i][0] + p_level * (param_fracs[i][1] - param_fracs[i][0])
                for i in range(len(param_fracs)) if (mask >> i) & 1
            )
            if val == target:
                hits += 1
        subset_hits_prescribed[float(nu)] = hits

    # Exact rational helper for Example 2/3 of Wei et al. (2025a)
    def _exact_sum(nu_val: Fraction, *, reverse: bool = False, right: bool = False) -> Fraction:
        return sum(
            (a + (1 - nu_val) * (b - a)
             for (a, b), v in zip(param_fracs, state_fracs)
             if (((nu_val < v) if right else (nu_val <= v)) != reverse)),
            Fraction(0),
        )

    def _exact_bisection(tol: Fraction, *, strict: bool) -> list[dict[str, object]]:
        lo, hi = Fraction(0), Fraction(1)
        rows: list[dict[str, object]] = []
        while hi - lo > tol:
            mid = (lo + hi) / 2
            val = _exact_sum(mid)
            if (val > 24) if strict else (val >= 24):
                lo = mid
            else:
                hi = mid
            rows.append({"step": len(rows) + 1, "mid": mid, "sum": val, "low": lo, "high": hi})
        return rows

    # Bisection on [0, 1] with stopping rule U - L <= tolerance (Algorithm 2 Step 5)
    tol_specs = (
        ("1e-2", Fraction(1, 10**2)),
        ("1e-3", Fraction(1, 10**3)),
        ("1e-5", Fraction(1, 10**5)),
        ("1e-9", Fraction(1, 10**9)),
    )
    comparison_rows: dict[str, dict[str, object]] = {}
    strict_vs_weak_identical = True
    trace_tol_001: list[dict[str, float]] = []
    for key, eps in tol_specs:
        rows_strict = _exact_bisection(eps, strict=True)
        rows_weak = _exact_bisection(eps, strict=False)
        if rows_strict != rows_weak or any(r["sum"] == 24 for r in rows_strict):
            strict_vs_weak_identical = False
        last = rows_weak[-1]
        lo_f: Fraction = last["low"]   # type: ignore[assignment]
        hi_f: Fraction = last["high"]  # type: ignore[assignment]
        mid_f = (lo_f + hi_f) / 2
        width_f = hi_f - lo_f
        mid_sum = _exact_sum(mid_f)
        solver_low = reliability_measure(weights, states, 24.0, tolerance=float(eps))
        comparison_rows[key] = {
            "tolerance": float(eps),
            "steps": len(rows_weak),
            "low_exact": f"{lo_f.numerator}/{lo_f.denominator}",
            "high_exact": f"{hi_f.numerator}/{hi_f.denominator}",
            "midpoint_exact": f"{mid_f.numerator}/{mid_f.denominator}",
            "low_float": float(lo_f),
            "high_float": float(hi_f),
            "width_float": float(width_f),
            "midpoint_float": float(mid_f),
            "low_round4": f"{float(lo_f):.4f}",
            "midpoint_round4": f"{float(mid_f):.4f}",
            "low_round8": f"{float(lo_f):.8f}",
            "midpoint_round8": f"{float(mid_f):.8f}",
            "midpoint_sum": float(mid_sum),
            "midpoint_feasible": bool(mid_sum >= 24),
            "abs_error_low": float(abs(lo_f - Fraction(3, 5))),
            "abs_error_midpoint": float(abs(mid_f - Fraction(3, 5))),
            "solver_float_low": solver_low,
        }
        if key == "1e-2":
            trace_tol_001 = [
                {
                    "step": int(r["step"]),
                    "mid": float(r["mid"]),      # type: ignore[arg-type]
                    "sum": float(r["sum"]),      # type: ignore[arg-type]
                    "low": float(r["low"]),      # type: ignore[arg-type]
                    "high": float(r["high"]),    # type: ignore[arg-type]
                }
                for r in rows_weak
            ]

    rev_sum_at_1 = _exact_sum(Fraction(1), reverse=True)
    rev_returns = 1.0 if rev_sum_at_1 >= 24 else 0.0
    row_001 = comparison_rows["1e-2"]

    return {
        "published_sums": published_sums,
        "computed_sums": computed,
        "sum_differences": sum_differences,
        "right_limit_at_0.6": float(right_limit_06),
        "subset_hits_prescribed_level": subset_hits_prescribed,
        "modified_upper_bound_check": modified_checks,
        "bisection_tol_0.01": {
            "steps": row_001["steps"],
            "low": row_001["low_float"],
            "high": row_001["high_float"],
            "width": row_001["width_float"],
            "midpoint_exact": row_001["midpoint_exact"],
            "midpoint_float": row_001["midpoint_float"],
            "midpoint_round4": round(float(row_001["midpoint_float"]), 4),
        },
        "bisection_comparison": {
            "stopping_rule": "U - L <= tolerance",
            "strict_vs_weak_identical": strict_vs_weak_identical,
            "reversed_indicator_sum_at_1": float(rev_sum_at_1),
            "reversed_indicator_returns": rev_returns,
            "rows": comparison_rows,
            "trace_tol_0.01": trace_tol_001,
        },
        "component_terms": component_terms,
        "published_RM_traverse": 0.6,
        "published_RM_bisection": 0.5977,
        "computed_RM": reliability_measure(weights, states, 24.0),
        "traverse_RM_at_step_0.1": max(
            (nu for nu in [round(1 - 0.1 * i, 1) for i in range(11)]
             if _attained(nu, weights, states) >= 24.0), default=0.0),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(verify_example(), indent=2, default=str))


# ---------------------------------------------------------------------------
# Design-level interface: the same catalog problem, evaluated under the
# uncertainty calculus instead of the possibilistic one.
# ---------------------------------------------------------------------------

def design_weights_and_states(benchmark: dict, chromosome: Sequence[int],
                              left_spread: float, right_spread: float
                              ) -> tuple[list[UncertainWeight], list[float]]:
    """Translate one design of the catalog problem into the uncertainty calculus.

    Each subsystem contributes the option it selected. The option's reliability
    ``p`` becomes the uncertain reliability measure of the component state, and
    its capacity TFN ``(w(1-dl), w, w(1+dr))`` becomes the zigzag uncertain
    variable with the same three parameters. Options carrying no capacity and no
    reliability are dropped, exactly as in the possibilistic evaluator.
    """
    weights: list[UncertainWeight] = []
    states: list[float] = []
    for row, choice in zip(benchmark["choices"], chromosome):
        p, _cost, w = row[choice]
        if w <= 0 and p <= 0.0:
            continue
        weights.append(UncertainWeight(
            "zigzag", (w * (1.0 - left_spread), float(w), w * (1.0 + right_spread))))
        states.append(float(p))
    return weights, states


def evaluate_design_uncertain(benchmark: dict, chromosome: Sequence[int],
                              threshold: float, left_spread: float = 0.1,
                              right_spread: float = 0.1) -> tuple[int, float]:
    """Return ``(cost, RM)`` for a complete design under the uncertainty calculus."""
    cost = sum(row[c][1] for row, c in zip(benchmark["choices"], chromosome))
    weights, states = design_weights_and_states(
        benchmark, chromosome, left_spread, right_spread)
    return cost, reliability_measure(weights, states, threshold)


def optimistic_bound_uncertain(benchmark: dict, prefix: Sequence[int],
                               threshold: float, left_spread: float = 0.1,
                               right_spread: float = 0.1) -> float:
    """Admissible upper bound on ``RM`` over every completion of ``prefix``.

    Each unassigned subsystem is replaced by a virtual option carrying the largest
    state measure and the largest capacity available in its catalog. Because the
    capacities within a subsystem are proportional TFNs sharing the spreads, the
    option of largest modal capacity dominates every other option pointwise in the
    inverse distribution; together with the monotonicity of the uncertain measure
    in each argument (Liu's Theorem 1), the substituted system attains at least as
    much weight at every confidence level, so its ``RM`` bounds every completion.
    """
    weights, states = design_weights_and_states(
        benchmark, list(prefix), left_spread, right_spread)
    for row in benchmark["choices"][len(prefix):]:
        best_p = max(option[0] for option in row)
        best_w = max(option[2] for option in row)
        if best_w <= 0 and best_p <= 0.0:
            continue
        weights.append(UncertainWeight(
            "zigzag", (best_w * (1.0 - left_spread), float(best_w),
                       best_w * (1.0 + right_spread))))
        states.append(float(best_p))
    return reliability_measure(weights, states, threshold)
