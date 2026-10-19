"""Reproduce numerical evidence using the existing bhvrp package, without modifying it.

Implement only this entry point and the independent evidence helpers below. Import
actual existing APIs after inspecting their signatures; do not create replacements
for registry, daily measures, aggregate, forecast, estimator or HAR code. The five
outputs are m2_registry.csv, m2_estimators.json, m2_har.json,
m2_forecasts.json, and m2_aggregates.csv. There is no timing benchmark.
"""
from __future__ import annotations

import numpy as np


def loop_nw(X: np.ndarray, resid: np.ndarray, lags: int = 44) -> np.ndarray:
    """Return uncorrected Bartlett HAC coefficient covariance, shape (k,k).

    X is a finite float64 full-column-rank design (n,k), including its constant;
    resid is finite (n,), n>k. Reject incompatible shapes, rank deficiency and
    lags outside the integer interval [0,n-1] with ValueError. Do not refit OLS.
    Form A=(X.T@X)^(-1) by a solve against identity. Initialize S to zero.
    In increasing t order add e[t]^2 outer(X[t],X[t]); then in increasing lag
    order 1..lags and t order lag..n-1 add (1-lag/(lags+1))*e[t]*e[t-lag]
    times the two transposed cross outer products. Return A@S@A. Use explicit
    time/lag loops, no package HAC routines or vectorized lag cross-products.
    No division by n, no n/(n-k) correction, no rounding. For lags=0 this is HC0.
    Units are squared coefficient units; square-root the diagonal for SEs.
    """
    raise NotImplementedError


def loop_hc0(X: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Return White HC0 coefficient covariance, float64 shape (k,k).

    Validate as loop_nw, form A by a linear solve, and independently sum
    e[t]^2 outer(X[t],X[t]) in increasing t with an explicit loop. Return
    A@S@A without a sample-size or degrees-of-freedom factor. Do not delegate
    to a package estimator or to loop_nw: this is a second explicit reference.
    """
    raise NotImplementedError


def regressor_offset(model_id: int, data: object, t_idx: int) -> int:
    """Return largest empirically detected input-day offset for this model.

    data is the existing package feature-input container built from the seeded
    market, with its daily RV,C,J,r,VIX inputs (or the package's equivalent).
    t_idx is a positional trading-day index with the entire [-60,+30] window
    in bounds and complete trailing features. Reject invalid IDs/indices.
    Read registry features and rebuild via existing feature/aggregate APIs.
    Include inputs of fixed models 29--31, even with an empty registry list.
    Independently perturb every consumed channel at t_idx+k for every integer
    k in [-60,30], always starting from an untouched deep copy. Use both 1.25x
    and 1.75x for positive values; if a nonnegative channel is zero use +1 and
    +2.

    Signed-return probes REPLACE the selected daily return r[t_idx+k], never
    increment it. Compute M=2*(1+sum_i abs(r[i])) in percent from the untouched
    full daily return series, using a float64 sum in increasing index order.
    Probe replacements -M and +M on separate copies. Inspect and document the
    package negative-return convention. If it takes the negative part of a
    trailing sum (or positive multiple/mean of that sum), for every affected
    window W containing the probed day p, |sum_{i in W,i!=p} r[i]| < M.
    Thus the two replacements force opposite signs of the window aggregate,
    including for h=1,5,22. If it aggregates daily negative parts instead,
    they force opposite signs of the daily return itself. Use the package's
    convention for rebuilding; never substitute a different clipping order.
    This rule avoids missed dependence from probes that stay on the zero
    branch, even when all original returns or window sums are positive.
    Reject nonfinite returns, overflow/nonfinite M or nonfinite rebuilt
    features with a descriptive structural error, not no-dependence output.
    Record the replacement rule, magnitude and actual convention in main's
    CSV metadata. The bound covers ordinary unweighted sums/means used for
    horizon returns; if inspection reveals another convention, explicitly
    derive threshold-crossing replacements from that documented convention
    rather than silently applying fixed additive probes.

    If raw inputs are required, perturb the appropriate day's primitives to
    realize these daily-return replacements and rerun measures. Do not
    recompute synthetic paths recursively after the perturbed day.
    Compare finite regressor values at t_idx with exact float inequality;
    report nonfinite baselines as structural errors, not as no dependence.
    Return the largest changed k over all features/channels/perturbations;
    return 0 for constants or no detected dependence. Never clamp positive
    offsets to zero. Caller maximizes over 20 origins and records the window
    limitation; this procedure does not prove absence of longer-range leaks.
    """
    raise NotImplementedError


def hand_fixture() -> tuple[dict[str, np.ndarray], dict[tuple[str, int], float]]:
    """Return literal 22-day daily inputs and independent final-day hand values.

    Return arrays under keys RV,C,J,r; all have shape (22,) in daily percent
    squared (RV,C,J) or percent (r). Use literal lists: C is twenty-two 1s,
    J is twenty-one 0s followed by 1, RV is twenty-one 1s followed by 2,
    and r is twenty-two 0s. Thus daily C+J=RV identically. Do not synthesize
    this fixture from a random generator or package computed values.

    Inspect the existing aggregate definition before implementing this stub.
    Select the literal hand table for its documented normalization, never
    by comparing observed results. For raw trailing sums the C(1,5,22)
    literals are (1.,5.,22.) and J literals are (1.,1.,1.). For trailing
    averages the corresponding literals are (1.,1.,1.) and
    (1.,0.2,0.045454545454545456). For monthly-scaled trailing sums (22/h)
    they are (22.,22.,22.) and (22.,4.4,1.). These are alternatives, not
    permission to change package conventions. Record which documented rule
    was used in the CSV. Negative-return quantities are all literal 0.,
    regardless of whether the documented rule uses sum-then-negative-part
    or negative-parts-then-sum. Keys of the returned hand dictionary are
    ('C',h), ('J',h), ('r_minus',h) for h in (1,5,22).
    No calls to aggregate code may produce hand values. If the documented
    convention differs from these tables, derive its nine literal entries
    from these fixed arrays and document the arithmetic in the implementation.
    Complete 22-day history avoids any short-window convention dependency.
    """
    raise NotImplementedError


def main(out_dir: str = 'results/m2', seed: int = 0) -> None:
    """Write five evidence files and print exactly one summary line per file.

    Returns None. Execute the MathSpec procedure using existing bhvrp code.
    Generate one 5000-day market with the supplied seed; never regenerate it
    for AC1/AC4/AC5. AC2 alone has fixed seed 0 with normal draws in specified
    order. HAR uses supplied seed via existing simulator; record all options.
    Train only on fully observed targets before index 3000, forecast on the
    common complete-feature holdout with complete future targets. Record
    sample bounds so the meaning of the 60 percent split is unambiguous.

    Registry CSV: exactly 31 rows with id, form in {level,log,none}, regressors,
    max_regressor_offset, offset_window_min, offset_window_max, sampled_origins,
    perturbation_rule, return_probe_magnitude, negative_return_convention,
    rv22_identity_max_abs_diff, rv22_identity_tolerance. Record signed-return
    replacements +/-M (not increments), as defined by regressor_offset.
    Summary fields may be repeated columns, not an extra model row. Direct
    target reference uses a fresh accumulator and inner j=1..22 loop at each
    origin. Never use another rolling or cumulative-sum implementation for it.

    Estimators JSON: coefficient max difference vs lstsq, NW and HC0 SE max
    differences vs the loop helpers, named tolerances and explicit conventions.
    Package covariance and reference must use the same fitted residuals.

    HAR JSON: generating coefficients; one-day estimate on exactly 5000 valid
    rows; population projection on exactly 1000000 valid rows; names, raw
    coefficients, mapped comparable vectors, componentwise absolute errors
    and maxima, mapping equation and direction, tolerance .05, seeds,
    burn-in and generator options. Reuse package's HAR mapping, not a factor
    of 22 heuristic. Never pretend a noninvertible map has an inverse. Report
    raw coefficients even if a comparison cannot be formed; include a reason.

    Forecast JSON includes s2_mode='sample', sample-variance ddof, split index,
    actual origin/target ranges, training/test counts, positive-input checks,
    n_level_predictions_le_zero_before_floor, floor, min_forecast_all_31,
    model29_max_abs_diff, model30_max_abs_diff, model31_max_abs_diff and exact
    zero tolerances. Use existing package expression order for references:
    in particular its two-half-products vs half-of-sum convention for model31.
    No clipping for models29--31, no preemptive floor for positive log outputs.

    Aggregates CSV columns quantity,h,computed,hand,abs_diff,tolerance,
    normalization. Nine fixture rows at final day; then fixture_max_abs_diff
    and seeded_C_plus_J_minus_RV_max_abs_diff summary rows (empty h/hand).
    Compute decomposition over every seeded day, not only regression rows.

    Always store observed failures beside thresholds; no assertion-based
    early exits, success-conditioned reporting, threshold rounding, or
    nan-reductions that hide invalid results. Encode nonfinite JSON entries
    as null plus a reason/count, not NaN. Create output directory as needed.
    Provide a normal CLI guard invoking main with optional --out-dir/--seed
    when this stub is implemented. Do not create test/check/reference files.
    """
    raise NotImplementedError
