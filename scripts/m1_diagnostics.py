"""M1 synthetic-measure diagnostics; run from an installed bhvrp environment."""
from __future__ import annotations


def main() -> None:
    """Write outputs/m1_diagnostics.json and return None.

    Use bhvrp.synth.make_intraday_days and bhvrp.measures; do not duplicate
    their estimators. Run diffusion and jump scenarios, each with n_days=1000,
    n_intraday=78,seed=0,daily_sigma=1,overnight_sd=0; jump_mult=None and 5.
    Convert generated prices to percent returns; separate_jumps uses defaults.
    JSON top-level keys: diffusion, jump, fixed_day. For each scenario report
    frac_j_positive, mean_c_over_mean_iv, mean_j_over_mean_jump_squared,
    max_abs_c_plus_j_minus_rv, min_j, filter_iterations (list [1000]),
    filter_max_iterations, and filter_nonconverged_count. Obtain filter metadata
    from local_variance_info for each day. A zero true-jump-squared denominator
    produces JSON null, never NaN. Other ratios are ratios of sample means.
    fixed_day contains returns=[1,-2,0.5], overnight=0.25, expected_rv=5.3125,
    computed_rv from realized_variance, and abs_error. Also route the fixed
    returns through an initial-zero cumulative log-price path divided by 100
    and to_percent_returns before realized_variance, exercising percent scaling.
    Create the output directory, serialize with allow_nan=False, and do not
    resample, tune, or assert acceptance thresholds. A standard executable
    __main__ guard should call main when implemented.
    """
    raise NotImplementedError
