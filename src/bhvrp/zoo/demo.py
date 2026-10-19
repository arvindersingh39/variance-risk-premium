"""Manual seeded diagnostics; invoke python -m bhvrp.zoo.demo."""


def run() -> None:
    """Print all milestone diagnostics and return None; no assertions/files.

    Regression fixture: default_rng(2025), n=5000; draw standard_normal
    (5000,4), prepend intercept, then standard_normal(5000) errors; true
    beta=[1,.2,-.3,.1,.4]. Compare .ols against independent lstsq and
    NW(44)/White SEs against loop SEs, printing maximum absolute errors.

    HAR fixture: coefs={c:.2,bd:.15,bw:.2,bm:.15}, simulate 5000 with
    seed 2026; projection uses seed 2027 and 1,000,000 days. Print all
    coefficient errors against [c+.09,bd,bw,bm] for horizon 1 and against
    population_projection for horizon 22, including maxima. Do not tune
    seeds, suppress errors or relabel a noisy projection as exact truth.

    Zoo fixture: independently simulate 5000 HAR days with seed 2028.
    default_rng(2029) draws in order: uniform(.05,.15,5000) jump fractions,
    standard_normal(5000) return multipliers, uniform(1.05,1.15,5000)
    VIX multipliers. Use RV=path, J=RV*fraction, C=RV-J,
    ret=sqrt(RV)*multiplier, VIX=sqrt(12*22*RV)*VIX_multiplier.
    These direct daily inputs exercise the zoo, not M1's measure estimator;
    real production daily C,J must always come from M1 unchanged.
    Use a business-day index starting 2000-01-03; first 3500 positional
    days form est_mask. Build features and forecast_all in default mode.
    After successful forecast validation, print minimum across common
    complete forecast rows (exclude warm-up NaNs), nonpositive counts,
    and exact array equality for fixed models against direct formulas on
    complete rows. Any invalid complete-row forecast must propagate the
    API's FloatingPointError, not merely be counted or repaired; do not
    catch it to continue with a partial table or tune the fixture to hide it.

    Hand fixture: x=arange(1,26), ret=-x. At t=21 the literal expected
    horizon aggregates h=1,5,22 are 484,440,253; corresponding negative
    returns are -484,-440,-253. Check both C=x and J=2*x (latter expected
    values doubled); print absolute errors, including trailing target
    fixture target_rv22(x)[0]=275 and NaN padding counts. Print that
    neg_return_aggregate(x,h) is zero for valid windows. No output files,
    timings, plots, acceptance assertions or external data are required.
    Implementation should add the conventional module __main__ guard.
    """
    raise NotImplementedError
