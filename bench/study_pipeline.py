"""One-core integration timing workload; not a test or reference solution."""
from __future__ import annotations


def main() -> None:
    """Generate 5000 stationary days with seed 0; time complete run_study.

    Parse optional --out directory. Set BLAS thread env to 1 before scientific
    imports. Use bhvrp.study_synth.make_market(...,stationary=True,out_dir=...),
    then pass ONLY returned bars/vix/tbill CSV paths to run_study, no truth or
    synthetic flags. Exclude generation from perf_counter timing; include all
    fits, predictability, exhaustive causality, start-day-1000 gap diagnostics,
    serialization, figures and report. Report elapsed seconds, target 120, both
    model gap ratios and .1 target, causality maxima and 1e-12 tolerance in JSON.
    Do not change seeds, thresholds, start dates or discard diagnostic dates in
    response to outcomes. Missing dependencies are explicit failures, not skips.
    Implementation must add the usual __main__ invocation for executable use.
    """
    raise NotImplementedError
