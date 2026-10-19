"""End-to-end study orchestration using earlier public scientific APIs."""
from __future__ import annotations


def run_study(bars: str, vix: str, tbill: str, out: str,
              seed: int = 0) -> dict[str, str]:
    """Run the full three-input study; return artifact-name -> absolute path.

    Use io loaders/daily_frame, existing measures and horizon features, M3's
    complete 31-model zoo, existing M4 OOS selection and robustness, existing
    premia/descriptives, existing predictability Panels A/B, and realtime.py.
    Resolve existing signatures rather than guessing or duplicating science.
    Before expensive processing validate dependencies. Missing predictability
    must fail naming the needed module.function, never silently skip it.

    Save every returned table as ordered round-trip CSV with its explicit dtype
    schema in metadata, every summary as JSON, all generated figures as Agg PNG,
    and report.md. Include signal_table.csv, full/rt signals, realtime_diagnostics
    .json, metadata.json, per-stage wall seconds, seed, software versions, sample,
    model registry IDs, all controls, units and artifact manifest. Pass input
    VIX squared (not divided by 12) to signal functions. Use T-bill in existing
    return regressions. Do not consult truth or infer input-generation settings.

    Primary rt uses 756 usable rows and default start. For gap outputs compute
    additional real-time fits with start_day=1000 and report fixed_model_gap on
    the final 500 calendar days for models 8/11 against the same full-sample
    model. Record both G/S and threshold .1, not just a Boolean. Run exhaustive
    realtime_causality for default models, saving maxima, date counts, seed and
    tolerance 1e-12; do not subsample for timing. Undefined diagnostics stay null.

    render_report handles exact sample comparison. Do not fabricate unavailable
    Appendix B numbers or report an exact-sample run as successfully replicated
    without its source resource. Return only successfully written artifact paths;
    propagate named dependency/source errors. Timings do not imply deterministic
    wall-clock values; numeric outputs are deterministic for inputs and seed.
    """
    raise NotImplementedError
