"""Markdown report with explicitly gated published-value comparison."""
from __future__ import annotations
import pandas as pd


def render_report(tables: dict[str, pd.DataFrame], sample: tuple[str, str],
                  out_path: str) -> None:
    """Write report.md and return None; preserve caller table/column order.

    Mode is 'published comparison' only for endpoints exactly 1990-01-02 and
    2010-10-01, otherwise 'computed only'; print mode, sample, units and table
    titles. Exact mode loads packaged bhvrp/published.json, one table mapping
    row->column->value with a source note per table. Align exact labels, print
    computed and published columns side by side, explicitly mark unavailable
    cells rather than infer values. Fail if the resource, source note, required
    table or label is absent. Values may only be transcribed from Appendix B;
    no numerical constants are supplied in the current context.
    Nonexact mode must not load the published resource. Escape Markdown labels,
    display missing values as blank. Link artifacts and include sibling metadata
    timings and realtime_diagnostics when present, without recomputing science.
    Serialization precision is enforced in CSV/JSON, not display formatting.
    """
    raise NotImplementedError
