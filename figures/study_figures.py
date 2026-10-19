"""Study PNG renderer, imported by the coordinator via this script path."""
from __future__ import annotations
import pandas as pd


def render_figures(signals: pd.DataFrame, out_dir: str) -> dict[str, str]:
    """Return figure-name -> PNG path using Agg selected before pyplot import.

    Plot dated full/rt CV and VP for fixed models 8/11 (monthly percent squared),
    and real-time z-scores for 8/11/30 (unitless), legends and axis units explicit.
    Preserve missing gaps, never interpolate or standardize full samples. Close
    figures after saving, fixed dimensions/DPI/style, no interactive display.
    """
    raise NotImplementedError
