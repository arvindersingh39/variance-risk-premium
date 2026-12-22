"""Shared setup: paths, data loading, plot style, saving.

Paths can be redirected with environment variables, which the synthetic demo uses:
  VRP_DATA    folder with spy_1m.parquet, VIX_History.csv and atm_iv21.csv   (default: data/)
  VRP_OUTPUT  folder for everything the pipeline writes                      (default: output/, figures in figures/)
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.environ.get("VRP_DATA", ROOT / "data"))
OUT = Path(os.environ.get("VRP_OUTPUT", ROOT / "output"))
FIGURES = OUT / "figures" if "VRP_OUTPUT" in os.environ else ROOT / "figures"
H = 22  # forecast horizon in sessions

# Categorical slots 1-3 of the reference palette (validated all-pairs, light mode).
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"


def vol(x) -> np.ndarray:
    """22-session variance in %² to annualized volatility in %."""
    return np.sqrt(np.asarray(x, float) * 252 / H)


def load() -> tuple[pd.DataFrame, np.ndarray]:
    """The signals written by run_bh.py, and the days on which every forecast exists."""
    s = pd.read_csv(OUT / "signals.csv", parse_dates=["date"]).set_index("date")
    common = (s["target"] > 0) & np.all([s[k] > 0 for k in ("cv_11", "atm22", "vix2_12", "rw22")], axis=0)
    return s, common.to_numpy()


def setup_style() -> None:
    """Journal-style defaults: thin marks, recessive grid, no top/right spines."""
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlepad": 16, "axes.labelsize": 8.5,
        "axes.labelcolor": INK_2, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID,
        "grid.linewidth": 0.5, "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.1, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 7.5, "legend.handlelength": 1.8,
        "axes.prop_cycle": matplotlib.cycler(color=[BLUE, ORANGE, AQUA]),
        "figure.facecolor": "white", "axes.facecolor": "white",
    })


def figure(rows: int, height_per_row: float = 1.75, width: float = 7.0, **kwargs):
    """Stacked panels sharing the time axis (two-column journal width)."""
    fig, axes = plt.subplots(rows, 1, figsize=(width, 0.5 + height_per_row * rows),
                             sharex=kwargs.pop("sharex", True), squeeze=False,
                             constrained_layout=True, **kwargs)
    return fig, axes[:, 0]


def date_axis(ax) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=9)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def panel_label(ax, letter: str, title: str) -> None:
    ax.set_title(f"({letter})  {title}")


def note(fig, text: str) -> None:
    """Small caption line under the figure: data source and seed."""
    fig.text(0.0, -0.01, text, ha="left", va="top", fontsize=7, color=MUTED)


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    png = FIGURES / f"{name}.png"
    fig.savefig(png)
    fig.savefig(FIGURES / f"{name}.pdf")
    plt.close(fig)
    print(f"wrote {png} (+ .pdf)")
    return png


def legend(ax, ncols: int = 1) -> None:
    """Legend in its own row between the panel title and the plot, off the data."""
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.995), ncols=ncols,
              borderaxespad=0.2, columnspacing=1.2, handletextpad=0.5)
