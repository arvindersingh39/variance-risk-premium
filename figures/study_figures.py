"""Noninteractive study graphics."""
from __future__ import annotations
import pandas as pd


def render_figures(signals: pd.DataFrame, out_dir: str) -> dict[str, str]:
    import matplotlib
    matplotlib.use('Agg', force=True)
    import matplotlib.pyplot as plt
    from pathlib import Path
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    with plt.rc_context({'font.size': 10, 'figure.dpi': 120}):
        for m in (8, 11):
            fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
            for ax, var in zip(axes, ('cv', 'vp')):
                for mode in ('full', 'rt'):
                    ax.plot(signals.index, signals[f'{var}_{mode}_{m}'], label=mode, linewidth=.8)
                ax.set_ylabel(f'{var.upper()} (monthly %²)')
                ax.legend()
            axes[0].set_title(f'Model {m}')
            axes[-1].set_xlabel('Date')
            fig.tight_layout()
            path = (root/f'signals_{m}.png').resolve()
            fig.savefig(path)
            plt.close(fig)
            result[f'signals_{m}'] = str(path)
        fig, ax = plt.subplots(figsize=(10, 4))
        for m in (8, 11, 30):
            ax.plot(signals.index, signals[f'z_rt_{m}'], label=f'Model {m}', linewidth=.8)
        ax.set(xlabel='Date', ylabel='Trailing VP z-score (unitless)')
        ax.legend()
        fig.tight_layout()
        path = (root/'z_scores.png').resolve()
        fig.savefig(path)
        plt.close(fig)
        result['z_scores'] = str(path)
    return result
