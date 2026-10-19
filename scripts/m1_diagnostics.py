"""M1 synthetic-measure diagnostics; run with src/ importable."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
from bhvrp.synth import make_intraday_days
from bhvrp.measures import (to_percent_returns, realized_variance,
                            separate_jumps, local_variance_info)


def main() -> None:
    """Compute the two seeded scenarios and fixed-day RV; write strict JSON."""
    report = {}
    for name, jump_mult in (('diffusion', None), ('jump', 5.0)):
        print(f'Computing {name} diagnostics', flush=True)
        prices, overnight, iv, jumps = make_intraday_days(
            n_days=1000, n_intraday=78, seed=0, daily_sigma=1.0,
            jump_mult=jump_mult, overnight_sd=0.0)
        returns = to_percent_returns(prices)
        separation = separate_jumps(returns, overnight)
        filters = [local_variance_info(day) for day in returns]
        passes = [result.iterations for result in filters]
        jump_squared_mean = float(np.mean(jumps * jumps))
        report[name] = {
            'frac_j_positive': float(np.mean(separation.j > 0)),
            'mean_c_over_mean_iv': float(np.mean(separation.c) / np.mean(iv)),
            'mean_j_over_mean_jump_squared': (
                float(np.mean(separation.j) / jump_squared_mean)
                if jump_squared_mean > 0 else None),
            'max_abs_c_plus_j_minus_rv': float(np.max(np.abs(
                separation.c + separation.j - separation.rv))),
            'min_j': float(np.min(separation.j)),
            'filter_iterations': passes,
            'filter_max_iterations': max(passes),
            'filter_nonconverged_count': sum(not result.converged for result in filters),
        }
    fixed_returns = np.array([[1.0, -2.0, 0.5]])
    fixed_prices = np.concatenate(
        (np.zeros((1, 1)), np.cumsum(fixed_returns, axis=1) / 100.0), axis=1)
    fixed_rv = float(realized_variance(
        to_percent_returns(fixed_prices), np.array([0.25]))[0])
    expected = 5.3125
    report['fixed_day'] = {
        'returns': fixed_returns[0].tolist(), 'overnight': 0.25,
        'expected_rv': expected, 'computed_rv': fixed_rv,
        'abs_error': abs(fixed_rv - expected),
    }
    output = Path('outputs/m1_diagnostics.json')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Wrote {output}', flush=True)


if __name__ == '__main__':
    main()
