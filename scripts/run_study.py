"""One-core three-file study command line."""
from __future__ import annotations


def main() -> None:
    import os
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bars', required=True, help='1-minute or 5-minute bars: parquet or CSV')
    parser.add_argument('--vix', required=True, help='daily VIX close (e.g. CBOE VIX_History.csv)')
    parser.add_argument('--tbill', help='3-month T-bill, annualized percent (optional; omitted = raw returns)')
    parser.add_argument('--out', required=True)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--min-obs', type=int, default=756, help='usable days before the first real-time fit')
    parser.add_argument('--z-window', type=int, default=756)
    parser.add_argument('--z-min', type=int, default=252)
    args = parser.parse_args()
    from bhvrp.study import run_study
    print(json.dumps(run_study(args.bars, args.vix, args.tbill, args.out, args.seed, min_obs=args.min_obs,
                               z_window=args.z_window, z_min=args.z_min), indent=2))


if __name__ == '__main__':
    main()
