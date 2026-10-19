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
    for name in ('bars', 'vix', 'tbill', 'out'):
        parser.add_argument('--'+name, required=True)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    from bhvrp.study import run_study
    print(json.dumps(run_study(args.bars, args.vix, args.tbill, args.out, args.seed), indent=2))


if __name__ == '__main__':
    main()
