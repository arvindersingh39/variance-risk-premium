"""One-core stationary integration workload, including exhaustive diagnostics."""
from __future__ import annotations


def main() -> None:
    import os
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    os.environ['MPLBACKEND'] = 'Agg'
    import argparse
    from pathlib import Path
    from time import perf_counter
    from bhvrp.study_synth import make_market
    from bhvrp.study import run_study
    from bhvrp.io import read_json, write_json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', default='bench/output/study_pipeline')
    args = parser.parse_args()
    root = Path(args.out)
    print('Generating 5000 stationary days, seed 0', flush=True)
    market = make_market(5000, 0, str(root/'inputs'), stationary=True)
    paths = market['paths']
    start = perf_counter()
    artifacts = run_study(paths['bars'], paths['vix'], paths['tbill'], str(root/'study'), seed=0)
    elapsed = perf_counter()-start
    diagnostics = read_json(artifacts['realtime_diagnostics'])
    result = dict(elapsed_seconds=elapsed, target_seconds=120.,
                  gap_ratios={m: diagnostics['gaps']['start_day_1000'][m]['ratio'] for m in ('8', '11')},
                  gap_ratio_target=.1, causality=diagnostics['causality'], causality_tolerance=1e-12,
                  artifacts=artifacts)
    write_json(result, str(root/'benchmark.json'))
    print(result, flush=True)


if __name__ == '__main__':
    main()
