"""Study command-line entrypoint with a post-forecasting selection step."""
import argparse
from pathlib import Path
import pandas as pd
from bhvrp.selection import write_selection_csvs


def main(argv: list[str] | None = None) -> int:
    """Consume the prepared daily forecasting-stage frame and run selection.

    Prepared feature inputs must preserve endpoint provenance or the original
    daily grid; raw M1 frames are converted through the existing zoo pipeline.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True,
                        help='Prepared daily forecasting frame in parquet format')
    parser.add_argument('--out-dir', type=Path, required=True,
                        help='Directory for the four model-selection CSVs')
    args = parser.parse_args(argv)
    print(f'Loading prepared forecasting frame: {args.data}', flush=True)
    data = pd.read_parquet(args.data)
    write_selection_csvs(data, args.out_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
