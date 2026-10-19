"""Run M4 after M3 has persisted its explicit trusted-local handoff."""
import argparse
import logging
import pickle
from collections.abc import Mapping
from bhvrp.m4 import run_m4


def main(argv: list[str] | None = None) -> int:
    """Consume a trusted pickle (never unpickle untrusted input) and run M4."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=['m4'])
    parser.add_argument('--m3-handoff', required=True, help='Trusted local M3 pickle')
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--n-draws', type=int, default=500)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    with open(args.m3_handoff, 'rb') as handle:
        handoff = pickle.load(handle)
    keys = ('logret', 'tbill3m', 'vix', 'first_stage', 'winners', 'frequency', 'tbill_units')
    if not isinstance(handoff, Mapping) or any(key not in handoff for key in keys):
        raise ValueError(f'M3 handoff must be a mapping containing {keys}')
    run_m4(**{key: handoff[key] for key in keys}, seed=args.seed,
           output_dir=args.output_dir, n_draws=args.n_draws)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
