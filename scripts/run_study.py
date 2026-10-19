"""Executable study entry point; no required inputs besides the three files."""
from __future__ import annotations


def main() -> None:
    """Parse --bars,--vix,--tbill,--out required and --seed int default 0.

    Set OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, NUMEXPR_NUM_THREADS
    to 1 and MPLBACKEND=Agg before importing NumPy/pandas/study. Call
    bhvrp.study.run_study and print its artifact manifest as JSON. Nonzero exit
    on errors, preserving the named missing dependency/source in stderr.
    Implementation must add the usual __main__ invocation for executable use.
    """
    raise NotImplementedError
