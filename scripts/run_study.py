"""Study command-line entrypoint with a post-forecasting selection step."""


def main(argv: list[str] | None = None) -> int:
    """Run selection after forecasting and return exit status 0 on success.

    Add argparse options --data (prepared M2/M6 daily frame in parquet,
    preserving its DatetimeIndex and target endpoint provenance or original
    daily grid needed to recover label availability) and --out-dir (output
    directory). Reuse existing feature/forecast pipeline functions rather
    than introducing alternative estimators. The prepared daily input is
    the forecasting stage's frame; call bhvrp.selection.write_selection_csvs
    on it as the post-forecasting model-selection step. If a study runner
    exists in the implementation workspace, preserve its earlier stages/
    options and add this call immediately after forecasting instead of
    replacing it. Do not perform VP/CV or return regressions. Errors
    propagate with context; argv=None reads the process arguments.
    Implement a standard __main__ guard when filling this stub.
    """
    raise NotImplementedError
