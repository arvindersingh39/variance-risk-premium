"""M4 stage consuming, not replacing, the M3 full-sample fit handoff."""
from pathlib import Path
import pandas as pd
from .premia import FirstStageFit

def run_m4(logret: pd.Series, tbill3m: pd.Series, vix: pd.Series, first_stage: dict[int, FirstStageFit], winners: list[int], *, seed: int, output_dir: str | Path, frequency: str = 'monthly', tbill_units: str = 'monthly_percent', n_draws: int = 500) -> dict[str, Path]:
    """Write and log the five M4 CSVs; return filename-to-Path mapping.

    Required fits are union({8,11,30}, winners); ignore extra fits. Winners are
    integer model ids supplied by the existing M3 selection output, not chosen
    anew. Use forecasts_from_fits -> build_vp_cv; build y at H=1,3,12 via
    build_lhs. run_panels writes m4_regressions.csv. Iterate ascending model,H
    to write m4_decomposition.csv columns model,H,beta_vp,beta_x,beta_cv,recon,
    abs_gap. descriptives writes m4_descriptives.csv. Save daily series for
    models 8 and 11 in m4_vp_cv_8_11.csv columns date,VP_8,CV_8,VP_11,CV_11,
    retaining the entire VIX index including missing entries; dates ISO YYYY-MM-DD.
    parameter_uncertainty on selected fits writes m4_param_uncertainty.csv.
    Create output_dir; CSV index=False, float_format='%.17g', lineterminator='\n',
    missing values empty. Log each written path through logging.getLogger(__name__).
    Default output location is supplied by CLI, conventionally outputs/.
    Existing M3 data acquisition, feature construction, estimation and selection
    are reused upstream, with no edits or substitute fits in this stage.
    """
    raise NotImplementedError
