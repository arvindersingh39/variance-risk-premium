"""Deterministic, intentionally controlled M4 integration fixture."""
import pandas as pd

def make_m4_dataset(seed: int, n_months: int) -> dict[str, pd.Series]:
    """Return daily series vix,rv,cv_8,cv_11,cv_30,tbill,logret.

    This is the complete generator contract; no external algorithm is needed.
    Require integer N=n_months>=36. Dates are all Monday-Friday business dates
    in N complete calendar months starting January 2000, with no holiday
    exclusions, in ascending order. Let D be their count and s=0,...,N-1 the
    month ordinal. Use float64 and exactly one rng=np.random.default_rng(seed).
    Make exactly these random calls, in this order, without intervening draws:
      U = rng.uniform(-1.0, 1.0, size=N)
      z = rng.standard_normal(size=N)
      xi = rng.standard_normal(size=D)
    Assign xi in ascending daily-date order. Set delta=12/(N-1),
    p_s=-4+s*delta, c_s=25+0.2*p_s+2*U_s (both monthly percent-squared).

    Define A with shape (N-3,N), initially zero: for t=0,...,N-4 set
    A[t,t+1]=A[t,t+2]=A[t,t+3]=1/3. These rows correspond to every predictor
    month with a full forward H=3 window; neither month t nor t+4 is included.
    Define B with shape (N-3,3), row t=[1,p_t,c_t], and C=B.T@A, shape (3,N).
    Compute reduced SVD C=Uc@diag(sigma)@Vh. Retain singular values strictly
    greater than 1e-12*sigma[0]; if sigma[0]==0 retain none. Let Vr be the
    retained rows of Vh, shape (rank,N). Set
      eta = 0.01*(z - Vr.T@(Vr@z))
    (eta=0.01*z if rank zero). Thus eta has units annualized percent and,
    conditional on U, is Gaussian with covariance 0.01**2 times the orthogonal
    projector onto null(C). Do not rescale eta, resample, or subtract any
    additional fitted component. This noise is deliberately NOT iid.

    Set annualized monthly excess e_s=0.5*(p_s-2*delta)+eta_s and monthly
    log return r_s=0.2+e_s/12 percent. At each business date in month s return
    vix=sqrt(12*(p_s+c_s)), all cv_* = c_s, rv=c_s+0.01*xi_d in monthly %^2,
    tbill=2.4 annualized percent and logret=r_s/(business-day count in s) in
    percent/day. Use frequency='daily', tbill_units='annualized_percent' for
    build_lhs; the unavailable bill before January affects only e_0, which is
    not in any forward predictor window. All output indexes are these daily
    dates; names equal dictionary keys and returned series are independent.

    Since mean(p_{t+1},p_{t+2},p_{t+3})=p_t+2*delta, the noiseless H3 LHS is
    0.5*p_t. Also B.T@A@eta=0 up to SVD roundoff, so its H3 intercept OLS
    coefficients are [0,0.5,0] up to roundoff, with positive residual variance
    almost surely. Equivalently one-month e_s has intercept -delta/2 and
    slope 0.5 on previous-month p, zero on CV, plus the constrained noise.
    This fixture enforces H3 slope moments rather than promising a chance
    |t_CV|<2 outcome under iid noise. Recommend seed=1729,N=600 for owner runs.
    Imperfect VP/CV correlation comes from U. This is an algebraic integration
    fixture, not realistic equity calibration; forecasts are not M3 estimates.
    """
    raise NotImplementedError
