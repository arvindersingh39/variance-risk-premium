"""Daily realized measures in percent squared, with within-day threshold filtering."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class JumpSeparation:
    """Daily arrays [N]; float64 percent squared, except Boolean jump_flag.

    tbpv is the comparison TBPV including overnight squared only in continuous mode.
    Frozen fields do not guarantee read-only NumPy buffers.
    """
    rv: np.ndarray
    tbpv: np.ndarray
    c: np.ndarray
    j: np.ndarray
    jump_flag: np.ndarray


@dataclass(frozen=True)
class LocalVarianceResult:
    """Filter variance [M] percent squared, last kept mask, passes and convergence.

    At a nonconverged cap, kept is the mask computed FROM returned variance,
    not necessarily the mask used to compute that variance.
    """
    variance: np.ndarray
    kept: np.ndarray
    iterations: int
    converged: bool


def to_percent_returns(log_price: np.ndarray) -> np.ndarray:
    """Return float64 [N,M] percent returns, 100*diff(log_price, axis=1).

    Input is finite dimensionless [N,M+1], M>=1. N=0 is allowed.
    Do not difference across day boundaries or mutate input; invalid input raises ValueError.
    """
    raise NotImplementedError


def realized_variance(r: np.ndarray, overnight: np.ndarray | None = None) -> np.ndarray:
    """Return float64 daily RV [N] in percent squared: sum(r*r,axis=1)+o*o.

    Finite r has shape [N,M], M>=1. Overnight is finite [N] percent,
    or None for zeros; scalar broadcasting is forbidden. N=0 is allowed.
    Invalid inputs raise ValueError; inputs are not modified.
    """
    raise NotImplementedError


def local_variance_info(r: np.ndarray, L: int = 25, c_V: float = 3.0, max_iter: int = 50) -> LocalVarianceResult:
    """Return local variances and exact-mask convergence diagnostics for one day.

    r is finite nonempty [M] percent. L>=2, max_iter>=1 are integers,
    c_V is finite positive. Invalid input raises ValueError.
    Start with every return kept (equivalent to initial variance infinity).
    In each synchronous pass, average squared kept returns with Gaussian weights
    exp(-0.5*((k-j)/L)**2), |k-j|<=L, excluding offsets -1,0,1.
    At zero denominator use the mean of ALL kept squared returns for the day,
    or zero if none remain. Compute the next mask q<=c_V**2*variance.
    Masks may re-admit observations: do not intersect with the preceding mask.
    Stop at exact mask equality or max_iter; return the last variance and mask,
    number of executed passes, and whether equality was reached on the last pass.
    No return or weight is borrowed from another day. No input mutation.
    """
    raise NotImplementedError


def local_variance(r: np.ndarray, L: int = 25, c_V: float = 3.0, max_iter: int = 50) -> np.ndarray:
    """Return float64 local variance [M] percent squared via local_variance_info.

    Identical parameters and validation; discard only its diagnostic fields.
    """
    raise NotImplementedError


def tbpv(r: np.ndarray, c: float = 3.0) -> np.ndarray:
    """Return intraday threshold bipower variation [N] in percent squared.

    Finite r is [N,M], M>=1; finite c>0. Invalid input raises ValueError.
    For each day call local_variance with L=25,c_V=3,max_iter=50 (independent
    of c), set theta=c*c*V, and use Z=abs(r) when r*r<=theta, otherwise
    sqrt(theta)*phi(c)/(c*sf(c)). Evaluate the ratio using logphi/logsf.
    Return (pi/2)*sum(Z[1:]*Z[:-1]); do not apply M/(M-1) or overnight terms.
    M=1 gives zero; N=0 gives an empty array. No input mutation.
    """
    raise NotImplementedError


def separate_jumps(r: np.ndarray, overnight: np.ndarray | None = None, overnight_in: str = 'jump', jump_test_alpha: float | None = 0.999) -> JumpSeparation:
    """Return frozen daily RV, comparison TBPV, C, J and (J>0) arrays.

    Units are percent squared. Validate r/overnight as for realized_variance.
    overnight_in must be 'jump' or 'continuous'; alpha is None or finite in (0,1).
    Compute intraday B=tbpv(r) and RVi=sum(r*r,axis=1). Comparison B includes
    o**2 only for continuous mode. Jraw=max(RV-Bcomparison,0).
    Intraday statistic is (RVi-B)/RVi/sqrt(((pi/2)**2+pi-5)/M), defined as
    zero for RVi=0. If alpha is not None retain Jraw only when statistic is
    strictly greater than norm.ppf(alpha). None gives the literal ungated rule.
    C=RV-J; jump_flag is Boolean J>0. Returned tbpv is Bcomparison even if
    the gate rejects. The gate ignores overnight and assumes constant intraday
    Gaussian variance; zero intraday variance cannot pass the default gate.
    Preserve empty day batches and do not modify inputs.
    """
    raise NotImplementedError
