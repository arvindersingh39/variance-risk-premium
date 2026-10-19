"""Manual seeded diagnostics; invoke python -m bhvrp.zoo.demo."""
import numpy as np
import pandas as pd
from .ols import ols, nw_cov, white_cov, nw_cov_loop, white_cov_loop
from .fit import forecast_all, _se
from .features import build_features, horizon_aggregates, neg_return_aggregate, target_rv22
from .har_sim import simulate_har, har_regress, population_projection


def run() -> None:
    """Print seeded diagnostics, without assertions, data files or tuning."""
    rng = np.random.default_rng(2025)
    X = np.column_stack((np.ones(5000), rng.standard_normal((5000, 4))))
    y = X @ np.array([1, .2, -.3, .1, .4]) + rng.standard_normal(5000)
    beta, u = ols(X, y)
    reference = np.linalg.lstsq(X, y, rcond=None)[0]
    print('lstsq vs ols max abs difference:', np.max(np.abs(beta-reference)))
    print('NW(44) SE vs loop max abs difference:',
          np.max(np.abs(_se(nw_cov(X, u)) - _se(nw_cov_loop(X, u)))))
    print('White SE vs loop max abs difference:',
          np.max(np.abs(_se(white_cov(X, u)) - _se(white_cov_loop(X, u)))))

    coefs = dict(c=.2, bd=.15, bw=.2, bm=.15)
    rv = simulate_har(5000, coefs, 2026)
    error1 = har_regress(rv, 1) - np.array([.2 + .09, .15, .2, .15])
    print('HAR 1-day coefficient errors:', error1, 'max abs:', np.max(np.abs(error1)))
    print('Computing million-day HAR projection (seed 2027)...', flush=True)
    projection = population_projection(coefs, 2027)
    error22 = har_regress(rv, 22) - projection
    print('HAR 22-day-sum coefficient errors vs projection:', error22,
          'max abs:', np.max(np.abs(error22)))

    rv = simulate_har(5000, coefs, 2028)
    rng = np.random.default_rng(2029)
    fractions = rng.uniform(.05, .15, 5000)
    return_multipliers = rng.standard_normal(5000)
    vix_multipliers = rng.uniform(1.05, 1.15, 5000)
    j = rv * fractions
    daily = pd.DataFrame({'RV': rv, 'C': rv-j, 'J': j,
                          'ret': np.sqrt(rv)*return_multipliers,
                          'VIX': np.sqrt(12*22*rv)*vix_multipliers},
                         index=pd.bdate_range('2000-01-03', periods=5000))
    feats = build_features(daily)
    print('Fitting and forecasting 31 models...', flush=True)
    predictions = forecast_all(feats, np.arange(5000) < 3500)
    common = predictions.notna().all(axis=1).to_numpy()
    values = predictions.to_numpy()[common]
    print('All-model forecast minimum on common complete rows:', np.min(values))
    print('All-model nonpositive forecast count:', np.count_nonzero(values <= 0))
    expected = {'m29': feats['vix2'].to_numpy(),
                'm30': feats['rv22'].to_numpy(),
                'm31': (0.5*feats['vix2'] + 0.5*feats['rv22']).to_numpy()}
    for name, truth in expected.items():
        valid = ~np.isnan(truth)
        print(name, 'exact equality:', np.array_equal(predictions[name].to_numpy()[valid], truth[valid]))

    x = np.arange(1, 26, dtype=np.float64)
    for h, literal in ((1, 484.0), (5, 440.0), (22, 253.0)):
        c = horizon_aggregates(x, h)
        j = horizon_aggregates(2*x, h)
        r = neg_return_aggregate(-x, h)
        positive_r = neg_return_aggregate(x, h)
        print(f'Hand fixture h={h}: C error={abs(c[21]-literal)}, '
              f'J error={abs(j[21]-2*literal)}, r error={abs(r[21]+literal)}; '
              f'NaN padding={np.isnan(c).sum()}, expected={h-1}; '
              f'positive-return aggregate all zero={np.all(positive_r[~np.isnan(positive_r)] == 0)}')
    target = target_rv22(x)
    print('Hand target fixture error:', abs(target[0]-275.0),
          'target NaN padding:', np.isnan(target).sum(), 'expected:', 22)


if __name__ == '__main__':
    run()
