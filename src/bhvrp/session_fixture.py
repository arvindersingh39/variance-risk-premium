"""Small in-memory session fixture, not an external data or test file."""
from __future__ import annotations

# Hand-derived expectations stored beside the fixture helper, not inferred by it.
HAND_VALUES = {
    '2024-03-08': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '14:30'},
    '2024-03-11': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '13:30'},
    '2024-03-12': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '13:30'},
    '2024-03-13': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '13:30'},
    '2024-03-14': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '13:30'},
    '2024-03-15': {'bins': 78, 'open': 100.0, 'close': 100.0, 'utc_open': '13:30'},
    '2024-11-29': {'bins': 42, 'open': 100.0, 'close': 100.0, 'utc_open': '14:30'},
}


def session_fixture() -> dict[str, object]:
    """Return raw naive bars, equivalent UTC-aware bars, vix, tbill, expected.

    Dates are HAND_VALUES order. One-minute bars 09:30 to 15:59, except Nov 29
    ends 12:59. For each five-minute group, open/close minute offsets are
    100,101,102,103,100; high=max(open,close), low=min(open,close). Thus each
    aggregated bar has open=close=100, high=103, low=100, no empty bins filled.
    Expected daily ret_co/ret_cc are zero except first day NaN. Include VIX=20
    and rate=2 on all dates except March 12, plus an extraneous March 10 row;
    expected aligned March 12 is NaN and March 10 is absent. Return a copy of
    HAND_VALUES plus those explicitly stated expectations; never compute the
    expected values by calling the loaders being exercised.
    """
    import copy
    import numpy as np
    import pandas as pd
    pieces = []
    for day, expected in HAND_VALUES.items():
        times = pd.date_range(day + ' 09:30', periods=expected['bins'] * 5, freq='min')
        values = np.tile([100., 101., 102., 103., 100.], expected['bins'])
        pieces.append(pd.DataFrame({'timestamp': times, 'open': values, 'high': values,
                                    'low': values, 'close': values}))
    bars = pd.concat(pieces, ignore_index=True)
    utc = bars.copy()
    utc['timestamp'] = pd.DatetimeIndex(bars['timestamp']).tz_localize('America/New_York').tz_convert('UTC')
    dates = [d for d in HAND_VALUES if d != '2024-03-12'] + ['2024-03-10']
    expected = copy.deepcopy(HAND_VALUES)
    for i, row in enumerate(expected.values()):
        row.update(high=103., low=100., ret_co=np.nan if i == 0 else 0.,
                   ret_cc=np.nan if i == 0 else 0.)
    return {'bars': bars, 'bars_utc': utc,
            'vix': pd.DataFrame({'date': dates, 'close': 20.}),
            'tbill': pd.DataFrame({'date': dates, 'rate': 2.}),
            'expected': expected, 'missing_ancillary_date': '2024-03-12',
            'dropped_ancillary_date': '2024-03-10'}
