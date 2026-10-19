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
    raise NotImplementedError
