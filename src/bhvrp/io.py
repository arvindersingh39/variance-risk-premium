"""Input schemas and lossless, explicitly typed study serialization."""
from __future__ import annotations
import pandas as pd


def load_bars(src: str | pd.DataFrame) -> pd.DataFrame:
    """Return NY-aware 5-minute OHLC frame indexed by timestamp.

    Require timestamp,open,high,low,close; ValueError names every missing column.
    Do not mutate DataFrames. Parse mixed aware ISO offsets per timestamp; naive
    stamps are NY wall times (ambiguous/nonexistent raises), aware convert to NY.
    Reject duplicates and nonpositive/nonfinite OHLC or inconsistent low/high.
    Stable-sort, mask 09:30<=local time<16:00, floor local timestamps to 5 minutes.
    Aggregate first open, max high, min low, last close; retain observed bins only.
    Five-minute input follows the same path. No holiday inference or forward fill.
    """
    raise NotImplementedError


def daily_frame(bars5: pd.DataFrame) -> pd.DataFrame:
    """Return trading-date frame open,close,ret_co,ret_cc, in that order.

    Index normalized naive dates named date, only dates with session bars. First
    session open, final five-minute close; ret_co=100*log(open/previous close),
    ret_cc=100*log(close/previous close). First day's returns NaN. Empty -> typed
    empty frame. Require valid NY-aware session bars; no cross-day filling.
    """
    raise NotImplementedError


def load_vix(src: str | pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Return float64 annualized-percent close Series on exact trading_days.

    Require date,close; name absent columns in ValueError. Reject duplicate dates,
    infinities, negative levels. ISO calendar dates, not UTC date conversion.
    Drop nontrading dates, preserve absent days as NaN; no fill in either direction.
    """
    raise NotImplementedError


def load_tbill(src: str | pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.Series:
    """Return float64 annualized-percent rate Series exactly on trading_days.

    Require date,rate; name missing columns. Same date/duplicate/NaN conventions
    as load_vix; permit negative rates, reject infinities. Never fill gaps.
    """
    raise NotImplementedError


def write_table(table: pd.DataFrame, path: str) -> None:
    """Write ordered CSV with shortest round-trip float repr and empty NaN cells.

    Materialize a named non-default index as its leading column; use 'date' for
    an unnamed DatetimeIndex, 'index' for another unnamed index. Reject collisions
    and duplicate labels. ISO dates/timestamps (offset retained if aware), UTF-8,
    newline LF, standard CSV quoting. Preserve column order, no float truncation.
    Supported scalar dtypes: float64, integer/nullable integer, bool/nullable bool,
    string, date/datetime. Reject unsupported object mixtures and infinities.
    Empty string is reserved for missing, so reject actual empty-string values.
    """
    raise NotImplementedError


def read_table(path: str, dtypes: dict[str, str], *,
               index_col: str | None = None) -> pd.DataFrame:
    """Read written CSV with exact float round trip and explicit column types.

    dtypes is an ordered map covering every serialized column, including any
    index column; require that order equals file header. Support float64, int64,
    Int64, bool, boolean, string, date, datetime64[ns], and timezone datetime dtype
    strings. Use round-trip float parsing, no automatic NA tokens other than
    empty cell; integers never pass through float. Restore requested index/name.
    Date denotes Python date values; datetime strings specify pandas dtype.
    Missing nullable cells restored as missing; compare NaN equal to NaN.
    """
    raise NotImplementedError


def write_json(value: object, path: str) -> None:
    """Write deterministic UTF-8 JSON, preserving mapping order and float repr.

    Recursively convert NumPy scalars to Python, NaN/pd.NA to null, dates/timestamps
    to ISO strings; forbid infinity. String keys only (caller stringifies model
    IDs). Supported tree: mappings, lists, tuples, scalars. No nonstandard NaN.
    Dates remain strings on read; missing scalar canonical form is None.
    """
    raise NotImplementedError


def read_json(path: str) -> object:
    """Return JSON's canonical Python tree, exact finite floats and null as None.

    Reject duplicate keys/nonstandard NaN/Infinity. Dates stay ISO strings, as
    written. Round-trip equality uses canonical JSON types and missing equality.
    """
    raise NotImplementedError
