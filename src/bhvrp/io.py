"""Session-safe inputs and lossless explicit-type serialization."""
from __future__ import annotations
import csv
import json
import math
from datetime import date, datetime
from pathlib import Path
from collections.abc import Mapping
import numpy as np
import pandas as pd


def _read(src):
    """DataFrame, parquet (needs pyarrow) or CSV; column names are matched case-insensitively."""
    if isinstance(src, pd.DataFrame):
        frame = src.copy()
    elif Path(src).suffix.lower() in ('.parquet', '.pq'):
        frame = pd.read_parquet(src)
    else:
        frame = pd.read_csv(src, float_precision='round_trip')
    lower = [str(c).strip().lower() for c in frame.columns]
    if len(set(lower)) != len(lower):
        raise ValueError('columns differ only by case')
    frame.columns = lower
    return frame


def _source(src, columns):
    frame = _read(src)
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError('missing columns: ' + ', '.join(missing))
    if not frame.columns.is_unique:
        raise ValueError('duplicate columns')
    return frame.loc[:, columns].copy()


def _ny(values):
    # A vectorized path covers homogeneous datetimes; mixed offsets need per-stamp parsing.
    try:
        idx = pd.DatetimeIndex(values)
        if idx.tz is None:
            return idx.tz_localize('America/New_York', ambiguous='raise', nonexistent='raise')
        return idx.tz_convert('America/New_York')
    except Exception:
        try:
            stamps = []
            for x in values:
                t = pd.Timestamp(x)
                stamps.append(t.tz_localize('America/New_York', ambiguous='raise', nonexistent='raise')
                              if t.tzinfo is None else t.tz_convert('America/New_York'))
            return pd.DatetimeIndex(stamps, tz='America/New_York')
        except Exception as exc:
            raise ValueError('invalid, ambiguous or nonexistent timestamp') from exc


def _ohlc(frame):
    try:
        a = frame[['open', 'high', 'low', 'close']].to_numpy(dtype=np.float64)
    except Exception as exc:
        raise ValueError('OHLC must be numeric') from exc
    if not np.isfinite(a).all() or (a <= 0).any():
        raise ValueError('OHLC must be positive and finite')
    if ((a[:, 2] > a[:, [0, 1, 3]].min(axis=1)) |
            (a[:, 1] < a[:, [0, 2, 3]].max(axis=1))).any():
        raise ValueError('inconsistent high/low')
    return a


def load_bars(src: str | pd.DataFrame) -> pd.DataFrame:
    f = _source(src, ['timestamp', 'open', 'high', 'low', 'close'])
    idx = _ny(f.pop('timestamp'))
    if idx.hasnans or not idx.is_unique:
        raise ValueError('missing or duplicate timestamps')
    a = _ohlc(f)
    f = pd.DataFrame(a, index=idx, columns=['open', 'high', 'low', 'close']).sort_index(kind='stable')
    mins = f.index.hour * 60 + f.index.minute
    f = f.loc[(mins >= 570) & (mins < 960)]
    f = f.groupby(f.index.floor('5min'), sort=True).agg({'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last'})
    f.index.name = 'timestamp'
    return f.astype(np.float64)


def daily_frame(bars5: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(bars5.index, pd.DatetimeIndex) or str(bars5.index.tz) != 'America/New_York':
        raise ValueError('bars require an America/New_York aware index')
    idx = bars5.index
    mins = idx.hour * 60 + idx.minute
    if idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing or ((mins < 570) | (mins >= 960)).any():
        raise ValueError('invalid session bar index')
    _ohlc(bars5)
    out = bars5.groupby(idx.tz_localize(None).normalize()).agg({'open': 'first', 'close': 'last'}).astype(float)
    prev = out['close'].shift(1)
    out['ret_co'] = 100 * np.log(out['open'] / prev)
    out['ret_cc'] = 100 * np.log(out['close'] / prev)
    out.index.name = 'date'
    return out


def _calendar(idx):
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None or idx.hasnans or not idx.is_unique or not idx.is_monotonic_increasing or not idx.equals(idx.normalize()):
        raise ValueError('trading_days must be sorted unique naive dates')


def _ancillary(src, trading_days, column, nonnegative):
    _calendar(trading_days)
    f = _source(src, ['date', column])
    try:
        idx = pd.DatetimeIndex([pd.Timestamp(x).date() for x in f['date']])
        values = pd.to_numeric(f[column], errors='raise').to_numpy(dtype=float)
    except Exception as exc:
        raise ValueError('invalid date or ' + column) from exc
    if idx.hasnans or not idx.is_unique:
        raise ValueError('missing or duplicate dates')
    if np.isinf(values).any() or (nonnegative and (values < 0).any()):
        raise ValueError('invalid ' + column)
    return pd.Series(values, index=idx, name=column).reindex(trading_days)


def load_vix(src: str | pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.Series:
    return _ancillary(src, trading_days, 'close', True)


def load_tbill(src: str | pd.DataFrame | None, trading_days: pd.DatetimeIndex) -> pd.Series:
    """3-month T-bill, annualized percent. None: a zero rate (excess returns become raw returns)."""
    if src is None:
        _calendar(trading_days)
        return pd.Series(0.0, index=trading_days, name='rate')
    return _ancillary(src, trading_days, 'rate', False)


def _parent(path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _cell(x):
    if x is None or x is pd.NA or pd.isna(x):
        return ''
    if isinstance(x, (pd.Timestamp, datetime, date, np.datetime64)):
        return pd.Timestamp(x).isoformat() if not isinstance(x, date) or isinstance(x, datetime) else x.isoformat()
    if isinstance(x, (float, np.floating)):
        if not np.isfinite(x):
            raise ValueError('infinite CSV value')
        return repr(float(x))
    if isinstance(x, (bool, np.bool_)):
        return 'True' if x else 'False'
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, str) and x:
        return x
    raise ValueError('unsupported CSV scalar or reserved empty string')


def write_table(table: pd.DataFrame, path: str) -> None:
    if not table.columns.is_unique:
        raise ValueError('duplicate column labels')
    f = table.copy()
    default = isinstance(f.index, pd.RangeIndex) and f.index.equals(pd.RangeIndex(len(f))) and f.index.name is None
    if not default:
        name = f.index.name or ('date' if isinstance(f.index, pd.DatetimeIndex) else 'index')
        if name in f.columns or isinstance(f.index, pd.MultiIndex):
            raise ValueError('index column collision or unsupported MultiIndex')
        f.index.name = name
        f = f.reset_index()
    # Homogeneous object columns only, ignoring missing values.
    for c in f:
        if f[c].dtype == object:
            types = set()
            for x in f[c]:
                if x is not None and x is not pd.NA and not pd.isna(x):
                    types.add('date' if isinstance(x, (date, datetime, pd.Timestamp)) else type(x))
            if len(types) > 1:
                raise ValueError('unsupported mixed object column: ' + str(c))
    with _parent(path).open('w', encoding='utf-8', newline='') as stream:
        w = csv.writer(stream, lineterminator='\n')
        w.writerow(f.columns)
        w.writerows([_cell(x) for x in row] for row in f.itertuples(index=False, name=None))


def read_table(path: str, dtypes: dict[str, str], *, index_col: str | None = None) -> pd.DataFrame:
    with open(path, encoding='utf-8', newline='') as stream:
        reader = csv.reader(stream)
        header = next(reader)
        if header != list(dtypes):
            raise ValueError('dtypes must cover the header in order')
        rows = list(reader)
    data = {}
    for j, (c, dtype) in enumerate(dtypes.items()):
        v = [r[j] for r in rows]
        if dtype == 'float64':
            data[c] = pd.Series([float(x) if x else np.nan for x in v], dtype='float64')
        elif dtype in ('int64', 'Int64'):
            data[c] = pd.Series([int(x) if x else pd.NA for x in v], dtype=dtype)
        elif dtype in ('bool', 'boolean'):
            if any(x not in ('', 'True', 'False') for x in v):
                raise ValueError('invalid boolean')
            data[c] = pd.Series([x == 'True' if x else pd.NA for x in v], dtype=dtype)
        elif dtype == 'string':
            data[c] = pd.Series([x if x else pd.NA for x in v], dtype='string')
        elif dtype == 'date':
            data[c] = pd.Series([date.fromisoformat(x) if x else None for x in v], dtype=object)
        elif dtype.startswith('datetime64[ns'):
            dt = pd.api.types.pandas_dtype(dtype)
            stamps = pd.to_datetime([x if x else None for x in v], utc=True) if isinstance(dt, pd.DatetimeTZDtype) else pd.to_datetime([x if x else None for x in v])
            data[c] = pd.Series(stamps, dtype=dt)
        else:
            raise ValueError('unsupported dtype: ' + dtype)
    out = pd.DataFrame(data)
    if index_col is not None:
        out = out.set_index(index_col)
    return out


def _json_tree(x):
    if x is None or x is pd.NA or x is pd.NaT:
        return None
    if isinstance(x, np.generic):
        return _json_tree(x.item())
    if isinstance(x, (datetime, date, pd.Timestamp)):
        return x.isoformat()
    if isinstance(x, float):
        if math.isnan(x):
            return None
        if not math.isfinite(x):
            raise ValueError('infinite JSON value')
        return x
    if isinstance(x, Mapping):
        if any(not isinstance(k, str) for k in x):
            raise ValueError('JSON keys must be strings')
        return {k: _json_tree(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_json_tree(v) for v in x]
    if isinstance(x, (str, int, bool)):
        return x
    raise ValueError('unsupported JSON type: ' + str(type(x)))


def write_json(value: object, path: str) -> None:
    with _parent(path).open('w', encoding='utf-8', newline='') as stream:
        json.dump(_json_tree(value), stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write('\n')


def read_json(path: str) -> object:
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError('duplicate JSON key: ' + k)
            result[k] = v
        return result
    def bad(x):
        raise ValueError('nonstandard JSON constant: ' + x)
    with open(path, encoding='utf-8') as stream:
        def finite_float(token):
            value = float(token)
            if not math.isfinite(value):
                raise ValueError('overflowing JSON number: ' + token)
            return value
        return json.load(stream, object_pairs_hook=pairs, parse_constant=bad, parse_float=finite_float)
