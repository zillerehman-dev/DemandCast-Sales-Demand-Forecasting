"""
DemandCast - reusable forecasting functions.

Everything the notebook and the Streamlit app share lives here:
data loading and validation, calendar / holiday / Islamic-calendar features,
leakage-safe lag and rolling features, the five forecasting models,
evaluation metrics, prediction intervals, inventory recommendations and
artifact loading.

Heavy training libraries (lightgbm, statsmodels, prophet, holidays) are
imported inside the functions that need them, so the Streamlit app only
needs pandas, numpy and plotly.

Data layout used throughout
---------------------------
Most model code works on a "panel": a set of 2-D matrices with one row per
store and one column per calendar day.

    S  sales            (NaN where the store has no record)
    O  open flag        (1 open, 0 closed, NaN no record)
    P  promo flag
    H  public-holiday flag

Working with matrices makes leakage checks easy: a feature for day t is
built only from columns < t.
"""
from __future__ import annotations

import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
SEASON = 7                      # weekly seasonality for daily retail sales
LAGS = [1, 7, 14, 28, 56, 364]  # 364 = one year back on the same weekday
ROLL_MEAN = [7, 14, 28]
ROLL_STD = [7, 28]
ROLL_MINMAX = 28
STATE_HOLIDAY_CODES = {"0": 0, "a": 1, "b": 1, "c": 1}
STORE_TYPE_CODES = {"a": 0, "b": 1, "c": 2, "d": 3}
ASSORTMENT_CODES = {"a": 0, "b": 1, "c": 2}
DEMAND_GROUPS = ["Low demand", "Medium demand", "High demand"]

DATASET_HELP = """
Rossmann dataset not found.

1. Download it from https://www.kaggle.com/competitions/rossmann-store-sales/data
   (you need to accept the competition rules on Kaggle first).
2. Put train.csv, test.csv and store.csv in the project's data/ folder.
   - Google Colab: run the setup cells in notebook Section 2; they upload and unzip the file for you
     (or read it from Google Drive / the Kaggle API).
   - Local Jupyter: unzip the download into data/ next to the notebook.
3. Re-run the notebook.
The project never generates fake sales data.
"""


# ---------------------------------------------------------------------------
# 1. Data loading and validation
# ---------------------------------------------------------------------------
def find_data_dir(candidates=None) -> Path:
    """Return the first folder that contains train.csv, test.csv and store.csv."""
    candidates = candidates or [
        Path("data"),
        Path("../data"),
        Path("/content/data"),
        Path("/content"),
    ]
    for c in candidates:
        if all((Path(c) / f).exists() for f in ["train.csv", "test.csv", "store.csv"]):
            return Path(c)
    raise FileNotFoundError(DATASET_HELP)


def load_rossmann(data_dir: Path):
    """Load train, test and store files with sensible dtypes."""
    dtypes = {"StateHoliday": str, "SchoolHoliday": "float32"}
    train = pd.read_csv(Path(data_dir) / "train.csv", dtype=dtypes, parse_dates=["Date"], low_memory=False)
    test = pd.read_csv(Path(data_dir) / "test.csv", dtype=dtypes, parse_dates=["Date"], low_memory=False)
    store = pd.read_csv(Path(data_dir) / "store.csv")
    return train, test, store


def validate_train(train: pd.DataFrame) -> dict:
    """Basic checks. Raises if something would break the pipeline, returns a summary otherwise."""
    required = {"Store", "Date", "Sales", "Open", "Promo", "StateHoliday", "DayOfWeek"}
    missing_cols = required - set(train.columns)
    if missing_cols:
        raise ValueError(f"train.csv is missing columns: {missing_cols}")
    dupes = int(train.duplicated(["Store", "Date"]).sum())
    full_days = (train["Date"].max() - train["Date"].min()).days + 1
    per_store = train.groupby("Store")["Date"].count()
    summary = {
        "rows": len(train),
        "stores": int(train["Store"].nunique()),
        "date_min": str(train["Date"].min().date()),
        "date_max": str(train["Date"].max().date()),
        "calendar_days": int(full_days),
        "duplicate_store_date_rows": dupes,
        "missing_values": int(train[list(required)].isna().sum().sum()),
        "stores_with_full_history": int((per_store == full_days).sum()),
        "stores_with_missing_dates": int((per_store < full_days).sum()),
        "negative_sales": int((train["Sales"] < 0).sum()),
        "open_days_with_zero_sales": int(((train["Open"] == 1) & (train["Sales"] == 0)).sum()),
        "closed_days_with_sales": int(((train["Open"] == 0) & (train["Sales"] > 0)).sum()),
    }
    assert summary["negative_sales"] == 0, "negative sales found"
    assert summary["closed_days_with_sales"] == 0, "closed days should have zero sales"
    return summary


def optimise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast numeric columns to save memory."""
    out = df.copy()
    for c in out.select_dtypes("integer").columns:
        out[c] = pd.to_numeric(out[c], downcast="integer")
    for c in out.select_dtypes("float").columns:
        out[c] = pd.to_numeric(out[c], downcast="float")
    return out


def clean_train(train: pd.DataFrame) -> pd.DataFrame:
    """Sort, drop exact duplicates, add a binary public-holiday flag. No future information is used."""
    df = train.drop_duplicates(["Store", "Date"]).sort_values(["Store", "Date"]).reset_index(drop=True)
    df["StateHoliday"] = df["StateHoliday"].astype(str).replace({"0.0": "0"})
    df["PublicHoliday"] = df["StateHoliday"].map(STATE_HOLIDAY_CODES).fillna(0).astype("int8")
    return optimise_dtypes(df)


# ---------------------------------------------------------------------------
# 2. Calendar, holiday and Islamic-calendar features
# ---------------------------------------------------------------------------
def islamic_event_dates(years):
    """
    First days of Eid-ul-Fitr and Eid-ul-Adha as observed in Pakistan, taken from the
    `holidays` package (which ships published/estimated dates; not a fixed Gregorian month).
    Ramadan is approximated as the 30 days before Eid-ul-Fitr (real length is 29 or 30 days,
    so the start may be off by one day).
    """
    import holidays

    pk = holidays.Pakistan(years=list(years))
    fitr = sorted(d for d, n in pk.items() if "Fitr" in n)
    adha = sorted(d for d, n in pk.items() if "Adha" in n)

    def first_days(days):
        days = [pd.Timestamp(d) for d in days]
        return [d for i, d in enumerate(days) if i == 0 or (d - days[i - 1]).days > 1]

    return first_days(fitr), first_days(adha)


def calendar_features(dates) -> pd.DataFrame:
    """Date-only features. Known in advance for any future date, so they are leakage-free."""
    dates = pd.DatetimeIndex(dates)
    years = range(dates.year.min() - 1, dates.year.max() + 2)
    fitr, adha = islamic_event_dates(years)
    df = pd.DataFrame(index=dates)
    df["day_of_week"] = dates.dayofweek
    df["day_of_month"] = dates.day
    df["month"] = dates.month
    df["year"] = dates.year
    df["week_of_year"] = dates.isocalendar().week.to_numpy().astype(int)
    df["quarter"] = dates.quarter
    df["is_weekend"] = (dates.dayofweek >= 5).astype(int)
    df["dow_sin"] = np.sin(2 * np.pi * dates.dayofweek / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dates.dayofweek / 7)
    df["doy_sin"] = np.sin(2 * np.pi * dates.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * dates.dayofyear / 365.25)

    ramadan = np.zeros(len(dates), dtype=int)
    eid_fitr = np.zeros(len(dates), dtype=int)
    eid_adha = np.zeros(len(dates), dtype=int)
    for f in fitr:
        ramadan |= ((dates >= f - pd.Timedelta(days=30)) & (dates < f)).astype(int)
        eid_fitr |= ((dates >= f) & (dates < f + pd.Timedelta(days=3))).astype(int)
    for a in adha:
        eid_adha |= ((dates >= a) & (dates < a + pd.Timedelta(days=3))).astype(int)
    df["ramadan"] = ramadan
    df["eid_ul_fitr"] = eid_fitr
    df["eid_ul_adha"] = eid_adha

    eids = np.array(sorted(fitr + adha), dtype="datetime64[ns]")
    d64 = dates.values
    idx = np.searchsorted(eids, d64)
    nxt = np.where(idx < len(eids), (eids[np.minimum(idx, len(eids) - 1)] - d64) / np.timedelta64(1, "D"), 99)
    prv = np.where(idx > 0, (d64 - eids[np.maximum(idx - 1, 0)]) / np.timedelta64(1, "D"), 99)
    df["days_to_next_eid"] = np.minimum(nxt, 30)
    df["days_since_eid"] = np.minimum(prv, 30)
    return df


ISLAMIC_FEATURES = ["ramadan", "eid_ul_fitr", "eid_ul_adha", "days_to_next_eid", "days_since_eid"]


def german_public_holidays(dates) -> np.ndarray:
    """Nationwide German public holidays (used only for future dates not covered by test.csv)."""
    import holidays

    dates = pd.DatetimeIndex(dates)
    de = holidays.Germany(years=sorted(set(dates.year)))
    return np.array([d.date() in de for d in dates], dtype=int)


# ---------------------------------------------------------------------------
# 3. Panel (store x day matrices)
# ---------------------------------------------------------------------------
def build_panel(train: pd.DataFrame, store_info: pd.DataFrame) -> dict:
    """Turn the long table into store x day matrices. Missing records stay NaN (not zero)."""
    dates = pd.date_range(train["Date"].min(), train["Date"].max(), freq="D")
    stores = np.sort(train["Store"].unique())

    def matrix(col):
        return (train.pivot(index="Store", columns="Date", values=col)
                .reindex(index=stores, columns=dates).to_numpy(dtype="float64"))

    info = store_info.set_index("Store").reindex(stores)
    return {
        "dates": dates,
        "stores": stores,
        "S": matrix("Sales"),
        "O": matrix("Open"),
        "P": matrix("Promo"),
        "H": matrix("PublicHoliday"),
        "static": pd.DataFrame({
            "store": stores,
            "store_type": info["StoreType"].map(STORE_TYPE_CODES).to_numpy(),
            "assortment": info["Assortment"].map(ASSORTMENT_CODES).to_numpy(),
            "competition_distance": info["CompetitionDistance"].to_numpy(dtype=float),
        }),
    }


def future_schedule(panel: dict, test: pd.DataFrame, horizon: int) -> dict:
    """
    Open / promo / holiday plan for the `horizon` days after the last observed date.

    These are *planned* inputs, not sales: store opening calendars and the chain-wide
    promotion calendar are decided in advance.
      - Where test.csv covers a store and date, its Open / Promo / StateHoliday values are used.
      - Otherwise: a store is assumed open on a weekday if it opened on that weekday in at least
        half of the last 52 weeks, and closed on nationwide German public holidays.
      - Promo runs chain-wide on a 14-day cycle in this data, so missing promo days repeat
        the value from 14 days earlier.
    """
    last = panel["dates"][-1]
    fdates = pd.date_range(last + pd.Timedelta(days=1), periods=horizon, freq="D")
    stores = panel["stores"]
    n, h = len(stores), horizon

    # Rule-based defaults
    recent = panel["O"][:, -364:]
    recent_dow = panel["dates"][-364:].dayofweek.to_numpy()
    open_share = np.stack([np.nanmean(recent[:, recent_dow == d], axis=1) for d in range(7)], axis=1)
    hol = german_public_holidays(fdates)
    O = (open_share[:, fdates.dayofweek.to_numpy()] >= 0.5).astype(float)
    O[:, hol == 1] = 0.0
    H = np.repeat(hol[None, :], n, axis=0).astype(float)

    # Chain promo calendar: last 14 known days repeated forward, then overwritten by test.csv
    chain_promo = pd.Series(np.nanmax(panel["P"], axis=0), index=panel["dates"])
    t = test.copy()
    t["StateHoliday"] = t["StateHoliday"].astype(str)
    test_chain = t.groupby("Date")["Promo"].max()
    known = pd.concat([chain_promo, test_chain])
    promo = []
    for d in fdates:
        if d in known.index:
            promo.append(known[d])
        else:
            promo.append(promo[-14] if len(promo) >= 14 else known[d - pd.Timedelta(days=14)])
    P = np.repeat(np.array(promo, dtype=float)[None, :], n, axis=0)

    # Overwrite with test.csv where available
    t = t[t["Date"].isin(fdates) & t["Store"].isin(stores)]
    r = np.searchsorted(stores, t["Store"].to_numpy())
    c = (t["Date"] - fdates[0]).dt.days.to_numpy()
    O[r, c] = t["Open"].fillna(1).to_numpy()
    P[r, c] = t["Promo"].to_numpy()
    H[r, c] = t["StateHoliday"].map(STATE_HOLIDAY_CODES).fillna(0).to_numpy()
    covered = np.zeros((n, h), dtype=bool)
    covered[r, c] = True
    P = np.where(O == 1, P, 0.0)
    return {"dates": fdates, "O": O, "P": P, "H": H, "from_test_csv": covered}


def extend_panel(panel: dict, sched: dict) -> dict:
    """Append future columns (sales unknown = NaN) to a panel."""
    out = dict(panel)
    n = len(panel["stores"])
    out["dates"] = panel["dates"].append(sched["dates"])
    out["S"] = np.hstack([panel["S"], np.full((n, len(sched["dates"])), np.nan)])
    for k in ["O", "P", "H"]:
        out[k] = np.hstack([panel[k], sched[k]])
    return out


def slice_stores(panel: dict, store_ids) -> dict:
    """Panel restricted to some stores (used for the SARIMA / Prophet benchmark subset)."""
    rows = np.searchsorted(panel["stores"], np.asarray(store_ids))
    out = {k: (v[rows] if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in panel.items()}
    out["stores"] = panel["stores"][rows]
    out["static"] = panel["static"].iloc[rows].reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# 4. Leakage-safe lag and rolling features
# ---------------------------------------------------------------------------
def open_day_sales(S, O):
    """Sales on open days, NaN on closed days. Rolling stats then describe normal trading days."""
    return np.where(O == 1, S, np.nan)


def _nanstat(fn, block):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return fn(block, axis=1)


def features_for_day(X, t, panel, cal: pd.DataFrame, use_islamic=True) -> pd.DataFrame:
    """
    Features for every store on day index t.

    X is the open-day sales matrix. Only columns < t are read, so a feature can never see
    the target day or anything after it. Each matrix row is one store, so windows never
    cross from one store into another (this is the matrix version of
    df.groupby('store')['sales'].shift(1).rolling(w)).
    """
    f = {}
    for lag in LAGS:
        f[f"lag_{lag}"] = X[:, t - lag] if t - lag >= 0 else np.full(X.shape[0], np.nan)
    for w in ROLL_MEAN:
        f[f"roll_mean_{w}"] = _nanstat(np.nanmean, X[:, max(0, t - w):t])
    for w in ROLL_STD:
        f[f"roll_std_{w}"] = _nanstat(np.nanstd, X[:, max(0, t - w):t])
    f[f"roll_min_{ROLL_MINMAX}"] = _nanstat(np.nanmin, X[:, max(0, t - ROLL_MINMAX):t])
    f[f"roll_max_{ROLL_MINMAX}"] = _nanstat(np.nanmax, X[:, max(0, t - ROLL_MINMAX):t])
    # Same weekday average over the last 4 weeks
    f["same_dow_mean_4w"] = _nanstat(np.nanmean, X[:, [t - 7 * k for k in range(1, 5) if t - 7 * k >= 0]])
    # Known-in-advance inputs for the target day
    f["open"] = panel["O"][:, t]
    f["promo"] = panel["P"][:, t]
    f["public_holiday"] = panel["H"][:, t]
    f["promo_yesterday"] = panel["P"][:, t - 1] if t > 0 else np.nan
    f["promo_tomorrow"] = panel["P"][:, t + 1] if t + 1 < panel["P"].shape[1] else np.nan
    f["holiday_tomorrow"] = panel["H"][:, t + 1] if t + 1 < panel["H"].shape[1] else 0.0
    df = pd.DataFrame(f)
    for c in panel["static"].columns:
        df[c] = panel["static"][c].to_numpy()
    row = cal.iloc[t]
    for c in cal.columns:
        if use_islamic or c not in ISLAMIC_FEATURES:
            df[c] = row[c]
    return df


CATEGORICAL = ["store", "store_type", "assortment"]


def training_matrix(panel, cal, last_t, first_t=28, use_islamic=True):
    """Stack features and log targets for open days first_t..last_t (inclusive)."""
    X = open_day_sales(panel["S"], panel["O"])
    frames, ys = [], []
    for t in range(first_t, last_t + 1):
        keep = (panel["O"][:, t] == 1) & ~np.isnan(panel["S"][:, t])
        if not keep.any():
            continue
        frames.append(features_for_day(X, t, panel, cal, use_islamic)[keep])
        ys.append(np.log1p(panel["S"][keep, t]))
    feats = pd.concat(frames, ignore_index=True)
    for c in CATEGORICAL:
        feats[c] = feats[c].astype("int32")
    return feats, np.concatenate(ys)


# ---------------------------------------------------------------------------
# 5. Models
# ---------------------------------------------------------------------------
def naive_forecast(panel, origin_t, horizon):
    """Last observed open-day sales value, repeated. Closed days are forecast as 0."""
    X = open_day_sales(panel["S"][:, :origin_t + 1], panel["O"][:, :origin_t + 1])
    last = pd.DataFrame(X).ffill(axis=1).iloc[:, -1].to_numpy()
    pred = np.repeat(last[:, None], horizon, axis=1)
    return _closed_to_zero(pred, panel, origin_t)


def seasonal_naive_forecast(panel, origin_t, horizon, season=SEASON):
    """
    Sales from the most recent same-weekday open day on or before the origin
    (looking back up to 4 weeks), i.e. the last weekly cycle repeated forward.
    Falls back to the naive value if that weekday had no open day recently.
    """
    X = open_day_sales(panel["S"][:, :origin_t + 1], panel["O"][:, :origin_t + 1])
    naive = naive_forecast(panel, origin_t, horizon)
    pred = np.full((X.shape[0], horizon), np.nan)
    for h in range(1, horizon + 1):
        t = origin_t + h
        for k in range(1, 5):
            src = t - season * (k + (h - 1) // season)
            if src > origin_t or src < 0:
                continue
            vals = X[:, src]
            fill = np.isnan(pred[:, h - 1]) & ~np.isnan(vals)
            pred[fill, h - 1] = vals[fill]
    pred = np.where(np.isnan(pred), naive, pred)
    return _closed_to_zero(pred, panel, origin_t)


def _closed_to_zero(pred, panel, origin_t):
    horizon = pred.shape[1]
    is_open = panel["O"][:, origin_t + 1: origin_t + 1 + horizon] == 1
    return np.where(is_open, pred, 0.0)


LGB_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.08,
    "num_leaves": 63,
    "min_data_in_leaf": 200,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_cat_to_onehot": 4,
    "seed": 42,
    "deterministic": True,
    "num_threads": 0,
    "verbose": -1,
}


def train_lightgbm(panel, cal, origin_t, rounds, use_islamic=True, params=None):
    """Train the global model on every open store-day up to and including the origin."""
    import lightgbm as lgb

    start = time.time()
    feats, y = training_matrix(panel, cal, origin_t, use_islamic=use_islamic)
    data = lgb.Dataset(feats, y, categorical_feature=CATEGORICAL, free_raw_data=True)
    booster = lgb.train(params or LGB_PARAMS, data, num_boost_round=rounds)
    return booster, {"rows": len(y), "seconds": time.time() - start, "features": list(feats.columns)}


def recursive_forecast(booster, panel, cal, origin_t, horizon, use_islamic=True):
    """
    Recursive multi-step forecast for all stores at once.
    Day 1 is predicted, written into a working copy of the history, then features for
    day 2 are rebuilt from that copy, and so on. Actual sales after the origin are
    blanked out first, so they can never leak in.
    """
    S = panel["S"].copy()
    S[:, origin_t + 1:] = np.nan
    X = open_day_sales(S, panel["O"])
    out = np.zeros((len(panel["stores"]), horizon))
    cols = booster.feature_name()
    for h in range(horizon):
        t = origin_t + 1 + h
        feats = features_for_day(X, t, panel, cal, use_islamic)
        for c in CATEGORICAL:
            feats[c] = feats[c].astype("int32")
        pred = np.clip(np.expm1(booster.predict(feats[cols])), 0, None)
        is_open = panel["O"][:, t] == 1
        pred = np.where(is_open, pred, 0.0)
        X[:, t] = np.where(is_open, pred, np.nan)
        out[:, h] = pred
    return out


def fit_sarima(y, exog, exog_future, order, seasonal_order, level=0.9):
    """
    SARIMA(p,d,q)(P,D,Q,7) with known exogenous inputs (open, promo, holiday).
    Returns mean, lower, upper (clipped at 0) and the fitted result.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order,
                    enforce_stationarity=False, enforce_invertibility=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = model.fit(disp=False, maxiter=100)
    fc = res.get_forecast(steps=len(exog_future), exog=exog_future)
    ci = fc.conf_int(alpha=1 - level)
    mean = np.clip(np.asarray(fc.predicted_mean), 0, None)
    lower = np.clip(np.asarray(ci)[:, 0], 0, None)
    upper = np.clip(np.asarray(ci)[:, 1], 0, None)
    return mean, np.minimum(lower, mean), np.maximum(upper, mean), res


def sarima_exog(panel, row, cols):
    return np.column_stack([np.nan_to_num(panel["O"][row, cols]), np.nan_to_num(panel["P"][row, cols]),
                            np.nan_to_num(panel["H"][row, cols])])


def prophet_holidays(cal: pd.DataFrame) -> pd.DataFrame:
    """Eid windows as Prophet holiday events (experimental, see notebook Section 7)."""
    rows = []
    for col, name in [("eid_ul_fitr", "eid_ul_fitr"), ("eid_ul_adha", "eid_ul_adha")]:
        for d in cal.index[cal[col] == 1]:
            rows.append({"holiday": name, "ds": d, "lower_window": -2, "upper_window": 2})
    return pd.DataFrame(rows)


def fit_prophet(train_df, future_df, holidays_df, level=0.9):
    """
    Prophet on open days only (closed days are forecast as 0 outside this function).
    train_df / future_df need columns ds, y (train only), promo, public_holiday, ramadan.
    """
    import logging
    from prophet import Prophet

    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False,
                holidays=holidays_df, interval_width=level, uncertainty_samples=300)
    for reg in ["promo", "public_holiday", "ramadan"]:
        m.add_regressor(reg)
    np.random.seed(42)
    m.fit(train_df)
    fc = m.predict(future_df)
    mean = np.clip(fc["yhat"].to_numpy(), 0, None)
    lower = np.clip(fc["yhat_lower"].to_numpy(), 0, None)
    upper = np.clip(fc["yhat_upper"].to_numpy(), 0, None)
    return mean, np.minimum(lower, mean), np.maximum(upper, mean), m


# ---------------------------------------------------------------------------
# 6. Backtest records
# ---------------------------------------------------------------------------
def make_records(model, panel, origin_t, pred, lower=None, upper=None, fold=None, stage="backtest",
                 train_seconds=np.nan):
    """Long table: one row per store and forecast day."""
    n, horizon = pred.shape
    cols = slice(origin_t + 1, origin_t + 1 + horizon)
    actual = panel["S"][:, cols]
    rec = pd.DataFrame({
        "stage": stage,
        "fold": fold,
        "model": model,
        "store": np.repeat(panel["stores"], horizon),
        "origin": panel["dates"][origin_t],
        "date": np.tile(panel["dates"][cols], n),
        "horizon": np.tile(np.arange(1, horizon + 1), n),
        "open": panel["O"][:, cols].reshape(-1),
        "promo": panel["P"][:, cols].reshape(-1),
        "actual": actual.reshape(-1),
        "pred": pred.reshape(-1),
        "lower": np.nan if lower is None else lower.reshape(-1),
        "upper": np.nan if upper is None else upper.reshape(-1),
        "train_seconds": train_seconds,
    })
    rec["abs_error"] = (rec["actual"] - rec["pred"]).abs()
    return rec


# ---------------------------------------------------------------------------
# 7. Metrics
# ---------------------------------------------------------------------------
def mae(a, p):
    return float(np.mean(np.abs(a - p))) if len(a) else np.nan


def mape(a, p):
    """Mean absolute percentage error. Days with zero actual are excluded; returns (value, n_excluded)."""
    mask = a != 0
    if not mask.any():
        return np.nan, int((~mask).sum())
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100), int((~mask).sum())


def smape(a, p):
    """Symmetric MAPE. Convention: a day where actual and forecast are both 0 counts as 0% error."""
    if not len(a):
        return np.nan
    denom = np.abs(a) + np.abs(p)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(denom == 0, 0.0, 2 * np.abs(a - p) / denom)
    return float(np.mean(terms) * 100)


def wape(a, p):
    """Weighted absolute percentage error. NaN (undefined) when total actual demand is 0."""
    total = np.sum(np.abs(a))
    return np.nan if total == 0 else float(np.sum(np.abs(a - p)) / total * 100)


def bias_pct(a, p):
    total = np.sum(a)
    return np.nan if total == 0 else float((np.sum(p) - total) / total * 100)


def metrics_table(records, group_cols, open_only=True):
    """
    Metrics per group. By default only open days are scored: every model forecasts 0 on
    closed days (the opening calendar is known), so including them would only inflate scores.
    """
    df = records.dropna(subset=["actual", "pred"])
    if open_only:
        df = df[df["open"] == 1]
    rows = []
    for key, g in df.groupby(group_cols, observed=True):
        key = key if isinstance(key, tuple) else (key,)
        a, p = g["actual"].to_numpy(float), g["pred"].to_numpy(float)
        m, excl = mape(a, p)
        rows.append({**dict(zip(group_cols, key)), "n_obs": len(g), "MAE": mae(a, p), "MAPE_%": m,
                     "MAPE_zero_actual_excluded": excl, "sMAPE_%": smape(a, p), "WAPE_%": wape(a, p),
                     "bias_%": bias_pct(a, p)})
    return pd.DataFrame(rows)


def improvement_vs(model_wape, baseline_wape):
    """100 x (baseline - model) / baseline. Positive = better than the baseline."""
    if baseline_wape is None or np.isnan(baseline_wape) or baseline_wape == 0:
        return np.nan
    return 100 * (baseline_wape - model_wape) / baseline_wape


# ---------------------------------------------------------------------------
# 8. Prediction intervals (empirical, from out-of-sample backtest errors)
# ---------------------------------------------------------------------------
def horizon_bucket(h):
    """Weekly horizon buckets: 1-7 -> 1, 8-14 -> 2, ..."""
    return (np.asarray(h) - 1) // 7 + 1


def calibrate_ratio_intervals(records, level=0.9, min_obs=200):
    """
    Learn interval multipliers from past out-of-sample errors.
    For open days we look at actual / forecast. The (1-level)/2 and (1+level)/2 quantiles of
    that ratio, per weekly horizon bucket, become the lower / upper multipliers.
    Ratios scale with store size, so one table works for big and small stores.
    """
    df = records[(records["open"] == 1) & (records["pred"] > 0)].dropna(subset=["actual"])
    df = df.assign(bucket=horizon_bucket(df["horizon"]), ratio=df["actual"] / df["pred"])
    lo_q, hi_q = (1 - level) / 2, (1 + level) / 2
    table = (df.groupby("bucket")["ratio"]
             .agg(n="size", lower=lambda r: r.quantile(lo_q), upper=lambda r: r.quantile(hi_q))
             .reset_index())
    table = table[table["n"] >= min_obs]
    table.attrs["level"] = level
    return table


def apply_ratio_intervals(pred, horizons, table):
    """Point forecast x multipliers. Horizons beyond the calibrated range reuse the last bucket."""
    b = np.minimum(horizon_bucket(horizons), table["bucket"].max())
    lut = table.set_index("bucket")
    lo = lut["lower"].reindex(b).to_numpy()
    hi = lut["upper"].reindex(b).to_numpy()
    lower = np.clip(pred * lo, 0, None)
    upper = np.clip(pred * hi, 0, None)
    return np.minimum(lower, pred), np.maximum(upper, pred)


def interval_coverage(records):
    """Share of open days where the actual value fell inside [lower, upper], plus average width."""
    df = records[(records["open"] == 1)].dropna(subset=["actual", "lower", "upper"])
    inside = (df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])
    return {"coverage_%": float(inside.mean() * 100) if len(df) else np.nan,
            "avg_width": float((df["upper"] - df["lower"]).mean()) if len(df) else np.nan,
            "n_obs": int(len(df))}


def cumulative_calibration(records, max_days=42, levels=(0.5, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99)):
    """
    For inventory: how much can total demand over the next L days exceed the summed forecast?
    For every store and forecast origin we compute sum(actual, days 1..L) / sum(forecast, days 1..L),
    then take quantiles across stores and origins for each L. This is calibrated on cumulative
    errors directly, instead of (wrongly) adding up daily upper bounds.
    """
    df = records.dropna(subset=["actual"]).sort_values(["store", "origin", "horizon"])
    g = df.groupby(["store", "origin"])
    df = df.assign(cum_a=g["actual"].cumsum(), cum_p=g["pred"].cumsum())
    df = df[(df["horizon"] <= max_days) & (df["cum_p"] > 0)]
    df = df.assign(ratio=df["cum_a"] / df["cum_p"])
    q = df.groupby("horizon")["ratio"].quantile(list(levels)).unstack()
    q.columns = [f"q{int(round(c * 100))}" for c in q.columns]
    return q.reset_index().rename(columns={"horizon": "days"})


# ---------------------------------------------------------------------------
# 9. Inventory recommendation
# ---------------------------------------------------------------------------
def recommend_order(daily_forecast, lead_time, review_period, current_stock, incoming, backorders,
                    service_level, cum_calib, unit_price=1.0):
    """
    Periodic-review order-up-to policy.

        protection period  = lead time + review period
        expected demand    = sum of point forecasts over the protection period
        safety stock       = expected demand x (calibrated ratio at the service level - 1)
        target stock       = expected demand + safety stock
        inventory position = current + incoming - backorders
        order quantity     = ceil(max(0, target - position))

    Forecasts are in sales value; dividing by unit_price converts them to units.
    """
    daily = np.asarray(daily_forecast, dtype=float) / unit_price
    protection = int(lead_time + review_period)
    warnings_out = []
    if protection > len(daily):
        warnings_out.append(f"Protection period ({protection} days) is longer than the available "
                            f"forecast ({len(daily)} days); only the available days are used.")
    days_used = min(protection, len(daily))
    expected = float(daily[:days_used].sum())
    lead_demand = float(daily[:min(int(lead_time), len(daily))].sum())

    col = f"q{int(round(service_level * 100))}"
    calib_days = int(cum_calib["days"].max())
    if days_used > calib_days:
        warnings_out.append(f"Safety stock uses the {calib_days}-day error calibration; "
                            f"longer periods were not backtested.")
    row = cum_calib[cum_calib["days"] == min(days_used, calib_days)].iloc[0]
    ratio = float(row[col])
    safety = max(0.0, expected * (ratio - 1))
    target = expected + safety
    position = current_stock + incoming - backorders
    # round first so floating-point noise (160.00000000000003) does not add a whole unit
    order = int(math.ceil(round(max(0.0, target - position), 6)))

    if lead_demand > position:
        warnings_out.append("Stockout risk: expected demand before the next delivery arrives "
                            "is higher than the current inventory position.")
    elif expected > position:
        warnings_out.append("Expected demand over the protection period exceeds available stock.")
    if position > 1.5 * target and target > 0:
        warnings_out.append("Overstock: inventory position is more than 1.5x the target stock level.")
    return {
        "protection_period_days": protection,
        "expected_demand": expected,
        "safety_stock": safety,
        "target_stock": target,
        "inventory_position": float(position),
        "order_quantity": order,
        "calibration_ratio": ratio,
        "warnings": warnings_out,
    }


# ---------------------------------------------------------------------------
# 10. Artifacts
# ---------------------------------------------------------------------------
ARTIFACT_FILES = {
    "history": "historical_sales.csv.gz",
    "forecasts": "forecasts.csv.gz",
    "metrics": "model_metrics.csv",
    "category_metrics": "category_metrics.csv",
    "groups": "store_demand_groups.csv",
    "benchmark": "benchmark_predictions.csv.gz",
    "cum_calib": "cumulative_calibration.csv",
    "importance": "feature_importance.csv",
    "metadata": "metadata.json",
}

REQUIRED_COLUMNS = {
    "forecasts": {"date", "store", "predicted_sales", "lower_bound", "upper_bound", "model"},
    "history": {"date", "store", "sales", "open"},
    "metrics": {"model", "WAPE_%", "MAE"},
}


def load_artifact(art_dir, key):
    """Load one artifact; returns None if the file is missing."""
    path = Path(art_dir) / ARTIFACT_FILES[key]
    if not path.exists():
        return None
    if path.suffix == ".json":
        return json.loads(path.read_text())
    parse = ["date", "origin"] if key in {"history", "forecasts", "benchmark"} else None
    df = pd.read_csv(path)
    for c in parse or []:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c])
    return df


def validate_artifact(key, df):
    """Return a list of problems (empty when the artifact looks fine)."""
    if df is None:
        return [f"{ARTIFACT_FILES[key]} is missing"]
    need = REQUIRED_COLUMNS.get(key, set())
    miss = need - set(df.columns)
    return [f"{ARTIFACT_FILES[key]} lacks columns {sorted(miss)}"] if miss else []
