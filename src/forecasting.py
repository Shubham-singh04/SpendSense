"""Monthly expense forecasting: readiness gate, baselines, leakage-free features, chronological evaluation.

Rules: (1) split by time, never shuffle; (2) features for month t use only months before t;
(3) every model must beat the simple baselines to be worth using; (4) with few months, metrics are noisy.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import config as C
from src.analytics import is_partial_month

FEATURE_COLUMNS = ["lag_1", "lag_2", "lag_3", "roll_mean_3", "month_sin", "month_cos"]


# ----------------------------------------------------------------------------- series and readiness
def monthly_expense_series(df):
    """Net expense (expenses - refunds) per month, indexed by month start, current partial month excluded.

    Months inside the range that have no records at all are NaN (not zero): "no data" differs from
    "zero spending". Use find_gap_months / fill_gaps to deal with them.
    """
    if df is None or df.empty:
        return pd.Series(dtype=float, name="net_expense")
    d = df[df["type"].isin(["expense", "refund"])].copy()
    all_months = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
    if d.empty:
        return pd.Series(dtype=float, name="net_expense")
    d["month"] = pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp()
    d["signed"] = np.where(d["type"] == "refund", -d["amount"], d["amount"])
    s = d.groupby("month")["signed"].sum()
    last_partial = is_partial_month(df)
    last_month = all_months.max()
    if last_partial and last_month in s.index:
        s = s.drop(last_month)
    if s.empty:
        return pd.Series(dtype=float, name="net_expense")
    s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
    s.name = "net_expense"
    return s.astype(float)


def find_gap_months(series):
    return [m for m in series.index[series.isna()]]


def fill_gaps(series):
    """Linear interpolation for months with no records (flagged to the user via warnings)."""
    return series.interpolate(limit_direction="both")


def check_forecast_readiness(series):
    n = int(series.notna().sum())
    if n < C.MIN_MONTHS_BASELINE:
        return {"status": "none", "n_months": n,
                "message": f"Only {n} complete month(s) of data. A reliable forecast cannot come from one or two "
                           f"months; at least {C.MIN_MONTHS_BASELINE} are needed for a simple baseline estimate."}
    if n < C.MIN_MONTHS_ML:
        return {"status": "baseline_only", "n_months": n,
                "message": f"{n} complete months of data: enough for a simple baseline estimate, but not for a "
                           f"machine-learning model (needs {C.MIN_MONTHS_ML}+ months)."}
    return {"status": "ml_ok", "n_months": n,
            "message": f"{n} complete months of data: baselines and machine-learning models can be compared."}


# ----------------------------------------------------------------------------- metrics and baselines
def mae(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.mean(np.abs(a - p)))


def rmse(actual, predicted):
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    return float(np.sqrt(np.mean((a - p) ** 2)))


def baseline_prediction(series, position, method):
    """One-step-ahead baseline for series.iloc[position] using ONLY earlier values. None if impossible."""
    if method == "naive":
        return float(series.iloc[position - 1]) if position >= 1 else None
    if method == "moving_average":
        return float(series.iloc[position - 3:position].mean()) if position >= 3 else None
    if method == "seasonal_naive":
        return float(series.iloc[position - 12]) if position >= 12 else None
    raise ValueError(f"Unknown baseline: {method}")


def baseline_predictions(series, positions, method):
    return [baseline_prediction(series, p, method) for p in positions]


# ----------------------------------------------------------------------------- features and split
def _features_for(history, month):
    """Features for predicting `month` from `history` (a series that ends BEFORE `month`)."""
    h = history.to_numpy(float)
    return {"lag_1": h[-1], "lag_2": h[-2], "lag_3": h[-3], "roll_mean_3": h[-3:].mean(),
            "month_sin": np.sin(2 * np.pi * month.month / 12), "month_cos": np.cos(2 * np.pi * month.month / 12)}


def make_features(series):
    """Feature table: target + lag_1..3, rolling mean of the PREVIOUS 3 months, cyclical month.

    The rolling mean is shifted by one so month t never sees its own value (no leakage).
    """
    s = series.astype(float)
    out = pd.DataFrame({"target": s})
    for k in (1, 2, 3):
        out[f"lag_{k}"] = s.shift(k)
    out["roll_mean_3"] = s.shift(1).rolling(3).mean()
    out["month_sin"] = np.sin(2 * np.pi * s.index.month / 12)
    out["month_cos"] = np.cos(2 * np.pi * s.index.month / 12)
    return out.dropna()


def chronological_split(features, train_fraction=C.TRAIN_FRACTION):
    """First `train_fraction` of rows (by time) train, the rest test. Order is never shuffled."""
    features = features.sort_index()
    cut = max(1, int(len(features) * train_fraction))
    train, test = features.iloc[:cut], features.iloc[cut:]
    if len(test):
        assert train.index.max() < test.index.min(), "training data must be earlier than test data"
    return train, test


def _model_factories():
    return {
        "ridge": lambda: make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=C.RANDOM_STATE),
    }


def evaluate_models(series):
    """Walk-forward evaluation on the chronological test months.

    For each test month the model is refit on ALL earlier feature rows and predicts that one month.
    Returns {"table": model/MAE/RMSE, "predictions": month x model, "n_test": int, "n_train_start": int}
    or None when the data is too short.
    """
    series = fill_gaps(series)
    feats = make_features(series)
    if len(feats) < C.MIN_TRAIN_ROWS + 2:
        return None
    train, test = chronological_split(feats)
    if len(train) < C.MIN_TRAIN_ROWS or test.empty:
        return None

    positions = [series.index.get_loc(m) for m in test.index]
    preds = {"month": list(test.index), "actual": list(test["target"])}
    for name in ("naive", "moving_average", "seasonal_naive"):
        vals = baseline_predictions(series, positions, name)
        if all(v is not None for v in vals):
            preds[name] = vals
    for name, make in _model_factories().items():
        out = []
        for m in test.index:
            past = feats[feats.index < m]
            model = make().fit(past[FEATURE_COLUMNS], past["target"])
            out.append(float(model.predict(feats.loc[[m], FEATURE_COLUMNS])[0]))
        preds[name] = out
    pred_df = pd.DataFrame(preds)
    rows = [{"model": c, "mae": mae(pred_df["actual"], pred_df[c]), "rmse": rmse(pred_df["actual"], pred_df[c])}
            for c in pred_df.columns if c not in ("month", "actual")]
    table = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    return {"table": table, "predictions": pred_df, "n_test": len(test), "n_train": len(train)}


# ----------------------------------------------------------------------------- next-month forecast
def _baseline_history_mae(series, method):
    pos = list(range(3, len(series)))
    if not pos:
        return None
    pred = baseline_predictions(series, pos, method)
    return mae(series.iloc[pos], pred)


def forecast_next_month(series):
    """Everything the UI needs for the next-month estimate (never raises for short data).

    Returns dict: status, message, next_month, predicted, low, high, method, mae, warnings, evaluation.
    low/high = predicted -/+ test MAE: a rough range, NOT a statistical confidence interval.
    """
    readiness = check_forecast_readiness(series)
    result = {"status": readiness["status"], "message": readiness["message"], "n_months": readiness["n_months"],
              "next_month": None, "predicted": None, "low": None, "high": None, "method": None,
              "mae": None, "warnings": [], "evaluation": None}
    if readiness["status"] == "none":
        return result

    gaps = find_gap_months(series)
    if gaps:
        result["warnings"].append(f"{len(gaps)} month(s) have no records and were filled by interpolation: "
                                  + ", ".join(m.strftime("%b %Y") for m in gaps) + ".")
    s = fill_gaps(series)
    result["next_month"] = s.index[-1] + pd.DateOffset(months=1)
    n = len(s)

    candidates = {}                                   # method -> (mae, prediction)
    ma_pred = float(s.iloc[-3:].mean())
    candidates["moving_average"] = (_baseline_history_mae(s, "moving_average"), ma_pred)
    candidates["naive"] = (_baseline_history_mae(s, "naive"), float(s.iloc[-1]))

    evaluation = None
    if readiness["status"] == "ml_ok":
        evaluation = evaluate_models(s)
        result["evaluation"] = evaluation
        if evaluation is not None:
            table = evaluation["table"].set_index("model")["mae"]
            for name in table.index:
                if name == "moving_average":
                    candidates[name] = (float(table[name]), ma_pred)
                elif name == "naive":
                    candidates[name] = (float(table[name]), float(s.iloc[-1]))
                elif name == "seasonal_naive":
                    candidates[name] = (float(table[name]), float(s.iloc[-12]) if n >= 12 else ma_pred)
                else:
                    feats = make_features(s)
                    model = _model_factories()[name]().fit(feats[FEATURE_COLUMNS], feats["target"])
                    row = pd.DataFrame([_features_for(s, result["next_month"])])[FEATURE_COLUMNS]
                    candidates[name] = (float(table[name]), float(model.predict(row)[0]))

    scored = {k: v for k, v in candidates.items() if v[0] is not None}
    if scored:
        method = min(scored, key=lambda k: scored[k][0])
        error, prediction = scored[method]
    else:
        method, (error, prediction) = "moving_average", candidates["moving_average"]
        result["warnings"].append("Too little history to measure forecast error; the range is not available.")
    result.update(method=method, predicted=max(0.0, prediction), mae=error)
    if error is not None:
        result["low"], result["high"] = max(0.0, prediction - error), prediction + error

    if readiness["status"] == "baseline_only":
        result["warnings"].append("Only a baseline (not machine learning) is used with fewer than "
                                  f"{C.MIN_MONTHS_ML} months of history.")
    if n < 24:
        result["warnings"].append(f"Only {n} months of history; treat this as a rough estimate.")
    if evaluation is not None and method in ("naive", "moving_average", "seasonal_naive"):
        result["warnings"].append("A simple baseline did at least as well as the machine-learning models on the "
                                  "test months, so the baseline is used.")
    if evaluation is not None:
        result["warnings"].append(f"Model ranking rests on only {evaluation['n_test']} test months and is noisy.")
    result["warnings"].append("The range is the model's average past error (MAE), not a statistical confidence interval.")
    return result
