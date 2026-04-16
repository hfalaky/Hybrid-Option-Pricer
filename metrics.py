import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_error_metrics(df):

    df = df.copy()

    out = {}

    # IV metrics
    out["baseline_iv_mae"] = mean_absolute_error(df["C_IV"], df["atm_iv"])
    out["baseline_iv_rmse"] = rmse(df["C_IV"], df["atm_iv"])

    out["hybrid_iv_mae"] = mean_absolute_error(df["C_IV"], df["pred_hybrid_iv"])
    out["hybrid_iv_rmse"] = rmse(df["C_IV"], df["pred_hybrid_iv"])

    # Price metrics
    out["baseline_price_mae"] = mean_absolute_error(df["market_price"], df["bs_baseline_price"])
    out["baseline_price_rmse"] = rmse(df["market_price"], df["bs_baseline_price"])

    out["hybrid_price_mae"] = mean_absolute_error(df["market_price"], df["pred_hybrid_price"])
    out["hybrid_price_rmse"] = rmse(df["market_price"], df["pred_hybrid_price"])

    return pd.Series(out)


def print_metrics(df, title="Metrics"):

    m = compute_error_metrics(df)

    print(f"\n===== {title} =====")
    for k, v in m.items():
        print(f"{k}: {v:.6f}")


def metrics_by_moneyness_bucket(df):


    df = df.copy()

    conditions = [
        df["moneyness"] < 0.98,
        (df["moneyness"] >= 0.98) & (df["moneyness"] <= 1.02),
        df["moneyness"] > 1.02,
    ]
    labels = ["ITM", "ATM", "OTM"]

    df["bucket"] = np.select(conditions, labels, default="OTHER")

    rows = []
    for bucket in labels:
        sub = df[df["bucket"] == bucket]
        if len(sub) == 0:
            continue

        rows.append({
            "bucket": bucket,
            "n": len(sub),
            "baseline_iv_rmse": rmse(sub["C_IV"], sub["atm_iv"]),
            "hybrid_iv_rmse": rmse(sub["C_IV"], sub["pred_hybrid_iv"]),
            "baseline_price_rmse": rmse(sub["market_price"], sub["bs_baseline_price"]),
            "hybrid_price_rmse": rmse(sub["market_price"], sub["pred_hybrid_price"]),
        })

    return pd.DataFrame(rows)