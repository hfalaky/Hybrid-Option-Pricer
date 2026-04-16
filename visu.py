# visu.py

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def plot_iv_smile(df, quote_date=None, expire_date=None):

    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    if quote_date is None:
        quote_date = data["QUOTE_DATE"].iloc[0]
    if expire_date is None:
        expire_date = data["EXPIRE_DATE"].iloc[0]

    quote_date = pd.to_datetime(quote_date)
    expire_date = pd.to_datetime(expire_date)

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == quote_date.normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == expire_date.normalize())
    ].copy()

    sub = sub.sort_values("STRIKE")

    if len(sub) == 0:
        print("No rows found for that quote_date and expire_date.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(sub["STRIKE"], sub["C_IV"], marker="o", label="Market IV")
    plt.plot(sub["STRIKE"], sub["atm_iv"], marker="o", label="ATM Baseline IV")
    plt.plot(sub["STRIKE"], sub["pred_hybrid_iv"], marker="o", label="Hybrid IV")
    plt.xlabel("Strike")
    plt.ylabel("Implied Volatility")
    plt.title(f"IV Smile | {quote_date.date()} | Exp {expire_date.date()}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_price_fit(df, quote_date=None, expire_date=None):

    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    if quote_date is None:
        quote_date = data["QUOTE_DATE"].iloc[0]
    if expire_date is None:
        expire_date = data["EXPIRE_DATE"].iloc[0]

    quote_date = pd.to_datetime(quote_date)
    expire_date = pd.to_datetime(expire_date)

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == quote_date.normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == expire_date.normalize())
    ].copy()

    sub = sub.sort_values("STRIKE")

    if len(sub) == 0:
        print("No rows found for that quote_date and expire_date.")
        return

    plt.figure(figsize=(8, 5))
    plt.plot(sub["STRIKE"], sub["market_price"], marker="o", label="Market Price")
    plt.plot(sub["STRIKE"], sub["bs_baseline_price"], marker="o", label="Baseline BS Price")
    plt.plot(sub["STRIKE"], sub["pred_hybrid_price"], marker="o", label="Hybrid Price")
    plt.xlabel("Strike")
    plt.ylabel("Option Price")
    plt.title(f"Price Fit | {quote_date.date()} | Exp {expire_date.date()}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_price_errors(df, quote_date=None, expire_date=None):


    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    if quote_date is None:
        quote_date = data["QUOTE_DATE"].iloc[0]
    if expire_date is None:
        expire_date = data["EXPIRE_DATE"].iloc[0]

    quote_date = pd.to_datetime(quote_date)
    expire_date = pd.to_datetime(expire_date)

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == quote_date.normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == expire_date.normalize())
    ].copy()

    sub = sub.sort_values("STRIKE")

    if len(sub) == 0:
        print("No rows found for that quote_date and expire_date.")
        return

    # compute errors
    baseline_err = sub["bs_baseline_price"] - sub["market_price"]
    hybrid_err = sub["pred_hybrid_price"] - sub["market_price"]

    plt.figure(figsize=(8, 5))

    plt.plot(sub["STRIKE"], baseline_err, marker="o", label="Baseline Error")
    plt.plot(sub["STRIKE"], hybrid_err, marker="o", label="Hybrid Error")

    plt.axhline(0, linestyle="--", linewidth=1)

    plt.xlabel("Strike")
    plt.ylabel("Pricing Error")
    plt.title(f"Pricing Errors | {quote_date.date()} | Exp {expire_date.date()}")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def plot_error_bar(metrics_df):

    if isinstance(metrics_df, pd.Series):
        metrics_df = metrics_df.to_dict()

    labels = [
        "Baseline IV RMSE",
        "Hybrid IV RMSE",
        "Baseline Price RMSE",
        "Hybrid Price RMSE",
    ]

    values = [
        metrics_df["baseline_iv_rmse"],
        metrics_df["hybrid_iv_rmse"],
        metrics_df["baseline_price_rmse"],
        metrics_df["hybrid_price_rmse"],
    ]

    plt.figure(figsize=(8, 5))
    plt.bar(labels, values)
    plt.ylabel("RMSE")
    plt.title("Model Error Comparison")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.show()