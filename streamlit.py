import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from preprocessing import load, preprocess_options
from bs import compute_atm_baseline_iv, add_baseline_price_and_target
from ml import (
    build_features,
    prepare_ml_data,
    time_split,
    fit_gradient_boosting,
    predict_iv,
    predict_price_from_iv,
)
from metrics import compute_error_metrics


st.set_page_config(page_title="Hybrid Option Pricing Dashboard", layout="wide")


# ---------- Plot helpers ----------
def make_iv_smile_plot(df, quote_date, expire_date):
    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == pd.to_datetime(quote_date).normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == pd.to_datetime(expire_date).normalize())
    ].copy().sort_values("STRIKE")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sub["STRIKE"], sub["C_IV"], marker="o", label="Market IV")
    ax.plot(sub["STRIKE"], sub["atm_iv"], marker="o", label="ATM Baseline IV")
    ax.plot(sub["STRIKE"], sub["pred_hybrid_iv"], marker="o", label="Hybrid IV")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Implied Volatility")
    ax.set_title(f"IV Smile | {pd.to_datetime(quote_date).date()} | Exp {pd.to_datetime(expire_date).date()}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_price_fit_plot(df, quote_date, expire_date):
    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == pd.to_datetime(quote_date).normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == pd.to_datetime(expire_date).normalize())
    ].copy().sort_values("STRIKE")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sub["STRIKE"], sub["market_price"], marker="o", label="Market Price")
    ax.plot(sub["STRIKE"], sub["bs_baseline_price"], marker="o", label="Baseline BS Price")
    ax.plot(sub["STRIKE"], sub["pred_hybrid_price"], marker="o", label="Hybrid Price")
    ax.set_xlabel("Strike")
    ax.set_ylabel("Option Price")
    ax.set_title(f"Price Fit | {pd.to_datetime(quote_date).date()} | Exp {pd.to_datetime(expire_date).date()}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_price_error_plot(df, quote_date, expire_date):
    data = df.copy()
    data["QUOTE_DATE"] = pd.to_datetime(data["QUOTE_DATE"])
    data["EXPIRE_DATE"] = pd.to_datetime(data["EXPIRE_DATE"])

    sub = data[
        (data["QUOTE_DATE"].dt.normalize() == pd.to_datetime(quote_date).normalize()) &
        (data["EXPIRE_DATE"].dt.normalize() == pd.to_datetime(expire_date).normalize())
    ].copy().sort_values("STRIKE")

    baseline_err = sub["bs_baseline_price"] - sub["market_price"]
    hybrid_err = sub["pred_hybrid_price"] - sub["market_price"]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sub["STRIKE"], baseline_err, marker="o", label="Baseline Error")
    ax.plot(sub["STRIKE"], hybrid_err, marker="o", label="Hybrid Error")
    ax.axhline(0, linestyle="--", linewidth=1)
    ax.set_xlabel("Strike")
    ax.set_ylabel("Pricing Error")
    ax.set_title(f"Pricing Errors | {pd.to_datetime(quote_date).date()} | Exp {pd.to_datetime(expire_date).date()}")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def make_rmse_bar_plot(metrics_dict):
    labels = [
        "Baseline IV RMSE",
        "Hybrid IV RMSE",
        "Baseline Price RMSE",
        "Hybrid Price RMSE",
    ]
    values = [
        metrics_dict["baseline_iv_rmse"],
        metrics_dict["hybrid_iv_rmse"],
        metrics_dict["baseline_price_rmse"],
        metrics_dict["hybrid_price_rmse"],
    ]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, values)
    ax.set_ylabel("RMSE")
    ax.set_title("Model Error Comparison")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    return fig


# ---------- Data pipeline ----------
@st.cache_data
def run_pipeline(csv_path):
    df = load(csv_path)
    df = preprocess_options(df)

    df = compute_atm_baseline_iv(df)
    df = add_baseline_price_and_target(df, r=0.0)

    df, feature_cols, target_col = build_features(df)
    df = prepare_ml_data(df, feature_cols, target_col)

    train_df, val_df, test_df = time_split(df)

    model = fit_gradient_boosting(train_df, feature_cols, target_col)

    val_df = predict_iv(model, val_df, feature_cols)
    val_df = predict_price_from_iv(val_df, r=0.0)

    test_df = predict_iv(model, test_df, feature_cols)
    test_df = predict_price_from_iv(test_df, r=0.0)

    val_metrics = compute_error_metrics(val_df).to_dict()
    test_metrics = compute_error_metrics(test_df).to_dict()

    return train_df, val_df, test_df, val_metrics, test_metrics


# ---------- Sidebar ----------
st.sidebar.title("Hybrid Option Pricing")
csv_path = st.sidebar.text_input("CSV path", value="xxxx.csv")
run_button = st.sidebar.button("Run pipeline")

st.title("Hybrid Option Pricing Dashboard")

if run_button:
    try:
        train_df, val_df, test_df, val_metrics, test_metrics = run_pipeline(csv_path)

        st.success("Pipeline ran successfully.")

        # Fixed plot selection: first available pair in test set
        plot_df = test_df.copy()
        plot_df["QUOTE_DATE"] = pd.to_datetime(plot_df["QUOTE_DATE"])
        plot_df["EXPIRE_DATE"] = pd.to_datetime(plot_df["EXPIRE_DATE"])

        available_pairs = (
            plot_df[["QUOTE_DATE", "EXPIRE_DATE"]]
            .drop_duplicates()
            .sort_values(["QUOTE_DATE", "EXPIRE_DATE"])
            .reset_index(drop=True)
        )

        if available_pairs.empty:
            st.error("No available quote date / expiry pairs found in the test set.")
        else:
            selected_quote_date = available_pairs.iloc[0]["QUOTE_DATE"]
            selected_expire_date = available_pairs.iloc[0]["EXPIRE_DATE"]

            # Summary stats
            st.subheader("Dataset Summary")
            c1, c2, c3 = st.columns(3)
            c1.metric("Train rows", f"{len(train_df):,}")
            c2.metric("Validation rows", f"{len(val_df):,}")
            c3.metric("Test rows", f"{len(test_df):,}")

            # Metrics
            st.subheader("Validation Metrics")
            vc1, vc2, vc3, vc4 = st.columns(4)
            vc1.metric("Baseline IV RMSE", f"{val_metrics['baseline_iv_rmse']:.6f}")
            vc2.metric("Hybrid IV RMSE", f"{val_metrics['hybrid_iv_rmse']:.6f}")
            vc3.metric("Baseline Price RMSE", f"{val_metrics['baseline_price_rmse']:.6f}")
            vc4.metric("Hybrid Price RMSE", f"{val_metrics['hybrid_price_rmse']:.6f}")

            st.subheader("Test Metrics")
            tc1, tc2, tc3, tc4 = st.columns(4)
            tc1.metric("Baseline IV RMSE", f"{test_metrics['baseline_iv_rmse']:.6f}")
            tc2.metric("Hybrid IV RMSE", f"{test_metrics['hybrid_iv_rmse']:.6f}")
            tc3.metric("Baseline Price RMSE", f"{test_metrics['baseline_price_rmse']:.6f}")
            tc4.metric("Hybrid Price RMSE", f"{test_metrics['hybrid_price_rmse']:.6f}")

            # Improvement callout
            baseline_price_rmse = test_metrics["baseline_price_rmse"]
            hybrid_price_rmse = test_metrics["hybrid_price_rmse"]
            baseline_iv_rmse = test_metrics["baseline_iv_rmse"]
            hybrid_iv_rmse = test_metrics["hybrid_iv_rmse"]

            price_improvement = 100 * (baseline_price_rmse - hybrid_price_rmse) / baseline_price_rmse if baseline_price_rmse != 0 else 0.0
            iv_improvement = 100 * (baseline_iv_rmse - hybrid_iv_rmse) / baseline_iv_rmse if baseline_iv_rmse != 0 else 0.0

            st.subheader("Key Result")
            k1, k2 = st.columns(2)
            k1.metric("IV RMSE reduction", f"{iv_improvement:.2f}%")
            k2.metric("Price RMSE reduction", f"{price_improvement:.2f}%")

            # Plots
            st.subheader("Plots")
            p1, p2 = st.columns(2)

            with p1:
                st.pyplot(make_iv_smile_plot(test_df, selected_quote_date, selected_expire_date), clear_figure=True)

            with p2:
                st.pyplot(make_price_fit_plot(test_df, selected_quote_date, selected_expire_date), clear_figure=True)

            p3, p4 = st.columns(2)

            with p3:
                st.pyplot(make_price_error_plot(test_df, selected_quote_date, selected_expire_date), clear_figure=True)

            with p4:
                st.pyplot(make_rmse_bar_plot(test_metrics), clear_figure=True)

            # Optional raw sample
            with st.expander("Show test-set sample"):
                show_cols = [
                    c for c in [
                        "QUOTE_DATE", "EXPIRE_DATE", "UNDERLYING_LAST", "STRIKE",
                        "market_price", "C_IV", "atm_iv", "pred_hybrid_iv",
                        "bs_baseline_price", "pred_hybrid_price", "moneyness", "ttm"
                    ]
                    if c in test_df.columns
                ]
                st.dataframe(test_df[show_cols].head(50), use_container_width=True)

    except Exception as e:
        st.error(f"Pipeline failed: {e}")
else:
    st.info("Enter your CSV path in the sidebar, then click 'Run pipeline'.")