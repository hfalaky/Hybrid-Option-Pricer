from preprocessing import load, preprocess_options
import numpy as np
from bs import compute_atm_baseline_iv, add_baseline_price_and_target, bs_call_price
from ml import build_features, prepare_ml_data, time_split, fit_gradient_boosting, predict_iv, predict_price_from_iv
from metrics import print_metrics, compute_error_metrics, metrics_by_moneyness_bucket
from visu import plot_iv_smile, plot_price_fit, plot_error_bar, plot_price_errors

df = load("xxxx.csv")
df = preprocess_options(df)

df = compute_atm_baseline_iv(df)




df = add_baseline_price_and_target(df, r=0.0)

df, feature_cols, target_col = build_features(df)
df = prepare_ml_data(df, feature_cols, target_col)

train_df, val_df, test_df = time_split(df)

model = fit_gradient_boosting(train_df, feature_cols, target_col)

test_df = predict_iv(model, test_df, feature_cols)
test_df = predict_price_from_iv(test_df, r=0.0)

print_metrics(test_df, title="Test Set")
m = compute_error_metrics(test_df)
print(metrics_by_moneyness_bucket(test_df))

plot_iv_smile(test_df)
plot_price_fit(test_df)
plot_price_errors(test_df)
plot_error_bar(m)