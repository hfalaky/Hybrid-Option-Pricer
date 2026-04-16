# ML.py

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from bs import bs_call_price


def build_features(df):

    # smile is IV en y et K en x

    # IV is lowest near ATM (K=S)      ,    IV donc based on distance | K-S |


 
    df = df.copy()

    # core engineered features
    df["log_moneyness"] = np.log(df["moneyness"])     # preferable than moneyness for symetry aroudn ATM (when K=S, log=0)
    #                                          donc log for  directional / linear component of the smile (skew)

    df["log_moneyness_sq"] = df["log_moneyness"] ** 2       # there to let the model capture the curvature of the volatility smile
    #                                           et square for the curvature of the smile 

    # how about dérivé, wouldnt it make it easy to prdict smile form
    # -----> YES, but you dont have the IV to calculate its dérivé

    df["sqrt_ttm"] = np.sqrt(df["ttm"])     

    df["inv_ttm"] = 1 / df["ttm"]

    '''
    Implied volatility behavior depends strongly on maturity.
    Examples observed in markets:
    Short maturity options:
                                very steep skew
                                noisy implied vol
    Long maturity options:
                                smoother smile
                                weaker skew
    The relationship between volatility corrections and maturity often behaves more like        f(√T) than f(T)
    
 '''


    feature_cols = [
        "log_moneyness",
        "log_moneyness_sq",
        "ttm",
        "sqrt_ttm",
        "atm_iv",       #atm implied volatility 
        "inv_ttm",
    ]

    target_col = "iv_residual"

    return df, feature_cols, target_col


def prepare_ml_data(df, feature_cols, target_col):
    #Keep only rows usable for ML.
    df = df.copy()
    needed_cols = feature_cols + [target_col, "QUOTE_DATE", "C_IV", "atm_iv"]
    e = [c for c in needed_cols if c in df.columns]
    df = df.dropna(subset= e)       #drop rows with missing value
    # remove impossible values just in case
    df = df[np.isfinite(df[feature_cols]).all(axis=1)]      #keep pnly rows where all values are finite
    df = df[np.isfinite(df[target_col])]
    return df




def time_split(df, train_frac=0.7, val_frac=0.15):
    
    #Split by date not random, to keep each date tog
    #Entire dates stay in the same split

    # split into: train, test, validation 
    
    df = df.copy()
    df["QUOTE_DATE"] = pd.to_datetime(df["QUOTE_DATE"])     #ehtyati
    df = df.sort_values("QUOTE_DATE")           # chronologicaly ehtyati bardo 

    unique_dates = np.array(sorted(df["QUOTE_DATE"].dt.normalize().unique()))           #an array of the dates, indep from time
    n_dates = len(unique_dates)     #count number of days


    train_end = int(n_dates * train_frac)           
    val_end = int(n_dates * (train_frac + val_frac))

    '''
    ex: 250 trading days
    
    train_frac = 0.7
    val_frac = 0.15

    train_end = 175
    val_end = 212

    train → first 175 days
    val → next 37 days
    test → last 38 days

'''

    # make sure test did not get squashed
    train_end = min(train_end, n_dates - 2)
    val_end = min(val_end, n_dates - 1)

    train_dates = unique_dates[:train_end]
    val_dates = unique_dates[train_end:val_end]
    test_dates = unique_dates[val_end:]

    train_df = df[df["QUOTE_DATE"].dt.normalize().isin(train_dates)].copy()     #assign rows based on date to dataset of data it belongs to
    val_df = df[df["QUOTE_DATE"].dt.normalize().isin(val_dates)].copy()
    test_df = df[df["QUOTE_DATE"].dt.normalize().isin(test_dates)].copy()

    return train_df, val_df, test_df



def fit_gradient_boosting(train_df, feature_cols, target_col):
    
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    model = GradientBoostingRegressor( n_estimators=200, learning_rate=0.05, max_depth=3, random_state=42, )

    model.fit(X_train, y_train)
    return model


def predict_iv(model, df, feature_cols):           #computes ML residual and hybrid IV
    """
    Predict residual IV, then convert it to hybrid IV.

    hybrid_iv = atm_iv + predicted_residual
    """
    df = df.copy()

    X = df[feature_cols]

    df["pred_iv_residual"] = model.predict(X)       # predicts  ^(residual)         =   (market-atm)

    df["pred_hybrid_iv"] = df["atm_iv"] + df["pred_iv_residual"]    #corrects ATM baseline with ML residual (which can be + or -)

    # keep volatility positive
    df["pred_hybrid_iv"] = df["pred_hybrid_iv"].clip(lower=1e-4)

    return df


def predict_price_from_iv(df, r=0.0):            #predicting C hybrid
    
    #compute C using final hybrid IV

    df = df.copy()

    df["pred_hybrid_price"] = bs_call_price( S=df["UNDERLYING_LAST"].values,K=df["STRIKE"].values,T=df["ttm"].values,r=r,
    sigma=df["pred_hybrid_iv"].values )

    return df




