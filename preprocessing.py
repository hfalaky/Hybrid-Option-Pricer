#preprocessing.py

import pandas as pd
import numpy as np


def load(path):
    df = pd.read_csv(path)
    return df



def remove_bad_rows(df):

    # drop rows that contain missing or invalid core data.
    df = df.copy()
    df = df.dropna(subset=[ "STRIKE","EXPIRE_DATE", "UNDERLYING_LAST"])      # UNDERLYING_LAST = spot 
    df = df[df["UNDERLYING_LAST"] > 0] #invalid
    df = df[df["STRIKE"] > 0]

    #also removes put columns as we're only interested by call data

    put_cols = [
    "P_BID",
    "P_ASK",
    "P_LAST",
    "P_IV",
    "P_DELTA",
    "P_GAMMA",
    "P_VEGA",
    "P_THETA",
    "P_VOLUME"
    ]

    df = df.drop(columns=[c for c in put_cols if c in df.columns])

    return df


def filter_iv_range(df):
  
    # remove unrealistic implied volatility values.

    # PS: the iv in dataset is the market observed iv (computed thru inverted bs)
   

    df = df.copy()

    if "C_IV" in df.columns:        #make sure iv column there
        df = df[(df["C_IV"] > 0.01) & (df["C_IV"] < 3.0)]       #remove unrealistic iv data rows
        #keeps only values between 1% and 300% volatility

    return df


def filter_bid_ask(df):

    #Remove rows where bid > ask     (mesh logicial)
  

    # Every options exchange (like the Chicago Board Options Exchange) maintains an order book.
    #The order book contains:  buy orders (someone wants to buy at $2.50) and sell orders (someone wants to sell at $2.55)

    # best bid  = highest buy order (the highest price a buyer is willing to pay for an asset): if you want to sell immediately, you usually sell at the bid price
    # best ask  = lowest sell order (lowest price a seller is willing to accept): If you want to buy immediately, you usually buy at the ask price

    # spread = bid-ask

    df = df.copy()

    if "C_BID" in df.columns and "C_ASK" in df.columns:
        df = df[df["C_BID"] <= df["C_ASK"]]

    return df




def compute_mid_price(df):
    
    # compute mid price using bid and ask

    # which is the average between the bid and the ask
    # it is commonly used as the best estimate of the fair market price of an option when the exact trade price is unknown
    
    df = df.copy()
    df["market_price"] = (df["C_BID"] + df["C_ASK"]) / 2        #mid price = market price
    df = df[df["market_price"] > 0]
    return df

    # market C option price for vol calculations and for validating prediction in end








def compute_time_to_maturity(df):

    df = df.copy()

    df = df[df["DTE"] > 1]      #remove options that expire in less than a day

    df["ttm"] = df["DTE"] / 365     #convert to years to match BS T conventional unit 
    #ttm = T

    return df

    




def filter_liquidity(df, min_mid_price=0.05, min_volume=1):


    # removes illiquid options from the dataset. 
    # Illiquid options are contracts that rarely trade or have unreliable prices, which can distort pricing models and analysis
    # == options with low trading activity:
    #                                           -Low Trading Volume:  few contracts trade each day.
    #                                           -Low Open Interest:  number of contracts currently open
    #                                           -Wide Bid–Ask Spreads

    df = df.copy()

    if "market_price" in df.columns:
        df = df[df["market_price"] >= min_mid_price]

    if "C_VOLUME" in df.columns:
        df = df[df["C_VOLUME"] >= min_volume]

    return df


def filter_moneyness(df,
                     lower=0.4,
                     upper=1.6):

    # only keeps near the money options

    # monyness tells u how profitable exercising the option would be right now (ratio Strike sur spot)

    #RAPPEL:
    #               STRIKE: the pre-agreed price at which the underlying asset can be bought
    #               SPOT: the live price of the stock

    df = df.copy()

    df["moneyness"] = df["STRIKE"] / df["UNDERLYING_LAST"]         # monyeness = K / S

    # <1 == in the money ITM           == Spot price is below strike, so a put is valuable: has intrinsec value (exercising it would immediately produce profit.)
    # >1 == out of the money OTM                  == Spot price is above strike, so a put has no intrinsic value
    # =1 == at the money ATM      

    df = df[(df["moneyness"] >= lower) &  (df["moneyness"] <= upper)]       #we want to keep near the money options for bs 
    
    # because ATM options have the largest Vega ----> most reliable and informative data for pricing models and volatility analysis

    return df






def preprocess_options(df):
    

    df = remove_bad_rows(df)

    df = filter_iv_range(df)

    df = filter_bid_ask(df)

    df = compute_mid_price(df)

    df = compute_time_to_maturity(df)

    df = filter_liquidity(df)

    df = filter_moneyness(df)

    return df