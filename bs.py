import numpy as np
from scipy.stats import norm
import pandas as pd


'''
Pick option with best Moneyness (=1) parmis ceux a meme T and trade date. the market volatility of that option will be sontant for all

The other options priced using that volatility share:
• the same underlying asset
• the same maturity
• the same risk-free rate
• the same assumed volatility leve

'''


def bs_call_price(S, K, T, r, sigma):

    # Black–Scholes price for a European call option

    # S = spot price 
    # K = strike price
    # T = time to maturity in years
    # r = risk-free interest rate
    # sigma = volatility

    S = np.asarray(S, dtype=float)      #vectorization since a lot of obs
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)

    price = np.full_like(S, np.nan, dtype=float)        # creates array of NaNs : initilialisation


    valid = (S > 0) & (K > 0) & (T > 0) & (sigma > 0)       # build validity mask ( ex: [True, True, False, True] )
    if not np.any(valid):
        return price.item() if price.ndim == 0 else price       # Early exit if nothing is valid


    sqrtT = np.sqrt(T[valid])           #Compute √T for valid rows

    d1 = (np.log(S[valid] / K[valid]) + (r + 0.5 * sigma[valid] ** 2) * T[valid]) / (sigma[valid] * sqrtT)
    d2 = d1 - sigma[valid] * sqrtT

    price[valid] = S[valid] * norm.cdf(d1) - K[valid] * np.exp(-r * T[valid]) * norm.cdf(d2)

    return price





def bs_vega(S, K, T, r, sigma):             #dc/dsigms

    # Vega of option
    # this measures sensitivity of option price to volatility
    # used later in implied vol inversion and diagnostics

    S = np.asarray(S, dtype=float)              #same
    K = np.asarray(K, dtype=float)
    T = np.asarray(T, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    vega = np.full_like(S, np.nan, dtype=float)
    valid = (S > 0) & (K > 0) & (T > 0) & (sigma > 0)
    if not np.any(valid):
        return vega
    sqrtT = np.sqrt(T[valid])


    d1 = (np.log(S[valid] / K[valid]) + (r + 0.5 * sigma[valid] ** 2) * T[valid]) / (sigma[valid] * sqrtT)          #same d1 formula

    vega[valid] = S[valid] * norm.pdf(d1) * sqrtT                   # = c/dsigma

    return vega



#compute baseline iv ATM



def compute_atm_baseline_iv(df):

    # for each expiration date, find the option whose strike is closest to spot
    # the IV of that option becomes the ATM volatility baseline for options with that T

    df = df.copy()

    # distance from ATM
    df["atm_distance"] = np.abs(df["moneyness"] - 1)        #ad eh be3id 3an 1:     0.99 == 1.01        Moneyness ideally = 1


    idx = df.groupby(["QUOTE_DATE", "EXPIRE_DATE"])["atm_distance"].idxmin()        #for each T, find min distance
    

    atm_iv = df.loc[idx, ["QUOTE_DATE", "EXPIRE_DATE", "C_IV"]]       # selects rows identified above: the mins for each T 

    atm_iv = atm_iv.rename(columns={"C_IV": "atm_iv"})      #rename column in atm_iv dataframe (seperate from our df)

    # attach ATM IV back to all rows with same expiry and trade date
    df = df.merge(atm_iv, on=["QUOTE_DATE", "EXPIRE_DATE"], how="left")         # now we have both columns in our df: c_iv and atm_iv

    '''
    EXPIRE_DATE	STRIKE	C_IV	atm_iv              nevermind.. will be by T and trade date both 
    Jun	          90	 0.30	0.22
    Jun	          100	 0.22	 0.22
    Jun	          110	  0.28	  0.22
    
    '''

    return df



def add_baseline_price_and_target(df, r=0.0):

    df = df.copy()

    df["bs_baseline_price"] = bs_call_price( S=df["UNDERLYING_LAST"].values, K=df["STRIKE"].values, T=df["ttm"].values,r=r,

        sigma=df["atm_iv"].values       # calculates C using BS with Volatilty (ATM)
    )

    df["iv_residual"] = df["C_IV"] - df["atm_iv"]           # Volatility error = Market - ATM 

    return df