import pandas as pd
import numpy as np

def rolling_stats_anomaly(df, window=45, k=3):
    """
    Detect anomalies based on rolling mean and std deviation.
    
    Parameters:
        df: DataFrame with "value" column and timestamp index
        window: rolling window size
        k: number of std deviations for threshold

    Returns:
        DataFrame with columns:
        - rolling_mean
        - rolling_std
        - upper_bound
        - lower_bound
        - is_anomaly
    """

    df = df.copy()
    df["rolling_mean"] = df["value"].rolling(window).mean()
    df["rolling_std"] = df["value"].rolling(window).std()

    df["upper_bound"] = df["rolling_mean"] + k * df["rolling_std"]
    df["lower_bound"] = df["rolling_mean"] - k * df["rolling_std"]

    df["is_anomaly"] = (df["value"] > df["upper_bound"]) | (df["value"] < df["lower_bound"])

    return df
