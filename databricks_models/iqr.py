import pandas as pd
import numpy as np

def iqr_anomaly(df, factor=1.5):
    """
    IQR-based anomaly detection.
    
    Parameters:
        df: DataFrame with "value"
        factor: IQR multiplier

    Returns:
        DataFrame with iqr_is_anomaly
    """

    df = df.copy()
    Q1 = df["value"].quantile(0.25)
    Q3 = df["value"].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - factor * IQR
    upper = Q3 + factor * IQR

    df["is_anomaly"] = (df["value"] < lower) | (df["value"] > upper)

    return df
