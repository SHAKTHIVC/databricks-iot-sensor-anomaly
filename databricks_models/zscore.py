import pandas as pd
import numpy as np

def zscore_anomaly(df, threshold=3):
    """
    Global Z-score anomaly detection.
    
    Parameters:
        df: DataFrame with "value"
        threshold: z-score threshold for anomaly

    Returns:
        DataFrame with a new column: zscore_is_anomaly
    """

    df = df.copy()
    mean = df["value"].mean()
    std = df["value"].std()

    df["z_score"] = (df["value"] - mean) / std
    df["is_anomaly"] = df["z_score"].abs() > threshold

    return df
