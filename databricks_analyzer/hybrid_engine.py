import numpy as np
import pandas as pd

from src.models.rolling_stats import rolling_stats_anomaly
from src.models.zscore import zscore_anomaly
from src.models.iqr import iqr_anomaly
from src.models.isolation_forest import isolation_forest_anomaly


def hybrid_anomaly_engine(
    df,
    iso_contamination=0.02,
    window_size=45,
    weights=None,
    threshold=0.5
):
    """
    Hybrid anomaly detection using weighted model voting.
    """

    if weights is None:
        weights = {
            "isolation_forest": 0.5,
            "rolling": 0.3,
            "zscore": 0.1,
            "iqr": 0.1
        }

    rolling_df = rolling_stats_anomaly(df, window=window_size)
    zscore_df = zscore_anomaly(df)
    iqr_df = iqr_anomaly(df)

    iso_df, iso_model = isolation_forest_anomaly(df, contamination=iso_contamination)

    combined = df.copy()

    combined["rolling"] = rolling_df["is_anomaly"].astype(int)
    combined["zscore"] = zscore_df["is_anomaly"].astype(int)
    combined["iqr"] = iqr_df["is_anomaly"].astype(int)
    combined["isolation_forest"] = iso_df["is_anomaly"].astype(int)

    combined["hybrid_score"] = (
        combined["rolling"] * weights["rolling"] +
        combined["zscore"] * weights["zscore"] +
        combined["iqr"] * weights["iqr"] +
        combined["isolation_forest"] * weights["isolation_forest"]
    )

    combined["final_anomaly"] = combined["hybrid_score"] >= threshold

    def severity(score):
        if score >= 0.8:
            return "high"
        elif score >= 0.5:
            return "medium"
        else:
            return "low"

    combined["severity"] = combined["hybrid_score"].apply(severity)

    return combined, iso_model, iso_df["anomaly_score"]
