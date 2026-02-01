import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def isolation_forest_anomaly(df, contamination=0.02, n_estimators=200, random_state=42):
    """
    Apply Isolation Forest anomaly detection.
    
    Parameters:
        df: DataFrame with 'value'
        contamination: expected proportion of anomalies
        n_estimators: number of trees
    """
    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=contamination,
        random_state=random_state
    )

    values = df[['value']].values  # reshape
    
    model.fit(values)
    
    anomaly_score = model.decision_function(values)
    anomaly_label = model.predict(values)  
    
    df_result = df.copy()
    df_result["anomaly_score"] = anomaly_score
    df_result["is_anomaly"] = anomaly_label == -1

    return df_result, model
