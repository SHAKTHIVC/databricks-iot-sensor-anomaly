import numpy as np
import pandas as pd

def classify_anomaly(df, idx, iso_scores=None, window=45, spike_threshold=10, drift_threshold=0.05):
    current = df.loc[idx, "value"]

    if df.index.get_loc(idx) < window:
        return "Insufficient History"

    segment = df["value"].iloc[df.index.get_loc(idx) - window : df.index.get_loc(idx)]

    diff = current - segment.iloc[-1]
    if abs(diff) > spike_threshold:
        return "Sudden Spike" if diff > 0 else "Sudden Drop"

    x = np.arange(len(segment))
    slope = np.polyfit(x, segment.values, 1)[0]
    if abs(slope) > drift_threshold:
        return "Drift"

    if segment.std() > 3:  
        return "Noise Burst"

    if current < 5 or current > 70:
        return "Threshold Crossing"

    rolling_mean = segment.mean()
    rolling_std = segment.std()
    if abs(current - rolling_mean) > 2.5 * rolling_std:
        return "Rolling Boundary Break"

    if iso_scores is not None:
        score = iso_scores.loc[idx]
        if score < -0.15:
            return "IsoForest Pattern Break"

    return "Unknown"
