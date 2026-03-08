# accuracy.py — Model Accuracy Metrics (Modular, No Side Effects)
# Compatible with: numpy==1.26.4, scikit-learn==1.5.1
# Usage: from accuracy import calculate_metrics

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(actual: list, predicted: list) -> dict:
    """
    Calculate comprehensive accuracy metrics for stock price predictions.

    Args:
        actual    : List or array of actual stock prices
        predicted : List or array of predicted stock prices

    Returns:
        dict with keys:
            mae        - Mean Absolute Error ($)
            rmse       - Root Mean Squared Error ($)
            mape       - Mean Absolute Percentage Error (%)
            r2         - R² Score (0–1, higher = better)
            dir_acc    - Directional Accuracy (%) — did we predict up/down correctly?
            within_1pct - % of predictions within 1% of actual price
            within_3pct - % of predictions within 3% of actual price
            within_5pct - % of predictions within 5% of actual price
            grade       - Letter grade summary (A/B/C/D)
    """
    actual    = np.array(actual, dtype=np.float64)
    predicted = np.array(predicted, dtype=np.float64)

    if len(actual) != len(predicted) or len(actual) < 2:
        raise ValueError("actual and predicted must have equal length >= 2")

    # --- Core metrics ---
    mae  = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2   = float(r2_score(actual, predicted))

    # MAPE — guard against division by zero
    nonzero = actual != 0
    mape = float(np.mean(np.abs((actual[nonzero] - predicted[nonzero]) / actual[nonzero])) * 100)

    # --- Directional accuracy ---
    # For each consecutive pair, did both agree on the direction of change?
    actual_dir    = np.sign(np.diff(actual))
    predicted_dir = np.sign(np.diff(predicted))
    dir_acc = float(np.mean(actual_dir == predicted_dir) * 100)

    # --- Tolerance bands ---
    pct_errors = np.abs((actual - predicted) / actual[actual != 0]) * 100
    within_1pct = float(np.mean(pct_errors <= 1.0) * 100)
    within_3pct = float(np.mean(pct_errors <= 3.0) * 100)
    within_5pct = float(np.mean(pct_errors <= 5.0) * 100)

    # --- Letter grade based on MAPE ---
    if mape < 2:
        grade = "A+"
    elif mape < 4:
        grade = "A"
    elif mape < 6:
        grade = "B"
    elif mape < 10:
        grade = "C"
    else:
        grade = "D"

    return {
        "mae":         round(mae,  4),
        "rmse":        round(rmse, 4),
        "mape":        round(mape, 4),
        "r2":          round(r2,   4),
        "dir_acc":     round(dir_acc,     2),
        "within_1pct": round(within_1pct, 2),
        "within_3pct": round(within_3pct, 2),
        "within_5pct": round(within_5pct, 2),
        "grade":       grade,
    }