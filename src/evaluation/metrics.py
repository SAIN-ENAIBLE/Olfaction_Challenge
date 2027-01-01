"""
metrics.py

Project-specific metrics and aggregation for the olfaction tasks.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


def per_label_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> np.ndarray:
    """Compute AP for each label, leaving labels without positives undefined."""
    per_label = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            per_label[j] = average_precision_score(y_true[:, j], y_score[:, j])
    return per_label


def macro_mean_average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Average AP over labels with at least one observed positive."""
    per_label = per_label_average_precision(y_true, y_score)
    return float(np.nanmean(per_label)) if np.isfinite(per_label).any() else float("nan")


def descriptor_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return one rank correlation per descriptor, with NaN for constant columns."""
    return np.array([
        spearmanr(actual, predicted).statistic if np.ptp(actual) > 0 and np.ptp(predicted) > 0 else np.nan
        for actual, predicted in zip(y_true.T, y_pred.T, strict=True)
    ])


def mean_descriptor_spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average rank correlations across nonconstant descriptor columns."""
    correlations = descriptor_spearman(y_true, y_pred)
    return float(np.nanmean(correlations)) if np.isfinite(correlations).any() else float("nan")


def cosine_distance(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average paired cosine distances, assigning distance 1 to zero profiles."""
    dot_products = np.sum(y_true * y_pred, axis=1)
    norms = np.maximum(np.linalg.norm(y_true, axis=1), 1e-8) * np.maximum(
        np.linalg.norm(y_pred, axis=1), 1e-8
    )
    return float(np.mean(1 - np.clip(dot_products / norms, -1, 1)))


def selection_score(lrap: float, macro_ap: float) -> float:
    return 0.5 * (lrap + macro_ap)


def summarise(combined: pd.DataFrame) -> pd.DataFrame:
    return combined.groupby(["fingerprint", "model", "split"], sort=False).agg(
        folds=("fold", "count"),
        lrap_mean=("lrap", "mean"),
        lrap_std=("lrap", "std"),
        map_mean=("map", "mean"),
        map_std=("map", "std"),
        score_mean=("score", "mean"),
        score_std=("score", "std"),
    ).reset_index()
