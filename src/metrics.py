"""Shared scoring for Task 1 odor-label experiments."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    label_ranking_average_precision_score,
)


def ranking_metrics(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float, np.ndarray]:
    lrap = float(label_ranking_average_precision_score(y_true, y_score))
    per_label = np.full(y_true.shape[1], np.nan, dtype=np.float64)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() > 0:
            per_label[j] = average_precision_score(y_true[:, j], y_score[:, j])
    return lrap, float(np.nanmean(per_label)), per_label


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
