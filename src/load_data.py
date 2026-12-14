"""
load_data.py

Load odor data splits without model or fingerprint dependencies.
"""

import csv
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SPLITS = ("train", "valid", "test")


def load_split(data_dir: Path, fold: int, split: str, *, task: int = 1) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """Return the frame, targets and descriptor names inferred from the CSV."""
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}")
    path = data_dir / f"fold{fold}" / f"{split}.csv"
    with path.open(encoding="utf-8-sig", newline="") as source:
        header = next(
            (row for row in csv.reader(source) if len(row) > 1 or (row and row[0].strip())),
            [],
        )
        duplicates = [name for name, count in Counter(header).items() if count > 1]
        if duplicates:
            names = ", ".join(repr(name) for name in duplicates)
            raise ValueError(f"{path}: duplicate CSV headers: {names}")
        source.seek(0)
        frame = pd.read_csv(source)
    metadata = ["CID", "SMILES"]
    if missing := set(metadata).difference(frame.columns):
        raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
    labels = frame.drop(columns=metadata)
    if labels.empty:
        raise ValueError(f"{path}: expected at least one molecule and one descriptor column")

    if task == 1:
        if not labels.isin([0, 1]).to_numpy().all():
            raise ValueError(f"{path}: expected binary odor labels")
        targets = labels.to_numpy(dtype=np.int8)
    elif task == 2:
        targets = np.empty(labels.shape, dtype=np.float32)
        for index, name in enumerate(labels.columns):
            try:
                values = pd.to_numeric(labels[name]).to_numpy(dtype=np.float64, na_value=np.nan)
            except ValueError as error:
                raise ValueError(f"{path}: nonnumeric rating in descriptor {name!r}: {error}") from error
            if not ((values >= 0) & (values <= 5)).all():
                raise ValueError(f"{path}: missing rating or value outside [0, 5] in descriptor {name!r}")
            targets[:, index] = values
    else:
        raise ValueError(f"Unknown odor task {task!r}; expected 1 or 2")

    return frame, targets, labels.columns.tolist()


def load_fold(data_dir: Path, fold: int, *, task: int = 1) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]:
    """Load train, validation and test, with target columns aligned to train."""
    train, y_train, labels = load_split(data_dir, fold, "train", task=task)
    frames = {"train": train}
    targets = {"train": y_train}
    for split in SPLITS[1:]:
        frame, values, columns = load_split(data_dir, fold, split, task=task)
        if columns != labels:
            path = data_dir / f"fold{fold}" / f"{split}.csv"
            raise ValueError(f"{path}: descriptor names or order differ from train")
        frames[split] = frame
        targets[split] = values
    return frames, targets, labels
