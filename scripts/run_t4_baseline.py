"""
run_t4_baseline.py

Compare Morgan or RDKit descriptor Ridge regression with a train-mean T4 baseline.

Train on the supplied mixture pairs, select Ridge alpha by validation RMSE,
and report RMSE and Spearman correlation on validation and test.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import root_mean_squared_error

ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(ROOT))

from src.models.base_models import mixture_ridge_grid
from src.features.morgan_fingerprint import MorganFingerprint
from src.features.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor
from src.training.results import finish_run, fold_dir, start_run
from src.training.training_config import load_training_config

DATA_DIR = ROOT / "data" / "T4_mixture_similarity"
OUT_DIR = ROOT / "results"
BASELINE = load_training_config("t4")["baseline"]
SPLITS = ("train", "valid", "test")
MIXTURE_COLUMNS = ("mixture_A_cids", "mixture_B_cids")


def load_split(fold: int, split: str) -> pd.DataFrame:
    path = DATA_DIR / f"fold{fold}" / f"{split}.csv"
    frame = pd.read_csv(path)
    distances = frame["distance"].to_numpy(dtype=float)
    if frame.empty or not ((0 <= distances) & (distances <= 1)).all():
        raise ValueError(f"{path}: expected at least one pair and distances in [0, 1]")
    for column in MIXTURE_COLUMNS:
        frame[column] = frame[column].map(parse_mixture)
    return frame


def parse_mixture(value: str) -> tuple[int, ...]:
    cids = json.loads(value)
    if (
        not isinstance(cids, list)
        or not cids
        or any(type(cid) is not int for cid in cids)
    ):
        raise ValueError(f"Expected a nonempty list of integer CIDs, got {value!r}")
    return tuple(sorted(cids))


def pair_features(a: np.ndarray, b: np.ndarray, n_a: int, n_b: int) -> np.ndarray:
    """Use the same features when the two mixtures are swapped."""
    norm_product = np.linalg.norm(a) * np.linalg.norm(b)
    cosine_distance = (
        1 - np.clip(np.dot(a, b) / norm_product, -1, 1) if norm_product else 0.0
    )
    return np.r_[np.abs(a - b), cosine_distance, n_a + n_b, abs(n_a - n_b)]


def mixture_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float]:
    correlation = np.nan
    if np.ptp(targets) > 0 and np.ptp(predictions) > 0:
        correlation = float(spearmanr(targets, predictions).statistic)
    return {"rmse": root_mean_squared_error(targets, predictions), "spearman": correlation}


def run_fold(
    fold: int,
    fingerprints: dict[int, np.ndarray],
    fingerprint_config: dict,
    run_dir: Path,
    *,
    fingerprint: str = BASELINE["fingerprint"],
) -> pd.DataFrame:
    frames = {split: load_split(fold, split) for split in SPLITS}
    targets = {
        split: frame["distance"].to_numpy(dtype=float)
        for split, frame in frames.items()
    }
    mixtures = {
        cids
        for frame in frames.values()
        for column in MIXTURE_COLUMNS
        for cids in frame[column]
    }
    if missing := {cid for cids in mixtures for cid in cids} - fingerprints.keys():
        raise ValueError(f"fold{fold}: missing SMILES for CIDs {sorted(missing)}")
    preprocessor = None
    if fingerprint == "rdkit":
        train_cids = sorted(
            {
                cid
                for column in MIXTURE_COLUMNS
                for cids in frames["train"][column]
                for cid in cids
            }
        )
        train_features = np.stack([fingerprints[cid] for cid in train_cids])
        preprocessor = fit_rdkit_preprocessor(train_features)
        cids = sorted({cid for mixture in mixtures for cid in mixture})
        descriptors = preprocessor.transform(
            np.stack([fingerprints[cid] for cid in cids])
        )
        fingerprints = dict(zip(cids, descriptors))
    pooled = {
        cids: np.mean([fingerprints[cid] for cid in cids], axis=0) for cids in mixtures
    }
    features = {
        split: np.stack(
            [
                pair_features(pooled[a], pooled[b], len(a), len(b))
                for a, b in frame[list(MIXTURE_COLUMNS)].itertuples(
                    index=False, name=None
                )
            ]
        )
        for split, frame in frames.items()
    }

    search_rows = []
    models = {}
    for spec in mixture_ridge_grid():
        alpha = spec["params"]["alpha"]
        model = spec["build"]()
        model.fit(features["train"], targets["train"])
        predictions = model.predict(features["valid"]).clip(0, 1)
        search_rows.append(
            {"alpha": alpha, "valid_rmse": root_mean_squared_error(targets["valid"], predictions)}
        )
        models[alpha] = model
    best_params = min(search_rows, key=lambda row: row["valid_rmse"])
    ridge = models[best_params["alpha"]]
    train_mean = float(targets["train"].mean())

    rows = []
    arrays = {}
    for split in ("valid", "test"):
        arrays[f"{split}_ids"] = frames[split]["pair_id"].to_numpy(dtype=str)
        arrays[f"{split}_targets"] = targets[split]
        predictions_by_model = {
            "train_mean": np.full_like(targets[split], train_mean),
            "ridge": ridge.predict(features[split]).clip(0, 1),
        }
        for name, predictions in predictions_by_model.items():
            arrays[f"{split}_predictions_{name}"] = predictions
            rows.append(
                {
                    "fold": fold,
                    "fingerprint": fingerprint,
                    "model": name,
                    "split": split,
                    **mixture_metrics(targets[split], predictions),
                }
            )

    out_dir = fold_dir(run_dir, fold)
    pd.DataFrame(search_rows).to_csv(
        out_dir / "hyperparameter_search.csv", index=False
    )
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n")
    joblib.dump(
        {
            "ridge": ridge,
            "train_mean": train_mean,
            "fingerprint_config": fingerprint_config,
            "preprocessor": preprocessor,
        },
        out_dir / "models.joblib",
    )
    np.savez_compressed(out_dir / "predictions.npz", **arrays)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    print(f"Finished fold {fold} with Ridge alpha {best_params['alpha']:g}", flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--n-folds", type=int, help="Run the first N folds (default: all)"
    )
    parser.add_argument(
        "--fingerprint",
        choices=("morgan", "rdkit"),
        default=BASELINE["fingerprint"],
        help="Molecular features (default: %(default)s)",
    )
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Root directory for results")
    args = parser.parse_args()
    folds = sorted(
        int(path.name[4:])
        for path in DATA_DIR.glob("fold*")
        if path.is_dir() and path.name[4:].isdigit()
    )
    if not folds:
        parser.error(f"No folds found in {DATA_DIR}")
    if args.n_folds is not None and not 1 <= args.n_folds <= len(folds):
        parser.error(f"--n-folds must be between 1 and {len(folds)}")

    molecules = pd.read_csv(DATA_DIR / "molecules.csv")
    if args.fingerprint == "rdkit":
        fingerprinter = RDKitDescriptors()
        fingerprint_config = {"feature_names": list(fingerprinter.feature_names)}
    elif args.fingerprint == "morgan":
        fingerprint_config = BASELINE["morgan"]
        fingerprinter = MorganFingerprint(**fingerprint_config)
    else:
        parser.error(f"Unknown fingerprint in configs/t4.yaml: {args.fingerprint!r}")
    selected_folds = folds[:args.n_folds]
    run_dir = start_run(
        args.output_dir, task="t4", experiment=f"baseline_{args.fingerprint}",
        runner=Path(__file__).name, fingerprint=args.fingerprint, folds=selected_folds,
        settings={**BASELINE, "fingerprint": args.fingerprint, args.fingerprint: fingerprint_config},
    )
    fingerprints = dict(
        zip(molecules["CID"], fingerprinter(molecules["SMILES"].tolist()))
    )
    metrics = pd.concat(
        [
            run_fold(
                fold,
                fingerprints,
                fingerprint_config,
                run_dir,
                fingerprint=args.fingerprint,
            )
            for fold in selected_folds
        ],
        ignore_index=True,
    )
    groups = metrics.groupby(["fingerprint", "model", "split"], sort=False)
    summary = groups.agg(
        folds=("fold", "nunique"),
        rmse_mean=("rmse", "mean"),
        rmse_std=("rmse", "std"),
        spearman_mean=("spearman", "mean"),
        spearman_std=("spearman", "std"),
    ).reset_index()
    finish_run(run_dir, metrics, summary)
    print(summary.to_string(index=False, na_rep="undefined"))
    print(f"Results saved to {run_dir}")


if __name__ == "__main__":
    main()
