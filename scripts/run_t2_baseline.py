"""Compare classical and learned embedding models on Task 2 odor profiles."""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import ndcg_score
from sklearn.model_selection import ParameterGrid
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.chemeleon_fingerprint import CheMeleonFingerprint
from src.embeddings import MoleculeDescriptor
from src.load_data import load_split as load_odor_split
from src.morgan_fingerprint import MorganFingerprint
from src.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor

DATA_DIR = ROOT / "data" / "T2_odor_profile"
OUT_DIR = ROOT / "results"
FINGERPRINTS = {"morgan": MorganFingerprint, "chemeleon": CheMeleonFingerprint, "rdkit": RDKitDescriptors}
EMBEDDING_DIM = 64
SEED = 0
FOLDS = sorted(
    int(path.name[4:]) for path in DATA_DIR.glob("fold*")
    if path.is_dir() and path.name[4:].isdigit()
)


def load_split(fold: int, split: str) -> tuple[pd.DataFrame, torch.Tensor, list[str]]:
    frame, ratings, descriptors = load_odor_split(DATA_DIR, fold, split, task=2)
    return frame[["CID", "SMILES"]], torch.from_numpy(ratings), descriptors


def fit_embeddings(model, x_train, y_train, x_valid, y_valid):
    """Fit both encoders in full batches and restore the lowest validation MSE."""
    mean = y_train.mean(dim=0)
    scale = y_train.std(dim=0, correction=0).clamp_min(1e-6)
    train_targets = (y_train - mean) / scale
    valid_targets = (y_valid - mean) / scale
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        loss = F.mse_loss(model(x_train), train_targets)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            valid_loss = F.mse_loss(model(x_valid), valid_targets).item()
        if not np.isfinite(valid_loss):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}")
        if valid_loss < best_loss:
            best_state = deepcopy(model.state_dict())
            best_loss = valid_loss
            best_epoch = epoch
        elif epoch - best_epoch >= 30:
            break
    model.load_state_dict(best_state)
    return mean, scale, best_epoch


def profile_metrics(targets: torch.Tensor, predictions: torch.Tensor) -> dict[str, float]:
    """Compute Task 2 metrics on the original intensity scale."""
    y, pred = targets.numpy(), predictions.numpy()
    correlations = [
        spearmanr(a, b).statistic for a, b in zip(y.T, pred.T)
        if np.ptp(a) > 0 and np.ptp(b) > 0
    ]
    return {
        "ndcg7": ndcg_score(y, pred, k=7),
        "spearman": float(np.mean(correlations)) if correlations else float("nan"),
        "cosine_distance": (1 - F.cosine_similarity(targets, predictions)).mean().item(),
    }


def fit_classical(
    features: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[dict, dict, pd.DataFrame]:
    """Tune the regressors by validation MSE on standardized targets."""
    models_and_grids = {
        "ridge": (
            make_pipeline(StandardScaler(), Ridge()),
            {"ridge__alpha": [1.0, 10.0, 100.0, 1000.0]},
        ),
        "gradient_boosting": (
            MultiOutputRegressor(HistGradientBoostingRegressor(
                max_iter=80, max_leaf_nodes=15, max_bins=32, l2_regularization=0.1,
                early_stopping=False, random_state=SEED,
            )),
            {"estimator__learning_rate": [0.05, 0.1], "estimator__min_samples_leaf": [5, 15]},
        ),
        "mlp": (
            make_pipeline(StandardScaler(), MLPRegressor(
                batch_size=32, max_iter=300, random_state=SEED,
            )),
            {"mlpregressor__hidden_layer_sizes": [(64,), (128,)],
             "mlpregressor__alpha": [0.001, 0.1]},
        ),
    }
    x_train, x_valid = features["train"].numpy(), features["valid"].numpy()
    y_train = ((targets["train"] - mean) / scale).numpy()
    y_valid = ((targets["valid"] - mean) / scale).numpy()
    models, best_params, search = {}, {}, []
    for name, (estimator, grid) in models_and_grids.items():
        lowest_loss = float("inf")
        for params in ParameterGrid(grid):
            candidate = clone(estimator).set_params(**params).fit(x_train, y_train)
            pred = candidate.predict(x_valid)
            loss = float(np.mean((pred - y_valid) ** 2))
            if not np.isfinite(loss):
                raise ValueError(f"{name}: non-finite validation MSE for {params}")
            search.append({"model": name, "params": json.dumps(params), "valid_mse": loss})
            if loss < lowest_loss:
                lowest_loss = loss
                models[name] = candidate
                best_params[name] = {"params": params, "valid_mse": loss}
    return models, best_params, pd.DataFrame(search)


def run_fold(fold: int, fingerprint: str = "morgan") -> pd.DataFrame:
    fingerprinter = FINGERPRINTS[fingerprint]()
    fingerprint_config = {}
    if fingerprint == "morgan":
        fingerprint_config = dict(radius=fingerprinter.radius, n_bits=fingerprinter.n_bits,
                                  include_chirality=fingerprinter.include_chirality)
    features, targets, cids = {}, {}, {}
    descriptors = None
    for split in ("train", "valid", "test"):
        frame, targets[split], columns = load_split(fold, split)
        if descriptors is not None and columns != descriptors:
            raise ValueError(f"fold{fold} {split}: descriptor names or order differ from train")
        descriptors = columns
        features[split] = fingerprinter(frame["SMILES"].tolist())
        cids[split] = frame["CID"].to_numpy()

    preprocessor = None
    if fingerprint == "rdkit":
        preprocessor = fit_rdkit_preprocessor(features["train"])
        imputer = preprocessor.named_steps["simpleimputer"]
        scaler = preprocessor.named_steps["standardscaler"]
        fingerprint_config = {
            "feature_names": list(fingerprinter.feature_names),
            "imputation_median": imputer.statistics_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }
        features = {split: preprocessor.transform(values) for split, values in features.items()}
    features = {split: torch.from_numpy(values).float() for split, values in features.items()}

    # Reset after feature extraction so the pretrained model cannot affect initialization.
    torch.manual_seed(SEED)
    config = dict(input_dim=features["train"].shape[1], n_labels=len(descriptors), embedding_dim=EMBEDDING_DIM)
    model = MoleculeDescriptor(**config)
    mean, scale, epoch = fit_embeddings(
        model, features["train"], targets["train"], features["valid"], targets["valid"]
    )
    classical, best_params, search = fit_classical(features, targets, mean, scale)
    out_dir = OUT_DIR / f"t2_{fingerprint}" / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_config": config, "state_dict": model.state_dict(), "epoch": epoch,
        "descriptors": descriptors, "target_mean": mean, "target_scale": scale,
        "fingerprint_name": fingerprint, "fingerprint": fingerprint_config,
    }, out_dir / "model.pt")

    rows = []
    with torch.no_grad():
        vectors = model.encode_descriptors()
        arrays = {"descriptors": np.array(descriptors), "descriptor_embeddings": vectors.numpy()}
        for split, x in features.items():
            molecules = model.encode_molecules(x)
            arrays[f"{split}_cids"] = cids[split]
            arrays[f"{split}_embeddings"] = molecules.numpy()
            if split != "train":
                predictions = (model(x) * scale + mean).clamp(0, 5)
                arrays[f"{split}_predictions"] = predictions.numpy()
                metrics = profile_metrics(targets[split], predictions)
                rows.append({"fingerprint": fingerprint, "fold": fold,
                             "model": "molecule_descriptor", "epoch": epoch,
                             "split": split, **metrics})
    np.savez_compressed(out_dir / "embeddings.npz", **arrays)

    classical_arrays = {"descriptors": np.array(descriptors)}
    for split in ("valid", "test"):
        classical_arrays[f"{split}_cids"] = cids[split]
        classical_arrays[f"{split}_targets"] = targets[split].numpy()
        predictions_by_model = {"mean_profile": mean.expand_as(targets[split])}
        for name, estimator in classical.items():
            standardized = torch.from_numpy(estimator.predict(features[split].numpy()))
            predictions_by_model[name] = (standardized * scale + mean).clamp(0, 5)
        for name, predictions in predictions_by_model.items():
            classical_arrays[f"{split}_predictions_{name}"] = predictions.numpy()
            rows.append({"fingerprint": fingerprint, "fold": fold, "model": name,
                         "epoch": None, "split": split, **profile_metrics(targets[split], predictions)})

    search.to_csv(out_dir / "hyperparameter_search.csv", index=False)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n")
    joblib.dump({"models": classical, "descriptors": descriptors, "target_mean": mean.numpy(),
                 "target_scale": scale.numpy(), "fingerprint": fingerprint,
                 "fingerprint_config": fingerprint_config, "preprocessor": preprocessor},
                out_dir / "classical_models.joblib")
    np.savez_compressed(out_dir / "classical_predictions.npz", **classical_arrays)
    results = pd.DataFrame(rows)
    results["epoch"] = results["epoch"].astype("Int64")
    results.to_csv(out_dir / "metrics.csv", index=False)
    print(f"Finished fold {fold} with {fingerprint}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fingerprint", type=str.lower, choices=[*FINGERPRINTS, "both"],
                        default="both", help="Features to evaluate (default: Morgan and CheMeleon)")
    parser.add_argument("--n-folds", type=int, help="Train the first N folds (default: all)")
    args = parser.parse_args()
    if not FOLDS:
        parser.error(f"No folds found in {DATA_DIR}")
    if args.n_folds is not None and not 1 <= args.n_folds <= len(FOLDS):
        parser.error(f"--n-folds must be between 1 and {len(FOLDS)}")
    fingerprints = ["morgan", "chemeleon"] if args.fingerprint == "both" else [args.fingerprint]
    runs = []
    for name in fingerprints:
        print(f"Training {name} on folds {FOLDS[:args.n_folds]}", flush=True)
        results = pd.concat([run_fold(fold, name) for fold in FOLDS[:args.n_folds]], ignore_index=True)
        results.to_csv(OUT_DIR / f"t2_{name}" / "all_fold_metrics.csv", index=False)
        runs.append(results)

    combined = pd.concat(runs, ignore_index=True)
    metrics = ["ndcg7", "spearman", "cosine_distance"]
    groups = combined.groupby(["fingerprint", "model", "split"], sort=False)
    summary = groups[metrics].mean()
    summary = summary.join(groups[metrics].std().add_suffix("_std"))
    summary["folds"] = groups["fold"].nunique()
    summary = summary.reset_index()
    if args.fingerprint == "both":
        summary.to_csv(OUT_DIR / "t2_model_comparison.csv", index=False)
        embedding_summary = summary.loc[
            summary["model"].eq("molecule_descriptor"), ["fingerprint", "split", *metrics, "folds"]
        ]
        embedding_summary.to_csv(OUT_DIR / "t2_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
