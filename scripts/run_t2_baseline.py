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
from sklearn.metrics import ndcg_score
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.models.base_models import (
    boosting_grid_regressor,
    random_forest_grid_regressor,
    t2_mlp_grid,
    t2_ridge_grid,
)
from src.features.chemeleon_fingerprint import CheMeleonFingerprint
from src.load_data import load_split as load_odor_split
from src.training.loss_function import ordinal_loss
from src.evaluation.metrics import cosine_distance, mean_descriptor_spearman
from src.features.morgan_fingerprint import MorganFingerprint
from src.models.descriptor_models import MoleculeDescriptor, OrdinalMoleculeDescriptor
from src.features.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor
from src.training.results import finish_run, fold_dir, start_run
from src.training.training_config import load_training_config

DATA_DIR = ROOT / "data" / "T2_odor_profile"
OUT_DIR = ROOT / "results"
FINGERPRINTS = {"morgan": MorganFingerprint, "chemeleon": CheMeleonFingerprint, "rdkit": RDKitDescriptors}
BASELINE = load_training_config("t2")["baseline"]
EMBEDDING = BASELINE["embedding"]
FOLDS = sorted(
    int(path.name[4:]) for path in DATA_DIR.glob("fold*")
    if path.is_dir() and path.name[4:].isdigit()
)
PROFILE_METRICS = ["ndcg7", "spearman", "cosine_distance"]


def load_split(fold: int, split: str) -> tuple[pd.DataFrame, torch.Tensor, list[str]]:
    frame, ratings, descriptors = load_odor_split(DATA_DIR, fold, split, task=2)
    return frame[["CID", "SMILES"]], torch.from_numpy(ratings), descriptors


def fit_embeddings(model, x_train, y_train, x_valid, y_valid, *, loss_name: str = EMBEDDING["loss"]):
    """Fit both encoders in full batches and restore the lowest validation MSE."""
    epochs = EMBEDDING["epochs"]
    if epochs < 1:
        raise ValueError("Embedding epochs must be positive")
    mean = y_train.mean(dim=0)
    scale = y_train.std(dim=0, correction=0).clamp_min(1e-6)
    train_targets = (y_train - mean) / scale
    valid_targets = (y_valid - mean) / scale
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=EMBEDDING["learning_rate"], weight_decay=EMBEDDING["weight_decay"],
    )
    best_loss = float("inf")
    best_epoch = 0
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(x_train)
        loss = ordinal_loss(logits, y_train) if loss_name == "ordinal" else F.mse_loss(logits, train_targets)
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            predictions = model(x_valid)
            if loss_name == "ordinal":
                predictions = (predictions.sigmoid().sum(dim=-1) - mean) / scale
            valid_loss = F.mse_loss(predictions, valid_targets).item()
        if not np.isfinite(valid_loss):
            raise ValueError(f"Non-finite validation loss at epoch {epoch}")
        if valid_loss < best_loss:
            best_state = deepcopy(model.state_dict())
            best_loss = valid_loss
            best_epoch = epoch
        elif epoch - best_epoch >= EMBEDDING["patience"]:
            break
    model.load_state_dict(best_state)
    return mean, scale, best_epoch


def profile_metrics(targets: torch.Tensor, predictions: torch.Tensor) -> dict[str, float]:
    """Compute Task 2 metrics on the original intensity scale."""
    y, pred = targets.numpy(), predictions.numpy()
    return {
        "ndcg7": ndcg_score(y, pred, k=7),
        "spearman": mean_descriptor_spearman(y, pred),
        "cosine_distance": cosine_distance(y, pred),
    }


def fit_classical(
    features: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mean: torch.Tensor,
    scale: torch.Tensor,
) -> tuple[dict, dict, pd.DataFrame]:
    """Tune the regressors by validation MSE on standardized targets."""
    searches = {
        "ridge": t2_ridge_grid(),
        "gradient_boosting": boosting_grid_regressor(),
        "random_forest": random_forest_grid_regressor(),
        "mlp": t2_mlp_grid(),
    }
    x_train, x_valid = features["train"].numpy(), features["valid"].numpy()
    y_train = ((targets["train"] - mean) / scale).numpy()
    y_valid = ((targets["valid"] - mean) / scale).numpy()
    models, best_params, search = {}, {}, []
    for name, candidates in searches.items():
        lowest_loss = float("inf")
        for spec in candidates:
            params = spec["params"]
            candidate = spec["build"]().fit(x_train, y_train)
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


def run_fold(
    fold: int, fingerprint: str, *, run_dir: Path, loss_name: str = EMBEDDING["loss"],
) -> pd.DataFrame:
    if loss_name not in ("mse", "ordinal"):
        raise ValueError(f"Unknown loss {loss_name!r}")
    fingerprint_config = BASELINE["morgan"] if fingerprint == "morgan" else {}
    fingerprinter = FINGERPRINTS[fingerprint](**fingerprint_config)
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
    torch.manual_seed(BASELINE["seed"])
    config = dict(input_dim=features["train"].shape[1], n_labels=len(descriptors),
                  embedding_dim=EMBEDDING["embedding_dim"])
    model_class = OrdinalMoleculeDescriptor if loss_name == "ordinal" else MoleculeDescriptor
    model = model_class(**config)
    mean, scale, epoch = fit_embeddings(
        model, features["train"], targets["train"], features["valid"], targets["valid"], loss_name=loss_name,
    )
    classical, best_params, search = fit_classical(features, targets, mean, scale)
    out_dir = fold_dir(run_dir, fold)
    torch.save({
        "model_config": config, "state_dict": model.state_dict(), "epoch": epoch,
        "descriptors": descriptors, "target_mean": mean, "target_scale": scale,
        "fingerprint_name": fingerprint, "fingerprint": fingerprint_config,
        "loss": loss_name,
    }, out_dir / "model.pt")

    rows = []
    prediction_arrays = {"descriptors": np.array(descriptors)}
    neural_model_name = (
        "molecule_descriptor_ordinal" if loss_name == "ordinal" else "molecule_descriptor"
    )
    with torch.no_grad():
        vectors = model.encode_descriptors()
        arrays = {"descriptors": np.array(descriptors), "descriptor_embeddings": vectors.numpy()}
        for split, x in features.items():
            molecules = model.encode_molecules(x)
            arrays[f"{split}_cids"] = cids[split]
            arrays[f"{split}_embeddings"] = molecules.numpy()
            if split != "train":
                predictions = model(x)
                if loss_name == "ordinal":
                    predictions = predictions.sigmoid().sum(dim=-1)
                else:
                    predictions = (predictions * scale + mean).clamp(0, 5)
                prediction_arrays[f"{split}_predictions_{neural_model_name}"] = predictions.numpy()
                metrics = profile_metrics(targets[split], predictions)
                rows.append({"fingerprint": fingerprint, "fold": fold,
                             "model": neural_model_name, "epoch": epoch,
                             "split": split, **metrics})
    np.savez_compressed(out_dir / "embeddings.npz", **arrays)

    for split in ("valid", "test"):
        prediction_arrays[f"{split}_ids"] = cids[split]
        prediction_arrays[f"{split}_targets"] = targets[split].numpy()
        predictions_by_model = {"mean_profile": mean.expand_as(targets[split])}
        for name, estimator in classical.items():
            standardized = torch.from_numpy(estimator.predict(features[split].numpy()))
            predictions_by_model[name] = (standardized * scale + mean).clamp(0, 5)
        for name, predictions in predictions_by_model.items():
            prediction_arrays[f"{split}_predictions_{name}"] = predictions.numpy()
            rows.append({"fingerprint": fingerprint, "fold": fold, "model": name,
                         "epoch": None, "split": split, **profile_metrics(targets[split], predictions)})

    search.to_csv(out_dir / "hyperparameter_search.csv", index=False)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n")
    joblib.dump({"models": classical, "descriptors": descriptors, "target_mean": mean.numpy(),
                 "target_scale": scale.numpy(), "fingerprint": fingerprint,
                 "fingerprint_config": fingerprint_config, "preprocessor": preprocessor},
                out_dir / "classical_models.joblib")
    np.savez_compressed(out_dir / "predictions.npz", **prediction_arrays)
    results = pd.DataFrame(rows)
    results["epoch"] = results["epoch"].astype("Int64")
    results.to_csv(out_dir / "metrics.csv", index=False)
    print(f"Finished fold {fold} with {fingerprint}", flush=True)
    return results


def summarise(results: pd.DataFrame, *, compare_losses: bool = False) -> pd.DataFrame:
    group_columns = ["fingerprint", "model", "split"]
    if compare_losses:
        group_columns.append("loss")
    groups = results.groupby(group_columns, sort=False)
    summary = groups[PROFILE_METRICS].mean()
    summary = summary.join(groups[PROFILE_METRICS].std().add_suffix("_std"))
    summary["folds"] = groups["fold"].nunique()
    return summary.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fingerprint", type=str.lower, choices=[*FINGERPRINTS, "both"],
                        default=BASELINE["fingerprint"],
                        help="Features to evaluate (default: %(default)s). 'both' runs Morgan and CheMeleon.")
    parser.add_argument("--n-folds", type=int, help="Train the first N folds (default: all)")
    parser.add_argument("--loss", choices=("mse", "ordinal", "both"), default=EMBEDDING["loss"],
                        help="Neural training loss (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help="Root directory for results")
    args = parser.parse_args()
    if not FOLDS:
        parser.error(f"No folds found in {DATA_DIR}")
    if args.n_folds is not None and not 1 <= args.n_folds <= len(FOLDS):
        parser.error(f"--n-folds must be between 1 and {len(FOLDS)}")
    fingerprints = ["morgan", "chemeleon"] if args.fingerprint == "both" else [args.fingerprint]
    losses = ("mse", "ordinal") if args.loss == "both" else (args.loss,)
    output_root = args.output_dir or OUT_DIR
    selected_folds = FOLDS[:args.n_folds]
    runs = []
    for name in fingerprints:
        for loss_name in losses:
            run_dir = start_run(
                output_root, task="t2", experiment=f"baseline_{name}_{loss_name}",
                runner=Path(__file__).name, fingerprint=name, loss=loss_name, folds=selected_folds,
                settings={**BASELINE, "fingerprint": name, "embedding": {**EMBEDDING, "loss": loss_name}},
            )
            print(f"Training {name} with {loss_name} on folds {selected_folds}", flush=True)
            results = pd.concat([
                run_fold(fold, name, loss_name=loss_name, run_dir=run_dir)
                for fold in selected_folds
            ], ignore_index=True)
            finish_run(run_dir, results, summarise(results))
            print(f"Results saved to {run_dir}")
            runs.append(results.assign(loss=loss_name))

    summary = summarise(pd.concat(runs, ignore_index=True), compare_losses=args.loss == "both")
    if args.loss == "both":
        comparison_dir = args.output_dir or OUT_DIR / "t2_loss_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        neural = summary[summary["model"].isin(["molecule_descriptor", "molecule_descriptor_ordinal"])]
        neural.to_csv(comparison_dir / "summary.csv", index=False)
    elif args.fingerprint == "both" and args.loss == "mse":
        summary.to_csv(output_root / "t2_model_comparison.csv", index=False)
        embedding_summary = summary.loc[
            summary["model"].eq("molecule_descriptor"), ["fingerprint", "split", *PROFILE_METRICS, "folds"]
        ]
        embedding_summary.to_csv(output_root / "t2_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
