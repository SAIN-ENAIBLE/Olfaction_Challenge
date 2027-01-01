"""Compare classical and learned embedding models on Task 2 odor profiles."""

import argparse
import json
import subprocess
import sys
from copy import deepcopy
from hashlib import file_digest, sha256
from importlib.metadata import version
from inspect import getfile
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import BadZipFile

import joblib
import numpy as np
import pandas as pd
import sklearn
import torch
from rdkit import rdBase
from sklearn.metrics import ndcg_score
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.models.base_models import (
    boosting_grid_regressor,
    knn_regressor,
    mlp_regressor,
    profile_ridge_grid,
    random_forest_grid_regressor,
)
from src.features.chemeleon_fingerprint import CheMeleonFingerprint, chemeleon_checkpoint_path
from src.features.openpom import OpenPOM, audit_pretraining_overlap
from src.load_data import SPLITS, load_fold, load_split as load_odor_split
from src.training.loss_function import ordinal_loss
from src.evaluation.metrics import cosine_distance, descriptor_spearman
from src.features.morgan_fingerprint import MorganFingerprint
from src.models.descriptor_models import MoleculeDescriptor, OrdinalMoleculeDescriptor
from src.features.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor
from src.training.results import finish_run, fold_dir, start_run
from src.training.training_config import load_training_config

DATA_DIR = ROOT / "data" / "T2_odor_profile"
OUT_DIR = ROOT / "results"
FINGERPRINTS = {"morgan": MorganFingerprint, "chemeleon": CheMeleonFingerprint, "rdkit": RDKitDescriptors}
REPRESENTATIONS = (*FINGERPRINTS, "openpom")
OPENPOM_PYTHON = ROOT / ".cache" / "openpom-venv" / "bin" / "python"
DEFAULT_OPENPOM_CHECKPOINT = ROOT / ".cache" / "openpom" / "checkpoint2.pt"
DEFAULT_OPENPOM_TRAINING_CSV = DEFAULT_OPENPOM_CHECKPOINT.with_name("training.csv")
FEATURE_CACHE_DIR = ROOT / ".cache" / "t2_features"
BASELINE = load_training_config("t2")["baseline"]
EMBEDDING = BASELINE["embedding"]
FOLDS = sorted(
    int(path.name[4:]) for path in DATA_DIR.glob("fold*")
    if path.is_dir() and path.name[4:].isdigit()
)
PROFILE_METRICS = ["ndcg7", "spearman", "cosine_distance", "rmse", "mae", "spearman_defined"]
EMBEDDING_MODELS = {"mse": "molecule_descriptor", "ordinal": "molecule_descriptor_ordinal"}
FoldData = tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]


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


def profile_metrics(
    targets: torch.Tensor, predictions: torch.Tensor, *, descriptor_metrics: pd.DataFrame | None = None,
) -> dict[str, float | int]:
    """Compute Task 2 metrics on the original intensity scale."""
    y, pred = targets.numpy(), predictions.numpy()
    scores = descriptor_metrics if descriptor_metrics is not None else per_descriptor_metrics(y, pred)
    defined = scores["spearman"].count()
    return {
        "ndcg7": ndcg_score(y, pred, k=7),
        "spearman": scores["spearman"].mean(),
        "spearman_defined": int(defined),
        "cosine_distance": cosine_distance(y, pred),
        "rmse": float(np.sqrt(np.mean(np.square(pred - y)))),
        "mae": scores["mae"].mean(),
    }


def per_descriptor_metrics(y: np.ndarray, predictions: np.ndarray) -> pd.DataFrame:
    errors = predictions - y
    return pd.DataFrame({
        "rmse": np.sqrt(np.mean(np.square(errors), axis=0)),
        "mae": np.mean(np.abs(errors), axis=0),
        "spearman": descriptor_spearman(y, predictions),
    })


def fit_classical(
    features: dict[str, torch.Tensor],
    targets: dict[str, torch.Tensor],
    mean: torch.Tensor,
    scale: torch.Tensor,
    *, fingerprint: str = "morgan",
) -> tuple[dict, dict, pd.DataFrame]:
    """Tune the regressors by validation MSE on standardized targets."""
    searches = {
        "ridge": profile_ridge_grid(),
        "gradient_boosting": boosting_grid_regressor(),
        "random_forest": random_forest_grid_regressor(),
        "mlp": mlp_regressor(),
        "knn": knn_regressor(len(features["train"]), fingerprint=fingerprint),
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


def openpom_features(molecules: list[str], checkpoint: Path) -> np.ndarray:
    """Extract OpenPOM features separately from the common training environment."""
    with TemporaryDirectory() as directory:
        inputs = Path(directory) / "smiles.npy"
        output = Path(directory) / "features.npy"
        np.save(inputs, np.asarray(molecules, dtype=str), allow_pickle=False)
        subprocess.run(
            [str(OPENPOM_PYTHON), "-m", "src.features.openpom", str(checkpoint.resolve()), str(inputs), str(output)],
            cwd=ROOT, check=True,
        )
        matrix = np.load(output, allow_pickle=False)
    return matrix


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def molecular_features(
    fingerprint: str, smiles_by_fold: dict[int, dict[str, list[str]]], checkpoint: Path | None,
) -> dict[str, np.ndarray]:
    """Cache raw features for the unique molecules across the selected folds."""
    unique = {smiles for splits in smiles_by_fold.values() for molecules in splits.values() for smiles in molecules}
    if any(not isinstance(smiles, str) or not smiles.strip() for smiles in unique):
        raise ValueError("T2 features require nonempty SMILES strings")
    molecules = sorted(unique)
    config = BASELINE["morgan"] if fingerprint == "morgan" else {}
    extractor_class = OpenPOM if fingerprint == "openpom" else FINGERPRINTS[fingerprint]
    identity = {"smiles": molecules, "settings": config, "rdkit": rdBase.rdkitVersion,
                "source": file_sha256(Path(getfile(extractor_class)))}
    if fingerprint == "chemeleon":
        checkpoint = chemeleon_checkpoint_path()
        identity.update(chemprop=version("chemprop"), torch=str(torch.__version__))
    elif fingerprint == "openpom":
        if checkpoint is None:
            raise ValueError("OpenPOM requires a checkpoint")
        packages = ("openpom", "deepchem", "dgl", "dgllife", "rdkit", "torch", "numpy")
        identity["openpom_environment"] = subprocess.check_output([
            str(OPENPOM_PYTHON), "-c", "from importlib.metadata import version; import sys; "
            "print(sys.version, *(version(name) for name in sys.argv[1:]))", *packages,
        ], text=True).strip()

    def cache_path() -> Path:
        if checkpoint is not None:
            identity["checkpoint_sha256"] = file_sha256(checkpoint)
        digest = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        return FEATURE_CACHE_DIR / f"{fingerprint}-{digest}.npz"

    def valid_matrix(matrix: np.ndarray) -> bool:
        if (matrix.ndim != 2 or matrix.shape[0] != len(molecules) or not matrix.shape[1]
                or not np.issubdtype(matrix.dtype, np.number)):
            return False
        return not np.isinf(matrix).any() if fingerprint == "rdkit" else np.isfinite(matrix).all()

    path = cache_path() if checkpoint is None or checkpoint.is_file() else None
    if path is not None and path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cached:
                matrix = cached["features"]
                if valid_matrix(matrix) and np.array_equal(cached["smiles"], molecules):
                    print(f"Loaded {len(molecules)} cached {fingerprint} feature vectors", flush=True)
                    return dict(zip(molecules, matrix, strict=True))
        except (KeyError, OSError, ValueError, BadZipFile):
            pass

    print(f"Extracting {fingerprint} features for {len(molecules)} unique molecules", flush=True)
    if fingerprint == "openpom":
        matrix = openpom_features(molecules, checkpoint)
    else:
        matrix = extractor_class(**config)(molecules)
    if not valid_matrix(matrix):
        raise ValueError(f"{fingerprint} returned an invalid feature matrix")
    extracted_path = cache_path()
    if path is not None and path != extracted_path:
        raise ValueError(f"The {fingerprint} checkpoint changed during feature extraction")
    path = extracted_path
    FEATURE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=FEATURE_CACHE_DIR) as directory:
        temporary = Path(directory) / path.name
        np.savez_compressed(temporary, smiles=np.asarray(molecules, dtype=str), features=matrix)
        temporary.replace(path)
    return dict(zip(molecules, matrix, strict=True))


def run_fold(
    fold: int, fingerprint: str, *, run_dir: Path, loss_name: str = EMBEDDING["loss"],
    openpom_checkpoint: Path | None = None, fold_data: FoldData | None = None,
    raw_features: dict[str, np.ndarray] | None = None,
) -> pd.DataFrame:
    losses = tuple(EMBEDDING_MODELS) if loss_name == "both" else (loss_name,)
    if any(loss not in EMBEDDING_MODELS for loss in losses):
        raise ValueError(f"Unknown loss {loss_name!r}")
    frames, ratings, descriptors = fold_data if fold_data is not None else load_fold(DATA_DIR, fold, task=2)
    targets = {split: torch.from_numpy(ratings[split]) for split in SPLITS}
    cids = {split: frames[split]["CID"].to_numpy() for split in SPLITS}
    smiles = {split: frames[split]["SMILES"].tolist() for split in SPLITS}
    if raw_features is None:
        raw_features = molecular_features(fingerprint, {fold: smiles}, openpom_checkpoint)
    features = {split: np.stack([raw_features[value] for value in molecules]) for split, molecules in smiles.items()}
    fingerprint_config = BASELINE["morgan"] if fingerprint == "morgan" else {}
    if fingerprint == "openpom":
        if openpom_checkpoint is None:
            raise ValueError("OpenPOM requires a checkpoint")
        fingerprint_config = {"checkpoint": str(openpom_checkpoint.resolve())}

    preprocessor = None
    if fingerprint == "rdkit":
        preprocessor = fit_rdkit_preprocessor(features["train"])
        imputer = preprocessor.named_steps["simpleimputer"]
        scaler = preprocessor.named_steps["standardscaler"]
        fingerprint_config = {
            "feature_names": list(RDKitDescriptors().feature_names),
            "imputation_median": imputer.statistics_.tolist(),
            "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(),
        }
        features = {split: preprocessor.transform(values) for split, values in features.items()}
    features = {split: torch.from_numpy(values).float() for split, values in features.items()}

    config = dict(input_dim=features["train"].shape[1], n_labels=len(descriptors),
                  embedding_dim=EMBEDDING["embedding_dim"])
    out_dir = fold_dir(run_dir, fold)
    epochs = {}
    prediction_arrays = {"descriptors": np.array(descriptors)}
    for loss in losses:
        # Start both loss variants from the same seeded encoders.
        torch.manual_seed(BASELINE["seed"])
        model_class = OrdinalMoleculeDescriptor if loss == "ordinal" else MoleculeDescriptor
        model = model_class(**config)
        mean, scale, epoch = fit_embeddings(
            model, features["train"], targets["train"], features["valid"], targets["valid"], loss_name=loss,
        )
        suffix = f"_{loss}" if loss_name == "both" else ""
        torch.save({
            "model_config": config, "state_dict": model.state_dict(), "epoch": epoch,
            "descriptors": descriptors, "target_mean": mean, "target_scale": scale,
            "fingerprint_name": fingerprint, "fingerprint": fingerprint_config, "loss": loss,
        }, out_dir / f"model{suffix}.pt")

        neural_model_name = EMBEDDING_MODELS[loss]
        epochs[neural_model_name] = epoch
        with torch.no_grad():
            arrays = {"descriptors": np.array(descriptors),
                      "descriptor_embeddings": model.encode_descriptors().numpy()}
            for split, x in features.items():
                arrays[f"{split}_cids"] = cids[split]
                arrays[f"{split}_embeddings"] = model.encode_molecules(x).numpy()
                if split != "train":
                    predictions = model(x)
                    if loss == "ordinal":
                        predictions = predictions.sigmoid().sum(dim=-1)
                    else:
                        predictions = (predictions * scale + mean).clamp(0, 5)
                    prediction_arrays[f"{split}_predictions_{neural_model_name}"] = predictions.numpy()
        np.savez_compressed(out_dir / f"embeddings{suffix}.npz", **arrays)

    classical, best_params, search = fit_classical(features, targets, mean, scale, fingerprint=fingerprint)
    rows, descriptor_rows = [], []
    for split in SPLITS[1:]:
        prediction_arrays[f"{split}_ids"] = cids[split]
        prediction_arrays[f"{split}_targets"] = targets[split].numpy()
        predictions_by_model = {"mean_profile": mean.expand_as(targets[split])}
        for name, estimator in classical.items():
            standardized = torch.from_numpy(estimator.predict(features[split].numpy()))
            predictions_by_model[name] = (standardized * scale + mean).clamp(0, 5)
        for name, predictions in predictions_by_model.items():
            prediction_arrays[f"{split}_predictions_{name}"] = predictions.numpy()

        for name in (*epochs, *predictions_by_model):
            predictions = prediction_arrays[f"{split}_predictions_{name}"]
            scores = per_descriptor_metrics(targets[split].numpy(), predictions)
            columns = {"fingerprint": fingerprint, "fold": fold, "model": name, "split": split}
            descriptor_rows.append(scores.assign(**columns, descriptor=descriptors))
            rows.append({**columns, "epoch": epochs.get(name), **profile_metrics(
                targets[split], torch.from_numpy(predictions), descriptor_metrics=scores,
            )})

    search.to_csv(out_dir / "hyperparameter_search.csv", index=False)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2) + "\n")
    joblib.dump({"models": classical, "descriptors": descriptors, "target_mean": mean.numpy(),
                 "target_scale": scale.numpy(), "fingerprint": fingerprint,
                 "fingerprint_config": fingerprint_config, "preprocessor": preprocessor},
                out_dir / "classical_models.joblib")
    np.savez_compressed(out_dir / "predictions.npz", **prediction_arrays)
    results = pd.DataFrame(rows)
    results["epoch"] = results["epoch"].astype("Int64")
    pd.concat(descriptor_rows, ignore_index=True)[
        ["fingerprint", "fold", "model", "split", "descriptor", "rmse", "mae", "spearman"]
    ].to_csv(out_dir / "per_descriptor_metrics.csv", index=False)
    results.to_csv(out_dir / "metrics.csv", index=False)
    print(f"Finished fold {fold} with {fingerprint}", flush=True)
    return results


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    groups = results.groupby(["fingerprint", "model", "split"], sort=False)
    summary = groups[PROFILE_METRICS].mean()
    summary = summary.join(groups[PROFILE_METRICS].std().add_suffix("_std"))
    summary["folds"] = groups["fold"].nunique()
    return summary.reset_index()


def summarise_descriptors(results: pd.DataFrame) -> pd.DataFrame:
    groups = results.groupby(["fingerprint", "model", "split", "descriptor"], sort=False)
    metrics = ["rmse", "mae", "spearman"]
    summary = groups[metrics].mean()
    summary = summary.join(groups[metrics].std().add_suffix("_std"))
    summary["folds"] = groups["fold"].nunique()
    summary["spearman_defined_folds"] = groups["spearman"].count()
    return summary.reset_index()


def benchmark_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Report the common mean-profile reference once per split and fold."""
    is_reference = results["model"].eq("mean_profile")
    reference = results.loc[is_reference, ["fold", "split", "model", *PROFILE_METRICS]].drop_duplicates()
    if reference.duplicated(["fold", "split"]).any():
        raise ValueError("Mean-profile metrics differ across representations on the same fold")
    return summarise(pd.concat([reference.assign(fingerprint="reference"), results.loc[~is_reference]],
                               ignore_index=True))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--benchmark", action="store_true", help="Run all representations and models on matched folds")
    mode.add_argument("--fingerprint", type=str.lower, choices=[*REPRESENTATIONS, "both", "all"],
                      default=BASELINE["fingerprint"],
                      help="Features to evaluate (default: %(default)s). 'both' runs Morgan and CheMeleon, "
                           "and 'all' runs all four representations.")
    parser.add_argument("--n-folds", type=int, help="Train the first N folds (default: all)")
    parser.add_argument("--loss", choices=(*EMBEDDING_MODELS, "both"),
                        help=f"Neural training loss for individual runs (default: {EMBEDDING['loss']})")
    parser.add_argument("--output-dir", type=Path, help="Root directory for results")
    parser.add_argument("--openpom-checkpoint", type=Path, help="OpenPOM checkpoint (default: .cache/openpom/checkpoint2.pt)")
    parser.add_argument("--openpom-training-csv", type=Path, help="Pretraining reference CSV for the OpenPOM overlap audit")
    args = parser.parse_args()
    if not FOLDS:
        parser.error(f"No folds found in {DATA_DIR}")
    if args.n_folds is not None and not 1 <= args.n_folds <= len(FOLDS):
        parser.error(f"--n-folds must be between 1 and {len(FOLDS)}")
    if args.benchmark and args.loss not in (None, "both"):
        parser.error("--benchmark requires both neural losses")
    all_representations = args.benchmark or args.fingerprint == "all"
    loss_name = "both" if args.benchmark else (args.loss or EMBEDDING["loss"])
    if all_representations:
        fingerprints = REPRESENTATIONS
    else:
        fingerprints = ("morgan", "chemeleon") if args.fingerprint == "both" else (args.fingerprint,)
    if "openpom" in fingerprints:
        args.openpom_checkpoint = args.openpom_checkpoint or DEFAULT_OPENPOM_CHECKPOINT
        if not args.openpom_checkpoint.is_file():
            parser.error(f"OpenPOM checkpoint not found at {args.openpom_checkpoint}")
        if not OPENPOM_PYTHON.is_file():
            parser.error(f"OpenPOM Python environment is missing at {OPENPOM_PYTHON}")
        if (args.openpom_training_csv is None
                and args.openpom_checkpoint.resolve() == DEFAULT_OPENPOM_CHECKPOINT.resolve()
                and DEFAULT_OPENPOM_TRAINING_CSV.is_file()):
            args.openpom_training_csv = DEFAULT_OPENPOM_TRAINING_CSV
        if args.openpom_training_csv is not None and not args.openpom_training_csv.is_file():
            parser.error(f"OpenPOM pretraining reference not found at {args.openpom_training_csv}")
    elif args.openpom_checkpoint is not None or args.openpom_training_csv is not None:
        parser.error("OpenPOM arguments require --fingerprint openpom, --fingerprint all, or --benchmark")

    output_root = args.output_dir or OUT_DIR
    if all_representations:
        output_root.mkdir(parents=True, exist_ok=True)
        output_root = Path(mkdtemp(prefix="t2-benchmark.", dir=output_root.resolve()))
        print(f"Benchmark results will be saved to {output_root}", flush=True)
    selected_folds = FOLDS[:args.n_folds]
    fold_data = {fold: load_fold(DATA_DIR, fold, task=2) for fold in selected_folds}
    smiles_by_fold = {
        fold: {split: frame["SMILES"].tolist() for split, frame in frames.items()}
        for fold, (frames, _, _) in fold_data.items()
    }
    runs = []
    for name in fingerprints:
        checkpoint = args.openpom_checkpoint if name == "openpom" else None
        settings = {**BASELINE, "fingerprint": name, "embedding": {**EMBEDDING, "loss": loss_name},
                    "python": sys.version.split()[0], "scikit_learn": sklearn.__version__, "torch": str(torch.__version__)}
        reference = args.openpom_training_csv
        if checkpoint is not None:
            settings["openpom"] = {"checkpoint": str(checkpoint.resolve()), "python": str(OPENPOM_PYTHON),
                                   "training_csv": str(reference.resolve()) if reference is not None else None}
        run_dir = start_run(
            output_root, task="t2", experiment=f"baseline_{name}_{loss_name}",
            runner=Path(__file__).name, fingerprint=name, loss=loss_name, folds=selected_folds,
            settings=settings,
        )
        if checkpoint is not None:
            audit = audit_pretraining_overlap(smiles_by_fold, reference)
            audit["reference_csv"] = settings["openpom"]["training_csv"]
            audit["checkpoint"] = settings["openpom"]["checkpoint"]
            audit.to_csv(run_dir / "pretraining_overlap.csv", index=False)
            if reference is None:
                print("OpenPOM overlap is unknown. Use --openpom-training-csv to supply its training reference.", flush=True)
            else:
                held_out = audit.loc[audit["split"].isin(["valid", "test"])]
                print(f"OpenPOM training overlap: {held_out['overlap'].sum()} of "
                      f"{held_out['molecules'].sum()} held-out rows across the selected folds", flush=True)
        raw_features = molecular_features(name, smiles_by_fold, checkpoint)
        print(f"Training {name} with {loss_name} on folds {selected_folds}", flush=True)
        results = pd.concat([
            run_fold(
                fold, name, loss_name=loss_name, run_dir=run_dir, openpom_checkpoint=checkpoint,
                fold_data=fold_data[fold], raw_features=raw_features,
            )
            for fold in selected_folds
        ], ignore_index=True)
        per_descriptor = pd.concat([
            pd.read_csv(run_dir / f"fold{fold}" / "per_descriptor_metrics.csv",
                        dtype={"descriptor": str}, keep_default_na=False, na_values={"spearman": [""]})
            for fold in selected_folds
        ], ignore_index=True)
        summarise_descriptors(per_descriptor).to_csv(run_dir / "per_descriptor_summary.csv", index=False)
        finish_run(run_dir, results, summarise(results))
        print(f"Results saved to {run_dir}")
        runs.append(results)

    combined = pd.concat(runs, ignore_index=True)
    if all_representations:
        summary = benchmark_summary(combined)
        output = output_root / "test_benchmarks.csv"
        temporary = output.with_suffix(".csv.tmp")
        summary.loc[summary["split"].eq("test")].to_csv(temporary, index=False)
        temporary.replace(output)
        print(f"Combined test benchmarks saved to {output}")
        return

    summary = summarise(combined)
    if loss_name == "both":
        comparison_dir = args.output_dir or OUT_DIR / "t2_loss_comparison"
        comparison_dir.mkdir(parents=True, exist_ok=True)
        loss_names = {model: loss for loss, model in EMBEDDING_MODELS.items()}
        neural = summary.loc[summary["model"].isin(loss_names)].copy()
        neural.insert(3, "loss", neural["model"].map(loss_names))
        neural.to_csv(comparison_dir / "summary.csv", index=False)
    elif args.fingerprint == "both" and loss_name == "mse":
        summary.to_csv(output_root / "t2_model_comparison.csv", index=False)
        embedding_summary = summary.loc[
            summary["model"].eq("molecule_descriptor"), ["fingerprint", "split", *PROFILE_METRICS, "folds"]
        ]
        embedding_summary.to_csv(output_root / "t2_comparison.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
