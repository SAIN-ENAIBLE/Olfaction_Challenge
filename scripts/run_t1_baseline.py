"""T1 baseline with CheMeleon, Morgan, RDKit, or OpenPOM features.

Train on data/T1_odor_labels, choose hyperparameters on
valid.csv, and report LRAP and macro mAP on test.csv.

The trained models are logistic regression, histogram gradient boosting, random forest, and a multilayer perceptron. A label-frequency predictor is scored alongside them as the task's sanity-check reference.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from tempfile import mkdtemp

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import parallel_config
from matplotlib.patches import Patch
from rdkit import Chem, rdBase
from sklearn.metrics import label_ranking_average_precision_score

ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(ROOT))

from src.models.base_models import (
    boosting_grid_classifier,
    logistic_grid,
    mlp_classifier,
    random_forest_grid_classifier,
)
from src.load_data import load_fold
from src.evaluation.metrics import (
    macro_mean_average_precision,
    per_label_average_precision,
    selection_score,
    summarise,
)
from src.features.morgan_fingerprint import MorganFingerprint
from src.features.openpom import OpenPOM, audit_pretraining_overlap
from src.features.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor
from src.training.results import finish_run, fold_dir, start_run
from src.training.training_config import load_training_config

DATA_DIR = ROOT / "data" / "T1_odor_labels"
OUT_DIR = ROOT / "results"
BASELINE = load_training_config("t1")["baseline"]
OPENPOM_CACHE_DIR = ROOT / ".cache" / "openpom"
OPENPOM_PYTHON = ROOT / ".cache" / "openpom-venv" / "bin" / "python"
DEFAULT_OPENPOM_CHECKPOINT = OPENPOM_CACHE_DIR / "checkpoint2.pt"
DEFAULT_OPENPOM_TRAINING_CSV = OPENPOM_CACHE_DIR / "training.csv"
FINGERPRINT_LABELS = {
    "chemeleon": "CheMeleon embeddings",
    "morgan": "Morgan fingerprints",
    "rdkit": "RDKit descriptors",
    "openpom": "OpenPOM embeddings",
}

# Detecting each fold automatically
FOLDS = sorted(int(path.name[4:]) for path in DATA_DIR.glob("fold*") if path.is_dir() and path.name[4:].isdigit())

MODEL_ORDER = [
    "label_frequency",
    "logistic_regression",
    "gradient_boosting",
    "random_forest",
    "mlp",
]
MODEL_LABELS = {
    "label_frequency": "Label frequency",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "random_forest": "Random forest",
    "mlp": "Multilayer perceptron",
}
MODEL_COLORS = {
    "label_frequency": "#7F7F7F",
    "logistic_regression": "#0072B2",
    "gradient_boosting": "#E69F00",
    "random_forest": "#CC79A7",
    "mlp": "#009E73",
}


def embed_unique(
    smiles: list[str],
    out_dir: Path,
    batch_size: int = BASELINE["embedding_batch_size"],
    *,
    fingerprint: str = BASELINE["fingerprint"],
    openpom_checkpoint: Path | None = None,
) -> np.ndarray:
    if fingerprint not in FINGERPRINT_LABELS:
        raise ValueError(f"Unknown fingerprint: {fingerprint}")
    cache_path = out_dir / f"{fingerprint}_embeddings.npz"
    settings: dict[str, int | bool | str] = {}
    if fingerprint == "morgan":
        settings = BASELINE["morgan"]
    elif fingerprint == "rdkit":
        settings["rdkit_version"] = rdBase.rdkitVersion
    elif fingerprint == "openpom":
        if openpom_checkpoint is None:
            raise ValueError("OpenPOM requires a trained checkpoint")
        settings["checkpoint_sha256"] = sha256(openpom_checkpoint.read_bytes()).hexdigest()
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cached:
            if np.array_equal(cached["smiles"], smiles) and all(
                key in cached and cached[key].item() == value for key, value in settings.items()
            ):
                matrix = cached["X"]
                print(f"Loaded cached embeddings {matrix.shape} from {cache_path}")
                return matrix

    if fingerprint == "morgan":
        fingerprinter = MorganFingerprint(**settings)
    elif fingerprint == "rdkit":
        fingerprinter = RDKitDescriptors()
    elif fingerprint == "openpom":
        os.environ.setdefault("DGLBACKEND", "pytorch")
        print(f"Loading OpenPOM on CPU from {openpom_checkpoint}", flush=True)
        fingerprinter = OpenPOM(openpom_checkpoint)
    else:
        from src.features.chemeleon_fingerprint import CheMeleonFingerprint

        device = "cpu"
        if torch.backends.mps.is_available():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        print(f"Loading CheMeleon fingerprint model on {device}")
        fingerprinter = CheMeleonFingerprint(device=device)

    chunks = []
    n = len(smiles)
    started = time.perf_counter()
    for start in range(0, n, batch_size):
        batch = smiles[start : start + batch_size]
        chunks.append(fingerprinter(batch))
        done = min(start + batch_size, n)
        print(f"  embedded {done}/{n}", flush=True)
    matrix = np.vstack(chunks)
    if fingerprint != "rdkit":
        matrix = matrix.astype(np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, smiles=np.array(smiles), X=matrix, **settings)
    print(f"Embeddings {matrix.shape} saved in {time.perf_counter() - started:.1f}s")
    return matrix


def scores_for(model, x: np.ndarray) -> np.ndarray:
    if isinstance(model, np.ndarray):
        return np.broadcast_to(model, (len(x), model.shape[0])).copy()
    probabilities = model.predict_proba(x)
    if isinstance(probabilities, list):
        return np.column_stack([probs[:, 1] for probs in probabilities])
    return np.asarray(probabilities)


def fit_candidates(x_train, y_train, x_valid, y_valid) -> tuple[dict, list[dict], dict]:
    # Weighted loss (already included in logreg. and grad. boosting).
    # pos_counts = y_train.sum(axis=0)
    # neg_counts = len(y_train) - pos_counts

    # pos_weight = neg_counts / np.maximum(pos_counts, 1)

    searches = {
        "logistic_regression": logistic_grid(),
        "gradient_boosting": boosting_grid_classifier(),
        "random_forest": random_forest_grid_classifier(),
        "mlp": mlp_classifier(),
    }
    best_models = {}
    best_params = {}
    rows = []
    for name, candidates in searches.items():
        print(f"\nTuning {MODEL_LABELS[name]} ({len(candidates)} settings)", flush=True)
        best_key = -np.inf
        for spec in candidates:
            started = time.perf_counter()
            model = spec["build"]()
            model.fit(x_train, y_train)
            valid_scores = scores_for(model, x_valid)
            lrap = label_ranking_average_precision_score(y_valid, valid_scores)
            macro_ap = macro_mean_average_precision(y_valid, valid_scores)
            key = selection_score(lrap, macro_ap)
            elapsed = time.perf_counter() - started
            row = {
                "model": name,
                "params": json.dumps(spec["params"]),
                "valid_lrap": lrap,
                "valid_map": macro_ap,
                "valid_score": key,
                "seconds": elapsed,
            }
            rows.append(row)
            print(
                f"  score={key:.4f}  LRAP={lrap:.4f}  mAP={macro_ap:.4f}  "
                f"{elapsed:.1f}s  {spec['params']}",
                flush=True,
            )
            if key > best_key:
                best_key = key
                best_models[name] = model
                best_params[name] = spec["params"]
    return best_models, rows, best_params


def save_figures(
    summary: pd.DataFrame, per_label: pd.DataFrame, fig_dir: Path, title: str
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )
    plot_metric_bars(summary, fig_dir, title)
    plot_per_label(per_label, fig_dir)
    plot_ap_against_prevalence(per_label, fig_dir)


def plot_metric_bars(summary: pd.DataFrame, fig_dir: Path, title: str) -> None:
    test = summary[summary["split"] == "test"].set_index("model").loc[MODEL_ORDER]
    valid = summary[summary["split"] == "valid"].set_index("model").loc[MODEL_ORDER]
    labels = [MODEL_LABELS[name] for name in MODEL_ORDER]
    colors = [MODEL_COLORS[name] for name in MODEL_ORDER]
    x = np.arange(len(MODEL_ORDER))
    width = 0.36

    legend_handles = [
        Patch(facecolor="#4C4C4C", alpha=0.4, edgecolor="#4C4C4C", label="Validation"),
        Patch(facecolor="#4C4C4C", edgecolor="black", linewidth=0.4, label="Test"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.8), sharey=True)
    for ax, metric, metric_title in (
        (axes[0], "lrap", "LRAP"),
        (axes[1], "map", "Macro mAP"),
    ):
        valid_vals = valid[metric].to_numpy()
        test_vals = test[metric].to_numpy()
        ax.bar(x - width / 2, valid_vals, width, color=colors, alpha=0.4, edgecolor=colors)
        bars = ax.bar(x + width / 2, test_vals, width, color=colors, edgecolor="black", linewidth=0.4)
        ax.set_xticks(x, labels, rotation=18, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(metric_title)
        ax.legend(handles=legend_handles, frameon=False, loc="upper right")
        for bar, value in zip(bars, test_vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.02,
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(fig_dir / "metric_comparison.png", dpi=160)
    plt.close(fig)


def plot_per_label(per_label: pd.DataFrame, fig_dir: Path) -> None:
    trained = MODEL_ORDER[1:]
    ordered = per_label.sort_values("train_prevalence", ascending=True)
    values = ordered[[f"test_ap_{name}" for name in trained]].to_numpy()
    fig, ax = plt.subplots(figsize=(6.4, 10.5))
    image = ax.imshow(values, aspect="auto", cmap="viridis", vmin=0, vmax=1)
    ax.set_yticks(np.arange(len(ordered)), ordered["label"], fontsize=8)
    ax.set_xticks(np.arange(len(trained)), [MODEL_LABELS[name] for name in trained], rotation=20, ha="right")
    ax.set_title("Test average precision by odor label\n(sorted by training prevalence)")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Average precision")
    fig.tight_layout()
    fig.savefig(fig_dir / "per_label_ap.png", dpi=160)
    plt.close(fig)


def plot_ap_against_prevalence(per_label: pd.DataFrame, fig_dir: Path) -> None:
    trained = MODEL_ORDER[1:]
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    ax.scatter(
        per_label["train_prevalence"],
        per_label["test_ap_label_frequency"],
        s=22,
        alpha=0.7,
        label=MODEL_LABELS["label_frequency"],
        color=MODEL_COLORS["label_frequency"],
        marker="x",
    )
    for name in trained:
        ax.scatter(
            per_label["train_prevalence"],
            per_label[f"test_ap_{name}"],
            s=28,
            alpha=0.85,
            label=MODEL_LABELS[name],
            color=MODEL_COLORS[name],
        )
    ax.set_xlim(0, max(0.05, per_label["train_prevalence"].max() * 1.08))
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training prevalence")
    ax.set_ylabel("Test average precision")
    ax.set_title("Test average precision by label frequency")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(fig_dir / "ap_vs_prevalence.png", dpi=160)
    plt.close(fig)


def run_fold(
    fold: int, fingerprint: str, *, run_dir: Path,
    openpom_checkpoint: Path | None = None,
) -> pd.DataFrame:
    out_dir = fold_dir(run_dir, fold)
    frames, targets, label_cols = load_fold(DATA_DIR, fold)
    for name, frame in frames.items():
        labels = targets[name]
        print(f"fold{fold} {name}: {len(frame)} molecules, {labels.shape[1]} labels, {int(labels.sum())} positives")

    missing = [s for frame in frames.values() for s in frame["SMILES"] if not isinstance(s, str) or not s]
    if missing:
        raise SystemExit(f"{len(missing)} rows have an empty SMILES string")

    all_smiles = []
    seen = set()
    for frame in frames.values():
        for smiles in frame["SMILES"]:
            if smiles not in seen:
                seen.add(smiles)
                all_smiles.append(smiles)
    invalid = [smiles for smiles in all_smiles if Chem.MolFromSmiles(smiles) is None]
    if invalid:
        raise SystemExit(f"{len(invalid)} SMILES could not be parsed. First: {invalid[:5]}")
    matrix = embed_unique(
        all_smiles, out_dir, fingerprint=fingerprint, openpom_checkpoint=openpom_checkpoint
    )
    index = {smiles: i for i, smiles in enumerate(all_smiles)}
    features = {
        name: matrix[[index[s] for s in frame["SMILES"]]]
        for name, frame in frames.items()
    }
    if fingerprint == "rdkit":
        preprocessor = fit_rdkit_preprocessor(features["train"])
        features = {split: preprocessor.transform(values) for split, values in features.items()}

    prevalence = targets["train"].mean(axis=0).astype(np.float64)
    dead = [label_cols[j] for j, rate in enumerate(prevalence) if rate == 0 or rate == 1]
    if dead:
        raise SystemExit(f"Train labels with no variation: {dead}")

    # Keep OpenPOM's Torch and DGL runtime out of separate joblib workers.
    backend = parallel_config(backend="threading") if fingerprint == "openpom" else nullcontext()
    with backend:
        best_models, search_rows, best_params = fit_candidates(
            features["train"],
            targets["train"],
            features["valid"],
            targets["valid"],
        )
    best_models["label_frequency"] = prevalence
    best_params["label_frequency"] = {"rule": "training positive rate of each label"}

    metric_rows = []
    per_label = pd.DataFrame(
        {
            "label": label_cols,
            "train_prevalence": prevalence,
            "train_positives": targets["train"].sum(axis=0),
            "valid_positives": targets["valid"].sum(axis=0),
            "test_positives": targets["test"].sum(axis=0),
        }
    )
    score_store = {}
    for name in MODEL_ORDER:
        model = best_models[name]
        for split in ("valid", "test"):
            y_score = scores_for(model, features[split])
            lrap = label_ranking_average_precision_score(targets[split], y_score)
            aps = per_label_average_precision(targets[split], y_score)
            macro_ap = float(np.nanmean(aps))
            metric_rows.append(
                {
                    "fold": fold,
                    "fingerprint": fingerprint,
                    "model": name,
                    "split": split,
                    "lrap": lrap,
                    "map": macro_ap,
                    "score": selection_score(lrap, macro_ap),
                }
            )
            per_label[f"{split}_ap_{name}"] = aps
            if split == "test":
                score_store[name] = y_score
            print(f"fold{fold} {MODEL_LABELS[name]:<24} {split:<5}  LRAP={lrap:.4f}  mAP={macro_ap:.4f}")

    summary = pd.DataFrame(metric_rows)
    summary.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(search_rows).to_csv(out_dir / "hyperparameter_search.csv", index=False)
    per_label.to_csv(out_dir / "per_label_ap.csv", index=False)
    (out_dir / "best_params.json").write_text(json.dumps(best_params, indent=2))
    np.savez_compressed(
        out_dir / "predictions.npz",
        labels=np.array(label_cols),
        test_ids=frames["test"]["CID"].to_numpy(),
        test_targets=targets["test"],
        **{f"test_predictions_{name}": scores for name, scores in score_store.items()},
    )
    title = f"T1 fold {fold} — {FINGERPRINT_LABELS[fingerprint]}"
    save_figures(summary, per_label, out_dir / "figures", title)
    print(f"\nWrote metrics and figures to {out_dir}")

    return summary


def audit_openpom_overlap(folds: list[int], training_csv: Path) -> pd.DataFrame:
    """Count exact structural matches, disregarding stereochemistry."""
    smiles_by_fold = {
        fold: {
            split: pd.read_csv(DATA_DIR / f"fold{fold}" / f"{split}.csv", usecols=["SMILES"])["SMILES"].tolist()
            for split in ("train", "valid", "test")
        }
        for fold in folds
    }
    return audit_pretraining_overlap(smiles_by_fold, training_csv)


def run_folds(
    folds: list[int], fingerprint: str, results_root: Path, *, openpom_checkpoint: Path | None = None,
    openpom_training_csv: Path | None = None,
) -> None:
    if not folds:
        raise ValueError(f"No folds selected in {DATA_DIR}")
    settings = {**BASELINE, "fingerprint": fingerprint}
    if fingerprint == "openpom":
        settings.update(
            openpom_checkpoint=str(openpom_checkpoint.resolve()) if openpom_checkpoint else None,
            openpom_training_csv=str(openpom_training_csv.resolve()) if openpom_training_csv else None,
        )
    run_dir = start_run(
        results_root, task="t1", experiment=f"baseline_{fingerprint}",
        runner=Path(__file__).name, fingerprint=fingerprint, folds=folds, settings=settings,
    )
    if fingerprint == "openpom":
        if openpom_training_csv is None:
            print("OpenPOM checkpoint training overlap was not checked.", flush=True)
            audit = pd.DataFrame(
                {"fold": fold, "split": split, "molecules": None, "overlap": None}
                for fold in folds for split in ("train", "valid", "test")
            )
        else:
            audit = audit_openpom_overlap(folds, openpom_training_csv)
            print(audit.to_string(index=False), flush=True)
            if audit.loc[audit["split"].isin(["valid", "test"]), "overlap"].any():
                print("The OpenPOM reference data overlaps held-out molecules. Scores are exploratory.", flush=True)
        audit["reference_csv"] = str(openpom_training_csv) if openpom_training_csv is not None else None
        audit["checkpoint"] = str(openpom_checkpoint)
        audit.to_csv(run_dir / "pretraining_overlap.csv", index=False)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    print(f"Running {FINGERPRINT_LABELS[fingerprint]} on folds: {folds}", flush=True)
    all_metrics = [
        run_fold(fold, fingerprint, run_dir=run_dir, openpom_checkpoint=openpom_checkpoint)
        for fold in folds
    ]
    combined = pd.concat(all_metrics, ignore_index=True)
    summary = summarise(combined)
    finish_run(run_dir, combined, summary)
    print("\nAcross-fold results:\n" + summary.to_string(index=False))
    print(f"Results saved to {run_dir}")


def verify_label_frequency(artifacts_dir: Path) -> pd.DataFrame:
    """Check the saved frequency baseline against the original fold CSVs."""
    fold_number = artifacts_dir.name.removeprefix("fold")
    if fold_number == artifacts_dir.name or not fold_number.isdecimal():
        raise ValueError(f"Expected a fold directory such as fold0, got {artifacts_dir}")

    frames, targets, labels = load_fold(DATA_DIR, int(fold_number))
    frequencies = targets["train"].mean(axis=0)
    predictions_path = artifacts_dir / "predictions.npz"
    if predictions_path.exists():
        ids_key, targets_key, scores_key = "test_ids", "test_targets", "test_predictions_label_frequency"
    else:
        predictions_path = artifacts_dir / "test_scores.npz"
        ids_key, targets_key, scores_key = "cids", "y_true", "score_label_frequency"

    with np.load(predictions_path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["labels"], labels, err_msg="Descriptor order differs")
        np.testing.assert_array_equal(
            saved[ids_key], frames["test"]["CID"].to_numpy(), err_msg="Test IDs differ",
        )
        np.testing.assert_array_equal(saved[targets_key], targets["test"], err_msg="Test targets differ")
        np.testing.assert_array_equal(
            saved[scores_key], np.broadcast_to(frequencies, targets["test"].shape),
            err_msg="Test predictions differ from the training label frequencies",
        )

    metrics = pd.read_csv(artifacts_dir / "metrics.csv")
    baseline = metrics.loc[metrics["model"].eq("label_frequency")].set_index("split")
    if not baseline.index.is_unique:
        raise ValueError("Saved label-frequency metrics contain duplicate splits")
    rows = []
    for split in ("valid", "test"):
        observed = targets[split]
        lrap = label_ranking_average_precision_score(observed, np.broadcast_to(frequencies, observed.shape))
        prevalence = observed.mean(axis=0)
        positive_prevalence = prevalence[prevalence > 0]
        macro_ap = positive_prevalence.mean() if positive_prevalence.size else np.nan
        score = (lrap + macro_ap) / 2
        np.testing.assert_allclose(
            baseline.loc[split, ["lrap", "map", "score"]].to_numpy(dtype=float),
            [lrap, macro_ap, score], err_msg=f"Saved {split} metrics differ",
        )
        rows.append({"split": split, "lrap": lrap, "map": macro_ap, "score": score})
    return pd.DataFrame(rows)


def run_benchmark(
    folds: list[int], results_root: Path, *, openpom_checkpoint: Path,
    openpom_training_csv: Path | None,
) -> Path:
    """Run the same folds for all fingerprints and combine their test summaries."""
    if not OPENPOM_PYTHON.is_file():
        raise FileNotFoundError(f"OpenPOM Python environment is missing at {OPENPOM_PYTHON}")

    results_root.mkdir(parents=True, exist_ok=True)
    benchmark_dir = Path(mkdtemp(prefix="t1-benchmark.", dir=results_root.resolve()))
    print(f"Benchmark results will be saved to {benchmark_dir}", flush=True)
    runner = Path(__file__).resolve()
    test_summaries = []

    for fingerprint in FINGERPRINT_LABELS:
        python = OPENPOM_PYTHON if fingerprint == "openpom" else sys.executable
        command = [str(python), "-u", str(runner), "--fingerprint", fingerprint,
                   "--n-folds", str(len(folds)), "--output-dir", str(benchmark_dir)]
        if fingerprint == "openpom":
            command.extend(["--openpom-checkpoint", str(openpom_checkpoint)])
            if openpom_training_csv is not None:
                command.extend(["--openpom-training-csv", str(openpom_training_csv)])
        print(f"Running benchmark for {fingerprint}", flush=True)
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{fingerprint} exited with status {error.returncode}. See {benchmark_dir}") from error

        experiment_dir = benchmark_dir / "t1" / f"baseline_{fingerprint}"
        metadata_paths = list(experiment_dir.glob("*/metadata.json"))
        if len(metadata_paths) != 1:
            raise ValueError(f"Expected one run in {experiment_dir}, found {len(metadata_paths)}")
        metadata_path = metadata_paths[0]
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["status"] != "completed" or metadata["folds"] != folds:
            raise ValueError(f"Expected a completed {fingerprint} run for folds {folds} in {metadata_path}")

        summary = pd.read_csv(metadata_path.parent / "summary.csv")
        test = summary.loc[summary["split"].eq("test")]
        if len(test) != len(MODEL_ORDER) or set(test["model"]) != set(MODEL_ORDER) or not (
            test["fingerprint"].eq(fingerprint) & test["folds"].eq(len(folds))
        ).all():
            raise ValueError(f"Incomplete test summary for {fingerprint} in {metadata_path.parent}")
        test_summaries.append(test)

    columns = ["fingerprint", "model", "folds", "lrap_mean", "lrap_std", "map_mean", "map_std"]
    benchmark_path = benchmark_dir / "test_benchmarks.csv"
    temporary_path = benchmark_path.with_suffix(".csv.tmp")
    benchmark = pd.concat(test_summaries, ignore_index=True)[columns].sort_values(["model", "fingerprint"])
    benchmark.to_csv(temporary_path, index=False)
    temporary_path.replace(benchmark_path)
    return benchmark_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-folds", type=int, default=None,
                        help="Number of folds to run (default: all available folds).")
    parser.add_argument("--openpom-checkpoint", type=Path, help="OpenPOM checkpoint (default: .cache/openpom/checkpoint2.pt)")
    parser.add_argument("--openpom-training-csv", type=Path,
                        help="Overlap audit CSV (default for the cached checkpoint: .cache/openpom/training.csv)")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Root directory for results")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fingerprint", type=str.lower, choices=tuple(FINGERPRINT_LABELS),
                      default=BASELINE["fingerprint"],
                      help="Choice of fingerprint to run over each fold (default: %(default)s).")
    mode.add_argument("--benchmark", action="store_true", help="Run all four fingerprints and write a combined test CSV")
    mode.add_argument("--verify-label-frequency", type=Path, metavar="FOLD_DIR",
                      help="Verify the label-frequency baseline in a saved fold")
    args = parser.parse_args()

    if args.verify_label_frequency is not None:
        try:
            summary = verify_label_frequency(args.verify_label_frequency)
        except (AssertionError, KeyError, OSError, ValueError) as error:
            parser.exit(1, f"Label-frequency verification failed: {error}\n")
        print(f"Verified label-frequency baseline in {args.verify_label_frequency}")
        print(summary.to_string(index=False, float_format="{:.6f}".format))
        return

    if not FOLDS:
        parser.error(f"No fold directories found in {DATA_DIR}.")
    if args.benchmark or args.fingerprint == "openpom":
        args.openpom_checkpoint = args.openpom_checkpoint or DEFAULT_OPENPOM_CHECKPOINT
        if not args.openpom_checkpoint.is_file():
            parser.error(f"OpenPOM checkpoint not found at {args.openpom_checkpoint}. Use --openpom-checkpoint to provide one.")
        if (
            args.openpom_training_csv is None
            and args.openpom_checkpoint.resolve() == DEFAULT_OPENPOM_CHECKPOINT.resolve()
            and DEFAULT_OPENPOM_TRAINING_CSV.is_file()
        ):
            args.openpom_training_csv = DEFAULT_OPENPOM_TRAINING_CSV
        if args.openpom_training_csv is not None and not args.openpom_training_csv.is_file():
            parser.error("--openpom-training-csv must point to an existing file")
    elif args.openpom_checkpoint is not None or args.openpom_training_csv is not None:
        parser.error("OpenPOM arguments require --fingerprint openpom or --benchmark")

    if args.n_folds is not None:
        if not 1 <= args.n_folds <= len(FOLDS):
            parser.error(f"--n-folds must be in the range [1, {len(FOLDS)}]")

    selected_folds = (
        FOLDS if args.n_folds is None else FOLDS[:args.n_folds]
    )

    if args.benchmark:
        try:
            benchmark_path = run_benchmark(
                selected_folds, args.output_dir, openpom_checkpoint=args.openpom_checkpoint,
                openpom_training_csv=args.openpom_training_csv,
            )
        except (KeyError, OSError, RuntimeError, ValueError) as error:
            parser.exit(1, f"T1 benchmark failed: {error}\n")
        print(f"Combined test benchmarks saved to {benchmark_path}")
        return

    run_folds(
        selected_folds, args.fingerprint, args.output_dir,
        openpom_checkpoint=args.openpom_checkpoint, openpom_training_csv=args.openpom_training_csv,
    )


if __name__ == "__main__":
    main()
