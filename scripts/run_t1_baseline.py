"""T1 baseline with CheMeleon, Morgan, RDKit, or OpenPOM features.

Train on data/T1_odor_labels, choose hyperparameters on
valid.csv, and report LRAP and macro mAP on test.csv.

The three trained models are logistic regression, histogram gradient boosting,
and a multilayer perceptron. A label-frequency predictor is scored alongside
them as the task's sanity-check reference.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from contextlib import nullcontext
from functools import cache
from hashlib import sha256
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from joblib import parallel_config
from matplotlib.patches import Patch
from rdkit import Chem, rdBase
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]

if not __package__:
    sys.path.insert(0, str(ROOT))

from src.embeddings import OpenPOM
from src.load_data import load_fold
from src.metrics import ranking_metrics, selection_score, summarise
from src.morgan_fingerprint import MorganFingerprint
from src.rdkit_descriptors import RDKitDescriptors, fit_rdkit_preprocessor

DATA_DIR = ROOT / "data" / "T1_odor_labels"
OUT_DIR = ROOT / "results"
OPENPOM_CACHE_DIR = ROOT / ".cache" / "openpom"
DEFAULT_OPENPOM_CHECKPOINT = OPENPOM_CACHE_DIR / "checkpoint2.pt"
DEFAULT_OPENPOM_TRAINING_CSV = OPENPOM_CACHE_DIR / "training.csv"
FINGERPRINT_LABELS = {
    "chemeleon": "CheMeleon embeddings",
    "morgan": "Morgan fingerprints",
    "rdkit": "RDKit descriptors",
    "openpom": "OpenPOM embeddings",
}
SEED = 0

# Detecting each fold automatically
FOLDS = sorted(int(path.name[4:]) for path in DATA_DIR.glob("fold*") if path.is_dir() and path.name[4:].isdigit())

# Morgan Fingerprint configuration
RADIUS = 2
MORGAN_BITS = 2048
MORGAN_CHIRALITY = True

MODEL_ORDER = [
    "label_frequency",
    "logistic_regression",
    "gradient_boosting",
    "mlp",
]
MODEL_LABELS = {
    "label_frequency": "Label frequency",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "mlp": "Multilayer perceptron",
}
MODEL_COLORS = {
    "label_frequency": "#7F7F7F",
    "logistic_regression": "#0072B2",
    "gradient_boosting": "#E69F00",
    "mlp": "#009E73",
}


def embed_unique(
    smiles: list[str],
    out_dir: Path,
    batch_size: int = 256,
    *,
    fingerprint: str = "chemeleon",
    openpom_checkpoint: Path | None = None,
) -> np.ndarray:
    if fingerprint not in FINGERPRINT_LABELS:
        raise ValueError(f"Unknown fingerprint: {fingerprint}")
    cache_path = out_dir / f"{fingerprint}_embeddings.npz"
    settings: dict[str, int | bool | str] = {}
    if fingerprint == "morgan":
        settings = dict(radius=RADIUS, n_bits=MORGAN_BITS, include_chirality=MORGAN_CHIRALITY)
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
        from src.chemeleon_fingerprint import CheMeleonFingerprint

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
        "gradient_boosting": boosting_grid(),
        "mlp": mlp_grid(),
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
            lrap, macro_ap, _ = ranking_metrics(y_valid, valid_scores)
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


def logistic_grid() -> list[dict]:
    grid = []
    for c in (1e-4, 1e-3, 1e-2, 1e-1):
        for class_weight in (None, "balanced"):
            params = {"C": c, "class_weight": class_weight}

            def build(c=c, class_weight=class_weight):
                estimator = LogisticRegression(
                    C=c,
                    class_weight=class_weight,
                    solver="lbfgs",
                    max_iter=400,
                    random_state=SEED,
                )
                return Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", OneVsRestClassifier(estimator, n_jobs=-1)),
                    ]
                )

            grid.append({"params": params, "build": build})
    return grid


def boosting_grid() -> list[dict]:
    grid = []
    for learning_rate in (0.05, 0.1):
        for max_depth in (3, None):
            params = {
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "min_samples_leaf": 20,
                "l2_regularization": 0.1,
                "class_weight": "balanced",
            }

            def build(learning_rate=learning_rate, max_depth=max_depth):
                estimator = HistGradientBoostingClassifier(
                    learning_rate=learning_rate,
                    max_depth=max_depth,
                    max_iter=200,
                    min_samples_leaf=20,
                    l2_regularization=0.1,
                    class_weight="balanced",
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=12,
                    random_state=SEED,
                )
                return OneVsRestClassifier(estimator, n_jobs=-1)

            grid.append({"params": params, "build": build})
    return grid


def mlp_grid() -> list[dict]:
    grid = []
    for hidden in ((256,), (512, 128)):
        for alpha in (1e-4, 1e-3):
            params = {"hidden_layer_sizes": list(hidden), "alpha": alpha}

            def build(hidden=hidden, alpha=alpha):
                estimator = MLPClassifier(
                    hidden_layer_sizes=hidden,
                    alpha=alpha,
                    activation="relu",
                    solver="adam",
                    batch_size=256,
                    learning_rate_init=1e-3,
                    max_iter=60,
                    early_stopping=True,
                    validation_fraction=0.15,
                    n_iter_no_change=8,
                    random_state=SEED
                )
                return Pipeline(
                    [
                        ("scaler", StandardScaler()),
                        ("clf", estimator),
                    ]
                )

            grid.append({"params": params, "build": build})
    return grid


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
    trained = ["logistic_regression", "gradient_boosting", "mlp"]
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
    trained = ["logistic_regression", "gradient_boosting", "mlp"]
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


def results_dir(fingerprint: str) -> Path:
    if fingerprint == "chemeleon":
        return OUT_DIR / "t1_chemeleon"
    if fingerprint == "morgan":
        return OUT_DIR / "t1_baseline_morgan"
    if fingerprint == "rdkit":
        return OUT_DIR / "t1_rdkit"
    if fingerprint == "openpom":
        return OUT_DIR / "t1_openpom"
    raise ValueError(f"Unknown fingerprint: {fingerprint}")


def run_fold(
    fold: int, fingerprint: str = "chemeleon", *, output_root: Path | None = None,
    openpom_checkpoint: Path | None = None,
) -> pd.DataFrame:
    out_dir = (output_root or results_dir(fingerprint)) / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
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
            lrap, macro_ap, aps = ranking_metrics(targets[split], y_score)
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
        out_dir / "test_scores.npz",
        labels=np.array(label_cols),
        cids=frames["test"]["CID"].to_numpy(),
        y_true=targets["test"],
        **{f"score_{name}": score_store[name] for name in MODEL_ORDER},
    )
    title = f"T1 fold {fold} — {FINGERPRINT_LABELS[fingerprint]}"
    save_figures(summary, per_label, out_dir / "figures", title)
    print(f"\nWrote metrics and figures to {out_dir}")

    return summary


def audit_openpom_overlap(folds: list[int], training_csv: Path) -> pd.DataFrame:
    """Count exact structural matches, disregarding stereochemistry."""
    training = pd.read_csv(training_csv)
    column = next((name for name in ("nonStereoSMILES", "SMILES", "smiles") if name in training), None)
    if column is None:
        raise ValueError(f"{training_csv}: no SMILES column found")

    @cache
    def canonical(smiles: str) -> str:
        mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
        if mol is None or mol.GetNumAtoms() == 0:
            raise ValueError(f"Cannot audit invalid SMILES: {smiles!r}")
        Chem.RemoveStereochemistry(mol)
        return Chem.MolToSmiles(mol)

    known = {canonical(smiles) for smiles in training[column]}
    if not known:
        raise ValueError(f"{training_csv}: no molecules to audit")
    rows = []
    for fold in folds:
        for split in ("train", "valid", "test"):
            smiles = pd.read_csv(DATA_DIR / f"fold{fold}" / f"{split}.csv", usecols=["SMILES"])["SMILES"]
            overlap = sum(canonical(s) in known for s in smiles)
            rows.append({"fold": fold, "split": split, "molecules": len(smiles), "overlap": overlap})
    return pd.DataFrame(rows)


def run_folds(
    folds: list[int], fingerprint: str, out_dir: Path, *, openpom_checkpoint: Path | None = None,
    openpom_training_csv: Path | None = None,
) -> None:
    if not folds:
        raise ValueError(f"No folds selected in {DATA_DIR}")
    if fingerprint == "openpom":
        out_dir.mkdir(parents=True, exist_ok=True)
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
        audit.to_csv(out_dir / "pretraining_overlap.csv", index=False)
    warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
    print(f"Running {FINGERPRINT_LABELS[fingerprint]} on folds: {folds}", flush=True)
    all_metrics = [
        run_fold(fold, fingerprint, output_root=out_dir, openpom_checkpoint=openpom_checkpoint)
        for fold in folds
    ]
    combined = pd.concat(all_metrics, ignore_index=True)
    combined.to_csv(out_dir / "all_fold_metrics.csv", index=False)
    summary = summarise(combined)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print("\nAcross-fold results:\n" + summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-folds", type=int, default=None,
                        help="Number of folds to run (default: all available folds).")
    parser.add_argument("--fingerprint", type=str.lower, choices=tuple(FINGERPRINT_LABELS), default="chemeleon",
                        help="Choice of fingerprint to run over each fold (default: chemeleon).")
    parser.add_argument("--openpom-checkpoint", type=Path, help="OpenPOM checkpoint (default: .cache/openpom/checkpoint2.pt)")
    parser.add_argument("--openpom-training-csv", type=Path,
                        help="Overlap audit CSV (default for the cached checkpoint: .cache/openpom/training.csv)")
    args = parser.parse_args()

    if not FOLDS:
        parser.error(f"No fold directories found in {DATA_DIR}.")
    if args.fingerprint == "openpom":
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
        parser.error("OpenPOM arguments require --fingerprint openpom")

    if args.n_folds is not None:
        if not 1 <= args.n_folds <= len(FOLDS):
            parser.error(f"--n-folds must be in the range [1, {len(FOLDS)}]")

    selected_folds = (
        FOLDS if args.n_folds is None else FOLDS[:args.n_folds]
    )

    run_folds(
        selected_folds, args.fingerprint, results_dir(args.fingerprint),
        openpom_checkpoint=args.openpom_checkpoint, openpom_training_csv=args.openpom_training_csv,
    )


if __name__ == "__main__":
    main()
