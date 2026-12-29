"""
run_t1_extended.py

Compare frozen and fine-tuned encoders on Task 1.
"""

import argparse
import json
import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from chemprop.data import BatchMolGraph, MolGraph
from rdkit import Chem
from sklearn.metrics import label_ranking_average_precision_score
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.features.chemeleon_fingerprint import CheMeleonFingerprint
from src.load_data import SPLITS, load_fold
from src.training.loss_function import nnpu_loss, weighted_bce_loss
from src.evaluation.metrics import macro_mean_average_precision, per_label_average_precision, selection_score, summarise
from src.models.classifiers import OdorClassifier
from src.training.results import finish_run, fold_dir, start_run
from src.training.training_config import load_training_config

DATA_DIR = ROOT / "data" / "T1_odor_labels"
OUT_DIR = ROOT / "results"
TRAINING = load_training_config("t1")["extended"]


def load_data(fold: int) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]:
    """Load Task 1 frames, binary targets, and descriptor names for one fold."""
    return load_fold(DATA_DIR, fold, task=1)


@torch.inference_mode()
def predict(model: OdorClassifier, graphs: list[MolGraph], device: str | torch.device) -> np.ndarray:
    model.eval()
    probs = []
    batch_size = TRAINING["batch_size"]
    for start in range(0, len(graphs), batch_size):
        batch = BatchMolGraph(graphs[start:start + batch_size])
        batch.to(device)
        probs.append(model(batch).sigmoid().cpu().numpy())

    return np.concatenate(probs)


def prepare_graphs(
    frames: dict[str, pd.DataFrame], source: CheMeleonFingerprint
) -> dict[str, list[MolGraph]]:
    """Featurize each distinct SMILES once and preserve split row order."""
    cache: dict[str, MolGraph] = {}
    graphs: dict[str, list[MolGraph]] = {}
    for split in SPLITS:
        graphs[split] = []
        for cid, smiles in frames[split][["CID", "SMILES"]].itertuples(index=False, name=None):
            if not isinstance(smiles, str) or not smiles.strip():
                raise ValueError(f"{split}: missing SMILES for CID {cid}")
            if smiles not in cache:
                molecule = Chem.MolFromSmiles(smiles)
                if molecule is None or molecule.GetNumAtoms() == 0:
                    raise ValueError(f"{split}: invalid SMILES for CID {cid}: {smiles!r}")
                cache[smiles] = source.featurizer(molecule)
            graphs[split].append(cache[smiles])
    return graphs


def fit_candidate(
    source: CheMeleonFingerprint,
    graphs: dict[str, list[MolGraph]],
    targets: dict[str, np.ndarray],
    *,
    fine_tune: bool,
    head_lr: float,
    encoder_lr: float,
    epochs: int,
    device: torch.device,
    loss: str = TRAINING["loss"],
    zero_weight: float = TRAINING["zero_weight"],
    class_priors: list[float] | None = None) -> tuple[OdorClassifier, int, float, list[dict]]:
    seed = TRAINING["seed"]
    batch_size = TRAINING["batch_size"]
    positive_samples = TRAINING["positive_samples_per_label"]
    torch.manual_seed(seed)
    shuffle = torch.Generator().manual_seed(seed)
    model = OdorClassifier(
        deepcopy(source.model), targets["train"].shape[1], fine_tune=fine_tune, **TRAINING["head"]
    ).to(device)
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if fine_tune:
        groups.append({
            "params": model.backbone.message_passing.parameters(),
            "lr": encoder_lr,
        })
    optimizer = torch.optim.AdamW(groups, weight_decay=TRAINING["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    y_train = torch.as_tensor(targets["train"], dtype=torch.float32, device=device)

    if loss not in ("bce", "wbce", "nnpu"):
        raise ValueError(f"Unknown loss {loss!r}")
    if loss == "wbce" and not 0 < zero_weight <= 1:
        raise ValueError("zero_weight must be in (0, 1]")
    if loss == "nnpu":
        n_labels = y_train.shape[1]
        if class_priors is None or len(class_priors) != n_labels:
            raise ValueError("nnPU requires one class prior per descriptor")
        priors = torch.as_tensor(class_priors, dtype=y_train.dtype, device=device)
        if priors.shape != (n_labels,) or not ((priors > 0) & (priors < 1)).all():
            raise ValueError("Class priors must be finite probabilities in (0, 1)")
        positive_rows = [
            torch.from_numpy(np.flatnonzero(column)) for column in targets["train"].T
        ]
        if any(len(rows) == 0 for rows in positive_rows):
            raise ValueError("nnPU requires recorded positives for every descriptor")
        positive_rng = torch.Generator().manual_seed(seed)

    best_state = None
    best_score = -np.inf
    best_epoch = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        if not fine_tune:
            model.backbone.eval()

        order = torch.randperm(len(y_train), generator=shuffle)
        for indices in order.split(batch_size):
            batch = BatchMolGraph([graphs["train"][i] for i in indices.tolist()])
            batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            observed = y_train[indices.to(device)]
            if loss == "bce":
                batch_loss = criterion(logits, observed)
            elif loss == "wbce":
                batch_loss = weighted_bce_loss(logits, observed, zero_weight)
            else:
                sampled_rows = torch.stack([
                    rows[torch.randint(len(rows), (positive_samples,), generator=positive_rng)]
                    for rows in positive_rows
                ], dim=1)
                positive_batch = BatchMolGraph([
                    graphs["train"][i] for i in sampled_rows.flatten().tolist()
                ])
                positive_batch.to(device)
                # Keep the logit for the descriptor each molecule was sampled for.
                positive_logits = model(positive_batch).reshape(
                    positive_samples, n_labels, n_labels
                ).diagonal(dim1=1, dim2=2)
                batch_loss = nnpu_loss(logits, positive_logits, priors)
            batch_loss.backward()
            optimizer.step()

        valid_scores = predict(model, graphs["valid"], device)
        lrap = label_ranking_average_precision_score(targets["valid"], valid_scores)
        macro_ap = macro_mean_average_precision(targets["valid"], valid_scores)
        score = selection_score(lrap, macro_ap)
        history.append({"epoch": epoch, "valid_lrap": lrap, "valid_map": macro_ap,
                        "valid_score": score})
        print(f"  Epoch {epoch:02d}  LRAP={lrap:.4f}  mAP={macro_ap:.4f}  score={score:.4f}",
              flush=True)
        if score > best_score:
            best_score = score
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        elif epoch - best_epoch >= TRAINING["patience"]:
            break

    if best_state is None:
        raise ValueError("Training produced no checkpoint with a finite validation score")
    model.load_state_dict(best_state)
    return model, best_epoch, best_score, history


def run_fold(
    fold: int, source: CheMeleonFingerprint, *, epochs: int, device: torch.device, run_dir: Path,
    loss: str = TRAINING["loss"], zero_weight: float = TRAINING["zero_weight"],
    class_priors: dict[str, float] | None = None,
) -> pd.DataFrame:
    frames, targets, labels = load_data(fold)
    ordered_priors = None
    if loss == "nnpu":
        if class_priors is None or set(class_priors) != set(labels):
            raise ValueError("nnPU class-prior names must match the dataset descriptors")
        ordered_priors = [class_priors[label] for label in labels]
    graphs = prepare_graphs(frames, source)
    out_dir = fold_dir(run_dir, fold)
    metric_rows, history_rows, settings, test_scores = [], [], {}, {}
    per_label = pd.DataFrame({"label": labels, "train_prevalence": targets["train"].mean(axis=0)})
    for split in SPLITS:
        per_label[f"{split}_positives"] = targets[split].sum(axis=0)

    for name, fine_tune, encoder_lr in (
        ("chemeleon_frozen", False, 0.0),
        ("chemeleon_finetuned", True, TRAINING["encoder_lr"]),
    ):
        print(f"fold{fold}: training {name} with {loss}", flush=True)
        model, epoch, valid_score, history = fit_candidate(
            source, graphs, targets, fine_tune=fine_tune, head_lr=TRAINING["head_lr"], encoder_lr=encoder_lr,
            epochs=epochs, device=device, loss=loss, zero_weight=zero_weight,
            class_priors=ordered_priors,
        )
        params = {"fine_tune": fine_tune, "head_lr": TRAINING["head_lr"], "encoder_lr": encoder_lr,
                  "batch_size": TRAINING["batch_size"], "seed": TRAINING["seed"], "loss": loss,
                  "head": TRAINING["head"], "weight_decay": TRAINING["weight_decay"],
                  "patience": TRAINING["patience"], "max_epochs": epochs}
        if loss == "wbce":
            params["zero_weight"] = zero_weight
        elif loss == "nnpu":
            params["class_priors"] = class_priors
            params["positive_samples_per_label"] = TRAINING["positive_samples_per_label"]
        settings[name] = {**params, "epoch": epoch, "valid_score": valid_score}
        history_rows.extend({"model": name, "loss": loss, **row} for row in history)

        for split in ("valid", "test"):
            scores = predict(model, graphs[split], device)
            lrap = label_ranking_average_precision_score(targets[split], scores)
            aps = per_label_average_precision(targets[split], scores)
            macro_ap = float(np.nanmean(aps))
            metric_rows.append({
                "fold": fold, "fingerprint": "chemeleon", "model": name, "split": split, "loss": loss,
                "lrap": lrap, "map": macro_ap, "score": selection_score(lrap, macro_ap),
            })
            per_label[f"{split}_ap_{name}"] = aps
            if split == "test":
                test_scores[name] = scores

        model.cpu()
        torch.save({
            "encoder": model.backbone.message_passing.state_dict(),
            "head": model.head.state_dict(),
            "labels": labels,
            "params": settings[name],
        }, out_dir / f"{name}.pt")

    selected = max(settings, key=lambda name: settings[name]["valid_score"])
    (out_dir / "best_params.json").write_text(json.dumps({
        "selected_on_validation": selected, "candidates": settings,
    }, indent=2) + "\n")
    np.savez_compressed(
        out_dir / "predictions.npz",
        test_ids=frames["test"]["CID"].to_numpy(),
        labels=np.array(labels),
        test_targets=targets["test"],
        **{f"test_predictions_{name}": scores for name, scores in test_scores.items()},
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(history_rows).to_csv(out_dir / "training_history.csv", index=False)
    per_label.to_csv(out_dir / "per_label_ap.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-folds", type=int, help="Run the first N folds (default: all)")
    parser.add_argument("--epochs", type=int, default=TRAINING["epochs"],
                        help="Epoch limit per candidate (default: %(default)s)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Training device (default: cpu)")
    parser.add_argument("--loss", choices=("bce", "wbce", "nnpu"), default=TRAINING["loss"],
                        help="Training loss (default: %(default)s)")
    parser.add_argument("--zero-weight", type=float, default=TRAINING["zero_weight"],
                        help="Weight of recorded zeros for WBCE (default: %(default)s)")
    parser.add_argument("--class-priors", type=Path, help="JSON mapping descriptor names to estimated true prevalences for nnPU")
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR, help="Root directory for results")
    args = parser.parse_args()

    folds = sorted(int(path.name[4:]) for path in DATA_DIR.glob("fold*")
                   if path.is_dir() and path.name[4:].isdigit())
    if not folds:
        parser.error(f"No folds found in {DATA_DIR}")
    if args.n_folds is not None and not 1 <= args.n_folds <= len(folds):
        parser.error(f"--n-folds must be between 1 and {len(folds)}")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    if args.loss == "wbce" and not 0 < args.zero_weight <= 1:
        parser.error("--zero-weight must be in (0, 1]")
    class_priors = None
    if args.loss == "nnpu":
        if args.class_priors is None:
            parser.error("--loss nnpu requires --class-priors")
        try:
            class_priors = json.loads(args.class_priors.read_text())
        except (OSError, ValueError) as error:
            parser.error(f"Could not load class priors: {error}")
        if not isinstance(class_priors, dict) or not all(
            type(value) in (int, float) and 0 < value < 1 for value in class_priors.values()
        ):
            parser.error("Class priors must map descriptor names to probabilities in (0, 1)")

    device = torch.device(args.device)
    selected_folds = folds[:args.n_folds]
    settings = {**TRAINING, "epochs": args.epochs, "device": str(device), "loss": args.loss}
    if args.loss == "wbce":
        settings["zero_weight"] = args.zero_weight
    elif args.loss == "nnpu":
        settings["class_priors"] = class_priors
    run_dir = start_run(
        args.output_dir, task="t1", experiment=f"extended_chemeleon_{args.loss}",
        runner=Path(__file__).name, fingerprint="chemeleon", loss=args.loss,
        folds=selected_folds, settings=settings,
    )
    source = CheMeleonFingerprint(device="cpu")
    metrics = pd.concat([
        run_fold(fold, source, epochs=args.epochs, device=device, loss=args.loss,
                 zero_weight=args.zero_weight, class_priors=class_priors, run_dir=run_dir)
        for fold in selected_folds
    ], ignore_index=True)
    summary = summarise(metrics)
    summary["loss"] = args.loss
    finish_run(run_dir, metrics, summary)
    print(summary.to_string(index=False))
    print(f"Results saved to {run_dir}")


if __name__ == "__main__":
    main()
