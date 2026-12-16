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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

from src.chemeleon_fingerprint import CheMeleonFingerprint
from src.load_data import SPLITS, load_fold
from src.metrics import ranking_metrics, selection_score, summarise
from src.nn_models import OdorClassifier

DATA_DIR = ROOT / "data" / "T1_odor_labels"
OUT_DIR = ROOT / "results" / "t1_extended"

SEED = 0

# CheMeleon configs
BATCH_SIZE = 64
PATIENCE = 5
HEAD_LR = 1e-3
ENCODER_LR = 1e-5


def load_data(fold: int) -> tuple[dict[str, pd.DataFrame], dict[str, np.ndarray], list[str]]:
    """Load Task 1 frames, binary targets, and descriptor names for one fold."""
    return load_fold(DATA_DIR, fold, task=1)


@torch.inference_mode()
def predict(model: OdorClassifier, graphs: list[MolGraph], device: str | torch.device) -> np.ndarray:
    model.eval()
    probs = []
    for start in range(0, len(graphs), BATCH_SIZE):
        batch = BatchMolGraph(graphs[start:start + BATCH_SIZE])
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
) -> tuple[OdorClassifier, int, float, list[dict]]:
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    model = OdorClassifier(
        deepcopy(source.model), targets["train"].shape[1], fine_tune=fine_tune
    ).to(device)
    groups = [{"params": model.head.parameters(), "lr": head_lr}]
    if fine_tune:
        groups.append({
            "params": model.backbone.message_passing.parameters(),
            "lr": encoder_lr,
        })
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    y_train = torch.as_tensor(targets["train"], dtype=torch.float32, device=device)
    best_state = None
    best_score = -np.inf
    best_epoch = 0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        if not fine_tune:
            model.backbone.eval()

        order = torch.randperm(len(y_train), generator=shuffle)
        for indices in order.split(BATCH_SIZE):
            batch = BatchMolGraph([graphs["train"][i] for i in indices.tolist()])
            batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch), y_train[indices.to(device)])
            loss.backward()
            optimizer.step()

        valid_scores = predict(model, graphs["valid"], device)
        lrap, macro_ap, _ = ranking_metrics(targets["valid"], valid_scores)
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
        elif epoch - best_epoch >= PATIENCE:
            break

    if best_state is None:
        raise ValueError("Training produced no checkpoint with a finite validation score")
    model.load_state_dict(best_state)
    return model, best_epoch, best_score, history


def run_fold(
    fold: int, source: CheMeleonFingerprint, *, epochs: int, device: torch.device
) -> pd.DataFrame:
    frames, targets, labels = load_data(fold)
    graphs = prepare_graphs(frames, source)
    out_dir = OUT_DIR / f"fold{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    metric_rows, history_rows, settings, test_scores = [], [], {}, {}
    per_label = pd.DataFrame({"label": labels, "train_prevalence": targets["train"].mean(axis=0)})
    for split in SPLITS:
        per_label[f"{split}_positives"] = targets[split].sum(axis=0)

    for name, fine_tune, encoder_lr in (
        ("chemeleon_frozen", False, 0.0),
        ("chemeleon_finetuned", True, ENCODER_LR),
    ):
        print(f"fold{fold}: training {name}", flush=True)
        model, epoch, valid_score, history = fit_candidate(
            source, graphs, targets, fine_tune=fine_tune, head_lr=HEAD_LR, encoder_lr=encoder_lr,
            epochs=epochs, device=device,
        )
        params = {"fine_tune": fine_tune, "head_lr": HEAD_LR, "encoder_lr": encoder_lr,
                  "batch_size": BATCH_SIZE, "seed": SEED}
        settings[name] = {**params, "epoch": epoch, "valid_score": valid_score}
        history_rows.extend({"model": name, **row} for row in history)

        for split in ("valid", "test"):
            scores = predict(model, graphs[split], device)
            lrap, macro_ap, aps = ranking_metrics(targets[split], scores)
            metric_rows.append({
                "fold": fold, "fingerprint": "chemeleon", "model": name, "split": split,
                "lrap": lrap, "map": macro_ap, "score": selection_score(lrap, macro_ap),
            })
            per_label[f"{split}_ap_{name}"] = aps
            if split == "test":
                test_scores[f"score_{name}"] = scores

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
        out_dir / "test_scores.npz",
        cids=frames["test"]["CID"].to_numpy(),
        labels=np.array(labels),
        y_true=targets["test"],
        **test_scores,
    )
    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    pd.DataFrame(history_rows).to_csv(out_dir / "training_history.csv", index=False)
    per_label.to_csv(out_dir / "per_label_ap.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-folds", type=int, help="Run the first N folds (default: all)")
    parser.add_argument("--epochs", type=int, default=20, help="Epoch limit per candidate (default: 20)")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="Training device (default: cpu)")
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

    device = torch.device(args.device)
    source = CheMeleonFingerprint(device="cpu")
    metrics = pd.concat([
        run_fold(fold, source, epochs=args.epochs, device=device)
        for fold in folds[:args.n_folds]
    ], ignore_index=True)
    metrics.to_csv(OUT_DIR / "all_fold_metrics.csv", index=False)
    summary = summarise(metrics)
    summary.to_csv(OUT_DIR / "summary.csv", index=False)
    print(summary.to_string(index=False))
    print(f"Results saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
