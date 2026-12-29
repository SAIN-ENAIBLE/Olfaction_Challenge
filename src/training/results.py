"""
results.py

Shared directory layout and metadata for training runs.
"""

import json
import re
import subprocess
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git_metadata(repo_root: Path) -> dict[str, str | bool | None]:
    """Record the code version and whether the working tree has edits."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}

    return {"commit": commit, "dirty": bool(status.strip())}


def _write_metadata(path: Path, metadata: dict[str, Any]) -> None:
    contents = json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(contents, encoding="utf-8")
    temporary_path.replace(path)


def start_run(results_root: Path, *, task: str, experiment: str, runner: str,
              fingerprint: str, folds: Iterable[int], settings: dict[str, Any],
              loss: str | None = None, repo_root: Path = REPO_ROOT
              ) -> Path:
    """Create a run directory and snapshot the resolved training settings.

    Pass settings after applying CLI overrides. Use JSON-compatible values
    so the recorded settings can be read directly by analysis tools.
    """
    for name in (task, experiment):
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
            raise ValueError(f"Invalid experiment directory component: {name!r}")

    started_at = datetime.now(timezone.utc)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    run_id = f"{timestamp}-{uuid4().hex[:8]}"
    run_dir = results_root / task / experiment / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    _write_metadata(
        run_dir / "metadata.json",
        {
            "schema_version": 1,
            "run_id": run_id,
            "task": task,
            "experiment": experiment,
            "runner": runner,
            "fingerprint": fingerprint,
            "loss": loss,
            "folds": list(folds),
            "settings": settings,
            "git": _git_metadata(repo_root),
            "status": "running",
            "started_at": started_at.isoformat(),
            "completed_at": None,
        },
    )
    return run_dir


def fold_dir(run_dir: Path, fold: int) -> Path:
    """Create and return the directory for one fold."""
    if fold < 0:
        raise ValueError(f"Fold number must be nonnegative: {fold}")

    directory = run_dir / f"fold{fold}"
    directory.mkdir(exist_ok=True)
    return directory


def finish_run(run_dir: Path, metrics: pd.DataFrame, summary: pd.DataFrame
               ) -> None:
    """Write aggregate CSVs and mark the run complete once both are saved."""
    metadata_path = run_dir / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    metrics.to_csv(run_dir / "all_fold_metrics.csv", index=False)
    summary.to_csv(run_dir / "summary.csv", index=False)

    metadata["status"] = "completed"
    metadata["completed_at"] = datetime.now(timezone.utc).isoformat()
    _write_metadata(metadata_path, metadata)
