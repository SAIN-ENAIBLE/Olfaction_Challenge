"""Load the training settings for each task."""

from functools import cache
from pathlib import Path

import yaml


CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


@cache
def load_training_config(task: str) -> dict:
    path = CONFIG_DIR / f"{task}.yaml"
    with path.open(encoding="utf-8") as stream:
        settings = yaml.safe_load(stream)
    if not isinstance(settings, dict):
        raise ValueError(f"{path}: expected a mapping of training settings")
    return settings
