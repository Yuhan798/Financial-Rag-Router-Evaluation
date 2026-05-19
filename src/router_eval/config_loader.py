"""Load model configs and evaluation test cases."""

import json
from pathlib import Path
from typing import Any, Dict, List, Union

import yaml

from .constants import BASE_DIR

PathLike = Union[str, Path]


def resolve_path(path: PathLike) -> Path:
    """Resolve a path relative to project root when it is not absolute."""
    path = Path(path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


def load_model_configs(config_path: PathLike = "model_config.yaml") -> List[Dict[str, Any]]:
    config_file = resolve_path(config_path)
    with open(config_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config["models"]


def load_test_cases(test_path: PathLike = "test_cases.json") -> List[Dict[str, Any]]:
    test_file = resolve_path(test_path)
    if not test_file.exists():
        # Backward-compatible fallback name.
        test_file = BASE_DIR / "test_cases_improved.json"
    with open(test_file, "r", encoding="utf-8") as f:
        return json.load(f)
