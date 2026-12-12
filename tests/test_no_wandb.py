"""The Weights & Biases scaffold stays removed.

The scaffold uploaded runs online with ``save_code: true`` when enabled, and no
training entry point used it. These checks keep it from coming back by accident.
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _yaml_keys(node: object) -> list[str]:
    """Return every mapping key in a parsed YAML document, at any depth."""
    keys: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            keys.append(str(key))
            keys.extend(_yaml_keys(value))
    elif isinstance(node, list):
        for item in node:
            keys.extend(_yaml_keys(item))
    return keys


def test_requirements_have_no_wandb_line() -> None:
    lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirement = re.compile(r"^\s*wandb\b", re.IGNORECASE)
    offending = [line for line in lines if requirement.match(line)]
    assert offending == [], f"requirements.txt still requires wandb: {offending}"


def test_configs_have_no_wandb_key_or_use_wandb_true() -> None:
    offending: list[str] = []
    for path in sorted((REPO_ROOT / "configs").glob("*.yaml")):
        document = yaml.safe_load(path.read_text(encoding="utf-8"))
        for key in _yaml_keys(document):
            if key.lower() == "wandb" or key.lower() == "use_wandb":
                offending.append(f"{path.name}: {key}")
        if re.search(r"use_wandb\s*:\s*true", path.read_text(encoding="utf-8")):
            offending.append(f"{path.name}: use_wandb: true")
    assert offending == [], f"configs still carry W&B settings: {offending}"


def test_experiment_tracking_module_is_absent() -> None:
    assert not (REPO_ROOT / "utils" / "experiment_tracking.py").exists()
