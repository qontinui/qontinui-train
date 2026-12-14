"""The Weights & Biases scaffold stays removed.

The scaffold uploaded runs online with ``save_code: true`` when enabled, and no
training entry point used it. These checks keep it from coming back by accident.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parent.parent
WANDB_IMPORT = re.compile(r"^\s*(?:import|from)\s+wandb\b", re.MULTILINE)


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


def _python_sources() -> list[Path]:
    """Return the Python files at the top level and inside packages.

    Below the top level, only directories holding an ``__init__.py`` are
    entered, so virtual environments, caches and dataset trees are never walked.
    """
    sources: list[Path] = []
    for directory, subdirectories, files in os.walk(REPO_ROOT):
        here = Path(directory)
        top_level = here == REPO_ROOT
        subdirectories[:] = [
            name
            for name in subdirectories
            if not name.startswith(".")
            and name != "__pycache__"
            and (top_level or (here / name / "__init__.py").is_file())
        ]
        sources.extend(here / name for name in files if name.endswith(".py"))
    return sources


def test_requirements_have_no_wandb_line() -> None:
    lines = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    requirement = re.compile(r"^\s*wandb\b", re.IGNORECASE)
    offending = [line for line in lines if requirement.match(line)]
    assert offending == [], f"requirements.txt still requires wandb: {offending}"


def test_pyproject_does_not_mention_wandb() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert not re.search(r"\bwandb\b", text, re.IGNORECASE), (
        "pyproject.toml mentions wandb"
    )


def test_configs_have_no_wandb_key_or_use_wandb_true() -> None:
    configs = REPO_ROOT / "configs"
    paths = sorted([*configs.glob("*.yaml"), *configs.glob("*.yml")])
    assert paths, "configs/ holds no YAML file, so this check would read nothing"
    offending: list[str] = []
    for path in paths:
        text = path.read_text(encoding="utf-8")
        for key in _yaml_keys(yaml.safe_load(text)):
            if "wandb" in key.lower():
                offending.append(f"{path.name}: {key}")
        if re.search(r"use_wandb\s*:\s*true", text):
            offending.append(f"{path.name}: use_wandb: true")
    assert offending == [], f"configs still carry W&B settings: {offending}"


def test_experiment_tracking_module_is_absent() -> None:
    assert not (REPO_ROOT / "utils" / "experiment_tracking.py").exists()


def test_no_python_source_imports_wandb() -> None:
    this_file = Path(__file__).resolve()
    sources = [path for path in _python_sources() if path.resolve() != this_file]
    assert sources, "found no Python file to read, so this check would read nothing"
    offending = [
        path.relative_to(REPO_ROOT).as_posix()
        for path in sources
        if WANDB_IMPORT.search(path.read_text(encoding="utf-8", errors="replace"))
    ]
    assert offending == [], f"these files import wandb: {offending}"
