"""The Weights & Biases scaffold stays removed.

The scaffold uploaded runs online with ``save_code: true`` when enabled, and no
training entry point used it. These checks keep it from coming back by accident.
They read repository files only, so they run in a plain ``git archive`` export.
"""

from __future__ import annotations

import ast
import os
import re
from collections.abc import Iterator
from pathlib import Path

import yaml  # type: ignore[import-untyped]

REPO_ROOT = Path(__file__).resolve().parent.parent
WANDB_NAME = re.compile(r"\bwandb\b|WandbLogger")
REQUIREMENT_LINE = re.compile(r"^\s*wandb\b", re.IGNORECASE)
IMPORT_LINE = re.compile(r"^\s*(?:import|from)\s")

# Never walked: dataset trees, vendored code and caches. Directories whose name
# starts with a dot (``.git``, ``.venv``, ``.mypy_cache``) are never walked either.
SKIPPED_DIRECTORIES = frozenset(
    {"__pycache__", "node_modules", "venv", "site-packages", "data", "datasets"}
)
# Prose and reference lists that may name W&B; configuration and code may not.
NON_CONFIG_DIRECTORIES = frozenset({"docs", "reference"})


def _walk(skip_top_level: frozenset[str] = frozenset()) -> Iterator[Path]:
    """Yield every file under the repository, skipping unwanted directories."""
    for directory, subdirectories, files in os.walk(REPO_ROOT):
        here = Path(directory)
        top_level = here == REPO_ROOT
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if not name.startswith(".")
            and name not in SKIPPED_DIRECTORIES
            and not (top_level and name in skip_top_level)
        )
        for name in sorted(files):
            yield here / name


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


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


def _imports_wandb(source: str) -> bool:
    """Return True when the Python source imports wandb or WandbLogger.

    Parsed with ``ast`` so ``import os, wandb``, multi-line imports and imports
    inside functions are all seen. A file that does not parse falls back to
    matching every line that starts an import statement.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return any(
            IMPORT_LINE.match(line) and WANDB_NAME.search(line)
            for line in source.splitlines()
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or "", *(alias.name for alias in node.names)]
        else:
            continue
        if any(WANDB_NAME.search(name) for name in names):
            return True
    return False


def test_requirements_files_have_no_wandb_line() -> None:
    paths = [
        path
        for path in _walk()
        if path.name.startswith("requirements") and path.suffix == ".txt"
    ]
    assert REPO_ROOT / "requirements.txt" in paths, "requirements.txt was not found"
    offending = [
        f"{_relative(path)}: {line.strip()}"
        for path in paths
        for line in path.read_text(encoding="utf-8").splitlines()
        if REQUIREMENT_LINE.match(line)
    ]
    assert offending == [], f"requirements files still require wandb: {offending}"


def test_pyproject_does_not_mention_wandb() -> None:
    text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert not re.search(r"\bwandb\b", text, re.IGNORECASE), (
        "pyproject.toml mentions wandb"
    )


def test_yaml_files_have_no_wandb_key() -> None:
    paths = [
        path
        for path in _walk(skip_top_level=NON_CONFIG_DIRECTORIES)
        if path.suffix in {".yaml", ".yml"}
    ]
    assert paths, "found no YAML file, so this check would read nothing"
    offending: list[str] = []
    for path in paths:
        documents = yaml.safe_load_all(path.read_text(encoding="utf-8"))
        for document in documents:
            offending.extend(
                f"{_relative(path)}: {key}"
                for key in _yaml_keys(document)
                if "wandb" in key.lower()
            )
    assert offending == [], f"YAML files still carry W&B settings: {offending}"


def test_experiment_tracking_module_is_absent() -> None:
    module = REPO_ROOT / "utils" / "experiment_tracking.py"
    assert not module.exists(), (
        "utils/experiment_tracking.py is back; the Weights & Biases scaffold "
        "was removed on purpose (small-defects plan, Phase 3)"
    )


def test_no_python_source_imports_wandb() -> None:
    sources = [path for path in _walk() if path.suffix == ".py"]
    assert sources, "found no Python file to read, so this check would read nothing"
    offending = [
        _relative(path)
        for path in sources
        if _imports_wandb(path.read_text(encoding="utf-8", errors="replace"))
    ]
    assert offending == [], f"these files import wandb: {offending}"


def test_import_detector_sees_every_import_shape() -> None:
    assert _imports_wandb("import wandb\n")
    assert _imports_wandb("import os, wandb\n")
    assert _imports_wandb("import wandb as wb\n")
    assert _imports_wandb("from wandb.sdk import init\n")
    assert _imports_wandb("from pytorch_lightning.loggers import WandbLogger\n")
    assert _imports_wandb("def f():\n    import wandb\n")
    assert _imports_wandb("from x import (\n    a,\n    WandbLogger,\n)\n")
    assert _imports_wandb("import wandb ->\n")  # unparseable: line fallback
    assert not _imports_wandb("import os\nx = 'wandb'\n# import wandb\n")
    assert not _imports_wandb("import wandbish\n")
