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
WANDB_NAME = re.compile(r"\bwandb\b|\bWandb\w*")
WANDB_TEXT = re.compile(r"wandb", re.IGNORECASE)
REQUIREMENT_LINE = re.compile(r"^[^#]*\bwandb\b", re.IGNORECASE)

# Never walked: vendored code, virtual environments and caches.
SKIPPED_DIRECTORIES = frozenset(
    {"__pycache__", "node_modules", "venv", "site-packages", ".git", ".venv", ".tox"}
)
# Dataset trees are skipped unless they are Python packages (``data/`` holds one).
DATA_DIRECTORIES = frozenset({"data", "datasets"})
# Prose and reference lists that may name W&B; configuration and code may not.
NON_CONFIG_DIRECTORIES = frozenset({"docs", "reference"})


def _walked(here: Path, name: str, top_level: bool, skip: frozenset[str]) -> bool:
    if name in SKIPPED_DIRECTORIES or name.endswith("_cache"):
        return False
    if top_level and name in skip:
        return False
    if name in DATA_DIRECTORIES:
        return (here / name / "__init__.py").is_file()
    return True


def _walk(skip_top_level: frozenset[str] = frozenset()) -> Iterator[Path]:
    """Yield every file under the repository, skipping unwanted directories."""
    for directory, subdirectories, files in os.walk(REPO_ROOT):
        here = Path(directory)
        top_level = here == REPO_ROOT
        subdirectories[:] = sorted(
            name
            for name in subdirectories
            if _walked(here, name, top_level, skip_top_level)
        )
        for name in sorted(files):
            yield here / name


def _relative(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _yaml_strings(node: object) -> list[str]:
    """Return every mapping key and string value in a parsed YAML document."""
    strings: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            strings.append(str(key))
            strings.extend(_yaml_strings(value))
    elif isinstance(node, list):
        for item in node:
            strings.extend(_yaml_strings(item))
    elif isinstance(node, str):
        strings.append(node)
    return strings


def _yaml_wandb_hits(text: str) -> list[str]:
    """Return the keys and values that name wandb, in every YAML document.

    Text that does not parse is matched as raw text instead, so a template or an
    unusual tag can never hide a mention or crash the check.
    """
    try:
        strings = [
            string
            for document in yaml.safe_load_all(text)
            for string in _yaml_strings(document)
        ]
    except yaml.YAMLError:
        return [line.strip() for line in text.splitlines() if WANDB_TEXT.search(line)]
    return [string for string in strings if WANDB_TEXT.search(string)]


def _imports_wandb(source: str) -> bool:
    """Return True when the Python source imports wandb or WandbLogger.

    Parsed with ``ast`` so ``import os, wandb``, multi-line imports and imports
    inside functions are all seen. A file that does not parse falls back to
    matching every line that starts an import statement.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return bool(
            re.search(r"^\s*(?:import|from)\s[^#\n]*\bwandb\b", source, re.MULTILINE)
            or re.search(r"\bWandb\w*", source)
        )
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and node.args:
            argument = node.args[0]
            callee = ast.unparse(node.func)
            if (
                callee.endswith(("import_module", "__import__"))
                and isinstance(argument, ast.Constant)
                and isinstance(argument.value, str)
                and WANDB_NAME.search(argument.value)
            ):
                return True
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
        if "requirements" in path.name and path.suffix == ".txt"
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
    offending = [
        f"{_relative(path)}: {hit}"
        for path in paths
        for hit in _yaml_wandb_hits(path.read_text(encoding="utf-8", errors="replace"))
    ]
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


def test_yaml_scanner_sees_keys_values_documents_and_bad_yaml() -> None:
    assert _yaml_wandb_hits("a: 1\n---\nwandb: {mode: online}\n") == ["wandb"]
    assert _yaml_wandb_hits("logger: wandb\n") == ["wandb"]
    assert _yaml_wandb_hits("loggers: [tensorboard, WandbLogger]\n") == ["WandbLogger"]
    assert _yaml_wandb_hits("a: {{ wandb }}\n:\t bad: [\n") != []
    assert _yaml_wandb_hits("a: 1\nb: [x]\n") == []


def test_import_detector_sees_every_import_shape() -> None:
    assert _imports_wandb("import wandb\n")
    assert _imports_wandb("import os, wandb\n")
    assert _imports_wandb("import wandb as wb\n")
    assert _imports_wandb("from wandb.sdk import init\n")
    assert _imports_wandb("from pytorch_lightning.loggers import WandbLogger\n")
    assert _imports_wandb("def f():\n    import wandb\n")
    assert _imports_wandb("from x import (\n    a,\n    WandbLogger,\n)\n")
    assert _imports_wandb("import wandb ->\n")  # unparseable: fallback
    assert _imports_wandb("from x import WandbCallback\n")
    assert _imports_wandb("import importlib\nimportlib.import_module('wandb')\n")
    assert _imports_wandb("__import__('wandb')\n")
    assert _imports_wandb("from x import (\n    WandbLogger,\n  ->\n")
    assert not _imports_wandb("import os\nx = 'wandb'\n# import wandb\n")
    assert not _imports_wandb("import wandbish\n")
