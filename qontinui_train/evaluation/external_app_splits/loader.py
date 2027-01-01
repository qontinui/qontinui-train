"""Per-domain held-out test split loader.

Reads the VGA correction log at ``corrections_dir/corrections.jsonl``
and returns, for each ``target_process`` (domain), a list of evaluation
samples in the same shape that ``grounding_eval.load_test_samples``
produces — i.e. ``{"messages": [user, assistant]}`` dicts with a
``<point>x y</point>`` assistant turn.

Selection rule (plan §13 v6 retrain trigger)
--------------------------------------------
Only entries that meet ALL of:

1. ``source == "builder"`` (i.e. the user confirmed/corrected during
   state-machine building, not from a runtime drift event); OR
   ``test_reserved is True`` (explicitly marked for holdout).
2. ``private`` is False (or respected via ``include_private=True``).
3. Image file on disk.

The strict default filter is there so runtime-correction noise does not
leak into the held-out set. Runtime corrections are retraining fuel; the
held-out set is for measuring a model.

``load_corrected_boxes`` reads the same log without those filters. The shadow
evaluation uses it to look up the right answer for a logged prediction.
"""

from __future__ import annotations

import json
import logging
import math
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple, TypeGuard

logger = logging.getLogger(__name__)

_DEFAULT_CORRECTIONS_DIR = Path("datasets/vga-corrections")
_ENV_OVERRIDE = "QONTINUI_VGA_CORRECTIONS_DIR"
_JSONL_NAME = "corrections.jsonl"


def resolve_corrections_dir() -> Path:
    """Return the directory that holds the correction log.

    ``$QONTINUI_VGA_CORRECTIONS_DIR``, else ``datasets/vga-corrections`` under the
    working directory. The directory is not created.
    """
    env = os.environ.get(_ENV_OVERRIDE)
    return Path(env) if env else _DEFAULT_CORRECTIONS_DIR


@dataclass
class EvalSample:
    """VLM-SFT-shaped sample bundled with its originating domain.

    The ``messages`` field is what ``grounding_eval.evaluate_model``
    consumes. The other fields are attached for diagnostics — the eval
    loop ignores them.
    """

    messages: list[dict[str, Any]]
    target_process: str
    image_path: Path
    image_sha: str
    prompt: str

    def to_vlm_dict(self) -> dict[str, Any]:
        """Return the bare ``{"messages": [...]}`` dict the eval loop needs."""
        return {"messages": self.messages}


# ---------------------------------------------------------------------------
# Prompt + coordinate conversion — mirror the exporter exactly.
# ---------------------------------------------------------------------------

_GROUND_PROMPT_TEMPLATE = (
    "Locate the following element in the screenshot and output its "
    "position as <point>x y</point> where x and y are integers between "
    "0 and 1000 (normalized coordinates).\n\nElement: {prompt}"
)


def _read_image_dimensions(image_path: Path) -> tuple[int, int] | None:
    try:
        from PIL import Image  # type: ignore[import-not-found]
    except ImportError as exc:
        logger.error("Pillow required for image dimensions: %s", exc)
        return None

    try:
        with Image.open(image_path) as im:
            w, h = im.size
            return (int(w), int(h))
    except (OSError, ValueError) as exc:
        logger.warning("Cannot open image %s: %s", image_path, exc)
        return None


def _normalized_thousand(
    bbox: dict[str, Any], image_w: int, image_h: int
) -> tuple[int, int]:
    cx = bbox["x"] + bbox["w"] / 2.0
    cy = bbox["y"] + bbox["h"] / 2.0
    if image_w <= 0 or image_h <= 0:
        return 0, 0
    nx = int(round(cx / image_w * 1000))
    ny = int(round(cy / image_h * 1000))
    return max(0, min(1000, nx)), max(0, min(1000, ny))


def is_box(value: Any) -> TypeGuard[dict[str, Any]]:
    """Whether ``value`` is a dict with finite numbers for x, y, w and h."""
    if not isinstance(value, dict):
        return False
    for key in ("x", "y", "w", "h"):
        number = value.get(key)
        if isinstance(number, bool) or not isinstance(number, int | float):
            return False
        try:
            if not math.isfinite(number):
                return False
        except OverflowError:  # an integer too large for a float
            return False
    return True


def _entry_to_eval_sample(entry: dict[str, Any]) -> EvalSample | None:
    image_path_str = entry.get("image_path")
    prompt = entry.get("prompt")
    bbox = entry.get("corrected_bbox")
    target_process = entry.get("target_process")
    image_sha = entry.get("image_sha", "")

    if not (
        isinstance(image_path_str, str)
        and image_path_str
        and isinstance(prompt, str)
        and is_box(bbox)
        and isinstance(target_process, str)
    ):
        return None

    image_path = Path(image_path_str)
    if not image_path.exists():
        logger.warning("Image not found, skipping: %s", image_path)
        return None

    dims = _read_image_dimensions(image_path)
    if dims is None:
        return None
    image_w, image_h = dims
    nx, ny = _normalized_thousand(bbox, image_w, image_h)

    uri = image_path.resolve().as_uri()

    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": uri},
                {
                    "type": "text",
                    "text": _GROUND_PROMPT_TEMPLATE.format(prompt=prompt),
                },
            ],
        },
        {
            "role": "assistant",
            "content": f"<point>{nx} {ny}</point>",
        },
    ]

    return EvalSample(
        messages=messages,
        target_process=target_process,
        image_path=image_path,
        image_sha=str(image_sha),
        prompt=prompt,
    )


# ---------------------------------------------------------------------------
# Reading the correction log
# ---------------------------------------------------------------------------


def read_json_objects(jsonl: Path) -> tuple[list[dict[str, Any]], int]:
    """Return a JSONL file's objects in order, and how many lines were malformed.

    A malformed line is one that is not a JSON object. Blank lines are ignored.
    """
    entries: list[dict[str, Any]] = []
    malformed = 0
    # Bytes, so that one line with a broken encoding does not stop the read.
    with jsonl.open("rb") as f:
        for lineno, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
            except (ValueError, RecursionError) as exc:
                logger.warning("%s:%d: invalid JSON (%s)", jsonl, lineno, exc)
                malformed += 1
                continue
            if not isinstance(entry, dict):
                logger.warning("%s:%d: not a JSON object", jsonl, lineno)
                malformed += 1
                continue
            entries.append(entry)
    return entries, malformed


def _parse_ts(value: Any) -> datetime | None:
    """Parse an ISO 8601 timestamp. One without an offset is taken as UTC."""
    if not isinstance(value, str):
        return None
    try:
        ts = datetime.fromisoformat(value)
    except ValueError:
        return None
    return ts if ts.tzinfo is not None else ts.replace(tzinfo=UTC)


class CorrectedBoxes(NamedTuple):
    """The correction log by ``(image_sha, prompt)``."""

    latest: dict[tuple[str, str], dict[str, Any]]
    # Every image path the log gives for a key, from superseded and malformed
    # entries too: a training export may have used any of them.
    image_paths: dict[tuple[str, str], set[str]]
    # Lines and entries that could not be used.
    malformed: int


def load_corrected_boxes(corrections_dir: Path) -> CorrectedBoxes:
    """Return the latest correction for each ``(image_sha, prompt)``.

    Every ``source`` counts, and private entries are included: callers only
    compare against the boxes and copy nothing out of the log.

    The latest ``ts`` wins, and on a tie the later line. An entry without a
    usable key, ``ts`` or ``corrected_bbox`` is malformed, so an older valid one
    for the same key stands.

    Raises:
        OSError: the log is missing (``FileNotFoundError``) or unreadable.
    """
    corrections_jsonl = corrections_dir.resolve() / _JSONL_NAME
    entries, malformed = read_json_objects(corrections_jsonl)

    latest: dict[tuple[str, str], tuple[datetime, dict[str, Any]]] = {}
    image_paths: dict[tuple[str, str], set[str]] = {}
    for entry in entries:
        image_sha = entry.get("image_sha")
        prompt = entry.get("prompt")
        if not (
            isinstance(image_sha, str)
            and image_sha
            and isinstance(prompt, str)
            and prompt
        ):
            malformed += 1
            continue
        key = (image_sha, prompt)
        image_path = entry.get("image_path")
        if isinstance(image_path, str) and image_path:
            image_paths.setdefault(key, set()).add(image_path)

        ts = _parse_ts(entry.get("ts"))
        if ts is None or not is_box(entry.get("corrected_bbox")):
            malformed += 1
            continue
        if key not in latest or ts >= latest[key][0]:
            latest[key] = (ts, entry)
    return CorrectedBoxes(
        latest={key: entry for key, (_, entry) in latest.items()},
        image_paths=image_paths,
        malformed=malformed,
    )


# ---------------------------------------------------------------------------
# Public loader
# ---------------------------------------------------------------------------


def load_per_domain_splits(
    corrections_dir: Path,
    *,
    include_private: bool = False,
    sources: tuple[str, ...] | None = None,
) -> dict[str, list[EvalSample]]:
    """Load VGA corrections grouped by ``target_process``.

    Args:
        corrections_dir: Directory containing ``corrections.jsonl`` (the
            same dir ``CorrectionLogger`` writes to).
        include_private: Pass True to include entries flagged private.
            Default False.
        sources: Tuple of acceptable ``source`` values. Defaults to
            ``("builder",)`` — runtime corrections are excluded from the
            held-out set. Entries with ``test_reserved=true`` are
            always included regardless of source.

    Returns:
        Mapping ``{target_process: [EvalSample, ...]}``. Domains with
        zero eligible samples are omitted.
    """
    if sources is None:
        sources = ("builder",)

    corrections_jsonl = corrections_dir / _JSONL_NAME
    if not corrections_jsonl.exists():
        logger.warning("Correction log not found: %s", corrections_jsonl)
        return {}

    per_domain: dict[str, list[EvalSample]] = {}

    entries, _ = read_json_objects(corrections_jsonl)
    for entry in entries:
        # Privacy filter.
        if not include_private:
            if entry.get("private", True):
                continue
            ip = entry.get("image_path")
            if ip and Path(f"{ip}.private").exists():
                continue

        # Source / reservation filter.
        is_reserved = bool(entry.get("test_reserved", False))
        if not is_reserved and entry.get("source") not in sources:
            continue

        sample = _entry_to_eval_sample(entry)
        if sample is None:
            continue

        per_domain.setdefault(sample.target_process, []).append(sample)

    for domain, samples in per_domain.items():
        logger.info("external_app_splits: domain=%s samples=%d", domain, len(samples))
    return per_domain
