"""Shadow evaluation: may a candidate grounding model replace the baseline?

While the baseline serves, every grounding call is logged. This module asks the
candidate the same questions and compares the two models, one domain
(``target_process``) at a time.

Inputs
------
``project.vga_shadow_samples`` holds the logged calls:

- ``image_sha``: lowercase SHA-256 of the PNG bytes
- ``image_path``: path of the screenshot on the host that logged the call
- ``prompt``: natural-language element description
- ``model_used``: the model that answered
- ``predicted_bbox``: its answer, ``{"x":..,"y":..,"w":..,"h":..}`` in pixels
- ``target_process``, ``created_at``

``corrections.jsonl`` holds the boxes people corrected or confirmed, and is the
only source of right answers. The two are joined on the exact
``(image_sha, prompt)``. Each key counts once, through its newest logged call.

What is measured
----------------
- On a corrected row the right answer is known, so both models get an accuracy:
  a hit is a point within 5% of a screen side from the centre of the corrected
  box.
- On an uncorrected row it is not known, so only ``agreement`` is measured: how
  often the candidate points where the baseline did. A disagreement may be a fix
  or a new fault, and nothing in the data tells them apart. Some of them are
  listed in the report, so that a person can correct them.
- A row the candidate was trained on counts in neither. It would
  measure what the model memorised.

Gate rule
---------
Corrected rows may over-represent the baseline's errors, and then accuracy on
them alone favours almost any candidate. A domain therefore passes only when, with at
least ``min_samples`` corrected and as many uncorrected rows,

- the candidate's accuracy is at least 5 points above the baseline's, and
- agreement is at least ``min_agreement`` percent.

With fewer rows the domain is ``not_enough_evidence``. Domains are never pooled:
the gate passes only when every domain passes. A domain that has corrections but
no logged call in the window cannot be measured. It does not stop the gate, since
an application nobody uses should not block every model, but the report names it
in ``unmeasured_domains``.

An evaluation that could not be carried out raises :class:`ShadowEvalError`. It
never looks like a failed gate.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from fractions import Fraction
from pathlib import Path, PureWindowsPath
from types import ModuleType
from typing import Any, Literal

from qontinui_train.evaluation.external_app_splits.loader import (
    is_box,
    load_corrected_boxes,
    read_json_objects,
    resolve_corrections_dir,
)
from qontinui_train.vlm_sample import element_description

logger = logging.getLogger(__name__)

# How far above the baseline's accuracy the candidate must be, in points.
_SHIP_GATE_DELTA_PP = 5
DEFAULT_MIN_AGREEMENT = 95.0
DEFAULT_MIN_SAMPLES = 20

_MAX_LISTED_DISAGREEMENTS = 20

Gate = Literal["passed", "failed", "not_enough_evidence"]

EXIT_PASSED = 0
EXIT_FAILED = 1
EXIT_NOT_MEASURED = 2
EXIT_NOT_ENOUGH_EVIDENCE = 3

_EXIT_CODES: dict[Gate, int] = {
    "passed": EXIT_PASSED,
    "failed": EXIT_FAILED,
    "not_enough_evidence": EXIT_NOT_ENOUGH_EVIDENCE,
}


class ShadowEvalError(RuntimeError):
    """The evaluation could not be carried out, so it says nothing of the model."""


@dataclass
class DomainResult:
    """Outcome for one ``target_process``.

    Accuracies and ``agreement`` are fractions, ``delta_pp`` is in percentage
    points. Each is ``None`` when no row lies under it.
    """

    corrected_samples: int
    uncorrected_samples: int
    # Rows left out of every ratio, by reason.
    trained_on_samples: int
    unreadable_images: int
    malformed_rows: int
    baseline_acc: float | None
    candidate_acc: float | None
    delta_pp: float | None
    agreement: float | None
    regression: bool
    gate: Gate
    gate_failures: list[str] = field(default_factory=list)
    # Uncorrected rows where the models disagree, newest first, as
    # {"image_sha", "prompt"}. At most _MAX_LISTED_DISAGREEMENTS.
    disagreements: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ShadowEvalReport:
    """Top-level result of a shadow-eval run."""

    candidate_model: str
    baseline_model: str
    per_domain_results: dict[str, DomainResult]
    gate_verdict: Gate
    # Domains with corrections but without a logged call this run looked at, sorted.
    unmeasured_domains: list[str] = field(default_factory=list)
    # Corrections whose key is not among the logged calls this run looked at.
    unmatched_corrections: int = 0
    # Lines and entries of the correction log that could not be used.
    malformed_corrections: int = 0
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    ended_at: datetime | None = None

    @property
    def overall_gate_pass(self) -> bool:
        return self.gate_verdict == "passed"

    @property
    def total_samples(self) -> int:
        """Rows that count in some ratio, over all domains."""
        return sum(
            r.corrected_samples + r.uncorrected_samples
            for r in self.per_domain_results.values()
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_model": self.candidate_model,
            "baseline_model": self.baseline_model,
            "overall_gate_pass": self.overall_gate_pass,
            "gate_verdict": self.gate_verdict,
            "total_samples": self.total_samples,
            "unmeasured_domains": self.unmeasured_domains,
            "unmatched_corrections": self.unmatched_corrections,
            "malformed_corrections": self.malformed_corrections,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "per_domain_results": {
                domain: asdict(r) for domain, r in self.per_domain_results.items()
            },
        }


# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------


def _import(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError as exc:
        raise ShadowEvalError(f"cannot import {name}: {exc}") from exc


def _grounding_eval() -> ModuleType:
    """Import ``evaluation/grounding_eval.py``, which is outside this package."""
    evaluation_dir = str(Path(__file__).resolve().parents[2] / "evaluation")
    if evaluation_dir not in sys.path:
        sys.path.insert(0, evaluation_dir)
    return _import("grounding_eval")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

_COLUMNS = ("image_sha", "image_path", "prompt", "predicted_bbox", "target_process")


def _query_shadow_samples(
    pg_url: str,
    baseline_model: str,
    target_process: str | None,
    since: datetime,
    limit: int,
    corrected_keys: set[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Return the newest row of each key, newest first.

    Every key with a correction is returned, and in each domain the ``limit``
    newest keys without one. That choice is made here rather than in SQL because
    the corrections are in a file; rows are streamed, so the ones it drops are
    never held.
    """
    psycopg = _import("psycopg")

    columns = ", ".join(_COLUMNS)
    where = "model_used = %(baseline)s AND created_at >= %(since)s"
    params: dict[str, Any] = {"baseline": baseline_model, "since": since}
    if target_process is not None:
        where += " AND target_process = %(target_process)s"
        params["target_process"] = target_process
    sql = f"""
        SELECT {columns} FROM (
            SELECT DISTINCT ON (image_sha, prompt) {columns}, created_at, id
            FROM project.vga_shadow_samples
            WHERE {where}
            ORDER BY image_sha, prompt, created_at DESC, id DESC
        ) AS newest
        ORDER BY created_at DESC, id DESC
    """

    rows: list[dict[str, Any]] = []
    uncorrected: dict[str, int] = {}
    try:
        # A named cursor stays on the server and sends the rows in batches.
        with (
            psycopg.connect(pg_url) as conn,
            conn.cursor(name="shadow_samples") as cur,
        ):
            cur.execute(sql, params)
            for values in cur:
                row = dict(zip(_COLUMNS, values, strict=True))
                if (row["image_sha"], row["prompt"]) not in corrected_keys:
                    domain = row["target_process"]
                    if uncorrected.get(domain, 0) >= limit:
                        continue
                    uncorrected[domain] = uncorrected.get(domain, 0) + 1
                rows.append(row)
    except Exception as exc:
        raise ShadowEvalError(f"cannot read the shadow samples: {exc}") from exc
    return rows


def _image_stem(path: str | Path) -> str:
    """Return the file name without its extension, for either path separator."""
    return PureWindowsPath(path).stem.lower()


@dataclass
class _TrainedOn:
    """What the candidate saw, as ``(image, element description)`` pairs."""

    by_path: set[tuple[Path, str]] = field(default_factory=set)
    by_stem: set[tuple[str, str]] = field(default_factory=set)

    def covers(self, image_sha: str, prompt: str, image_paths: set[str]) -> bool:
        """Whether the candidate saw this prompt on this image.

        The training image may be a copy elsewhere, so a file named after the
        screenshot's SHA matches too. The corrections export names its redacted
        images so, with the SHA of the original.
        """
        return (image_sha.lower(), prompt) in self.by_stem or any(
            (Path(path).resolve(), prompt) in self.by_path for path in image_paths
        )


def _load_trained_on(files: Sequence[Path], grounding_eval: ModuleType) -> _TrainedOn:
    """Read what the candidate was trained on.

    A line that cannot be understood raises: skipping it could let a row the
    candidate has already seen count as evidence. So do files that hold no
    sample between them; one empty file among others is fine.
    """
    seen = _TrainedOn()
    for file in files:
        try:
            samples, malformed = read_json_objects(file)
        except OSError as exc:
            raise ShadowEvalError(f"cannot read training file {file}: {exc}") from exc
        if malformed:
            raise ShadowEvalError(
                f"training file {file} has {malformed} line(s) that are not JSON objects"
            )
        for sample in samples:
            if not isinstance(sample.get("messages"), list):
                raise ShadowEvalError(
                    f"training file {file} has a line without a 'messages' list"
                )
            try:
                image_path = grounding_eval.parse_image_path(sample)
                text = grounding_eval.parse_prompt_text(sample)
            except (AttributeError, TypeError) as exc:
                raise ShadowEvalError(
                    f"training file {file} has an unreadable sample: {exc}"
                ) from exc
            if image_path is None or not text:
                raise ShadowEvalError(
                    f"training file {file} has a sample without a local image "
                    "or without a prompt"
                )
            prompt = element_description(text)
            seen.by_path.add((image_path.resolve(), prompt))
            seen.by_stem.add((_image_stem(image_path), prompt))
    if files and not seen.by_path:
        names = ", ".join(str(file) for file in files)
        raise ShadowEvalError(f"no training sample in {names}")
    return seen


def _image_dims(image_path: str) -> tuple[int, int] | None:
    """Return the image's width and height, or ``None`` if it cannot be decoded."""
    from PIL import Image

    try:
        with Image.open(image_path) as im:
            im.load()  # open() reads only the header
            return im.size
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        logger.warning("Cannot open image %s: %s", image_path, exc)
        return None


# ---------------------------------------------------------------------------
# Scoring one row
# ---------------------------------------------------------------------------


def _predict(
    sample: dict[str, Any], model_name: str, api_base: str
) -> tuple[float, float] | None:
    """Ask the model about one logged call.

    Returns its ``(x, y)`` point in 0-to-1000 coordinates, or ``None`` when the
    answer holds no readable point. No answer at all raises.
    """
    grounding_eval = _grounding_eval()

    vlm_sample = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "image": Path(sample["image_path"]).resolve().as_uri(),
                    },
                    {
                        "type": "text",
                        "text": (
                            "Locate the following element in the screenshot "
                            "and output its position as <point>x y</point> "
                            "where x and y are integers between 0 and 1000 "
                            "(normalized coordinates).\n\n"
                            f"Element: {sample['prompt']}"
                        ),
                    },
                ],
            }
        ]
    }

    try:
        raw = grounding_eval.run_model_inference(vlm_sample, model_name, api_base)
    except Exception as exc:
        raise ShadowEvalError(f"cannot query model {model_name}: {exc}") from exc
    if raw is None:
        raise ShadowEvalError(f"model {model_name} at {api_base} gave no answer")
    point: tuple[float, float] | None = grounding_eval.parse_point(raw)
    return point


def _bbox_center_normalized(
    bbox: dict[str, Any], image_w: int, image_h: int
) -> tuple[float, float]:
    cx_px = bbox["x"] + bbox["w"] / 2.0
    cy_px = bbox["y"] + bbox["h"] / 2.0
    return (cx_px / image_w * 1000.0, cy_px / image_h * 1000.0)


def _within_tolerance(
    pred: tuple[float, float] | None,
    target: tuple[float, float],
    tolerance_normalized: float = 50.0,
) -> bool:
    """Hit within `tolerance_normalized` units of the 0–1000 normalized grid.

    50 units ≈ 5% of the frame. Matches the default tolerance in
    ``grounding_eval`` once re-scaled to 0–1000.
    """
    if pred is None:
        return False
    dx = pred[0] - target[0]
    dy = pred[1] - target[1]
    dist: float = (dx * dx + dy * dy) ** 0.5
    return dist <= tolerance_normalized


# ---------------------------------------------------------------------------
# Scoring one domain
# ---------------------------------------------------------------------------


@dataclass
class _Counts:
    """Row counts for one domain."""

    corrected: int = 0
    baseline_correct: int = 0
    candidate_correct: int = 0
    uncorrected: int = 0
    agreeing: int = 0
    trained_on: int = 0
    unreadable: int = 0
    malformed: int = 0
    disagreements: list[dict[str, str]] = field(default_factory=list)


def _ratio(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _gate(
    counts: _Counts, min_agreement: float, min_samples: int
) -> tuple[Gate, list[str]]:
    """Decide one domain's gate, with a reason for everything that stopped it."""
    short = [
        f"only {n} {kind} rows, {min_samples} needed"
        for kind, n in (
            ("corrected", counts.corrected),
            ("uncorrected", counts.uncorrected),
        )
        if n < min_samples
    ]
    if short:
        return "not_enough_evidence", short

    failures: list[str] = []
    # Counts are compared, not ratios: 7/20 - 6/20 is below 0.05 in floats.
    gained = counts.candidate_correct - counts.baseline_correct
    if 100 * gained < _SHIP_GATE_DELTA_PP * counts.corrected:
        failures.append(
            f"accuracy on corrected rows: candidate {counts.candidate_correct}, "
            f"baseline {counts.baseline_correct} of {counts.corrected}, "
            f"+{_SHIP_GATE_DELTA_PP} points needed"
        )
    # The floor as written in decimal: 64.4 is not exact as a float.
    if 100 * counts.agreeing < Fraction(str(min_agreement)) * counts.uncorrected:
        failures.append(
            f"agreement on uncorrected rows: {counts.agreeing} of "
            f"{counts.uncorrected}, {min_agreement:g}% needed"
        )
    return ("failed" if failures else "passed"), failures


def _domain_result(
    counts: _Counts, min_agreement: float, min_samples: int
) -> DomainResult:
    gate, gate_failures = _gate(counts, min_agreement, min_samples)
    gained = counts.candidate_correct - counts.baseline_correct
    return DomainResult(
        corrected_samples=counts.corrected,
        uncorrected_samples=counts.uncorrected,
        trained_on_samples=counts.trained_on,
        unreadable_images=counts.unreadable,
        malformed_rows=counts.malformed,
        baseline_acc=_ratio(counts.baseline_correct, counts.corrected),
        candidate_acc=_ratio(counts.candidate_correct, counts.corrected),
        delta_pp=_ratio(100 * gained, counts.corrected),
        agreement=_ratio(counts.agreeing, counts.uncorrected),
        regression=gained < 0,
        gate=gate,
        gate_failures=gate_failures,
        disagreements=counts.disagreements,
    )


def _verdict(results: dict[str, DomainResult]) -> Gate:
    gates = {r.gate for r in results.values()}
    if "failed" in gates:
        return "failed"
    if "not_enough_evidence" in gates or not gates:
        return "not_enough_evidence"
    return "passed"


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def run_shadow_eval(
    pg_url: str,
    candidate_model: str,
    baseline_model: str = "qontinui-grounding-v5",
    api_base: str = "http://localhost:5800/v1",
    target_process: str | None = None,
    limit: int = 500,
    since: datetime | None = None,
    corrections_dir: Path | None = None,
    *,
    trained_on: Sequence[Path],
    min_agreement: float = DEFAULT_MIN_AGREEMENT,
    min_samples: int = DEFAULT_MIN_SAMPLES,
) -> ShadowEvalReport:
    """Run the shadow eval and return its report.

    Args:
        pg_url: Postgres connection string of the database that holds
            ``project.vga_shadow_samples``.
        candidate_model: model name being considered for production.
        baseline_model: model name currently shipping.
        api_base: OpenAI-compatible base URL (llama-swap @ 5800).
        target_process: optional filter — only eval one domain.
        limit: max number of uncorrected rows per domain, newest first. It is
            not shared between domains, so a busy one cannot push another out of
            the report. Corrected rows are not limited.
        since: only consider rows created after this time; default is
            30 days back.
        corrections_dir: directory that holds ``corrections.jsonl``; default is
            :func:`resolve_corrections_dir`.
        trained_on: the VLM-SFT JSONL files the candidate was trained or
            validated on. Pass an empty list if it saw no corrections; files
            that hold no sample between them are an error.
        min_agreement: agreement needed on uncorrected rows, in percent.
        min_samples: corrected rows, and uncorrected rows, needed per domain.

    Raises:
        ShadowEvalError: the evaluation could not be carried out.
        ValueError: ``limit``, ``min_agreement`` or ``min_samples`` is out of
            range.
    """
    if limit < 1:
        raise ValueError(f"limit must be at least 1, not {limit}")
    if not 0 <= min_agreement <= 100:
        raise ValueError(f"min_agreement must be 0 to 100, not {min_agreement}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be at least 1, not {min_samples}")

    started_at = datetime.now(UTC)
    if since is None:
        since = started_at - timedelta(days=30)
    if corrections_dir is None:
        corrections_dir = resolve_corrections_dir()

    _import("PIL.Image")
    _import("openai")
    grounding_eval = _grounding_eval()
    try:
        corrections = load_corrected_boxes(corrections_dir)
    except OSError as exc:
        raise ShadowEvalError(f"cannot read the correction log: {exc}") from exc
    trained = _load_trained_on(trained_on, grounding_eval)
    rows = _query_shadow_samples(
        pg_url=pg_url,
        baseline_model=baseline_model,
        target_process=target_process,
        since=since,
        limit=limit,
        corrected_keys=set(corrections.latest),
    )

    domains: dict[str, _Counts] = {}
    matched = 0
    for row in rows:
        counts = domains.setdefault(row["target_process"], _Counts())
        key = (row["image_sha"], row["prompt"])
        correction = corrections.latest.get(key)

        if correction is not None:
            matched += 1
        # Also without a correction: the export may have used one that is malformed
        # here.
        paths = {row["image_path"]} | corrections.image_paths.get(key, set())
        if trained.covers(*key, paths):
            counts.trained_on += 1
            continue

        if not is_box(row["predicted_bbox"]):
            counts.malformed += 1
            continue
        dims = _image_dims(row["image_path"])
        if dims is None:
            counts.unreadable += 1
            continue

        baseline_point = _bbox_center_normalized(row["predicted_bbox"], *dims)
        candidate_point = _predict(row, candidate_model, api_base)

        if correction is not None:
            truth = _bbox_center_normalized(correction["corrected_bbox"], *dims)
            counts.corrected += 1
            counts.baseline_correct += _within_tolerance(baseline_point, truth)
            counts.candidate_correct += _within_tolerance(candidate_point, truth)
        else:
            counts.uncorrected += 1
            if _within_tolerance(candidate_point, baseline_point):
                counts.agreeing += 1
            elif len(counts.disagreements) < _MAX_LISTED_DISAGREEMENTS:
                counts.disagreements.append(
                    {"image_sha": row["image_sha"], "prompt": row["prompt"]}
                )

    results = {
        domain: _domain_result(counts, min_agreement, min_samples)
        for domain, counts in domains.items()
    }
    corrected_domains = {
        domain
        for entry in corrections.latest.values()
        if isinstance(domain := entry.get("target_process"), str)
        and target_process in (None, domain)
    }
    report = ShadowEvalReport(
        candidate_model=candidate_model,
        baseline_model=baseline_model,
        per_domain_results=results,
        gate_verdict=_verdict(results),
        unmeasured_domains=sorted(corrected_domains - results.keys()),
        unmatched_corrections=len(corrections.latest) - matched,
        malformed_corrections=corrections.malformed,
        started_at=started_at,
        ended_at=datetime.now(UTC),
    )

    logger.info(
        "shadow_eval: candidate=%s baseline=%s domains=%d gate=%s",
        candidate_model,
        baseline_model,
        len(results),
        report.gate_verdict,
    )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser():  # type: ignore[no-untyped-def]
    import argparse

    parser = argparse.ArgumentParser(
        description="Decide whether a candidate grounding model may ship.",
        epilog=(
            "Exit codes: 0 the gate passed, 1 it failed, 2 the evaluation could "
            "not be carried out, 3 not enough evidence."
        ),
    )
    parser.add_argument("--pg-url", required=True)
    parser.add_argument("--candidate-model", required=True)
    parser.add_argument("--baseline-model", default="qontinui-grounding-v5")
    parser.add_argument("--api-base", default="http://localhost:5800/v1")
    parser.add_argument("--target-process", default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=500,
        help=(
            "max number of uncorrected rows per domain, newest first; corrected "
            "rows are not limited (default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--corrections-dir",
        type=Path,
        default=None,
        help=(
            "directory that holds corrections.jsonl (default: "
            "$QONTINUI_VGA_CORRECTIONS_DIR, else datasets/vga-corrections)"
        ),
    )
    parser.add_argument(
        "--min-agreement",
        type=float,
        default=DEFAULT_MIN_AGREEMENT,
        metavar="PERCENT",
        help="agreement needed on uncorrected rows (default: %(default)g)",
    )
    parser.add_argument(
        "--min-samples",
        type=int,
        default=DEFAULT_MIN_SAMPLES,
        help=(
            "corrected rows, and uncorrected rows, needed per domain "
            "(default: %(default)s)"
        ),
    )
    training = parser.add_mutually_exclusive_group(required=True)
    training.add_argument(
        "--trained-on",
        type=Path,
        action="append",
        metavar="FILE",
        help=(
            "a JSONL file the candidate was trained or validated on, whose "
            "corrections then do not count; repeat for each file"
        ),
    )
    training.add_argument(
        "--not-trained-on-corrections",
        action="store_true",
        help="state that the candidate saw no corrections in training",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )
    return parser


def _print_report(report: ShadowEvalReport) -> None:
    try:
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True), flush=True)
    except OSError:
        # Python flushes stdout again at exit and would exit 120 if that fails.
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        os.close(devnull)
        raise


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(levelname)s %(name)s - %(message)s",
    )

    try:
        report = run_shadow_eval(
            pg_url=args.pg_url,
            candidate_model=args.candidate_model,
            baseline_model=args.baseline_model,
            api_base=args.api_base,
            target_process=args.target_process,
            limit=args.limit,
            corrections_dir=args.corrections_dir,
            trained_on=args.trained_on or [],
            min_agreement=args.min_agreement,
            min_samples=args.min_samples,
        )
        _print_report(report)
    except (ShadowEvalError, ValueError) as exc:
        logger.error("shadow_eval: not measured: %s", exc)
        return EXIT_NOT_MEASURED
    except Exception:
        # An uncaught exception would exit 1, which means "the gate failed".
        logger.exception("shadow_eval: not measured")
        return EXIT_NOT_MEASURED

    return _EXIT_CODES[report.gate_verdict]


if __name__ == "__main__":
    sys.exit(main())
