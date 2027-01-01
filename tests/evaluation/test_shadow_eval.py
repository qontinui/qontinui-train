"""The shadow evaluation: what counts as evidence, and when the gate passes.

The database is a fake ``psycopg`` and the model a fake ``openai``. Points are
given in the 0-to-1000 coordinates a model answers in; screenshots are not
square, so mixing up their sides moves a box.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import subprocess
import sys
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image
from qontinui.vga.prompts import GROUND_PROMPT_TEMPLATE

from qontinui_train.evaluation import shadow_eval
from qontinui_train.evaluation.shadow_eval import (
    DomainResult,
    ShadowEvalReport,
    run_shadow_eval,
)

NOW = datetime(2026, 12, 1, tzinfo=UTC)
RIGHT = (500, 500)
WRONG = (100, 100)
OTHER = (900, 900)
WIDTH, HEIGHT = 2000, 500


def _box(center: tuple[float, float]) -> dict[str, float]:
    """A box in pixels around a point in 0-to-1000 coordinates."""
    x, y = center[0] * WIDTH / 1000, center[1] * HEIGHT / 1000
    return {"x": x - 10, "y": y - 5, "w": 20, "h": 10}


def _answer(center: tuple[float, float]) -> str:
    return f"<point>{center[0]} {center[1]}</point>"


class World:
    """The logged calls, the correction log and the model of one test."""

    def __init__(self, tmp_path: Path) -> None:
        self.dir = tmp_path / "corrections"
        self.dir.mkdir()
        self.log = self.dir / "corrections.jsonl"
        self.log.touch()
        buffer = io.BytesIO()
        Image.new("RGB", (WIDTH, HEIGHT)).save(buffer, format="PNG")
        self.png = buffer.getvalue()
        self.rows: list[dict[str, Any]] = []  # oldest first
        self.answers: dict[str, str | None] = {}
        self.asked: list[str] = []
        self.requests: list[dict[str, Any]] = []
        self.servers: set[str] = set()
        self.fetched = 0
        self.queries: list[tuple[str, dict[str, Any]]] = []
        self.query_error: Exception | None = None
        self.model_error: Exception | None = None

    # -- building ----------------------------------------------------------

    def logged(
        self,
        prompt: str,
        baseline: tuple[float, float] = WRONG,
        candidate: tuple[float, float] = RIGHT,
        domain: str = "app",
        **columns: Any,
    ) -> dict[str, Any]:
        """Log one baseline call, and set what the candidate says to it."""
        image = self.dir / "a shot.png"
        image.write_bytes(self.png)
        row = {
            "image_sha": hashlib.sha256(self.png).hexdigest(),
            "image_path": str(image),
            "prompt": prompt,
            "predicted_bbox": _box(baseline),
            "target_process": domain,
            **columns,
        }
        self.rows.append(row)
        self.answers[prompt] = _answer(candidate)
        return row

    def correct(
        self, row: dict[str, Any], center: tuple[float, float] = RIGHT, **entry: Any
    ) -> None:
        line = {
            "ts": NOW.isoformat(),
            "image_sha": row["image_sha"],
            "image_path": row["image_path"],
            "prompt": row["prompt"],
            "corrected_bbox": _box(center),
            "source": "builder",
            "target_process": row["target_process"],
            "private": False,
            **entry,
        }
        with self.log.open("a", encoding="utf-8") as f:
            f.write(json.dumps(line) + "\n")

    def corrected(
        self, n: int, domain: str = "app", baseline_right: int = 0, right: int = 20
    ) -> list[dict[str, Any]]:
        """``n`` corrected calls; each model is right on the first few."""
        rows = [
            self.logged(
                f"{domain} corrected {i}",
                baseline=RIGHT if i < baseline_right else WRONG,
                candidate=RIGHT if i < right else OTHER,
                domain=domain,
            )
            for i in range(n)
        ]
        for row in rows:
            self.correct(row)
        return rows

    def uncorrected(self, n: int, domain: str = "app", agreeing: int = 20) -> None:
        for i in range(n):
            self.logged(
                f"{domain} uncorrected {i}",
                baseline=RIGHT,
                candidate=RIGHT if i < agreeing else OTHER,
                domain=domain,
            )

    def training_file(self, *rows: dict[str, Any], name: str = "train.jsonl") -> Path:
        path = self.dir / name
        with path.open("w", encoding="utf-8") as f:
            for row in rows:
                text = GROUND_PROMPT_TEMPLATE.format(description=row["prompt"])
                content = [
                    {"type": "image", "image": Path(row["image_path"]).as_uri()},
                    {"type": "text", "text": text},
                ]
                messages = [
                    {"role": "user", "content": content},
                    {"role": "assistant", "content": _answer(RIGHT)},
                ]
                f.write(json.dumps({"messages": messages}) + "\n")
        return path

    # -- running -----------------------------------------------------------

    def run(self, **kwargs: Any) -> ShadowEvalReport:
        arguments: dict[str, Any] = {"corrections_dir": self.dir, "trained_on": []}
        return run_shadow_eval("dsn", "candidate", **(arguments | kwargs))

    def app(self, **kwargs: Any) -> DomainResult:
        return self.run(**kwargs).per_domain_results["app"]

    def main(self, *extra: str) -> int:
        return shadow_eval.main(
            [
                *("--pg-url", "dsn", "--candidate-model", "candidate"),
                *("--corrections-dir", str(self.dir)),
                *(extra or ("--not-trained-on-corrections",)),
            ]
        )

    # -- fakes -------------------------------------------------------------

    def connect(self, _dsn: str) -> Any:
        world = self

        class Cursor:
            """Does what the SQL says about duplicates and order, not the rest."""

            def __enter__(self) -> Cursor:
                return self

            def __exit__(self, *_exc: object) -> None: ...

            def execute(self, sql: str, params: dict[str, Any]) -> None:
                if world.query_error:
                    raise world.query_error
                world.queries.append((sql, params))

            def __iter__(self) -> Any:
                sql, _ = world.queries[-1]
                columns = sql.split("SELECT ")[1].split(" FROM")[0].split(", ")
                seen = set()
                for row in reversed(world.rows):
                    key = (row["image_sha"], row["prompt"])
                    if "DISTINCT ON (image_sha, prompt)" in sql and key in seen:
                        continue
                    seen.add(key)
                    world.fetched += 1
                    yield tuple(row[column] for column in columns)

        class Connection:
            def __enter__(self) -> Connection:
                return self

            def __exit__(self, *_exc: object) -> None: ...

            def cursor(self, name: str) -> Cursor:
                assert name  # an unnamed cursor loads the whole result at once
                return Cursor()

        return Connection()

    def openai_client(self, *, base_url: str, **_kwargs: Any) -> SimpleNamespace:
        self.servers.add(base_url)
        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        )

    def create(self, **request: Any) -> SimpleNamespace:
        if self.model_error:
            raise self.model_error
        image, text = request["messages"][0]["content"]
        encoded = image["image_url"]["url"].removeprefix("data:image/png;base64,")
        assert base64.b64decode(encoded) == self.png
        prompt = text["text"].split("\n\nElement: ", 1)[1]
        self.asked.append(prompt)
        self.requests.append({k: v for k, v in request.items() if k != "messages"})
        message = SimpleNamespace(content=self.answers[prompt])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    world = World(tmp_path)
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=world.openai_client)
    )
    monkeypatch.setitem(sys.modules, "psycopg", SimpleNamespace(connect=world.connect))
    return world


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------


def test_a_better_candidate_passes(world: World) -> None:
    world.corrected(20, baseline_right=10)
    world.uncorrected(20)

    report = world.run()

    app = report.per_domain_results["app"]
    assert (app.corrected_samples, app.uncorrected_samples) == (20, 20)
    assert (app.baseline_acc, app.candidate_acc) == (0.5, 1.0)
    assert (app.delta_pp, app.agreement) == (50.0, 1.0)
    assert (app.gate, app.gate_failures, app.regression) == ("passed", [], False)
    assert report.gate_verdict == "passed"
    assert report.overall_gate_pass is True
    assert world.main() == 0


def test_report_dict_carries_what_the_shipping_daemon_reads(world: World) -> None:
    world.corrected(20)
    world.uncorrected(20)

    report = json.loads(json.dumps(world.run().to_dict()))

    assert report["overall_gate_pass"] is True
    assert report["gate_verdict"] == "passed"
    assert report["total_samples"] == 40
    app = report["per_domain_results"]["app"]
    assert (app["gate"], app["gate_failures"], app["delta_pp"]) == ("passed", [], 100)


def test_breaking_uncorrected_rows_fails_and_names_agreement(world: World) -> None:
    world.corrected(20)
    world.uncorrected(20, agreeing=18)

    report = world.run()

    app = report.per_domain_results["app"]
    assert app.agreement == 0.9
    assert app.gate == "failed"
    [reason] = app.gate_failures
    assert "agreement" in reason
    assert [d["prompt"] for d in app.disagreements] == [
        "app uncorrected 19",
        "app uncorrected 18",
    ]
    assert app.disagreements[0]["image_sha"] == world.rows[0]["image_sha"]
    assert report.overall_gate_pass is False
    assert world.main() == 1


def test_agreement_floor(world: World) -> None:
    world.corrected(20)
    world.uncorrected(20, agreeing=19)
    assert world.app().gate == "passed"
    assert world.app(min_agreement=96).gate == "failed"


@pytest.mark.parametrize(("agreeing", "gate"), [(161, "passed"), (160, "failed")])
def test_agreement_exactly_on_a_decimal_floor_passes(
    world: World, agreeing: int, gate: str
) -> None:
    """161 of 250 is 64.4%, but as floats 64.4 * 250 is more than 16100."""
    world.corrected(20)
    world.uncorrected(250, agreeing=agreeing)
    assert world.app(min_agreement=64.4).gate == gate


def test_at_most_twenty_disagreements_are_listed(world: World) -> None:
    world.uncorrected(25, agreeing=0)
    app = world.app()
    assert app.agreement == 0
    assert len(app.disagreements) == 20


def test_exactly_five_points_passes(world: World) -> None:
    world.corrected(20, baseline_right=6, right=7)
    world.uncorrected(20)
    assert world.app().gate == "passed"


def test_less_than_five_points_fails_and_names_accuracy(world: World) -> None:
    world.corrected(21, baseline_right=6, right=7)
    world.uncorrected(20)
    app = world.app()
    assert app.gate == "failed"
    [reason] = app.gate_failures
    assert "accuracy" in reason


def test_a_worse_candidate_is_a_regression(world: World) -> None:
    world.corrected(20, baseline_right=10, right=5)
    world.uncorrected(20)
    app = world.app()
    assert (app.delta_pp, app.regression, app.gate) == (-25.0, True, "failed")


@pytest.mark.parametrize(
    ("corrected", "uncorrected", "short"),
    [(19, 20, "only 19 corrected"), (20, 19, "only 19 uncorrected")],
)
def test_too_few_rows_is_not_enough_evidence(
    world: World, corrected: int, uncorrected: int, short: str
) -> None:
    world.corrected(corrected)
    world.uncorrected(uncorrected)

    report = world.run()

    app = report.per_domain_results["app"]
    assert app.gate == "not_enough_evidence"
    [reason] = app.gate_failures
    assert reason.startswith(short)
    assert report.gate_verdict == "not_enough_evidence"
    assert report.overall_gate_pass is False
    assert world.main() == 3
    assert world.app(min_samples=19).gate == "passed"


def test_no_rows_at_all_is_not_enough_evidence(world: World) -> None:
    report = world.run()
    assert report.gate_verdict == "not_enough_evidence"
    assert report.overall_gate_pass is False


def test_a_ratio_without_rows_is_none(world: World) -> None:
    world.uncorrected(1)
    app = world.app()
    assert (app.baseline_acc, app.candidate_acc, app.delta_pp) == (None, None, None)
    assert app.agreement == 1.0


def test_a_good_domain_does_not_hide_a_bad_one(world: World) -> None:
    world.corrected(200, domain="good", right=200)
    world.uncorrected(200, domain="good", agreeing=200)
    world.corrected(20, domain="bad", right=0)
    world.uncorrected(20, domain="bad")

    report = world.run()

    gates = {d: r.gate for d, r in report.per_domain_results.items()}
    assert gates == {"good": "passed", "bad": "failed"}
    assert report.gate_verdict == "failed"


def test_a_failed_domain_outranks_one_short_of_evidence(world: World) -> None:
    world.corrected(20, domain="bad", right=0)
    world.uncorrected(20, domain="bad")
    world.uncorrected(1, domain="short")
    assert world.run().gate_verdict == "failed"


@pytest.mark.parametrize(
    "bad", [{"min_agreement": 101}, {"min_samples": 0}, {"limit": 0}]
)
def test_thresholds_out_of_range_are_refused(world: World, bad: dict[str, int]) -> None:
    with pytest.raises(ValueError, match=next(iter(bad))):
        world.run(**bad)


# ---------------------------------------------------------------------------
# Which rows count
# ---------------------------------------------------------------------------


def test_the_query_names_the_real_table_and_column(world: World) -> None:
    since = NOW - timedelta(days=3)
    world.run(baseline_model="base", target_process="app", since=since)

    [(sql, params)] = world.queries
    columns = "image_sha, image_path, prompt, predicted_bbox, target_process"
    assert " ".join(sql.split()) == (
        f"SELECT {columns} FROM ("
        f" SELECT DISTINCT ON (image_sha, prompt) {columns}, created_at, id"
        " FROM project.vga_shadow_samples"
        " WHERE model_used = %(baseline)s AND created_at >= %(since)s"
        " AND target_process = %(target_process)s"
        " ORDER BY image_sha, prompt, created_at DESC, id DESC"
        " ) AS newest ORDER BY created_at DESC, id DESC"
    )
    assert params == {"baseline": "base", "since": since, "target_process": "app"}


def test_the_query_covers_all_domains_and_thirty_days_by_default(world: World) -> None:
    report = world.run()

    [(sql, params)] = world.queries
    where = "WHERE model_used = %(baseline)s AND created_at >= %(since)s ORDER BY"
    assert where in " ".join(sql.split())
    since = report.started_at - timedelta(days=30)
    assert params == {"baseline": "qontinui-grounding-v5", "since": since}


@pytest.mark.parametrize("is_corrected", [True, False])
def test_twenty_copies_of_one_row_count_once(world: World, is_corrected: bool) -> None:
    for _ in range(19):
        world.logged("same", baseline=OTHER)
    newest = world.logged("same", baseline=RIGHT)
    if is_corrected:
        world.correct(newest)

    app = world.app()

    counted = (app.corrected_samples, app.uncorrected_samples)
    assert counted == ((1, 0) if is_corrected else (0, 1))
    assert world.asked == ["same"]
    assert world.fetched == 1
    # The newest row is the one used: its box is where the candidate points.
    assert (app.baseline_acc if is_corrected else app.agreement) == 1.0


def test_the_limit_applies_to_uncorrected_rows_only(world: World) -> None:
    world.corrected(5)
    world.uncorrected(10)
    world.correct(world.logged("newest"))

    app = world.app(limit=3)

    assert (app.corrected_samples, app.uncorrected_samples) == (6, 3)
    assert world.asked[1:4] == [f"app uncorrected {i}" for i in (9, 8, 7)]


def test_a_busy_domain_does_not_push_another_out_of_the_report(world: World) -> None:
    world.uncorrected(20, domain="quiet", agreeing=0)  # older than all of "busy"
    world.corrected(20, domain="busy")
    world.uncorrected(25, domain="busy", agreeing=25)

    report = world.run(limit=20)

    counted = {d: r.uncorrected_samples for d, r in report.per_domain_results.items()}
    assert counted == {"busy": 20, "quiet": 20}
    assert report.overall_gate_pass is False


def test_a_domain_with_corrections_but_no_logged_call_is_named(world: World) -> None:
    world.corrected(20)
    world.uncorrected(20)
    for domain in ("dormant b", "dormant a"):
        world.correct(world.rows[0], prompt=domain, target_process=domain)

    report = world.run()

    assert report.unmeasured_domains == ["dormant a", "dormant b"]
    assert report.to_dict()["unmeasured_domains"] == ["dormant a", "dormant b"]
    assert report.overall_gate_pass is True
    assert world.run(target_process="app").unmeasured_domains == []
    assert world.run(target_process="dormant a").unmeasured_domains == ["dormant a"]


def test_keys_match_exactly(world: World) -> None:
    row = world.logged("Save button")
    world.correct(row, prompt="save button")
    world.correct(row, prompt="Save button ")

    report = world.run()

    assert report.per_domain_results["app"].corrected_samples == 0
    assert report.per_domain_results["app"].uncorrected_samples == 1
    assert report.unmatched_corrections == 2


def test_a_trained_on_row_does_not_count(world: World) -> None:
    rows = world.corrected(4)
    train = world.training_file(rows[0], name="train.jsonl")
    val = world.training_file(rows[1], name="val.jsonl")

    report = world.run(trained_on=[train, val])

    app = report.per_domain_results["app"]
    assert (app.trained_on_samples, app.corrected_samples) == (2, 2)
    assert app.uncorrected_samples == 0
    assert report.unmatched_corrections == 0
    assert sorted(world.asked) == ["app corrected 2", "app corrected 3"]


def test_trained_on_matches_the_path_in_the_correction(world: World) -> None:
    row = world.logged("moved")
    elsewhere = str(world.dir / "elsewhere.png")
    world.correct(row, image_path=elsewhere)
    train = world.training_file({**row, "image_path": elsewhere})
    assert world.app(trained_on=[train]).trained_on_samples == 1


@pytest.mark.parametrize("superseded", [{}, {"corrected_bbox": None}, {"ts": None}])
def test_trained_on_matches_the_path_in_an_older_correction(
    world: World, superseded: dict[str, Any]
) -> None:
    row = world.logged("moved")
    elsewhere = str(world.dir / "elsewhere.png")
    older = {"ts": (NOW - timedelta(days=1)).isoformat(), "image_path": elsewhere}
    world.correct(row, **(older | superseded))
    world.correct(row)
    train = world.training_file({**row, "image_path": elsewhere})
    assert world.app(trained_on=[train]).trained_on_samples == 1


def test_trained_on_matches_an_image_named_after_the_screenshot(world: World) -> None:
    """The centralized corrections export writes redacted-images/<image_sha>.png."""
    rows = world.corrected(2)
    redacted = world.dir / "redacted-images" / f"{rows[0]['image_sha']}.png"
    train = world.training_file({**rows[0], "image_path": str(redacted)})
    app = world.app(trained_on=[train])
    # The other row has the same image but another prompt, so it still counts.
    assert (app.trained_on_samples, app.corrected_samples) == (1, 1)


def test_trained_on_applies_when_the_only_correction_is_malformed(
    world: World,
) -> None:
    """The export needs no ``ts``, so it used this correction."""
    row = world.logged("x")
    elsewhere = str(world.dir / "elsewhere.png")
    world.correct(row, ts=None, image_path=elsewhere)
    train = world.training_file({**row, "image_path": elsewhere})

    app = world.app(trained_on=[train])

    assert (app.trained_on_samples, app.uncorrected_samples) == (1, 0)


def test_one_empty_training_file_among_others_is_fine(world: World) -> None:
    rows = world.corrected(2)
    train = world.training_file(rows[0])
    val = world.training_file(name="val.jsonl")
    assert world.app(trained_on=[train, val]).trained_on_samples == 1


def test_the_same_prompt_on_another_image_was_not_trained_on(world: World) -> None:
    [row] = world.corrected(1)
    train = world.training_file({**row, "image_path": str(world.dir / "other.png")})
    app = world.app(trained_on=[train])
    assert (app.trained_on_samples, app.corrected_samples) == (0, 1)


def test_trained_on_cannot_be_left_out(world: World) -> None:
    with pytest.raises(TypeError, match="trained_on"):
        run_shadow_eval("dsn", "candidate", corrections_dir=world.dir)  # type: ignore[call-arg]
    with pytest.raises(SystemExit) as exit_info:
        world.main("--limit", "5")
    assert exit_info.value.code == 2


def test_cli_passes_every_training_file(world: World) -> None:
    rows = world.corrected(22)
    world.uncorrected(20)
    files = [world.training_file(r, name=f"{i}.jsonl") for i, r in enumerate(rows[:3])]

    def arguments(n: int) -> list[str]:
        return [part for file in files[:n] for part in ("--trained-on", str(file))]

    assert world.main(*arguments(2)) == 0
    assert world.main(*arguments(3)) == 3
    assert world.main(*arguments(3), "--min-samples", "19") == 0


# ---------------------------------------------------------------------------
# Which correction counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("newer", "older"),
    [
        # As strings each of these pairs compares the other way round.
        ("2026-12-01T10:00:00.500Z", "2026-12-01T12:00:00+05:00"),
        ("2026-12-01T09:30:00+00:00", "2026-12-01T10:00:00.000+02:00"),
        ("2026-12-01T10:00:00.000001+00:00", "2026-12-01T10:00:00Z"),
    ],
)
@pytest.mark.parametrize("newer_first", [True, False])
def test_the_latest_correction_wins(
    world: World, newer: str, older: str, newer_first: bool
) -> None:
    row = world.logged("x", candidate=RIGHT)
    entries = [(newer, RIGHT), (older, OTHER)]
    for ts, center in entries if newer_first else reversed(entries):
        world.correct(row, center, ts=ts)
    assert world.app().candidate_acc == 1.0


def test_on_a_tie_the_later_line_wins(world: World) -> None:
    row = world.logged("x", candidate=RIGHT)
    world.correct(row, OTHER, ts="2026-12-01T10:00:00+00:00")
    world.correct(row, RIGHT, ts="2026-12-01T10:00:00Z")
    assert world.app().candidate_acc == 1.0


@pytest.mark.parametrize(
    "broken",
    [
        {"corrected_bbox": None},
        {"corrected_bbox": {"x": 1, "y": 1, "w": 1}},
        {"corrected_bbox": {"x": "1", "y": 1, "w": 1, "h": 1}},
        {"corrected_bbox": {"x": float("nan"), "y": 1, "w": 1, "h": 1}},
        {"corrected_bbox": {"x": 10**400, "y": 1, "w": 1, "h": 1}},
        {"ts": "yesterday"},
        {"ts": None},
    ],
)
def test_a_malformed_newest_correction_falls_back(
    world: World, broken: dict[str, Any]
) -> None:
    row = world.logged("x", candidate=RIGHT)
    world.correct(row, RIGHT)
    newest = {"ts": (NOW + timedelta(days=1)).isoformat()}
    world.correct(row, OTHER, **(newest | broken))

    report = world.run()

    assert report.per_domain_results["app"].candidate_acc == 1.0
    assert report.malformed_corrections == 1


def test_lines_that_are_not_objects_are_counted(world: World) -> None:
    with world.log.open("ab") as f:
        f.write(b'{"torn\n[1, 2]\n\n"\xff"\n')
    world.corrected(1)

    report = world.run()

    assert report.malformed_corrections == 3
    assert report.per_domain_results["app"].corrected_samples == 1


def test_private_and_runtime_corrections_are_used(world: World) -> None:
    row = world.logged("x")
    world.correct(row, private=True, source="runtime")
    Path(f"{row['image_path']}.private").touch()
    assert world.app().corrected_samples == 1


def test_default_corrections_dir(
    world: World, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    world.corrected(1)
    monkeypatch.setenv("QONTINUI_VGA_CORRECTIONS_DIR", str(world.dir))
    assert world.app(corrections_dir=None).corrected_samples == 1

    monkeypatch.delenv("QONTINUI_VGA_CORRECTIONS_DIR")
    monkeypatch.chdir(tmp_path)
    expected = tmp_path.resolve() / "datasets" / "vga-corrections"
    with pytest.raises(shadow_eval.ShadowEvalError) as error:
        world.run(corrections_dir=None)
    assert str(expected / "corrections.jsonl") in str(error.value)
    assert not expected.exists()


# ---------------------------------------------------------------------------
# Answers, and what cannot be measured
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("point", "is_hit"),
    [
        ((550, 500), True),
        ((551, 500), False),
        ((500, 450), True),
        ((500, 449), False),
        ((530, 540), True),
        ((536, 536), False),
    ],
)
def test_a_hit_is_within_fifty_units(
    world: World, point: tuple[int, int], is_hit: bool
) -> None:
    world.correct(world.logged("corrected", baseline=point, candidate=point))
    world.logged("uncorrected", baseline=RIGHT, candidate=point)

    app = world.app()

    expected = float(is_hit)
    assert (app.baseline_acc, app.candidate_acc) == (expected, expected)
    assert app.agreement == expected


def test_the_candidate_is_asked_at_the_given_server(world: World) -> None:
    world.corrected(1)
    world.uncorrected(1)

    world.run(api_base="http://models.test/v1")

    assert world.servers == {"http://models.test/v1"}
    request = {"model": "candidate", "max_tokens": 50, "temperature": 0.0}
    assert world.requests == [request, request]


def test_cli_passes_its_arguments_on(world: World) -> None:
    world.corrected(3)
    world.uncorrected(3)

    world.main(
        *("--not-trained-on-corrections", "--limit", "2", "--baseline-model", "base"),
        *("--target-process", "app", "--api-base", "http://models.test/v1"),
    )

    [(_, params)] = world.queries
    assert (params["baseline"], params["target_process"]) == ("base", "app")
    assert world.servers == {"http://models.test/v1"}
    assert len(world.requests) == 3 + 2


def test_an_answer_without_a_point_is_a_miss(world: World) -> None:
    [row] = world.corrected(1)
    world.uncorrected(1)
    world.answers[row["prompt"]] = "I cannot see it"
    world.answers["app uncorrected 0"] = "I cannot see it"

    app = world.app()

    assert (app.corrected_samples, app.candidate_acc) == (1, 0.0)
    assert (app.uncorrected_samples, app.agreement) == (1, 0.0)
    assert len(app.disagreements) == 1


@pytest.mark.parametrize("content", [None, b"", b"not an image", "truncated"])
def test_unreadable_images_are_counted(world: World, content: Any) -> None:
    bad = world.dir / "bad.png"
    if content is not None:
        bad.write_bytes(world.png[:200] if content == "truncated" else content)
    world.corrected(1)
    world.correct(world.logged("bad corrected", image_path=str(bad)))
    world.logged("bad uncorrected", image_path=str(bad))

    app = world.app()

    assert app.unreadable_images == 2
    assert (app.corrected_samples, app.uncorrected_samples) == (1, 0)


def test_rows_with_a_malformed_box_are_counted(world: World) -> None:
    world.corrected(1)
    world.correct(world.logged("bad corrected", predicted_bbox={"x": 1}))
    world.logged("bad uncorrected", predicted_bbox=None)

    app = world.app()

    assert app.malformed_rows == 2
    assert (app.corrected_samples, app.uncorrected_samples) == (1, 0)


def _break_query(world: World, _patch: pytest.MonkeyPatch) -> None:
    world.query_error = RuntimeError("no such table")


def _remove_log(world: World, _patch: pytest.MonkeyPatch) -> None:
    world.log.unlink()


def _break_model(world: World, _patch: pytest.MonkeyPatch) -> None:
    world.model_error = ConnectionError("refused")


def _hide(module: str) -> Callable[[World, pytest.MonkeyPatch], None]:
    def hide(_world: World, patch: pytest.MonkeyPatch) -> None:
        patch.setitem(sys.modules, module, None)

    return hide


@pytest.mark.parametrize(
    ("break_it", "message"),
    [
        pytest.param(_break_query, "no such table", id="query"),
        pytest.param(_remove_log, "corrections.jsonl", id="missing log"),
        pytest.param(_break_model, "gave no answer", id="unreachable model"),
        pytest.param(_hide("psycopg"), "psycopg", id="no psycopg"),
        pytest.param(_hide("openai"), "cannot import openai", id="no openai"),
        pytest.param(_hide("PIL.Image"), "PIL", id="no Pillow"),
        pytest.param(_hide("grounding_eval"), "grounding_eval", id="no scorer"),
    ],
)
def test_what_cannot_be_measured_raises_and_exits_2(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    break_it: Callable[[World, pytest.MonkeyPatch], None],
    message: str,
) -> None:
    world.corrected(20)
    world.uncorrected(20)
    break_it(world, monkeypatch)

    with pytest.raises(shadow_eval.ShadowEvalError, match=message):
        world.run()
    with caplog.at_level(logging.ERROR):
        assert world.main() == 2


@pytest.mark.parametrize(
    "content",
    [
        None,
        "",
        "\n",
        "{torn\n",
        "[]\n",
        '{"prompt": "x"}\n',
        '{"messages": [1]}\n',
        '{"messages": []}\n',
        '{"messages": [{"role": "user", "content": "Element: Save"}]}\n',
        '{"messages": [{"role": "user", "content": '
        '[{"type": "image", "image": "file:///a.png"}]}]}\n',
    ],
)
def test_an_unusable_training_file_raises_and_exits_2(
    world: World, content: str | None
) -> None:
    world.corrected(20)
    world.uncorrected(20)
    file = world.dir / "train.jsonl"
    if content is not None:
        file.write_text(content, encoding="utf-8")

    with pytest.raises(shadow_eval.ShadowEvalError, match="train.jsonl"):
        world.run(trained_on=[file])
    assert world.main("--trained-on", str(file)) == 2


def test_an_unexpected_error_does_not_look_like_a_failed_gate(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(**_kwargs: Any) -> None:
        raise KeyError("bug")

    monkeypatch.setattr(shadow_eval, "run_shadow_eval", crash)
    assert world.main() == 2


@pytest.mark.skipif(not Path("/dev/full").exists(), reason="needs /dev/full")
def test_a_passing_report_that_cannot_be_written_exits_2() -> None:
    """In a real process, because Python flushes stdout once more at exit."""
    program = """
import sys
from qontinui_train.evaluation import shadow_eval as s
report = s.ShadowEvalReport("candidate", "baseline", {}, gate_verdict="passed")
s.run_shadow_eval = lambda **_kwargs: report
sys.exit(s.main(["--pg-url", "dsn", "--candidate-model", "candidate",
                 "--not-trained-on-corrections"]))
"""
    root = Path(shadow_eval.__file__).resolve().parents[2]

    def exit_code(stdout: str) -> int:
        with open(stdout, "w") as out:
            return subprocess.run(
                [sys.executable, "-c", program],
                cwd=root,
                stdout=out,
                stderr=subprocess.DEVNULL,
                timeout=120,
                check=False,
            ).returncode

    assert exit_code("/dev/null") == 0
    assert exit_code("/dev/full") == 2
