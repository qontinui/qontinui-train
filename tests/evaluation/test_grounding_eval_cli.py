"""The evaluation script, run the way a person runs it."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import grounding_eval
import pytest
from PIL import Image


PROMPT = (
    "Locate the following element in the screenshot and output its position as "
    "<point>x y</point> where x and y are integers between 0 and 1000 "
    "(normalized coordinates).\n\nElement: Save button"
)


@pytest.fixture
def argv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., list[str]]:
    """Arguments for one sample per answer, with a model that gives those answers."""

    def build(*answers: str) -> list[str]:
        image = tmp_path / "a shot.png"
        Image.new("RGB", (200, 100)).save(image)
        content = [
            {"type": "image", "image": image.as_uri()},
            {"type": "text", "text": PROMPT},
        ]
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": "<point>500 500</point>"},
        ]
        test_jsonl = tmp_path / "test.jsonl"
        test_jsonl.write_text(
            (json.dumps({"messages": messages}) + "\n") * len(answers), encoding="utf-8"
        )

        remaining = iter(answers)

        def create(**_request: Any) -> SimpleNamespace:
            message = SimpleNamespace(content=next(remaining))
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        monkeypatch.setitem(
            sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kw: client)
        )
        output_dir = str(tmp_path / "out")
        return [
            *("--test-jsonl", str(test_jsonl)),
            *("--output-dir", output_dir, "--finetuned-model", "model"),
        ]

    return build


def _result(tmp_path: Path) -> dict[str, Any]:
    [result] = json.loads((tmp_path / "out/eval_results.json").read_text())["results"]
    return result


def test_main_scores_a_thousand_scale_sample(tmp_path: Path, argv) -> None:
    """An answer 10 units off is a hit, and its image is found and sent."""
    grounding_eval.main(argv("<point>510 500</point>"))

    result = _result(tmp_path)
    assert result["n_parsed"] == 1
    assert result["acc_center"] == 1.0
    assert result["mean_distance_error"] == pytest.approx(0.01 / 2**0.5)


def test_main_averages_distance_over_readable_answers(tmp_path: Path, argv) -> None:
    """Neither an answer without a point nor a malformed one counts as distance 0."""
    grounding_eval.main(argv("<point>510 500</point>", "no idea", "510 500.1.2"))

    result = _result(tmp_path)
    assert (result["n_parsed"], result["n_failed"]) == (1, 2)
    assert result["mean_distance_error"] == pytest.approx(0.01 / 2**0.5)
