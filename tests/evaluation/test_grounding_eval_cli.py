"""The evaluation script, run the way a person runs it."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import grounding_eval
import pytest
from PIL import Image


def test_main_scores_a_thousand_scale_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An answer 10 units off is a hit, and its image is found and sent."""
    image = tmp_path / "a shot.png"
    Image.new("RGB", (200, 100)).save(image)
    prompt = (
        "Locate the following element in the screenshot and output its position as "
        "<point>x y</point> where x and y are integers between 0 and 1000 "
        "(normalized coordinates).\n\nElement: Save button"
    )
    sample = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image.as_uri()},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": "<point>500 500</point>"},
        ]
    }
    test_jsonl = tmp_path / "test.jsonl"
    test_jsonl.write_text(json.dumps(sample), encoding="utf-8")

    def create(**_request: Any) -> SimpleNamespace:
        message = SimpleNamespace(content="<point>510 500</point>")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kw: client)
    )

    output_dir = tmp_path / "out"
    argv = ["--test-jsonl", str(test_jsonl), "--output-dir", str(output_dir)]
    grounding_eval.main([*argv, "--finetuned-model", "model"])

    [result] = json.loads((output_dir / "eval_results.json").read_text())["results"]
    assert result["n_parsed"] == 1
    assert result["acc_center"] == 1.0
    assert result["mean_distance_error"] == pytest.approx(0.01 / 2**0.5)
