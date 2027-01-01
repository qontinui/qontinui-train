"""Scoring on the label's own scale, and finding the image a sample names."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import grounding_eval
import pytest
from benchmarks._common import make_vlm_sample
from PIL import Image
from qontinui.vga.prompts import GROUND_PROMPT_TEMPLATE

from qontinui_train.evaluation import shadow_eval
from qontinui_train.evaluation.external_app_splits.loader import (
    load_per_domain_splits,
)
from qontinui_train.export.grounding_to_vlm import PROMPT_TEMPLATES
from qontinui_train.vlm_sample import (
    build_description,
    element_description,
    point_scale,
)

THOUSAND_PROMPT = GROUND_PROMPT_TEMPLATE.format(description="Save button")
UNIT_PROMPT = "Find and point to: the Save button"

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows paths")
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX paths")


def _sample(prompt: str, answer: str, image: str = "/nowhere.png") -> dict[str, Any]:
    return {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            },
            {"role": "assistant", "content": f"<point>{answer}</point>"},
        ]
    }


def _evaluate(
    monkeypatch: pytest.MonkeyPatch,
    cases: list[tuple[str, str, str]],
    missing_images: int = 0,
) -> dict[str, Any]:
    """Score ``(prompt, label, model answer)`` cases at the default tolerance.

    *missing_images* more samples point at a file that doesn't exist.
    """
    answers = iter([f"<point>{answer}</point>" for _, _, answer in cases])
    monkeypatch.setattr(
        grounding_eval, "run_model_inference", lambda *_args, **_kw: next(answers)
    )
    tolerance = grounding_eval._build_parser().parse_args([]).tolerance
    return grounding_eval.evaluate_model(
        # The model is a stand-in, so any file that exists will do as the image.
        [_sample(prompt, label, __file__) for prompt, label, _ in cases]
        + [_sample(UNIT_PROMPT, "0.5 0.5")] * missing_images,
        "model",
        "http://unused",
        tolerance,
    )


def _write_image(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (200, 100)).save(path)
    return path


def _write_corrections(directory: Path, image: Path) -> Path:
    entry = {
        "image_path": str(image),
        "prompt": "Save button",
        "corrected_bbox": {"x": 90, "y": 20, "w": 20, "h": 10},
        "target_process": "app",
        "source": "builder",
        "private": False,
    }
    (directory / "corrections.jsonl").write_text(json.dumps(entry), encoding="utf-8")
    return directory


# --- scale -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("answer", "hit"), [("510 500", 1.0), ("550 500", 1.0), ("600 500", 0.0)]
)
def test_thousand_scale_tolerance(monkeypatch, answer, hit):
    result = _evaluate(monkeypatch, [(THOUSAND_PROMPT, "500 500", answer)])
    assert result["acc_center"] == hit


@pytest.mark.parametrize(("answer", "hit"), [("0.54 0.5", 1.0), ("0.6 0.5", 0.0)])
def test_unit_scale_tolerance(monkeypatch, answer, hit):
    result = _evaluate(monkeypatch, [(UNIT_PROMPT, "0.5 0.5", answer)])
    assert result["acc_center"] == hit


def test_distances_are_fractions_of_the_screen(monkeypatch):
    thousand = _evaluate(monkeypatch, [(THOUSAND_PROMPT, "500 500", "600 500")])
    unit = _evaluate(monkeypatch, [(UNIT_PROMPT, "0.5 0.5", "0.6 0.5")])
    expected = pytest.approx(0.1 / 2**0.5)
    assert thousand["mean_distance_error"] == expected
    assert unit["mean_distance_error"] == expected
    assert [c["mde"] for c in thousand["per_component"].values()] == [expected]


def test_mixed_scales_are_scored_per_sample(monkeypatch):
    result = _evaluate(
        monkeypatch,
        [
            (THOUSAND_PROMPT, "500 500", "510 500"),
            (UNIT_PROMPT, "0.5 0.5", "0.6 0.5"),
            (THOUSAND_PROMPT, "500 500", "600 500"),
            (UNIT_PROMPT, "0.5 0.5", "0.51 0.5"),
        ],
    )
    assert result["acc_center"] == 0.5
    assert result["mean_distance_error"] == pytest.approx(0.22 / 2**0.5 / 4)


# --- samples without a score -------------------------------------------------


def test_unreadable_answers_do_not_lower_the_distance(monkeypatch):
    cases = [(UNIT_PROMPT, "0.5 0.5", "0.6 0.5"), (UNIT_PROMPT, "0.5 0.5", "none")]
    result = _evaluate(monkeypatch, cases)
    expected = pytest.approx(0.1 / 2**0.5)
    assert result["mean_distance_error"] == expected
    [component] = result["per_component"].values()
    assert (component["samples"], component["parsed"]) == (2, 1)
    assert component["mde"] == expected
    assert result["n_failed"] == 1


@pytest.mark.parametrize(
    "answer", ["0.5 0.5.1", "<point>0.5.1 0.5</point>", ". .", "0.5 .", "1..2 3"]
)
def test_malformed_numbers_are_unreadable_not_a_crash(answer):
    assert grounding_eval.parse_point(answer) is None


@pytest.mark.parametrize("answer", ["0.5 .25", "<point>0.50 0.25</point>"])
def test_ordinary_numbers_are_read(answer):
    assert grounding_eval.parse_point(answer) == (0.5, 0.25)


def test_no_readable_answer_means_no_distance(monkeypatch, capsys):
    good = _evaluate(monkeypatch, [(UNIT_PROMPT, "0.5 0.5", "0.5 0.5")])
    bad = _evaluate(monkeypatch, [(UNIT_PROMPT, "0.5 0.5", "none")])
    assert bad["mean_distance_error"] is None
    assert [c["mde"] for c in bad["per_component"].values()] == [None]
    grounding_eval.print_results([good, bad])
    assert "MDE:          n/a" in capsys.readouterr().out


def test_missing_images_are_counted_not_scored(monkeypatch):
    cases = [(UNIT_PROMPT, "0.5 0.5", "0.5 0.5")]
    result = _evaluate(monkeypatch, cases, missing_images=3)
    assert result["acc_center"] == 1.0
    assert (result["n_total"], result["n_missing_images"]) == (4, 3)
    assert result["n_failed"] == 0


def test_no_image_at_all_is_an_error(monkeypatch):
    with pytest.raises(ValueError, match="None of the 2 samples .*nowhere.png"):
        _evaluate(monkeypatch, [], missing_images=2)


@pytest.mark.parametrize(
    ("prompt", "label"),
    [
        (UNIT_PROMPT, "500 500"),
        (THOUSAND_PROMPT, "500 1001"),
        (UNIT_PROMPT, "0.5.1 0.5"),
        (UNIT_PROMPT, "no point"),
    ],
)
def test_unusable_ground_truth_is_an_error(monkeypatch, prompt, label):
    """It's raised before any model call, though the bad sample is the second."""
    monkeypatch.setattr(
        grounding_eval,
        "run_model_inference",
        lambda *_args: pytest.fail("model called"),
    )
    samples = [_sample(UNIT_PROMPT, "0.5 0.5"), _sample(prompt, label)]
    with pytest.raises(ValueError, match="Sample 2 .*nowhere.png.*ground-truth point"):
        grounding_eval.evaluate_model(samples, "model", "http://unused", 0.05)


def test_every_producer_reads_as_its_own_scale(tmp_path):
    image = _write_image(tmp_path / "shot.png")
    [split] = load_per_domain_splits(_write_corrections(tmp_path, image))["app"]
    assert point_scale(grounding_eval.parse_prompt_text(split.to_vlm_dict())) == 1000.0
    assert point_scale(THOUSAND_PROMPT) == 1000.0
    label = "a Slider labeled 'integers between 0 and 1000'"
    for template in PROMPT_TEMPLATES:
        assert point_scale(template.format(desc=label)) == 1.0


def test_element_description():
    assert element_description(THOUSAND_PROMPT) == "Save button"
    assert element_description(UNIT_PROMPT) == "the Save button"
    for other in ("Click on Save", "Where is the Save button"):
        assert element_description(other) == other


@pytest.mark.parametrize("text", ["Save", "Save changes?", "Where is the exit?"])
def test_every_exporter_prompt_gives_back_its_description(text):
    description = build_description({"role": "button", "text": text}, None)
    assert description == f"button labeled '{text}'"
    for template in PROMPT_TEMPLATES:
        prompt = template.format(desc=description)
        assert element_description(prompt) == description
    for bare in ("button", "is this on?"):
        for template in PROMPT_TEMPLATES:
            assert element_description(template.format(desc=bare)) == bare


def test_a_corrections_prompt_gives_back_its_description(tmp_path):
    image = _write_image(tmp_path / "shot.png")
    [split] = load_per_domain_splits(_write_corrections(tmp_path, image))["app"]
    prompt = grounding_eval.parse_prompt_text(split.to_vlm_dict())
    assert "Element: " in prompt
    assert element_description(prompt) == prompt.split("Element: ", 1)[1]


# --- image paths -------------------------------------------------------------


def _image_path(image: str) -> Path | None:
    return grounding_eval.parse_image_path(_sample(UNIT_PROMPT, "0.5 0.5", image))


@pytest.mark.parametrize("name", ["a b.png", "a b#1%20.png"])
def test_encoded_uri_and_plain_path_resolve(tmp_path, name):
    image = _write_image(tmp_path / name)
    assert _image_path(image.as_uri()) == image
    assert _image_path(str(image)) == image


@posix_only
def test_old_unencoded_uri_keeps_its_leading_slash():
    assert _image_path("file:///data/a b.png") == Path("/data/a b.png")


@windows_only
def test_windows_uris():
    assert _image_path("file:///C:/data/a b.png") == Path("C:/data/a b.png")
    assert _image_path("file://server/share/a.png") == Path("//server/share/a.png")


@pytest.mark.parametrize("image", ["", "https://example.com/a.png"])
def test_references_that_are_not_local_files(image):
    assert _image_path(image) is None


def test_benchmark_writer_round_trips(tmp_path):
    image = _write_image(tmp_path / "a b%20.png")
    sample = make_vlm_sample(str(image), "Save Button", (0.5, 0.5))
    assert grounding_eval.parse_image_path(sample) == image


def test_external_app_writer_round_trips(tmp_path):
    image = _write_image(tmp_path / "a b%20.png")
    [split] = load_per_domain_splits(_write_corrections(tmp_path, image))["app"]
    assert grounding_eval.parse_image_path(split.to_vlm_dict()) == image


def test_shadow_eval_finds_grounding_eval_and_the_image(tmp_path, monkeypatch):
    """``_predict`` locates ``evaluation/`` itself; the conftest entry is removed."""
    image = _write_image(tmp_path / "a b%20.png")
    evaluation_dir = Path(grounding_eval.__file__).parent.resolve()
    monkeypatch.setattr(
        sys, "path", [p for p in sys.path if Path(p).resolve() != evaluation_dir]
    )
    monkeypatch.delitem(sys.modules, "grounding_eval")
    requests: list[dict[str, Any]] = []

    def create(**request: Any) -> SimpleNamespace:
        requests.append(request)
        message = SimpleNamespace(content="<point>550 280</point>")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setitem(
        sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kw: client)
    )

    point = shadow_eval._predict(
        {"image_path": str(image), "prompt": "Save button"}, "model", "http://unused"
    )

    assert point == (550.0, 280.0)
    [request] = requests
    sent_image, sent_text = request["messages"][0]["content"]
    encoded = grounding_eval.load_image_b64(image)
    assert sent_image["image_url"]["url"] == f"data:image/png;base64,{encoded}"
    assert sent_text["text"] == THOUSAND_PROMPT
