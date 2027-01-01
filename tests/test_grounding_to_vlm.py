"""How the exporter divides grounding records over the splits."""

from __future__ import annotations

import json
import random
from typing import Any

from qontinui_train.export.grounding_to_vlm import (
    convert,
    record_to_samples,
    split_records,
)
from qontinui_train.vlm_sample import element_description


def _element(text: str) -> dict[str, Any]:
    return {"role": "button", "text": text, "bbox": [0, 0, 10, 10]}


def _record(image: str, action: str, *texts: str) -> dict[str, Any]:
    return {
        "image_hash": image,
        "image_path": f"images/{image}.png",
        "viewport_width": 100,
        "viewport_height": 100,
        "source": "dynamic",
        "action": {"type": action},
        "elements": [_element(text) for text in texts],
    }


def test_a_screenshot_is_in_one_split_with_each_element_once(tmp_path):
    records = [
        _record(f"shot{i}", f"action{j}", "Save", f"Extra {j}")
        for i in range(10)
        for j in range(5)
    ]
    (tmp_path / "grounding.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    stats = convert(tmp_path, tmp_path / "out")
    assert stats["total_records"] == 50
    images = []
    for split in ("train", "val", "test"):
        lines = (tmp_path / "out" / f"vlm_{split}.jsonl").read_text().splitlines()
        assert lines
        images.append(
            {json.loads(x)["messages"][0]["content"][0]["image"] for x in lines}
        )
    assert sum(map(len, images)) == len(set().union(*images)) == 10
    # "Save" once and the five extras, for each of the ten screenshots.
    assert stats["train"] + stats["val"] + stats["test"] == 60


def test_screens_that_look_alike_stay_in_one_split():
    records = [
        {**_record(f"s{i}-{j}", "click", "Save"), "phash": f"{i:016x}"}
        for i in range(10)
        for j in range(4)
    ]
    splits = split_records(records)
    assert all(splits)
    hashes = [{record["phash"] for record in split} for split in splits]
    assert sum(map(len, hashes)) == 10


def test_a_record_without_a_perceptual_hash_borrows_it_from_its_screenshot():
    records = []
    for i in range(10):
        phash = f"{i:016x}"
        records += [
            _record(f"x{i}", "find", "Save"),
            {**_record(f"y{i}", "click", "Save"), "phash": phash},
            {**_record(f"x{i}", "click", "Save"), "phash": phash},
        ]
    screens = [{r["image_hash"][1:] for r in split} for split in split_records(records)]
    assert sum(map(len, screens)) == 10


def test_a_screen_from_the_static_gallery_is_only_in_test():
    static = {**_record("shot0", "click", "Save"), "source": "static"}
    records = [_record(f"shot{i}", "click", "Save") for i in range(10)]
    train, val, test = split_records([*records, static])
    assert "shot0" not in {record["image_hash"] for record in train + val}
    assert sum(record["image_hash"] == "shot0" for record in test) == 2


def test_an_element_is_described_with_its_own_records_metadata(tmp_path):
    styled = _record("shot", "find", "Delete")
    styled["metadata"] = {"component": "Button", "variant": "destructive"}
    plain = _record("shot", "click", "Email")
    texts = {
        element_description(sample["messages"][0]["content"][1]["text"])
        for record in (styled, plain)
        for sample in record_to_samples(record, tmp_path, random.Random(0))
    }
    assert texts == {"destructive Button labeled 'Delete'", "button labeled 'Email'"}


def test_an_unlabeled_detector_box_makes_no_sample(tmp_path):
    record = _record("shot", "click", "Save")
    unlabeled = {"role": "interactive", "text": None, "bbox": [20, 20, 10, 10]}
    record["elements"].append(unlabeled)
    samples = record_to_samples(record, tmp_path, random.Random(0))
    assert [
        element_description(sample["messages"][0]["content"][1]["text"])
        for sample in samples
    ] == ["button labeled 'Save'"]
