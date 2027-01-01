"""Which grounding records the writer keeps and which it drops as duplicates."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from qontinui_train.export import grounding_record
from qontinui_train.export.grounding_record import (
    GroundingAction,
    GroundingJSONLWriter,
    GroundingRecord,
)

BOX = (10, 20, 30, 40)


def _png(shade: int = 0, corner: int | None = None) -> bytes:
    image = Image.new("RGB", (64, 64), (shade, shade, shade))
    if corner is not None:
        image.putpixel((0, 0), (corner, corner, corner))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _action(type: str = "click", **fields: Any) -> GroundingAction:
    fields = {
        "target_bbox": BOX,
        "target_description": "button labeled 'Save'",
        "success": True,
        **fields,
    }
    return GroundingAction(type=type, **fields)


def _record(action: GroundingAction | None = None) -> GroundingRecord:
    return GroundingRecord(
        image_hash="",
        image_path="",
        viewport_width=64,
        viewport_height=64,
        action=action,
    )


def _lines(directory: Path) -> list[dict[str, Any]]:
    text = (directory / "grounding.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_a_find_and_a_click_on_one_screen_are_both_written(tmp_path):
    writer = GroundingJSONLWriter(tmp_path)
    assert writer.write(_record(GroundingAction("find", BOX)), _png())
    [image] = (tmp_path / "images").iterdir()
    os.utime(image, (1, 1))
    assert writer.write(_record(GroundingAction("click", BOX)), _png())
    find, click = _lines(tmp_path)
    assert (find["action"]["type"], click["action"]["type"]) == ("find", "click")
    assert find["image_path"] == click["image_path"]
    assert image.stat().st_mtime == 1, "the image file was written again"


def test_the_same_click_is_written_once(tmp_path):
    writer = GroundingJSONLWriter(tmp_path)
    assert writer.write(_record(_action()), _png())
    assert not writer.write(_record(_action()), _png())
    assert not GroundingJSONLWriter(tmp_path).write(_record(_action()), _png())
    assert len(_lines(tmp_path)) == 1


def test_a_click_in_a_rotated_file_is_not_written_again(tmp_path, monkeypatch):
    GroundingJSONLWriter(tmp_path).write(_record(_action()), _png())
    monkeypatch.setattr(grounding_record, "_MAX_JSONL_BYTES", 1)
    GroundingJSONLWriter(tmp_path).write(_record(_action("find")), _png())
    assert (tmp_path / "grounding.1.jsonl").exists()
    writer = GroundingJSONLWriter(tmp_path)
    assert not writer.write(_record(_action()), _png())
    assert not writer.write(_record(_action("find")), _png())


@pytest.mark.parametrize(
    "other",
    [
        {"success": False},
        {"success": None},
        {"target_bbox": (11, 20, 30, 40)},
        {"target_bbox": None},
        {"target_description": "button labeled 'Cancel'"},
    ],
)
def test_clicks_that_differ_are_both_written(tmp_path, other):
    writer = GroundingJSONLWriter(tmp_path)
    assert writer.write(_record(_action()), _png())
    assert writer.write(_record(_action(**other)), _png())
    assert len(_lines(tmp_path)) == 2


def test_clicks_on_screens_that_look_alike_are_both_written(tmp_path):
    writer = GroundingJSONLWriter(tmp_path)
    assert writer.write(_record(_action()), _png(corner=1))
    assert writer.write(_record(_action()), _png(corner=2))


def test_a_screen_without_an_action_is_written_once(tmp_path, monkeypatch):
    # A fixed hash stands in for the optional imagehash package.
    monkeypatch.setattr(
        GroundingJSONLWriter, "_compute_phash", staticmethod(lambda _: "00")
    )
    monkeypatch.setattr(
        GroundingJSONLWriter,
        "_is_phash_duplicate",
        lambda self, phash: phash in self._seen_phashes,
    )
    writer = GroundingJSONLWriter(tmp_path)
    assert writer.write(_record(), _png(corner=1))
    assert not writer.write(_record(), _png(corner=1))
    assert not writer.write(_record(), _png(corner=2))
    assert writer.write(_record(_action()), _png(corner=2))


def test_unreadable_lines_do_not_stop_the_writer(tmp_path):
    good = json.dumps({"image_hash": "x", "action": {"type": "click"}})
    (tmp_path / "grounding.jsonl").write_text(
        f'{{"image_ha\n[]\n{{"action": {{"target_bbox": 3}}}}\n{good}\n',
        encoding="utf-8",
    )
    writer = GroundingJSONLWriter(tmp_path)
    record = _record(GroundingAction(type="click"))
    record.image_hash = "x"
    assert not writer.write(record)


def test_an_absent_description_is_left_out():
    assert (
        "target_description"
        not in _record(_action(target_description=None)).to_dict()["action"]
    )
    action = _record(_action()).to_dict()["action"]
    assert action["target_description"] == "button labeled 'Save'"
