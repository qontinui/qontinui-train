"""How the exporter divides grounding records over the splits."""

from __future__ import annotations

import json
from typing import Any

from qontinui_train.export.grounding_to_vlm import main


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
    main(["--input-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])
    stats = json.loads((tmp_path / "out" / "split_stats.json").read_text())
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
