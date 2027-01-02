"""``ButtonYOLO.export_onnx`` leaves the model at the path it returns."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qontinui_train.button_detection.models.button_yolo import ButtonYOLO


class _FakeModel:
    """Stands in for ultralytics, which chooses the export path itself."""

    def __init__(self, exported: Path) -> None:
        self.exported = exported

    def export(self, **_: Any) -> str:
        self.exported.write_bytes(b"onnx")
        return str(self.exported)


def test_yolov8_export_writes_output_path(tmp_path: Path) -> None:
    # Skip __init__, which loads a real model.
    detector = ButtonYOLO.__new__(ButtonYOLO)
    detector.model_type = "yolov8"
    detector.model = _FakeModel(tmp_path / "yolov8n.onnx")
    output = tmp_path / "models" / "buttons.onnx"

    returned = detector.export_onnx(str(output))

    assert returned == str(output)
    assert output.read_bytes() == b"onnx"
    assert not detector.model.exported.exists()
