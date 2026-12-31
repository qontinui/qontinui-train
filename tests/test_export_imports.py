"""The export package imports on its own, as the runner uses it."""

from __future__ import annotations

import subprocess
import sys


def test_star_import_gives_the_runner_its_names():
    # The runner's python-bridge/services/training_export_service.py does this. A new
    # process, so that modules other tests imported can't hide a broken import.
    code = (
        "from qontinui_train.export.training_export_service import *\n"
        "ExportConfig, TrainingExportService"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
