import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(__file__).resolve().parents[1]/".cache"/"ultralytics"))
# The tests must not depend on the AI components that may be installed on this computer.
os.environ.setdefault("ZVISION_LAB_ENGINE", str(Path(__file__).resolve().parents[1]/".cache"/"no-engine"))


@pytest.fixture(scope="session")
def app():
    from PyQt6.QtWidgets import QApplication
    return QApplication.instance() or QApplication([])
