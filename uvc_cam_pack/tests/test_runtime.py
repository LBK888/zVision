import json
from pathlib import Path

from uvc_lab.config import CameraConfig
from uvc_lab.runtime import camera_command, execute_camera_tool, model_path


def test_model_resources_do_not_replace_missing_custom_paths(tmp_path, monkeypatch):
    import uvc_lab.runtime as runtime
    (tmp_path/"models").mkdir()
    bundled = tmp_path/"models"/"yolo26n-seg.pt"
    bundled.write_bytes(b"test resource")
    monkeypatch.setattr(runtime, "resources", lambda: tmp_path)
    assert model_path("yolo26n-seg.pt") == str(bundled)
    assert model_path("missing/yolo26n-seg.pt") == "missing/yolo26n-seg.pt"


def test_camera_helper_uses_structured_file_results():
    result = camera_command("modes", CameraConfig(source="demo"))
    assert result["evidence"] == "simulation"
    assert result["modes"][0]["width"] > 0


def test_camera_helper_failure_is_written_to_result_file(tmp_path):
    output = tmp_path/"result.json"
    assert execute_camera_tool("unknown", "{}", output) == 1
    result = json.loads(output.read_text(encoding="utf-8"))
    assert result["ok"] is False
    assert "Unknown camera action" in result["error"]


def test_a_process_of_the_components_finds_what_the_program_installed(tmp_path, monkeypatch):
    """The EXE keeps everything in its own folder. Its analysis runs in the Python of the components, which is
    not an EXE: in 0.5.0 it looked in .cache, so idtracker.ai was never used and bundled models were downloaded again."""
    import os
    import subprocess
    import sys
    from uvc_lab import engine, models
    from uvc_lab.worker import available
    home, unpacked = tmp_path/"zVision Lab", tmp_path/"unpacked"
    for name in ("ZVISION_LAB_ENGINE", "ZVISION_LAB_HOME", "ZVISION_LAB_BUNDLED_MODELS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("UVC_LAB_DATA_DIR", str(home))
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(unpacked), raising=False)
    for file in (home/"engine"/"components.json", engine.script("python"), engine.script("idtrackerai"), home/"models"/"fish.pt", unpacked/"models"/"yolo26n-seg.pt"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(b"{}")
    here = available()
    assert here["idtracker"] and Path(here["engine"]) == home/"engine" and [Path(m).name for m in here["models"]] == ["yolo26n-seg.pt", "fish.pt"]
    code = ("import json; from uvc_lab.worker import available; from uvc_lab.runtime import model_path; "
            "print(json.dumps([available(), model_path('yolo26n-seg.pt'), model_path('fish.pt')]))")
    env = {**engine.environment(), "PYTHONPATH": str(Path(__file__).resolve().parents[1])}
    env.pop("PYTHONNOUSERSITE")                       # the packages of this test may be installed there
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, cwd=home, timeout=60)
    assert result.returncode == 0, result.stderr
    there, bundled, own = json.loads(result.stdout.splitlines()[-1])
    assert there == here
    assert (Path(bundled), Path(own)) == (unpacked/"models"/"yolo26n-seg.pt", home/"models"/"fish.pt")
    assert Path(models.folder()) == home/"models"
