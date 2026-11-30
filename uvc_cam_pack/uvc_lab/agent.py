"""Machine-readable local operations shared by the CLI and MCP server."""
import argparse
import contextlib
import json
from pathlib import Path
import sys

from .config import AppConfig


def validate_profile(profile: str) -> dict:
    """Validate a capture/analysis JSON profile and estimate recording space."""
    from .storage import estimate_storage
    cfg = AppConfig.load(Path(profile))
    cfg.validate()
    return {"valid": True, "storage": estimate_storage(cfg)}


def capture(profile: str) -> dict:
    """Acquire one finite session using the devices and output path in the profile."""
    from .acquisition import CaptureSession
    cfg = AppConfig.load(Path(profile))
    if cfg.capture.duration_s is None:
        raise ValueError("Set capture.duration_s for unattended acquisition")
    return {"run": str(CaptureSession(cfg).run())}


def analyze(profile: str, source: str) -> dict:
    """Run YOLO and tracking on an acquisition run or image sequence directory."""
    from .analysis import AnalysisJob
    output = AnalysisJob(AppConfig.load(Path(profile)), Path(source)).run()
    return {"run": str(output), "report": str(output / "report.xlsx")}


def export_report(source: str) -> dict:
    """Regenerate report.xlsx from a completed run, including legacy SQLite records."""
    from .storage import export_excel
    root = Path(source).resolve()
    if not (root / "records.sqlite").is_file():
        raise ValueError("Run directory must contain records.sqlite")
    return {"report": str(export_excel(root))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("validate", "capture", "analyze", "export"):
        sub = commands.add_parser(name)
        if name != "export":
            sub.add_argument("profile")
        if name in ("analyze", "export"):
            sub.add_argument("source")
    args = vars(parser.parse_args())
    operation = {"validate": validate_profile, "capture": capture, "analyze": analyze,
                 "export": export_report}[args.pop("command")]
    try:
        with contextlib.redirect_stdout(sys.stderr):
            result = operation(**args)
    except Exception as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps({"ok": True, **result}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
