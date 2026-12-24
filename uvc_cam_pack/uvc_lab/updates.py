"""Look for a newer release, and fetch it for the executable or for a source checkout."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

from . import __version__
from .engine import HIDDEN
from .models import fetch, fetch_json
from .runtime import frozen

REPOSITORY = "LBK888/zVision"
# 0.3 and earlier were published as "uvc-lab-v...".
TAG = re.compile(r"^(?:zvision-lab|uvc-lab)-v(\d+(?:\.\d+)*)$")


@dataclass
class Release:
    version: str
    page: str
    notes: str = ""
    file: str = ""
    url: str = ""
    size: int = 0
    sha256: str = ""


def number(version: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", version))


def newest(timeout=15) -> Release | None:
    """The newest published release of this program, or None when this one is current."""
    best = None
    for item in fetch_json(f"https://api.github.com/repos/{REPOSITORY}/releases?per_page=30", timeout):
        tag = TAG.match(item["tag_name"])
        if not tag or item["draft"] or item["prerelease"] or number(tag[1]) <= number(__version__):
            continue
        if best is None or number(tag[1]) > number(best.version):
            asset = next((a for a in item["assets"] if a["name"].lower().endswith(".exe")), None) or {}
            best = Release(tag[1], item["html_url"], item.get("body") or "", asset.get("name", ""), asset.get("browser_download_url", ""),
                           asset.get("size", 0), (asset.get("digest") or "").removeprefix("sha256:"))
    return best


def download(release: Release, progress, stop) -> Path:
    """Save the new executable beside the running one. The old version is kept."""
    if not release.url or not release.sha256:
        raise RuntimeError("This release has no verifiable Windows program: "+release.page)
    here = Path(sys.executable).parent
    if not frozen() or not os.access(here, os.W_OK):
        here = Path.home()/"Downloads"
    target = here/Path(release.file).name
    fetch(release.url, target, release.sha256, release.size, progress, stop)
    return target


def source_checkout() -> Path | None:
    """Root of the git checkout this program runs from."""
    if frozen() or not shutil.which("git"):
        return None
    here = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "-C", str(here), "rev-parse", "--show-toplevel"], capture_output=True, text=True, **HIDDEN)
    if result.returncode:
        return None
    tracked = subprocess.run(["git", "-C", str(here), "ls-files", "--error-unmatch", "uvc_lab/__init__.py"], capture_output=True, **HIDDEN)
    return here if tracked.returncode == 0 else None


def update_source(checkout: Path) -> str:
    """Fast-forward only: local changes are never overwritten."""
    log = []
    for command in (["git", "-C", str(checkout), "pull", "--ff-only"], [sys.executable, "-m", "pip", "install", "-e", str(checkout)]):
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", **HIDDEN)
        log.append((result.stdout+result.stderr).strip())
        if result.returncode:
            raise RuntimeError(log[-1][-1500:])
    return "\n".join(log)
