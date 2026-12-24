"""Model catalogue: the lab's own models on Hugging Face plus files already on this computer."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import threading
import urllib.parse
import urllib.request
import uuid

from .runtime import data_directory, frozen, resources

REPOSITORY = "leobk/zVision"
SUFFIXES = (".pt", ".onnx", ".engine")
AGENT = {"User-Agent": "zVision-Lab"}


@dataclass
class Model:
    name: str
    path: str = ""          # empty until downloaded
    size: int = 0
    sha256: str = ""
    online: bool = False
    revision: str = "main"

    @property
    def installed(self) -> bool:
        return bool(self.path)


def folder() -> Path:
    return data_directory()/("models" if frozen() else ".cache/models")


def installed() -> list[Model]:
    found = {}
    for place in (folder(), resources()/"models"):
        if place.is_dir():
            for p in sorted(place.iterdir()):
                if p.suffix.lower() in SUFFIXES:
                    found.setdefault(p.name, Model(p.name, str(p), p.stat().st_size))
    return list(found.values())


def online(timeout=15) -> list[Model]:
    """List of downloadable models. The size and SHA-256 come from the repository itself."""
    info = fetch_json(f"https://huggingface.co/api/models/{REPOSITORY}", timeout)
    revision = info.get("sha") or "main"
    tree = fetch_json(f"https://huggingface.co/api/models/{REPOSITORY}/tree/{revision}?recursive=true", timeout)
    return [Model(Path(f["path"]).name, "", f["size"], (f.get("lfs") or {}).get("oid", ""), True, revision+"/"+f["path"])
            for f in tree if f["type"] == "file" and f["path"].lower().endswith(SUFFIXES)]


def fetch_json(url, timeout):
    with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=timeout) as response:
        return json.load(response)


def catalogue(remote: list[Model] | None = None) -> list[Model]:
    local = {m.name: m for m in installed()}
    listed = []
    for m in remote or []:
        here = local.pop(m.name, None)
        listed.append(Model(m.name, here.path if here else "", m.size, m.sha256, True, m.revision))
    return listed+list(local.values())


def download(model: Model, progress=lambda done, total: None, stop: threading.Event | None = None) -> Path:
    if not model.sha256:
        raise ValueError(f"{model.name}: the repository gives no checksum")
    url = f"https://huggingface.co/{REPOSITORY}/resolve/{urllib.parse.quote(model.revision)}"
    target = folder()/Path(model.name).name
    fetch(url, target, model.sha256, model.size, progress, stop)
    return target


def fetch(url: str, target: Path, sha256: str, size=0, progress=lambda done, total: None, stop: threading.Event | None = None) -> None:
    """Download to a temporary file; it only gets its real name once the checksum matches."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(f"{target.name}.{uuid.uuid4().hex[:8]}.partial")
    digest, done = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=AGENT), timeout=60) as response, partial.open("wb") as f:
            total = size or int(response.headers.get("Content-Length") or 0)
            while block := response.read(1 << 20):
                if stop is not None and stop.is_set():
                    from .engine import Cancelled
                    raise Cancelled()
                f.write(block)
                digest.update(block)
                done += len(block)
                progress(done, total)
        if digest.hexdigest() != sha256.removeprefix("sha256:").lower():
            raise RuntimeError(f"{target.name}: the download does not match its checksum")
        os.replace(partial, target)
    finally:
        partial.unlink(missing_ok=True)
