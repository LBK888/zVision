"""Which processors can run the analysis, and how busy they are right now."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
import platform
import subprocess
import sys

from . import engine
from .runtime import frozen

HIDDEN = engine.HIDDEN
# Names come from the driver classes, loads from the counters Task Manager uses.
WINDOWS_QUERY = r"""
$ErrorActionPreference='SilentlyContinue'
$c='HKLM:\SYSTEM\CurrentControlSet\Control\Class\{f01a9d53-3ff6-48d2-9f97-c8a7004be10c}'
$npu=@(Get-ChildItem $c | ForEach-Object {(Get-ItemProperty $_.PSPath).DriverDesc} | Where-Object {$_})
$gpu=@(Get-ChildItem 'HKLM:\SOFTWARE\Microsoft\DirectX' | ForEach-Object {Get-ItemProperty $_.PSPath} |
  Where-Object {$_.Description -and $_.VendorId -ne 5140} | ForEach-Object {@{name=$_.Description;luid=('{0:x8}' -f [int64]$_.AdapterLuid);vendor=$_.VendorId}})
$load=@((Get-Counter '\GPU Engine(*)\Utilization Percentage').CounterSamples | ForEach-Object {
  if ($_.InstanceName -match 'luid_0x[0-9a-f]+_0x([0-9a-f]+)_.*engtype_(.*)$') {@{luid=$Matches[1];engine=$Matches[2];value=$_.CookedValue}}} |
  Group-Object {$_.luid+'|'+$_.engine} | ForEach-Object {@{key=$_.Name;value=($_.Group | ForEach-Object {$_.value} | Measure-Object -Sum).Sum}})
$cpu=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
$name=(Get-ItemProperty 'HKLM:\HARDWARE\DESCRIPTION\System\CentralProcessor\0').ProcessorNameString
@{npu=$npu;gpu=$gpu;load=$load;cpu=$cpu;name=$name} | ConvertTo-Json -Depth 4 -Compress
"""


@dataclass
class Device:
    id: str                 # what the analysis settings store: "cuda:0", "intel:npu", "cpu"
    label: str              # "GPU0", "NPU0", "CPU"
    name: str
    load: float | None = None
    usable: bool = True
    needs: str = ""         # "components": usable after installing them; "unsupported"

    def text(self) -> str:
        load = "" if self.load is None else f"  {self.load:.0f}%"
        return f"{self.label} ({self.name}){load}"


def output(command, timeout=20) -> str:
    try:
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, **HIDDEN).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nvidia() -> list[dict]:
    rows = []
    for line in output(["nvidia-smi", "--query-gpu=index,name,utilization.gpu", "--format=csv,noheader,nounits"]).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[0].isdigit():
            rows.append({"index": int(parts[0]), "name": parts[1].removeprefix("NVIDIA ").removeprefix("GeForce "),
                         "load": float(parts[2]) if parts[2].replace(".", "").isdigit() else None})
    return rows


_abilities: dict | None = None


def abilities(refresh=False) -> dict:
    """What the Python that will run the analysis supports. Asked in a separate process."""
    global _abilities
    if _abilities is None or refresh:
        if engine.installed():
            python = str(engine.script("python"))
        elif frozen():
            _abilities = {"cuda": 0, "openvino": []}    # the distributed program itself is CPU only
            return _abilities
        else:
            python = sys.executable
        code = ("import json\nr={'cuda':0,'openvino':[],'mps':False}\n"
                "try:\n import torch\n r['cuda']=torch.cuda.device_count() if torch.cuda.is_available() else 0\n"
                " r['mps']=bool(getattr(torch.backends,'mps',None) and torch.backends.mps.is_available())\nexcept Exception: pass\n"
                "try:\n import openvino\n r['openvino']=openvino.Core().available_devices\nexcept Exception: pass\nprint(json.dumps(r))")
        try:
            result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=90, env=engine.environment(), **HIDDEN)
            _abilities = json.loads(result.stdout.splitlines()[-1])
        except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
            _abilities = {"cuda": 0, "openvino": []}
    return _abilities


def list_devices(refresh=False) -> list[Device]:
    can = abilities(refresh)
    intel = {name.split(".")[0] for name in can["openvino"]}
    devices = [Device(f"cuda:{g['index']}", f"GPU{g['index']}", g["name"], g["load"], g["index"] < can["cuda"],
                      "" if g["index"] < can["cuda"] else "components") for g in nvidia()]
    if os.name != "nt":
        if can.get("mps"):
            devices.append(Device("mps", "GPU0", "Apple"))
        load = 100*os.getloadavg()[0]/(os.cpu_count() or 1)
        return devices+[Device("cpu", "CPU", platform.processor() or platform.machine(), min(100., load))]
    try:
        system = json.loads(output(["powershell", "-NoProfile", "-NonInteractive", "-Command", WINDOWS_QUERY], 30))
    except ValueError:
        system = {"npu": [], "gpu": [], "load": [], "cpu": None, "name": platform.processor()}
    loads: dict[str, float] = {}
    for item in system["load"] or []:
        luid = item["key"].split("|")[0]
        loads[luid] = max(loads.get(luid, 0.), min(100., item["value"] or 0.))
    known = {g["luid"].lower() for g in system["gpu"] or []}
    for g in system["gpu"] or []:
        if g["vendor"] == 4318:         # NVIDIA cards were listed above
            continue
        number = sum(d.label.startswith("GPU") for d in devices)
        is_intel = g["vendor"] == 32902
        usable = is_intel and "GPU" in intel
        devices.append(Device("intel:gpu" if is_intel else f"gpu:{number}", f"GPU{number}", g["name"], loads.get(g["luid"].lower()),
                              usable, "" if usable else ("components" if is_intel and not engine.installed() else "unsupported")))
    # Windows does not register an NPU as a display adapter; it is the counter without one.
    spare = [value for luid, value in loads.items() if luid not in known]
    for number, name in enumerate(system["npu"] or []):
        usable = "Intel" in name and "NPU" in intel
        devices.append(Device("intel:npu" if number == 0 else f"npu:{number}", f"NPU{number}", name.replace("(R)", ""),
                              min(spare) if spare and number == 0 else None, usable,
                              "" if usable else ("components" if "Intel" in name and not engine.installed() else "unsupported")))
    name = (system.get("name") or "").replace("(R)", "").replace("(TM)", "").strip()
    return devices+[Device("cpu", "CPU", name, system.get("cpu"))]


def preferred(devices: list[Device]) -> Device:
    """The least busy usable graphics card, otherwise the processor."""
    cards = [d for d in devices if d.usable and (d.id.startswith("cuda") or d.id == "mps")]
    return min(cards, key=lambda d: d.load or 0) if cards else next(d for d in devices if d.id == "cpu")
