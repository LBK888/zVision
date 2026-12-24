"""Launch the local zVision Lab MCP server over stdio."""
import asyncio
import json
import subprocess
import sys
from typing import Any

from mcp.server.fastmcp import FastMCP


async def run_cli(command: str, *arguments: str) -> dict[str, Any]:
    # Isolate native imaging libraries and their console output from MCP stdio.
    result = await asyncio.to_thread(
        subprocess.run, [sys.executable, "-X", "utf8", "-m", "uvc_lab.agent", command, *arguments],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, encoding="utf-8",
    )
    if not result.stdout.strip():
        raise RuntimeError(f"zVision Lab exited with status {result.returncode}")
    payload = json.loads(result.stdout)
    if not payload["ok"]:
        raise RuntimeError(payload["error"])
    return payload


def main():
    server = FastMCP("zVision Lab")

    @server.tool()
    async def validate_profile(profile: str) -> dict[str, Any]:
        """Validate a JSON profile and estimate recording space."""
        return await run_cli("validate", profile)

    @server.tool()
    async def capture(profile: str) -> dict[str, Any]:
        """Record a finite camera session using the profile's settings."""
        return await run_cli("capture", profile)

    @server.tool()
    async def analyze(profile: str, source: str) -> dict[str, Any]:
        """Run YOLO and tracking on an acquisition run or image sequence."""
        return await run_cli("analyze", profile, source)

    @server.tool()
    async def export_report(source: str) -> dict[str, Any]:
        """Regenerate the Excel workbook from a run's SQLite records."""
        return await run_cli("export", source)

    server.run(transport="stdio")


if __name__ == "__main__":
    main()
