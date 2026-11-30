"""Headless analysis entry point used by the Google Colab notebook."""
import argparse
from pathlib import Path

import cv2
import torch

from .analysis import AnalysisJob
from .config import AppConfig
from .storage import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("result_record", type=Path)
    parser.add_argument("revision")
    parser.add_argument("--save-base-images", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA GPU unavailable. Select a GPU runtime in Colab.")
    config = AppConfig.load(args.settings)
    config.analysis.device = "0"
    if args.source.is_file():
        decoder = cv2.VideoCapture(str(args.source))
        try:
            fps = decoder.get(cv2.CAP_PROP_FPS)
        finally:
            decoder.release()
        if not 0 < fps < float("inf"):
            raise ValueError("Cannot determine input video playback FPS")
        config.storage.video_fps = fps
    else:
        config.storage.video_fps = 1 / config.analysis.sequence_interval_s

    last_percent = -1
    def progress(kind, data):
        nonlocal last_percent
        if kind == "analysis_progress":
            percent = 100 * data["current"] // data["total"]
            if percent != last_percent:
                print(f"{percent}% ({data['current']}/{data['total']})", flush=True)
                last_percent = percent

    job = AnalysisJob(config, args.source, status=progress)
    output = job.run(save_base_images=args.save_base_images)
    atomic_json(output / "colab.json", {
        "git_commit": args.revision, "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "input": str(args.source.resolve()), "save_base_images": args.save_base_images,
    })
    args.result_record.write_text(str(output), encoding="utf-8")


if __name__ == "__main__":
    main()
