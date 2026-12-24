"""Take pictures of the real window for the documentation and for visual checks.

python tools/render_ui.py [folder] [--all]     --all saves every step in every language
The plate is drawn, and a simple stand-in finds the animals: no experiment data, no model.
"""
import argparse
import os
from pathlib import Path
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root), str(root/"tests")]
import cv2
import numpy as np
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

import helpers
from uvc_lab.config import AppConfig
from uvc_lab.ui import ANALYSIS, EDITOR, REVIEW, MainWindow

SIZE = 1440, 960


def background() -> np.ndarray:
    y, x = np.mgrid[:SIZE[1], :SIZE[0]]
    light = 205-28*np.hypot((x-SIZE[0]/2)/SIZE[0], (y-SIZE[1]/2)/SIZE[1])
    image = np.repeat(light[..., None], 3, 2).astype(np.uint8)
    for r in range(2):
        for c in range(3):
            center = 240+480*c, 240+480*r
            cv2.circle(image, center, 222, (222, 226, 224), -1, cv2.LINE_AA)
            cv2.circle(image, center, 222, (112, 122, 120), 5, cv2.LINE_AA)
    for x in (480, 960):
        cv2.putText(image, "SIMULATED", (x-62, 472), cv2.FONT_HERSHEY_SIMPLEX, .7, (105, 105, 105), 2, cv2.LINE_AA)
    return image


def picture(frame: int, base: np.ndarray) -> np.ndarray:
    image = base.copy()
    for well in range(6):
        for k in range(3 if well != 5 else 2):
            phase = 2.1*k+well
            turn = .013*(1+k*.35)*frame+phase
            reach = 95+45*np.sin(.021*frame+phase)
            x = 240+480*(well % 3)+reach*np.cos(turn)
            y = 240+480*(well//3)+reach*np.sin(turn*1.15)
            ahead = np.array([np.cos(turn+1.5), np.sin(turn+1.5)])
            for step in range(12):
                bend = 5*np.sin(.5*frame+step*.5)*step/12
                p = np.array([x, y])-ahead*step*4+np.array([-ahead[1], ahead[0]])*bend
                cv2.circle(image, tuple(np.round(p).astype(int).tolist()), max(2, 8-step*6//11), (48, 52, 56), -1, cv2.LINE_AA)
    return image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path, default=root/"docs")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--language", nargs="*", default=["zh_TW", "en", "ja"])
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    app = QApplication([])
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        temp = Path(temp)
        video = temp/"plate.mp4"
        writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 20, SIZE)
        base = background()
        for frame in range(240):
            writer.write(picture(frame, base))
        writer.release()
        run = None
        for language in args.language:
            config = AppConfig(language=language)
            config.capture.min_free_gb = 0
            config.storage.directory = str(temp/"runs")
            window = MainWindow(config)
            window.worker = helpers.LocalWorker()
            window.show_error = lambda text, details="": print("ERROR", text, details)
            window.resize(1520, 940)
            window.show()
            window.refresh_devices()
            window.open_paths([video])
            window.find_wells()
            window.detect()
            while window.task or not window.found_devices:
                QTest.qWait(50)
            if run is None:
                window.start_analysis()
                while window.task:
                    QTest.qWait(50)
                run = window.last_run
                window.open_paths([video])
                window.detect()
                while window.task:
                    QTest.qWait(50)
            for step in range(7) if args.all else (ANALYSIS, EDITOR):
                window.nav.setCurrentRow(step)
                if step == REVIEW:
                    window.open_paths([run])
                    window.set_position(90)
                if step == EDITOR:
                    window.editor.open_run(run)
                    window.editor._step_issue(1)
                    QTest.qWait(800)
                QTest.qWait(300)
                name = {ANALYSIS: "ui", EDITOR: "editor"}.get(step, f"step{step+1}")
                window.grab().save(str(args.folder/f"{name}-{language}.png"))
            window.editor._saved_version = window.editor.doc.version
            window.close()
    app.quit()


if __name__ == "__main__":
    main()
