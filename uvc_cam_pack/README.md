# zVision Lab

[English](README.md) | [繁體中文（台灣）](readme_TW.md)

Record animals, detect them with YOLO, track every individual, and correct the tracks, all in one window. Works with UVC cameras, videos and photo sequences. The interface is available in Traditional Chinese (Taiwan), English and Japanese.

zVision Lab was called **UVC Lab** up to version 0.3. It replaces the deprecated `yolo_tracker_GUI`.

![Detect and track](docs/ui-en.png)

*Pictures on this page show a simulated plate.*

## Download for Windows

Download **`zVision-Lab-0.4.0-Windows-x64.exe`** from the [release page](https://github.com/LBK888/zVision/releases/tag/zvision-lab-v0.4.0) and run it. Python and FFmpeg are not required. The first start takes a while because the program unpacks itself.

The program runs on the CPU as downloaded. To use a graphics card and idtracker.ai, choose **Settings and tools → AI components** once. It downloads about 3 GB, needs 12 GB of free space during installation, and does not touch other Python installations. The device list needs the components for NVIDIA GPUs and Intel NPUs.

The EXE is not code-signed; compare its SHA-256 with the checksums on the release page. Settings, models and logs are stored in `%LOCALAPPDATA%\zVision Lab` (or `%LOCALAPPDATA%\UVC Lab` if you used an earlier version).

## How it works

**Drop a file anywhere in the window**, whichever step is open: a video, a photo folder, a model, an experiment folder, a settings file, or a track file. You can start at any step.

| Step | What you do |
|---|---|
| 01 Camera | Find cameras, set resolution, exposure and focus, open the live image |
| 02 Areas and scale | On the image: draw areas, divide them into a grid, or let **Find wells** do it. Draw a line of known length to set the scale |
| 03 Recording | Interval, duration, what to save |
| 04 Detect and track | Choose a model, press **Detect** to count the animals, check them on the image, start the analysis |
| 05 Check and edit tracks | Go through the doubtful moments and correct them |
| 06 Hardware and log | External motion controller, temperature sensor, log |
| 07 Results | Play back, export to Excel, redraw the video |

Settings that can be read from the file are filled in for you: video frame rate, photo interval (from file names, then EXIF, then file times; never zero), number of wells, number of animals and the fastest available device.

### Number of animals

Enter `3` when every ROI has three animals, and `3, r01_c02=5, r02_c03=0` when row 1 column 2 has five and row 2 column 3 is empty. IDs then stay 1 to N for the whole recording, with every tracking method. Leave the field empty if the number is unknown.

**Detect** looks at 12 frames and fills in the number. Correct it on the image: click an object and press Delete, drag a box around a missed one, or give it a fixed ID.

### Tracking methods

| Method | Use |
|---|---|
| **Hybrid** (default) | Runs UKF, fixed-number tracking and idtracker.ai in every ROI, and keeps the more reliable result. The slowest |
| idtracker.ai | Recognizes individuals by appearance. Only for videos with a known number of animals, at least 300 frames |
| UKF, SORT, ByteTrack | Fast, position only |

Hybrid uses idtracker.ai in an ROI only if its own quality measures are high enough (silhouette ≥ 0.91, estimated accuracy ≥ 0.95, coverage ≥ 0.90). Otherwise it keeps the fixed-number result. Without a number of animals, only UKF runs. The results page says which result was used in each ROI and why.

Test on 12 wells of 20 FPS zebrafish video (38 fish, same detections):

| Method | IDF1 | Changes to the wrong fish |
|---|---|---|
| UKF | 16.7% | 9 (but 1,929 IDs instead of 38) |
| Fixed number | 86.5% | 23 |
| idtracker.ai in every well, gaps filled | 91.2% | 68 |
| **Hybrid** | **97.0%** | **8** |

The rules were chosen with these same 12 wells, and the reference was checked only at doubtful moments, so expect lower numbers on other recordings. [Details and limits](docs/validation.md)

Time: a 75-second, six-well video took 11 minutes on an RTX 5090, 7 of them for idtracker.ai.

### Checking and editing

![Check and edit tracks](docs/editor-en.png)

Step 05 lists moments where the trackers disagree, jumps, crossings and gaps. For each one, **replay** it, **accept** the suggestion, or **keep** the current result. If neither is right, cut, merge, swap, delete or draw boxes yourself. Every edit can be undone.

**Apply to results** writes the corrections to the experiment and updates Excel and the video. The original detections are kept. You can also edit tracks that were made elsewhere: drop a video with its Excel, CSV or SQLite track file.

### Models

The model menu lists the models on your computer and those in the lab's [Hugging Face repository](https://huggingface.co/leobk/zVision); choosing one of the latter downloads and verifies it. You can also drop your own `.pt` file. The two bundled YOLO26 models know everyday objects only and are meant for trying out the program.

### Updates

Once a day at start, the program asks GitHub whether a newer version exists and then shows a button. You can also check under **Settings and tools**. The EXE is downloaded beside the current one and verified. A source checkout is updated with `git pull --ff-only`, which never overwrites your changes.

## Run from source

```powershell
cd uvc_cam_pack
.\install.ps1
.\start.bat
```

This needs Python 3.12 or newer, and FFmpeg on `PATH` for recording videos. `python -m uvc_lab --demo` starts with simulated cameras. The Python package is still called `uvc_lab`, so existing scripts keep working.

[Analyze Google Drive videos on a Colab GPU](https://colab.research.google.com/github/LBK888/zVision/blob/main/uvc_cam_pack/notebooks/uvc_lab_colab.ipynb) (idtracker.ai is not available there).

## Without the window

```powershell
python -m uvc_lab --config profiles/demo.json --capture
python -m uvc_lab --config your-settings.json --analyze G:\experiment
```

```json
{"tracker": "hybrid", "animals_per_roi": 3, "animals_by_roi": {"r01_c02": 5, "r02_c03": 0}}
```

`profiles/` contains starting points for recording; they are requested settings, not guaranteed camera capabilities. MCP tools for agents and the Excel columns are described in [docs/agents.md](docs/agents.md).

## Output

```text
settings.json       Complete settings; the API token is removed
manifest.json       State, versions, camera settings, tracking summary per ROI
records.sqlite      Frames, detections, tracks, results of every tracker, sensors
models.json         Models used, with SHA-256
report.xlsx         Spots, Frames, Detections, Tracks, Keypoints, Segments, Environment
videos/             Video with boxes and IDs, one per ROI
roi/                Video of each ROI, used by step 05 and idtracker.ai (base/ for photos)
idtracker/          idtracker.ai files
edits/              Progress of step 05
```

For more than 1,000 images, Excel leaves out the outline points and full records, which would fill millions of rows. `records.sqlite` always contains them.

## Limits

- Two animals can still exchange IDs after touching or disappearing together. Check these moments in step 05.
- idtracker.ai needs individuals that look different. With similar animals its quality measures are low and hybrid falls back to the fixed number.
- No physical UVC camera has been tested with this version. Camera controls, FPS, USB load and long recordings need testing on your hardware.
- Several cameras are coordinated by software, not by a hardware trigger.
- "Raw" images are decoded, unprocessed 8-bit images, not sensor data.
- Physical units need a scale, measured on the corrected image.

## Development

```powershell
python -m pip install -e '.[ai,test]'
python -m pytest -q
python tools/render_ui.py
```

[Windows build](packaging/README.md) · [Hardware API](docs/hardware-api.md) · [Design notes](docs/analysis-design.md) · [Validation](docs/validation.md) · [Third-party software](THIRD_PARTY.md)
