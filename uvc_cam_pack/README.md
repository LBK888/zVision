# zVision Lab

[English](README.md) | [繁體中文（台灣）](readme_TW.md)

Record animals, detect them with YOLO, track every individual, and correct the tracks, all in one window. Works with UVC cameras, videos and photo sequences. The interface is available in Traditional Chinese (Taiwan), English and Japanese.

zVision Lab was called **UVC Lab** up to version 0.3. It replaces the deprecated `yolo_tracker_GUI`.

![Detect and track](docs/ui-en.png)

*Pictures on this page show a simulated plate.*

## Download for Windows

Download **`zVision-Lab-0.5.0-Windows-x64.exe`** from the [release page](https://github.com/LBK888/zVision/releases/tag/zvision-lab-v0.5.0) and run it. Python and FFmpeg are not required. The first start takes a while because the program unpacks itself.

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
| 07 Results | Play back, redraw the video, save path pictures, export to Excel, delete a record |
| 08 Fine-tuning | Label images, train a model for your animals, read the report |

Settings that can be read from the file are filled in for you: video frame rate, photo interval (from file names, then EXIF, then file times; never zero), number of wells, number of animals and the fastest available device.

### Areas: before recording or before tracking

If the image is divided into cells, the program asks when you start recording:

- **Record the whole image** (recommended if you will track): one file per camera. The cells are stored with it, and the analysis divides the image and tracks every cell on its own. You can still move the cells in step 04.
- **Save every cell**: one file per cell. The cells cannot be changed afterwards.

A single area is always saved as that area.

### While the analysis runs

The window shows the first image of the ROI in work and two bars in the middle: this ROI above, the whole analysis below, with the time so far and the time left. idtracker.ai does not report its progress; the upper bar keeps moving meanwhile.

### Number of animals

Enter `3` when every ROI has three animals, and `3, r01_c02=5, r02_c03=0` when row 1 column 2 has five and row 2 column 3 is empty. IDs then stay 1 to N for the whole recording, with every tracking method. Leave the field empty if the number is unknown.

**Detect** looks at 12 frames and fills in the number. Correct it on the image: click an object and press Delete, drag a box around a missed one, or give it a fixed ID.

### Output

- **Video**: tick what to draw and press **Redraw video**. Class, confidence and ID are separate choices. **Long trail** is twice as long as the normal trail.
- **Path picture**: the way of every animal during the whole recording in one picture. It changes on the screen as you change the options. **Create and save** writes PNG, JPEG or TIFF, for one ROI or for all.

| Option | Choices |
|---|---|
| Color | By ID (the colors of the video), by time (hsv colors, from red to magenta), one color |
| Background | Middle frame, median (without the animals), white, black |
| Scale bar | Needs the size of a pixel in µm, from step 02 or typed here |
| Title | Above the picture, so it hides no path |

One color depends on the background: black on white, white on black, otherwise the opposite of the average color. The opposite of a medium gray is the same gray, so it is made darker or lighter. A path is interrupted, not joined by a straight line, where an animal was not found on more than 10 images.

### Tracking methods

| Method | Use |
|---|---|
| **Hybrid** (default) | Runs UKF, fixed-number tracking and idtracker.ai in every ROI, and keeps the more reliable result. The slowest |
| idtracker.ai | Recognizes individuals by appearance. Only for videos with a known number of animals, at least 300 frames |
| UKF, SORT, ByteTrack | Fast, position only |
| Fixed camera, one object (no AI) | One animal per ROI in front of a fixed camera. Compares every image with the background; needs no model and no graphics card |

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

The **Order** button below the timeline changes how the tracks are listed: by ID, by problem (IDs that share a problem next to each other), by start time, or by end time.

**Apply to results** writes the corrections to the experiment and updates Excel and the video. The original detections are kept. You can also edit tracks that were made elsewhere: drop a video with its Excel, CSV or SQLite track file.

### Models

The model menu lists the models on your computer and those in the lab's [Hugging Face repository](https://huggingface.co/leobk/zVision); choosing one of the latter downloads and verifies it. You can also drop your own `.pt` file. The two bundled YOLO26 models know everyday objects only and are meant for trying out the program.

### Fine-tuning

Step 08 trains a model with your own images. Training needs an NVIDIA graphics card and the AI components (**Settings and tools** → **AI components**); data sets can be prepared and labeled without them.

1. **Data set**: open a zip downloaded from Roboflow (a YOLO format). Look through the images; draw, move and delete boxes, outlines and keypoints; rename or join classes; divide the images into training, validation and test again. Images can also be added from corrected tracking results, from the objects marked in step 04, or from a folder.
2. **Augmentation**: every kind is shown on one of your images at its strongest setting.
3. **Model and settings**: the base model (YOLO26, YOLO12, RT-DETR and others) is downloaded and verified. YOLO12 has no official weights for outlines and keypoints; those start from its box model.
4. **Training and reports**: charts during training, stop and continue, then a report as HTML and Excel with scores from the test images. **Track with this model** adds it to the model menu.

**Update ultralytics and models** installs the newest ultralytics beside the tested version, so it can be taken back at any time. Copies of one image and, if you wish, images of one recording always stay in the same part; otherwise the scores look better than they are.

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
