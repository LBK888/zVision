# Agent interfaces

Install from the uvc_cam_pack source directory with `python -m pip install -e ".[ai,agent]"`. The GUI EXE bundles the imaging runtime. The MCP host launches the source installation with the selected Python interpreter.

```json
{"mcpServers":{"zvision-lab":{"command":"G:/uvc_cam_pack/.venv/Scripts/python.exe","args":["-m","uvc_lab.mcp_server"]}}}
```

Replace the example interpreter with an absolute path on the agent machine. Use absolute profile, model, source and storage paths when the host starts in another directory. Copy the supplied `skills/zvision-lab` folder into the agent's skill directory.

| MCP tool | JSON CLI command after `python -m uvc_lab.agent` | Result |
|---|---|---|
| validate_profile(profile) | validate PROFILE | Profile validation and disk estimate |
| capture(profile) | capture PROFILE | Completed capture directory |
| analyze(profile, source) | analyze PROFILE RUN_VIDEO_OR_IMAGES | Analysis directory and workbook |
| export_report(source) | export RUN | Rebuilt report.xlsx |

CLI stdout is a JSON object. Errors return exit status 1 and an error message. Capture uses the profile's cameras, motion controller and duration. Use a finite duration. The demo profile is suitable for software-only testing. Allow the MCP client sufficient time for a capture or analysis call. Existing GUI and headless options remain available with `python -m uvc_lab --help`.

## Tracking

`analysis.tracker` accepts `hybrid` (default), `idtracker`, `ukf`, `sort`, `bytetrack` and `single`. Set `animals_per_roi`, and `animals_by_roi` for wells that differ; IDs then stay 1 to N with every tracker. `fixed` from version 0.3 is still accepted. `single` follows one animal per ROI in front of a fixed camera without a model; it needs at least 3 images.

`analysis.overlays` chooses what the annotated video shows: `boxes`, `masks`, `class`, `confidence`, `ids`, `keypoints`, `trails`, `trails_long`, `velocity`, `timestamp`. Profiles with the former `labels` key still open.

`hybrid` needs the number of animals, a video of at least 300 frames and the AI components to use idtracker.ai. Install the components once from the window, or set `ZVISION_LAB_ENGINE` to an existing environment. Expect one to ten minutes per ROI on a GPU. `summary.tracking` in `manifest.json` lists for every ROI which result was `chosen`, the quality measures of idtracker.ai, why it was skipped, and how many `differences` the other results have. The `candidates` table in `records.sqlite` holds every result.

## Workbook

Spots is sheet 1 for SOMTrack coordinate-table imports. Each row is a positive, associated detection. TRACK_ID combines stream and identity. POSITION_X/Y are measured bounding-box centers in tile pixels. POSITION_T is elapsed acquisition time in seconds for analysis runs. Assign experimental groups and replicates in SOMTrack. Capture alone has no tracks. For sheets exceeding Excel's row limit, load each numbered Spots sheet with the same experimental assignment.

Keypoints and Segments report model-level measurements in tile pixels, with zero-based point and vertex indices. Above 1,000 images, Segments and the JSON columns leave out outlines and masks; read them from `records.sqlite`. Use the positive column to filter low-confidence evidence. Segments includes disconnected components and holes, with parent_contour = -1 for roots. Older polygon-only data exports its stored vertices. Custom pose models can supply comma-separated joint names in the model table or an ordered keypoint_labels array in JSON. Unnamed points have stable indexed labels.

## Recording and disk use

The 2 MP profile requests a 30 FPS camera stream and writes a 20 FPS MP4. Choose the 1 MP / 30 FPS profile when you want 30 FPS output. The selected camera mode and the host's measured acquisition rate determine how many independent observations are available. Set the output FPS to the target sampling rate. Continuous recording logs dropped and duplicated CFR frames. Timelapse writes one video frame per acquisition. The video-frame references in new runs identify actual encoded observations.

H.264 CRF 15 and a 40 Mbps cap are the supplied MP4 settings. Lower CRF requests higher quality within the bitrate limit. At 40 Mbps, one stream can use roughly 18 GB per hour plus overhead. Each ROI tile records its own stream. AVI uses MJPEG quality 2 with 4:4:4 chroma. MKV uses FFV1 to preserve decoded tile pixels exactly, with file size dependent on the image. Storage estimates for these two formats are conservative.

Video-only mode omits raw and processed per-frame stills during capture. Analysis currently writes a PNG base cache for overlay editing, so place analysis output on a drive with sufficient space. Runs recorded with 0.1.0 can still use their saved image sequences. A video-only 0.1.0 run lacks the per-observation segment references needed to reconstruct the original analysis timeline.
