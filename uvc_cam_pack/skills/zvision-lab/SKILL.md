---
name: zvision-lab
description: Record UVC camera sessions, detect and track animals in videos, recorded runs and image sequences with YOLO, or regenerate tracking workbooks for SOMTrack using zVision Lab (formerly UVC Lab).
---

Use the local MCP tools or the matching `python -m uvc_lab.agent` commands. Resolve profile, input and output paths on the server machine. Start with `validate_profile` (CLI `validate PROFILE`) for a new profile. Use an explicit duration for agent capture. A profile with a demo source simulates acquisition.

For video-only capture, set `storage.video=true`, `raw=false`, `processed=false`. Choose MP4 for compact recording or MKV for lossless FFV1. Pass the complete capture run directory to `analyze PROFILE SOURCE` to preserve acquisition timestamps and ROI masks. Set custom pose labels in model order using `analysis.models[].keypoint_labels`.

When the number of animals in each ROI is known, set `animals_per_roi`, and `animals_by_roi` such as `{"r01_c02": 5}` for wells that differ. Keep `analysis.tracker="hybrid"` unless the user wants a fast result. After the run, read `summary.tracking`, `summary.fixed_number` and `summary.unknown_rois` in `manifest.json`: `chosen` names the result used in each ROI, `differences` counts moments to check in step 05 of the window, and frequent `frames_with_more` suggests the number is too low. IDs can still swap after animals touch.

Use `export SOURCE` to regenerate a workbook from stored measurements. Read Spots for SOMTrack, Keypoints for named pose coordinates, and Segments for ordered contour vertices. Group geometry by stream, sequence, object and model. Distinguish missing observations from coordinates equal to zero.
