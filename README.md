---
license: apache-2.0
---
**zVision is trained yolo package for zebrafish research**

## Camera acquisition and tracking: use zVision Lab

**`yolo_tracker_GUI` is deprecated. Use [zVision Lab (`uvc_cam_pack`)](uvc_cam_pack/README.md) for new camera acquisition, timelapse, YOLO analysis, and tracking workflows.** The legacy code remains available for reference and existing experiments.

- [zVision Lab documentation — English](uvc_cam_pack/README.md)
- [zVision Lab 使用說明 — 台灣繁體中文](uvc_cam_pack/readme_TW.md)
- [Windows x64 single-file EXE](https://github.com/LBK888/zVision/releases/tag/zvision-lab-v0.5.1) — no Python installation required; graphics card support and idtracker.ai can be added from within the program.

zVision Lab (formerly UVC Lab) records from UVC cameras, detects animals with YOLO, tracks a known number of individuals per well by combining position and appearance (idtracker.ai), and lets you check and correct the tracks on the video. It can also fine-tune a model with your own images. It downloads the models below directly. Its interface supports Traditional Chinese (Taiwan), English, and Japanese.

**`yolo_tracker_GUI` 已停止作為新工作流程使用（deprecated）。新的攝影、縮時拍攝與追蹤分析請改用 [`uvc_cam_pack` / zVision Lab](uvc_cam_pack/readme_TW.md)。** 舊程式保留供既有實驗與參考使用。

## Zebrafish models

Currently, we are open-sourcing three vision models:

1. zVision-widecam: A wide-angle camera/webcam model designed for top-view segmentation and tracking of 5–10 dpf larvae.
2. zVision-stereom: Optimized for analyzing 5–10 dpf fish under a stereomicroscope.
3. zVision-adultsys: Enables keypoint tracking for adult fish in tanks or standalone systems.

Lab Webpage: [http://lbk.tw/](http://lbk.tw/)

Model download:
[https://huggingface.co/leobk/zVision/](https://huggingface.co/leobk/zVision/)

zVision-widecam fine-tuned from YOLOv11:  
![image](https://github.com/user-attachments/assets/8b0ddb52-cee3-42de-a2f9-4de66d66858b)

 zVision-adultsys model demo on Raspberry Pi4:  
![image](https://github.com/user-attachments/assets/786382d0-2980-4002-aba2-adebb485704e)

