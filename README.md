# EyeTracker Overlay

Webcam-based gaze tracker with a transparent, always-on-top, click-through screen overlay — built for streaming (Windows and Linux).

## Features
- MediaPipe Face Landmarker iris + head-pose tracking, plus a ResNet34 ONNX gaze model on the GPU (DirectML on Windows, WebGPU/Vulkan on Linux); without a fast GPU it falls back to iris-only tracking
- 9 / 13 / 16-point calibration
- Overlay styles: ghost, ring, dot, trail — adjustable color, size and opacity
- Smoothing filter and blink detection

## Requirements
- Windows 10/11, or Linux (tested on KDE Plasma Wayland with an AMD GPU)
- Python 3.11 – 3.13
- A webcam

## Installation

### Windows
```bash
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
```
### Linux
```bash
uv sync --extra dev
```
- Your user must be in the `video` group to open the webcam (V4L2).
- The GPU model runs through `onnxruntime-webgpu` (Vulkan); ROCm is not needed.
- The app runs under XWayland (`QT_QPA_PLATFORM=xcb`) so the overlay can stay on top; set `QT_QPA_PLATFORM` yourself to override.
- Global shortcuts go through xdg-desktop-portal. On first start the app writes `~/.local/share/applications/io.github.eyetracker.Overlay.desktop` so the desktop can identify it (it also appears in the app menu); the desktop may ask you to approve the shortcuts. If you decline, use the buttons in the main window. You can change the keys in System Settings → Shortcuts → EyeTracker Overlay.

The models (`models/`) are downloaded automatically on first run.

## Usage
Windows: run `Baslat.bat` or `.venv\Scripts\python run.py`.

Linux: run `./baslat.sh` or `.venv/bin/python run.py`.

Global shortcuts: `Ctrl+Shift+E` overlay on/off, `Ctrl+Shift+C` calibrate, `Ctrl+Shift+P` pause, `Ctrl+Shift+R` recenter.
Settings and calibration data are stored locally in `data/` (not tracked by git).

Calibration files are saved as version 7. Older version 6 files still load (iris-only); recalibrate once to enable the GPU model. Older app versions cannot read version 7 files: recalibrate there or delete `data/calibration.json`.

## Tests
```bash
.venv\Scripts\python -m pytest      # Windows
.venv/bin/python -m pytest           # Linux
```

## Models
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Google)
- [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) — ResNet34 gaze weights

Model weights are subject to their respective licenses.

## Icons
UI icons are from [Lucide](https://lucide.dev) (ISC License).
