# EyeTracker Overlay

Webcam-based gaze tracker with a transparent, always-on-top, click-through screen overlay — built for streaming (Windows).

## Features
- MediaPipe Face Landmarker + ResNet34 ONNX gaze model (DirectML acceleration)
- 9 / 13 / 16-point calibration
- Overlay styles: ghost, ring, dot, trail — adjustable color, size and opacity
- Smoothing filter and blink detection

## Requirements
- Windows 10/11
- Python 3.11 – 3.13
- A webcam

## Installation
```bash
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
```
The models (`models/`) are downloaded automatically on first run.

## Usage
Run `Baslat.bat` or:
```bash
.venv\Scripts\python run.py
```
Settings and calibration data are stored locally in `data/` (not tracked by git).

## Tests
```bash
.venv\Scripts\python -m pytest
```

## Models
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) (Google)
- [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) — ResNet34 gaze weights

Model weights are subject to their respective licenses.
