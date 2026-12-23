# EyeTracker Overlay

Webcam-based gaze tracker with a transparent, always-on-top, click-through screen overlay — built for streaming (Windows and Linux).

## Features
- MediaPipe Face Landmarker iris + head-pose tracking, plus a ResNet34 ONNX gaze model on the GPU (DirectML on Windows, WebGPU/Vulkan on Linux); without a fast GPU it falls back to iris-only tracking
- 9 / 13 / 16-point calibration with a light, distance and framing check first; it repeats targets that do not fit and measures the real error at the end
- Overlay styles: ghost, ring, dot, trail — adjustable color, size and opacity
- Smoothing filter and blink detection
- Shared rooms: friends watching your stream appear on your screen as named markers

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
Settings and calibration data are stored locally in `data/` (not tracked by git). `data/calibration_samples.json` holds the measured angles of the last calibration, without images, so accuracy problems can be examined.

### Shared room
Several people can show where they look on one shared screen, for example a Discord stream.

1. The person sharing the screen opens the **Oda** tab, enters a name, clicks **Oda aç** and sends the code to the others.
2. The others paste the code, click **Odaya katıl**, put the stream in full screen on the monitor chosen under **Ekran**, and calibrate on it.
3. Their markers appear on the host's screen, and through the stream everyone sees them.

Nobody needs a static IP, an open port or a certificate. Connections are made with [iroh](https://www.iroh.computer): peer to peer and end-to-end encrypted, through a relay when the networks allow no direct route. The default relays are n0's free public ones, which come without an uptime guarantee. Only the name, marker color and gaze position are sent, never the camera image; people in a room can see each other's IP address.

A viewer sees the stream with a delay, so their marker lags behind on fast-moving content. The room code stays the same between runs (`data/room.json`); removing someone renews it. After updating from a version without rooms, run the installation step again to get the `iroh` package.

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
