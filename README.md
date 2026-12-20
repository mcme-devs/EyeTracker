# EyeTracker Overlay

Webcam tabanlı göz takibi + yayınlar için şeffaf, her zaman üstte, tıklama geçirgen ekran overlay'i (Windows).

## Özellikler
- MediaPipe Face Landmarker + ResNet34 ONNX gaze modeli (DirectML hızlandırma)
- 9 / 13 / 16 noktalı kalibrasyon
- Overlay stilleri: ghost, ring, dot, trail; renk/boyut/opaklık ayarı
- Yumuşatma filtresi ve göz kırpma algılama

## Kurulum
```bash
python -m venv .venv
.venv\Scripts\pip install -e .[dev]
```
Python 3.11–3.13 gerekir. Modeller (`models/`) ilk çalıştırmada otomatik indirilir.

## Çalıştırma
`Baslat.bat` veya `python run.py`

## Test
```bash
.venv\Scripts\python -m pytest
```

## Kullanılan modeller
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker)
- [yakhyo/gaze-estimation](https://github.com/yakhyo/gaze-estimation) — ResNet34 gaze weights
