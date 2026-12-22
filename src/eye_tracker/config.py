"""Application configuration, presets, and JSON persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import sys
from pathlib import Path
from typing import Literal

from .room import clean_name

OverlayStyle = Literal["ghost", "ring", "dot", "trail"]
CalibrationMode = Literal["9-point", "13-point", "16-point"]
ResolutionPreset = Literal["1080p", "720p", "480p"]

if getattr(sys, "frozen", False):
    # Packaged build: keep data/ and models/ next to the executable.
    PROJECT_ROOT = Path(sys.executable).resolve().parent
else:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
CONFIG_PATH = DATA_DIR / "config.json"
CALIBRATION_PATH = DATA_DIR / "calibration.json"
# Measured angles of the last calibration, to compare models on real data. Never leaves the machine.
CALIBRATION_SAMPLES_PATH = DATA_DIR / "calibration_samples.json"
ROOM_PATH = DATA_DIR / "room.json"
FACE_LANDMARKER_MODEL_PATH = MODELS_DIR / "face_landmarker.task"
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
GAZE_ONNX_MODEL_PATH = MODELS_DIR / "resnet34_gaze.onnx"
GAZE_ONNX_MODEL_URL = (
    "https://github.com/yakhyo/gaze-estimation/releases/download/"
    "weights/resnet34_gaze.onnx"
)

RESOLUTION_PRESETS: dict[ResolutionPreset, tuple[str, int, int]] = {
    "1080p": ("1080p (1920 × 1080)", 1920, 1080),
    "720p": ("720p (1280 × 720)", 1280, 720),
    "480p": ("480p (640 × 480)", 640, 480),
}

COLOR_PRESETS: dict[str, tuple[str, str]] = {
    "coral": ("Mercan", "#F43F5E"),
    "cyan": ("Camgöbeği", "#22D3EE"),
    "amber": ("Kehribar", "#F59E0B"),
    "lime": ("Fıstık yeşili", "#A3E635"),
    "white": ("Beyaz", "#F8FAFC"),
}

STYLE_LABELS: dict[OverlayStyle, str] = {
    "ghost": "Baloncuk",
    "ring": "Halka",
    "dot": "Nokta",
    "trail": "Kuyruk",
}


@dataclass
class AppConfig:
    """User-configurable runtime settings."""

    camera_index: int = 0
    camera_resolution: ResolutionPreset = "1080p"
    monitor_index: int = 0
    mirror_camera: bool = True
    overlay_enabled: bool = True
    overlay_style: OverlayStyle = "ghost"
    overlay_color: str = "#22D3EE"
    overlay_size: int = 68
    overlay_opacity: float = 0.72
    show_trail: bool = True
    smoothing: float = 0.65  # 0.0 = raw/fast, 1.0 = ultra-smooth
    head_gain: float = 1.0   # 0.0 = eyes only, 1.0 = physical 27" monitor, up to 1.8 for huge screens
    calibration_mode: CalibrationMode = "13-point"
    show_preview: bool = True
    blink_threshold: float = 0.52
    room_name: str = ""  # shown next to the marker in a shared room

    def resolution_wh(self) -> tuple[int, int]:
        _, w, h = RESOLUTION_PRESETS.get(self.camera_resolution, RESOLUTION_PRESETS["1080p"])
        return w, h

    def save(self, path: Path = CONFIG_PATH) -> None:
        """Persist configuration to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = CONFIG_PATH) -> "AppConfig":
        """Load configuration from JSON, falling back to defaults on missing or invalid fields."""
        if not path.exists():
            return cls()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return cls()
            defaults = asdict(cls())
            filtered = {k: v for k, v in raw.items() if k in defaults}
            cfg = cls(**filtered)
            cfg.overlay_size = max(24, min(160, int(cfg.overlay_size)))
            cfg.overlay_opacity = max(0.15, min(1.0, float(cfg.overlay_opacity)))
            cfg.smoothing = max(0.0, min(1.0, float(cfg.smoothing)))
            cfg.head_gain = max(0.0, min(1.8, float(cfg.head_gain)))
            cfg.room_name = clean_name(cfg.room_name)
            if cfg.overlay_style not in STYLE_LABELS:
                cfg.overlay_style = "ghost"
            if cfg.calibration_mode not in ("9-point", "13-point", "16-point"):
                cfg.calibration_mode = "13-point"
            if cfg.camera_resolution not in RESOLUTION_PRESETS:
                cfg.camera_resolution = "1080p"
            return cfg
        except (OSError, ValueError, TypeError):
            return cls()
