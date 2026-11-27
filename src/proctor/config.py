"""All tunable settings in one place."""
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"
FACE_DIR = PROJECT_ROOT / "registered_faces"

# OpenCV Zoo models (downloaded automatically on first run; mirrors tried in order)
YUNET_FILE = "face_detection_yunet_2023mar.onnx"
SFACE_FILE = "face_recognition_sface_2021dec.onnx"
YUNET_URLS = [
    f"https://huggingface.co/opencv/face_detection_yunet/resolve/main/{YUNET_FILE}",
    f"https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/{YUNET_FILE}",
]
SFACE_URLS = [
    f"https://huggingface.co/opencv/face_recognition_sface/resolve/main/{SFACE_FILE}",
    f"https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/{SFACE_FILE}",
]
YOLO_WEIGHTS = "yolov8n.pt"  # downloaded automatically by ultralytics


@dataclass
class ProctorConfig:
    # Points added to the suspicious-activity score for each violation type
    weights: dict = field(default_factory=lambda: {
        "no_face": 2,            # candidate left the frame or looked away
        "multiple_faces": 5,     # someone else is in view
        "identity_mismatch": 10, # face does not match the registered candidate
        "phone": 8,              # mobile phone detected
        "book": 4,               # book / notes detected
        "tab_switch": 6,         # exam window lost focus
    })
    # The same violation is only counted once in this many seconds
    cooldown_seconds: float = 5.0
    # Exam is terminated automatically when the score reaches this value
    termination_threshold: int = 30
    # A violation must be seen in this many consecutive checks before it counts
    # (avoids false alarms from a single noisy frame); tab switches count at once
    confirm_frames: int = 3
    # Face recognition: cosine similarity needed to accept the candidate (SFace default 0.363)
    face_match_threshold: float = 0.363
    # How often (seconds) to re-check the candidate's identity during the exam
    identity_check_interval: float = 10.0
    # YOLO confidence needed to accept a phone/book detection
    object_confidence: float = 0.45
    # Run YOLO on every Nth camera frame to keep the UI smooth on a laptop CPU
    yolo_every_n_frames: int = 5
    exam_minutes: int = 10
