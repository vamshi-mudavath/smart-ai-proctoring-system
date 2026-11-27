"""Face detection (YuNet) and face authentication (SFace) with OpenCV."""
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .config import MODEL_DIR, SFACE_FILE, SFACE_URLS, YUNET_FILE, YUNET_URLS


def _download(urls: list[str], dest: Path) -> Path:
    """Download a model file once, trying each mirror in turn."""
    if dest.exists() and dest.stat().st_size > 10_000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            print(f"Downloading {dest.name} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) < 10_000:          # an error page, not a model
                raise ValueError("file too small")
            dest.write_bytes(data)
            return dest
        except Exception as err:            # try the next mirror
            errors.append(f"{url}: {err}")
    raise RuntimeError(f"Could not download {dest.name}. Put it in {dest.parent} manually.\n" + "\n".join(errors))


class FaceAuthenticator:
    def __init__(self, match_threshold: float = 0.363):
        det_path = _download(YUNET_URLS, MODEL_DIR / YUNET_FILE)
        rec_path = _download(SFACE_URLS, MODEL_DIR / SFACE_FILE)
        self.detector = cv2.FaceDetectorYN.create(str(det_path), "", (320, 320), 0.8, 0.3, 5000)
        self.recognizer = cv2.FaceRecognizerSF.create(str(rec_path), "")
        self.match_threshold = match_threshold
        self.reference = None  # embedding of the registered candidate

    def detect(self, frame: np.ndarray) -> np.ndarray:
        """Return an array of faces (x, y, w, h, landmarks..., score); empty if none."""
        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(frame)
        return faces if faces is not None else np.empty((0, 15), dtype=np.float32)

    def embed(self, frame: np.ndarray, face: np.ndarray) -> np.ndarray:
        aligned = self.recognizer.alignCrop(frame, face)
        return self.recognizer.feature(aligned)

    def register(self, frame: np.ndarray) -> tuple[bool, str]:
        faces = self.detect(frame)
        if len(faces) == 0:
            return False, "No face found. Look at the camera in good light."
        if len(faces) > 1:
            return False, "More than one face found. Only the candidate should be in view."
        self.reference = self.embed(frame, faces[0])
        return True, "Face registered."

    def save_reference(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.reference)

    def load_reference(self, path: Path) -> bool:
        if path.exists():
            self.reference = np.load(path)
            return True
        return False

    def similarity(self, frame: np.ndarray, face: np.ndarray) -> float:
        emb = self.embed(frame, face)
        return float(self.recognizer.match(self.reference, emb, cv2.FaceRecognizerSF_FR_COSINE))

    def is_candidate(self, frame: np.ndarray, face: np.ndarray) -> bool:
        return self.reference is not None and self.similarity(frame, face) >= self.match_threshold
