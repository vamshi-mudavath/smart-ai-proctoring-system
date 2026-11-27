"""Prohibited-object detection with YOLOv8 (COCO classes)."""
from dataclasses import dataclass

# COCO class names used by YOLOv8
WATCHED = {"cell phone": "phone", "book": "book", "person": "person"}


@dataclass
class Detection:
    label: str       # phone / book / person
    confidence: float
    box: tuple       # x1, y1, x2, y2


class ObjectDetector:
    def __init__(self, weights: str = "yolov8n.pt", confidence: float = 0.45):
        from ultralytics import YOLO  # imported here so the rest of the app loads fast
        self.model = YOLO(weights)
        self.confidence = confidence

    def detect(self, frame) -> list[Detection]:
        result = self.model.predict(frame, conf=self.confidence, verbose=False)[0]
        found = []
        for box in result.boxes:
            name = result.names[int(box.cls)]
            if name in WATCHED:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
                found.append(Detection(WATCHED[name], float(box.conf), (x1, y1, x2, y2)))
        return found


def violations_from(faces_count: int, detections: list[Detection], identity_ok: bool | None) -> set[str]:
    """Translate what the camera sees into violation types for the monitor."""
    active = set()
    people = sum(1 for d in detections if d.label == "person")
    if faces_count == 0:
        active.add("no_face")
    if faces_count > 1 or people > 1:
        active.add("multiple_faces")
    if any(d.label == "phone" for d in detections):
        active.add("phone")
    if any(d.label == "book" for d in detections):
        active.add("book")
    if identity_ok is False:
        active.add("identity_mismatch")
    return active
