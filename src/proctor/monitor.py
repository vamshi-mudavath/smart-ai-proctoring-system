"""Suspicious-activity scoring, violation log and automatic termination.

This module has no camera or UI code, so the rules can be unit-tested.
"""
import csv
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from .config import ProctorConfig

LABELS = {
    "no_face": "No face visible",
    "multiple_faces": "Multiple faces detected",
    "identity_mismatch": "Face does not match registered candidate",
    "phone": "Mobile phone detected",
    "book": "Book / notes detected",
    "tab_switch": "Exam window lost focus (tab/app switch)",
}


@dataclass
class Violation:
    timestamp: str
    kind: str
    description: str
    points: int
    total_score: int


class ViolationMonitor:
    """Turns per-frame observations into confirmed, scored, logged violations."""

    def __init__(self, candidate: str, config: ProctorConfig | None = None,
                 log_dir: Path | None = None, clock=time.monotonic):
        self.config = config or ProctorConfig()
        self.candidate = candidate
        self.clock = clock
        self.score = 0
        self.terminated = False
        self.violations: list[Violation] = []
        self._streak = {kind: 0 for kind in self.config.weights}
        self._last_counted = {}
        self.log_path = None
        if log_dir is not None:
            log_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe = "".join(c if c.isalnum() else "_" for c in candidate) or "candidate"
            self.log_path = log_dir / f"violations_{safe}_{stamp}.csv"
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(["timestamp", "candidate", "violation", "description", "points", "total_score"])

    def observe(self, active: set[str]) -> list[Violation]:
        """Report which violation types are visible in the current check.

        Returns the violations that were newly confirmed and scored.
        """
        if self.terminated:
            return []
        new = []
        for kind in self.config.weights:
            if kind in active:
                self._streak[kind] += 1
                needed = 1 if kind == "tab_switch" else self.config.confirm_frames
                if self._streak[kind] >= needed and self._cooled_down(kind):
                    new.append(self._record(kind))
                    if self.terminated:
                        break
            else:
                self._streak[kind] = 0
        return new

    def _cooled_down(self, kind: str) -> bool:
        last = self._last_counted.get(kind)
        return last is None or self.clock() - last >= self.config.cooldown_seconds

    def _record(self, kind: str) -> Violation:
        points = self.config.weights[kind]
        self.score += points
        self._last_counted[kind] = self.clock()
        v = Violation(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), kind, LABELS[kind], points, self.score)
        self.violations.append(v)
        if self.log_path:
            with open(self.log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([v.timestamp, self.candidate, v.kind, v.description, v.points, v.total_score])
        if self.score >= self.config.termination_threshold:
            self.terminated = True
        return v

    @property
    def risk_level(self) -> str:
        ratio = self.score / self.config.termination_threshold
        return "Low" if ratio < 0.34 else "Medium" if ratio < 0.67 else "High"

    def summary(self) -> dict:
        counts = {}
        for v in self.violations:
            counts[v.kind] = counts.get(v.kind, 0) + 1
        return {"candidate": self.candidate, "score": self.score, "risk": self.risk_level,
                "terminated": self.terminated, "violations": len(self.violations), "by_type": counts,
                "log_file": str(self.log_path) if self.log_path else None}
