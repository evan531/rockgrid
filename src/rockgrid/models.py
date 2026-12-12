"""Data models and JSON serialization for rockgrid beatmaps."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

STEM_NAMES: tuple[str, ...] = ("vocals", "drums", "bass", "other")


@dataclass
class Bar:
    """Represents a single musical bar anchored at its downbeat."""

    index: int
    start_sec: float
    beats: int
    local_bpm: float
    warp: bool = True
    flagged: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": int(self.index),
            "start_sec": round(float(self.start_sec), 6),
            "beats": int(self.beats),
            "local_bpm": round(float(self.local_bpm), 3),
            "warp": bool(self.warp),
            "flagged": bool(self.flagged),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Bar:
        return cls(
            index=int(data["index"]),
            start_sec=float(data["start_sec"]),
            beats=int(data["beats"]),
            local_bpm=float(data["local_bpm"]),
            warp=bool(data.get("warp", True)),
            flagged=bool(data.get("flagged", False)),
        )


@dataclass
class BeatMap:
    """Editable beatmap stored as beatmap.json in a project workspace."""

    source_file: str
    sample_rate: int
    num_samples: int
    detected_median_bpm: float
    target_bpm: float
    bars: list[Bar]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_file": str(self.source_file),
            "sample_rate": int(self.sample_rate),
            "num_samples": int(self.num_samples),
            "detected_median_bpm": round(float(self.detected_median_bpm), 3),
            "target_bpm": round(float(self.target_bpm), 3),
            "bars": [bar.to_dict() for bar in self.bars],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeatMap:
        return cls(
            source_file=str(data["source_file"]),
            sample_rate=int(data["sample_rate"]),
            num_samples=int(data["num_samples"]),
            detected_median_bpm=float(data["detected_median_bpm"]),
            target_bpm=float(data["target_bpm"]),
            bars=[Bar.from_dict(item) for item in data.get("bars", [])],
        )

    def save(self, path: Path) -> None:
        """Write beatmap JSON with explicit UTF-8 encoding."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: Path) -> BeatMap:
        """Load beatmap JSON with explicit UTF-8 encoding."""
        raw = path.read_text(encoding="utf-8")
        return cls.from_dict(json.loads(raw))
