"""Runtime configuration for locally saved, frozen artifacts."""
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

ROOT = Path(__file__).resolve().parents[1]
Device = Literal["auto", "cpu", "cuda"]


@dataclass(frozen=True)
class Settings:
    model_dir: Path = ROOT / "models"
    report_dir: Path = ROOT / "reports"
    device: Device = "auto"

    def __post_init__(self) -> None:
        if self.device not in ("auto", "cpu", "cuda"):
            raise ValueError("SENTIMENT_DEVICE must be auto, cpu, or cuda")

    @classmethod
    def from_environment(cls) -> "Settings":
        return cls(
            model_dir=Path(os.environ.get("SENTIMENT_MODEL_DIR", ROOT / "models")).resolve(),
            report_dir=Path(os.environ.get("SENTIMENT_REPORT_DIR", ROOT / "reports")).resolve(),
            device=os.environ.get("SENTIMENT_DEVICE", "auto"),
        )
