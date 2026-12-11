from dataclasses import dataclass, field
from pathlib import Path
import os


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "train"


@dataclass(frozen=True)
class Config:
    dataset_root: Path = field(default_factory=lambda: Path(os.getenv("PHM_DATASET_ROOT", str(DEFAULT_DATA_ROOT))))
    cutters: tuple[str, ...] = ("c1", "c4", "c6")
    window_size: int = int(os.getenv("PHM_WINDOW_SIZE", "1000"))
    step_size: int = int(os.getenv("PHM_STEP_SIZE", "500"))
    batch_size: int = int(os.getenv("PHM_BATCH_SIZE", "64"))
    epochs: int = int(os.getenv("PHM_EPOCHS", "40"))
    learning_rate: float = float(os.getenv("PHM_LEARNING_RATE", "1e-3"))
    weight_decay: float = float(os.getenv("PHM_WEIGHT_DECAY", "1e-4"))
    dropout: float = float(os.getenv("PHM_DROPOUT", "0.25"))
    patience: int = int(os.getenv("PHM_PATIENCE", "8"))
    random_seed: int = 42
    num_workers: int = 0
    output_root: Path = PROJECT_ROOT / "results"

    def validate(self) -> None:
        if self.window_size <= 1 or self.step_size <= 0:
            raise ValueError("window_size and step_size must be positive")
        if not self.dataset_root.exists():
            raise FileNotFoundError(
                f"Dataset root does not exist: {self.dataset_root}. "
                "Set PHM_DATASET_ROOT to a directory containing c1, c4, and c6."
            )
