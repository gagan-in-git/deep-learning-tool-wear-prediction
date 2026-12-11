from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


SENSOR_CHANNEL_NAMES = (
    "Force X", "Force Y", "Force Z",
    "Vibration X", "Vibration Y", "Vibration Z", "AE-RMS",
)


@dataclass
class CutObservation:
    cutter_id: str
    cut_id: int
    sensor_path: Path
    wear_value: float


def discover_dataset(dataset_root: Path, cutters: tuple[str, ...]) -> list[CutObservation]:
    observations = []
    for cutter in cutters:
        cutter_dir = dataset_root / cutter
        if not cutter_dir.is_dir():
            raise FileNotFoundError(f"Missing cutter directory: {cutter_dir}")
        wear_path = cutter_dir / f"{cutter}_wear.csv"
        if not wear_path.exists():
            raise FileNotFoundError(f"Missing wear file: {wear_path}")
        wear = pd.read_csv(wear_path)
        required = {"cut", "flute_1", "flute_2", "flute_3"}
        if not required.issubset(wear.columns):
            raise ValueError(f"Unexpected wear columns in {wear_path}: {list(wear.columns)}")
        numeric = wear[list(required)].apply(pd.to_numeric, errors="raise")
        wear["cut"] = numeric["cut"].astype(int)
        wear["wear_value"] = numeric[["flute_1", "flute_2", "flute_3"]].mean(axis=1)
        wear = wear.set_index("cut", drop=False)
        sensor_dir = cutter_dir / cutter if (cutter_dir / cutter).is_dir() else cutter_dir
        sensor_paths = sorted(sensor_dir.glob(f"c_{cutter[1:]}_*.csv"))
        sensor_paths = [p for p in sensor_paths if "wear" not in p.name.lower()]
        sensor_ids = set()
        for path in sensor_paths:
            match = re.fullmatch(rf"c_{re.escape(cutter[1:])}_(\d+)\.csv", path.name, flags=re.I)
            if not match:
                continue
            cut_id = int(match.group(1))
            sensor_ids.add(cut_id)
            if cut_id not in wear.index:
                raise ValueError(f"Sensor cut {cutter}/{cut_id} has no wear measurement")
            observations.append(CutObservation(cutter, cut_id, path, float(wear.loc[cut_id, "wear_value"])))
        wear_ids = set(wear.index.astype(int))
        if sensor_ids != wear_ids:
            raise ValueError(
                f"Sensor/wear mismatch for {cutter}: "
                f"sensor_only={sorted(sensor_ids-wear_ids)}, wear_only={sorted(wear_ids-sensor_ids)}"
            )
    return sorted(observations, key=lambda x: (x.cutter_id, x.cut_id))


def load_sensor(path: Path) -> np.ndarray:
    signal = pd.read_csv(path, header=None).to_numpy(dtype=np.float64)
    if signal.ndim != 2 or signal.shape[1] != 7 or signal.shape[0] < 2:
        raise ValueError(f"Expected a signal with 7 channels in {path}; shape={signal.shape}")
    if not np.isfinite(signal).all():
        raise ValueError(f"Non-finite sensor value in {path}")
    return signal


def make_windows(signal: np.ndarray, window_size: int, step_size: int) -> np.ndarray:
    if len(signal) < window_size:
        raise ValueError(f"Signal length {len(signal)} is smaller than window size {window_size}")
    count = (len(signal) - window_size) // step_size + 1
    return np.asarray([signal[i:i + window_size] for i in range(0, count * step_size, step_size)])


def fit_channel_scaler(observations: list[CutObservation], window_size: int, step_size: int):
    sums = np.zeros(7, dtype=np.float64)
    sums_sq = np.zeros(7, dtype=np.float64)
    count = 0
    for observation in observations:
        windows = make_windows(load_sensor(observation.sensor_path), window_size, step_size)
        sums += windows.sum(axis=(0, 1))
        sums_sq += (windows * windows).sum(axis=(0, 1))
        count += windows.shape[0] * windows.shape[1]
    mean = sums / count
    std = np.sqrt(np.maximum(sums_sq / count - mean * mean, 1e-12))
    return mean.astype(np.float32), std.astype(np.float32)


class WindowDataset(Dataset):
    def __init__(
        self,
        observations: list[CutObservation],
        window_size: int,
        step_size: int,
        mean: np.ndarray | None = None,
        std: np.ndarray | None = None,
    ) -> None:
        self.mean = np.zeros(7, dtype=np.float32) if mean is None else mean
        self.std = np.ones(7, dtype=np.float32) if std is None else std
        samples, targets, cutter_ids, cut_ids = [], [], [], []
        for observation in observations:
            windows = make_windows(load_sensor(observation.sensor_path), window_size, step_size)
            windows = (windows - self.mean) / self.std
            samples.extend(windows.astype(np.float32))
            targets.extend([observation.wear_value] * len(windows))
            cutter_ids.extend([observation.cutter_id] * len(windows))
            cut_ids.extend([observation.cut_id] * len(windows))
        if not samples:
            raise ValueError("No windows were generated")
        self.samples = torch.from_numpy(np.asarray(samples)).permute(0, 2, 1)
        self.targets = torch.tensor(targets, dtype=torch.float32)
        self.cutter_ids = cutter_ids
        self.cut_ids = cut_ids

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        return self.samples[index], self.targets[index]
