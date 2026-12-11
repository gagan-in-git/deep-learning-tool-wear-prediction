import numpy as np
import pandas as pd
import pytest

from src.data import CutObservation, discover_dataset, load_sensor, make_windows


def test_make_windows_has_expected_count():
    signal = np.arange(100).reshape(100, 1)
    windows = make_windows(signal, window_size=20, step_size=10)
    assert windows.shape == (9, 20, 1)


def test_make_windows_rejects_short_signal():
    with pytest.raises(ValueError, match="smaller than window size"):
        make_windows(np.zeros((5, 7)), window_size=10, step_size=5)


def test_discovery_matches_sensors_to_wear(tmp_path):
    cutter = "c1"
    cutter_dir = tmp_path / cutter
    cutter_dir.mkdir()
    pd.DataFrame({
        "cut": [1, 2],
        "flute_1": [1.0, 2.0],
        "flute_2": [1.5, 2.5],
        "flute_3": [2.0, 3.0],
    }).to_csv(cutter_dir / "c1_wear.csv", index=False)
    nested = cutter_dir / cutter
    nested.mkdir()
    pd.DataFrame(np.zeros((20, 7))).to_csv(nested / "c_1_1.csv", index=False, header=False)
    pd.DataFrame(np.zeros((20, 7))).to_csv(nested / "c_1_2.csv", index=False, header=False)
    observations = discover_dataset(tmp_path, (cutter,))
    assert [o.cut_id for o in observations] == [1, 2]
    assert observations[0].wear_value == pytest.approx(1.5)


def test_load_sensor_requires_seven_channels(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame(np.zeros((10, 6))).to_csv(path, index=False, header=False)
    with pytest.raises(ValueError, match="7 channels"):
        load_sensor(path)
