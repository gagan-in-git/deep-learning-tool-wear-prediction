# Deep Learning for Multisensor Tool-Wear Prediction Using Raw Sensor Signals

This repository is a standalone PyTorch research project for predicting CNC milling
tool wear from the raw seven-channel training signals in the PHM 2010 dataset.
The target is the arithmetic mean of three measured flute wear values:

`wear = (flute_1 + flute_2 + flute_3) / 3`

The implementation uses a 1D convolutional neural network over raw, standardized
sensor windows. It does not use the classical statistical feature engineering
implementation or artifacts from the separate classical tool-wear project.

## Sensor channels

1. Force X
2. Force Y
3. Force Z
4. Vibration X
5. Vibration Y
6. Vibration Z
7. AE-RMS

## Method

- Discover cuts and targets for C1, C4, and C6.
- Split at cutter level for Leave-One-Cutter-Out (LOCO) validation.
- Generate overlapping windows only after the cutter-level outer split.
- Standardize each channel using training-cutter window statistics only.
- Train a 1D CNN with MSE loss, Adam, learning-rate reduction, dropout,
  batch normalization, and cutter-held validation plus early stopping.
- Aggregate window predictions by arithmetic mean at cut level.
- Report cut-level MAE, RMSE, and R-squared against a train-cutter mean baseline.

## Dataset setup

This repository never downloads or embeds copyrighted/proprietary dataset data.
Place the PHM data in this shape:

```text
<dataset-root>/
  c1/
    c1_wear.csv
    c_1_*.csv
  c4/
    c4_wear.csv
    c_1_*.csv
  c6/
    c6_wear.csv
    c_1_*.csv
```

Set `PHM_DATASET_ROOT` or pass an absolute path to code that builds `Config`.
The loader also accepts the classical nested layout `<root>/c1/c1/c_1_*.csv`.

## Installation

```powershell
py -3.13 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[test]"
```

## Run tests

```powershell
pytest -q
```

## Run the experiment

```powershell
$env:PHM_DATASET_ROOT = "C:\absolute\path\to\phm2010\train"
python main.py --window-size 1000 --step-size 500 --epochs 40 --batch-size 64
```

The pipeline writes:

- `results/metrics/loco_metrics.csv`
- `results/metrics/model_comparison.csv`
- `results/metrics/training_history.csv`
- `results/predictions/loco_predictions.csv`
- `results/models/<cutter>_model.pt`
- `results/models/<cutter>_scaler.npz`
- `results/figures/*.png`

Only real dataset execution produces real experimental results. Until the dataset
is available, no result metrics are generated or claimed.
