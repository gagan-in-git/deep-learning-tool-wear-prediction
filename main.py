import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.config import Config
from src.data import WindowDataset, discover_dataset, fit_channel_scaler
from src.evaluation import aggregate_cut_predictions, predict_windows, regression_metrics
from src.model import RawSignalCNN
from src.train import seed_everything, train_model
from src.visualize import save_visualizations


def run(config: Config) -> dict:
    config.validate()
    seed_everything(config.random_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    observations = discover_dataset(config.dataset_root, config.cutters)
    output_root = config.output_root
    (output_root / "metrics").mkdir(parents=True, exist_ok=True)
    (output_root / "predictions").mkdir(parents=True, exist_ok=True)
    (output_root / "models").mkdir(parents=True, exist_ok=True)

    metric_rows, prediction_rows, history_rows = [], [], []
    for test_cutter in config.cutters:
        train_observations = [o for o in observations if o.cutter_id != test_cutter]
        test_observations = [o for o in observations if o.cutter_id == test_cutter]

        # Split the two training cutters by cutter, never by window.
        # The remaining training cutter provides early-stopping validation.
        val_cutter = next(cutter for cutter in config.cutters if cutter != test_cutter and cutter != train_observations[0].cutter_id)
        train_ids = [o for o in train_observations if o.cutter_id != val_cutter]
        val_ids = [o for o in train_observations if o.cutter_id == val_cutter]
        mean, std = fit_channel_scaler(train_ids, config.window_size, config.step_size)

        train_dataset = WindowDataset(train_ids, config.window_size, config.step_size, mean, std)
        val_dataset = WindowDataset(val_ids, config.window_size, config.step_size, mean, std)
        test_dataset = WindowDataset(test_observations, config.window_size, config.step_size, mean, std)
        train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=config.batch_size)

        model = RawSignalCNN(dropout=config.dropout)
        model, history, summary = train_model(
            model, train_loader, val_loader, config.epochs, config.learning_rate,
            config.weight_decay, config.patience, device,
        )
        for row in history:
            history_rows.append({"test_cutter": test_cutter, **row})
        torch.save(model.state_dict(), output_root / "models" / f"{test_cutter}_model.pt")
        np.savez(output_root / "models" / f"{test_cutter}_scaler.npz", mean=mean, std=std)

        window_predictions = predict_windows(model, test_dataset, config.batch_size, device)
        cuts = aggregate_cut_predictions(test_dataset, window_predictions)
        metrics = regression_metrics(cuts["actual"], cuts["predicted"])
        metric_rows.append({"experiment": f"LOCO_{test_cutter}", "test_cutter": test_cutter, "model": "1D-CNN", **metrics, **summary})
        cuts.insert(1, "experiment", f"LOCO_{test_cutter}")
        prediction_rows.append(cuts)
        print(f"{test_cutter}: fold complete | MAE={metrics['MAE']:.4f} RMSE={metrics['RMSE']:.4f} R2={metrics['R2']:.4f}")

    metrics_df = pd.DataFrame(metric_rows)
    predictions_df = pd.concat(prediction_rows, ignore_index=True)
    history_df = pd.DataFrame(history_rows)
    metrics_df.to_csv(output_root / "metrics" / "loco_metrics.csv", index=False)
    predictions_df.to_csv(output_root / "predictions" / "loco_predictions.csv", index=False)
    history_df.to_csv(output_root / "metrics" / "training_history.csv", index=False)

    mean_baseline_rows = []
    for test_cutter in config.cutters:
        train_targets = [o.wear_value for o in observations if o.cutter_id != test_cutter]
        test_targets = [o.wear_value for o in observations if o.cutter_id == test_cutter]
        baseline = np.repeat(np.mean(train_targets), len(test_targets))
        mean_baseline_rows.append({"test_cutter": test_cutter, "model": "Mean-Baseline", **regression_metrics(test_targets, baseline)})
    baseline_df = pd.DataFrame(mean_baseline_rows)
    comparison_df = pd.concat([baseline_df, metrics_df.assign(model="1D-CNN").drop(columns=["experiment", "best_epoch", "best_val_mse"])], ignore_index=True)
    comparison_df.to_csv(output_root / "metrics" / "model_comparison.csv", index=False)
    save_visualizations(predictions_df, metrics_df.assign(model="1D-CNN"), history_df, output_root)
    (output_root / "metrics" / "run_summary.json").write_text(json.dumps({
        "cutter_level_target": "arithmetic mean of flute_1, flute_2, and flute_3",
        "channels": ["Force X", "Force Y", "Force Z", "Vibration X", "Vibration Y", "Vibration Z", "AE-RMS"],
        "window_size": config.window_size,
        "step_size": config.step_size,
        "device": str(device),
        "mean_metrics": metrics_df[["MAE", "RMSE", "R2"]].mean(numeric_only=True).to_dict(),
    }, indent=2), encoding="utf-8")
    return {"metrics": metrics_df, "predictions": predictions_df}


def main() -> None:
    parser = argparse.ArgumentParser(description="Raw-signal 1D-CNN tool-wear prediction")
    parser.add_argument("--window-size", type=int)
    parser.add_argument("--step-size", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    args = parser.parse_args()
    config = Config(
        dataset_root=Config().dataset_root,
        window_size=args.window_size or Config().window_size,
        step_size=args.step_size or Config().step_size,
        epochs=args.epochs or Config().epochs,
        batch_size=args.batch_size or Config().batch_size,
    )
    run(config)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        print(f"\nERROR: {exc}")
        raise SystemExit(1) from None
