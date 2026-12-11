from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def regression_metrics(actual, predicted) -> dict:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    residual = predicted - actual
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    ss_res = float(np.sum(residual ** 2))
    ss_tot = float(np.sum((actual - np.mean(actual)) ** 2))
    r2 = float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    return {"MAE": mae, "RMSE": rmse, "R2": r2}


def predict_windows(model, dataset, batch_size: int, device):
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size)
    predictions = []
    with torch.no_grad():
        for inputs, _ in loader:
            predictions.extend(model(inputs.to(device)).cpu().numpy().tolist())
    return np.asarray(predictions)


def aggregate_cut_predictions(dataset, predicted_windows) -> pd.DataFrame:
    grouped = defaultdict(list)
    actual = {}
    for cutter_id, cut_id, prediction in zip(dataset.cutter_ids, dataset.cut_ids, predicted_windows):
        key = (cutter_id, cut_id)
        grouped[key].append(float(prediction))
    for (cutter_id, cut_id), values in grouped.items():
        index = next(i for i, (cid, uid) in enumerate(zip(dataset.cutter_ids, dataset.cut_ids)) if cid == cutter_id and uid == cut_id)
        actual[cutter_id, cut_id] = float(dataset.targets[index].item())
    rows = [
        {
            "cutter_id": cutter,
            "cut_id": cut,
            "actual": actual[cutter, cut],
            "predicted": float(np.mean(grouped[cutter, cut])),
        }
        for cutter, cut in sorted(grouped)
    ]
    return pd.DataFrame(rows)
