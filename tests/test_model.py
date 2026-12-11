import numpy as np
import torch

from src.evaluation import aggregate_cut_predictions, regression_metrics
from src.model import RawSignalCNN


def test_cnn_output_shape():
    model = RawSignalCNN(in_channels=7, dropout=0.0)
    output = model(torch.randn(8, 7, 1000))
    assert output.shape == (8,)


def test_metrics_are_finite_and_scale_correct():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert metrics["MAE"] == 0.0
    assert metrics["RMSE"] == 0.0
    assert metrics["R2"] == 1.0
