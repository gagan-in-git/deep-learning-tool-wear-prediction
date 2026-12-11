from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_visualizations(predictions: pd.DataFrame, metrics: pd.DataFrame, history: pd.DataFrame, output_root: Path) -> None:
    figures = output_root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(predictions["actual"], predictions["predicted"], alpha=0.7)
    limits = [min(predictions[["actual", "predicted"]].min()), max(predictions[["actual", "predicted"]].max())]
    ax.plot(limits, limits, "r--", linewidth=1)
    ax.set(xlabel="Measured mean flute wear", ylabel="Predicted mean flute wear", title="LOCO: predicted vs. measured")
    fig.tight_layout()
    fig.savefig(figures / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)

    if not metrics.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.barplot(data=metrics, x="test_cutter", y="RMSE", hue="model", ax=ax)
        ax.set_title("Leave-one-cutter-out RMSE")
        fig.tight_layout()
        fig.savefig(figures / "loco_rmse.png", dpi=150)
        plt.close(fig)

    if not history.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        for fold, fold_history in history.groupby("test_cutter"):
            ax.plot(fold_history["epoch"], fold_history["val_mse"], label=fold)
        ax.set(xlabel="Epoch", ylabel="Validation MSE", title="Fold validation curves")
        ax.legend()
        fig.tight_layout()
        fig.savefig(figures / "training_curves.png", dpi=150)
        plt.close(fig)
