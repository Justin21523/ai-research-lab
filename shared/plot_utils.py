"""輕量 Matplotlib 繪圖工具。"""
from __future__ import annotations

import matplotlib.pyplot as plt


def plot_loss_curves(history: dict, title: str, save_path: str | None = None):
    """history 為 {曲線名稱: [數值,...]}，可含單條或多條（如 train_loss / val_loss）。"""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, values in history.items():
        ax.plot(range(1, len(values) + 1), values, label=name)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig


def plot_metric_comparison(labels: list, values: list, ylabel: str, title: str,
                           save_path: str | None = None):
    """不同超參數或模型的對照長條圖。"""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar([str(l) for l in labels], values)
    ax.bar_label(bars, fmt="%.3g")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    return fig
