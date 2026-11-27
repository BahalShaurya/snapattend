"""Report charts (PNG). Every chart has a matching CSV table."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Colour-blind-checked categorical order; text stays in neutral ink.
SERIES = ("#257de0", "#f47230", "#00b894")
INK, GRID = "#191919", "#dddddd"
DPI = 160


def _figure(title: str, width: float = 7.0, height: float = 4.2):
    fig, axis = plt.subplots(figsize=(width, height))
    axis.set_title(title, color=INK, fontsize=11, loc="left")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    return fig, axis


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def curve(
    path: Path, x: pd.Series, y: pd.Series, thresholds: pd.Series, title: str,
    x_label: str, y_label: str, marks: dict[str, float],
) -> None:
    """ROC or precision-recall curve with chosen thresholds marked."""
    fig, axis = _figure(title, 5.4, 4.8)
    valid = x.notna() & y.notna()
    axis.plot(x[valid], y[valid], color=SERIES[0], linewidth=2, marker="o", markersize=4)
    for offset, (label, value) in enumerate(marks.items()):
        if not valid.any():
            break
        index = (thresholds[valid] - value).abs().idxmin()
        axis.plot(x[index], y[index], marker="o", markersize=10, color=SERIES[1 + offset % 2],
                  linestyle="none", label=f"{label} = {value:.2f}")
    if marks:
        axis.legend(frameon=False, loc="lower right")
    axis.set(xlim=(-0.03, 1.03), ylim=(-0.03, 1.05), xlabel=x_label, ylabel=y_label)
    _save(fig, path)


def grouped_bars(
    path: Path, table: pd.DataFrame, category: str, metrics: list[str], title: str,
    note: str = "",
) -> None:
    """Rates (0-1) for each category, labelled on the bars; 'n/a' when undefined."""
    fig, axis = _figure(title, max(7.0, 1.7 * len(table)), 4.4)
    positions = np.arange(len(table))
    width = 0.8 / len(metrics)
    for index, metric in enumerate(metrics):
        offsets = positions - 0.4 + width * (index + 0.5)
        values = table[metric].astype(float)
        axis.bar(offsets, values.fillna(0), width - 0.03, color=SERIES[index], label=metric)
        for x, value in zip(offsets, values):
            text = "n/a" if np.isnan(value) else f"{value:.2f}"
            axis.text(x, 0.01 if np.isnan(value) else value + 0.01, text,
                      ha="center", va="bottom", fontsize=8, color=INK)
    axis.set_xticks(positions, table[category].astype(str))
    axis.set_ylim(0, 1.18)
    if len(metrics) > 1:
        axis.legend(frameon=False, ncol=len(metrics), loc="upper right")
    if note:
        axis.set_xlabel(note, fontsize=8)
    _save(fig, path)


def timing_bars(path: Path, table: pd.DataFrame) -> None:
    """Seconds per photo."""
    fig, axis = _figure("Processing time per photo (seconds)", max(7.0, 0.8 * len(table)))
    bars = axis.bar(table["photo"], table["total_seconds"], color=SERIES[0], width=0.6)
    axis.bar_label(bars, fmt="%.2f", fontsize=8, color=INK)
    axis.margins(y=0.12)
    plt.setp(axis.get_xticklabels(), rotation=30, ha="right")
    _save(fig, path)
