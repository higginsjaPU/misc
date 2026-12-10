"""Depth-profile plots. Depth increases downward."""
from __future__ import annotations

from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_profiles(df: pd.DataFrame, columns: Sequence[str], *, depth_col="depth_m",
                  labels: Sequence[str] | None = None, marker="o", axes=None,
                  zero_line: Sequence[str] = (), **kwargs):
    """Plot one panel per column against depth.

    `zero_line` lists columns that get a vertical line at 0 (saturation indices).
    """
    n = len(columns)
    if axes is None:
        fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.5), sharey=True, squeeze=False)
        axes = axes[0]
        axes[0].invert_yaxis()
    labels = labels or columns
    for ax, col, lab in zip(axes, columns, labels):
        ax.plot(df[col], df[depth_col], marker=marker, **kwargs)
        ax.set_xlabel(lab)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        if col in zero_line or col.startswith("SI_"):
            ax.axvline(0.0, color="0.5", lw=0.8, ls="--")
    axes[0].set_ylabel(depth_col.replace("_m", " (m)"))
    axes[0].figure.tight_layout()
    return axes


def plot_column(result: pd.DataFrame, columns: Sequence[str], *,
                labels: Sequence[str] | None = None, times_yr: Sequence[float] | None = None,
                observed: pd.DataFrame | None = None, observed_columns: Sequence[str] | None = None,
                depth_col="depth_m"):
    """Plot model profiles from `run_column`, one line per output time.

    `observed` optionally overlays measured data (columns named in
    `observed_columns`, same order as `columns`).
    """
    all_times = np.sort(result["time_yr"].unique())
    if times_yr is None:
        times = all_times
    else:
        times = [all_times[np.argmin(np.abs(all_times - t))] for t in times_yr]
    n = len(columns)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 4.5), sharey=True, squeeze=False)
    axes = axes[0]
    axes[0].invert_yaxis()
    cmap = plt.get_cmap("viridis")
    for i, t in enumerate(times):
        sub = result[result["time_yr"] == t]
        color = cmap(i / max(1, len(times) - 1))
        for ax, col in zip(axes, columns):
            ax.plot(sub[col], sub[depth_col], color=color, label=f"{t:.3g} yr")
    if observed is not None:
        for ax, col in zip(axes, observed_columns or columns):
            if col in observed.columns:
                ax.plot(observed[col], observed[depth_col], "ko", mfc="none", label="observed")
    for ax, col, lab in zip(axes, columns, labels or columns):
        ax.set_xlabel(lab)
        ax.xaxis.set_label_position("top")
        ax.xaxis.tick_top()
        if col.startswith("SI_"):
            ax.axvline(0.0, color="0.5", lw=0.8, ls="--")
    axes[0].set_ylabel("depth (m)")
    axes[-1].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return axes
