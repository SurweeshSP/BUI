"""Optional Exploratory Figure: Spatial tap-density heatmap and vertical tap progression on mobile UIs."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import ensure_dirs, load_config, resolve_path


def make_spatial_plot(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(figs_dir)

    steps_df = pd.read_parquet(processed_dir / "steps_tagged.parquet")

    # Filter to valid normalized touch coordinates in [0, 1]
    valid = steps_df[
        (steps_df["touch_x"] >= 0.0)
        & (steps_df["touch_x"] <= 1.0)
        & (steps_df["touch_y"] >= 0.0)
        & (steps_df["touch_y"] <= 1.0)
    ].copy()

    # Keep tap-like interactions (touch-to-lift distance <= 0.05)
    dist = np.hypot(valid["lift_y"] - valid["touch_y"], valid["lift_x"] - valid["touch_x"])
    taps = valid[dist <= 0.05].copy()
    if len(taps) < 20:
        taps = valid

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))

    # Left: 2D spatial tap-density heatmap (origin at top-left of mobile screen)
    ax0 = axes[0]
    h = ax0.hist2d(
        taps["touch_x"],
        taps["touch_y"],
        bins=[24, 40],
        range=[[0.0, 1.0], [0.0, 1.0]],
        cmap="inferno",
    )
    ax0.invert_yaxis()
    ax0.set_xlabel("Normalized Screen X (0 = Left, 1 = Right)")
    ax0.set_ylabel("Normalized Screen Y (0 = Top, 1 = Bottom)")
    ax0.set_title(f"Exploratory Mobile Tap-Density Heatmap (n={len(taps):,})")
    fig.colorbar(h[3], ax=ax0, label="Tap Count")

    # Right: Vertical tap progression across step_id
    ax1 = axes[1]
    taps_cap = taps[taps["step_id"] <= 12]
    prog = (
        taps_cap.groupby("step_id")["touch_y"]
        .agg(["count", "mean", "std"])
        .reset_index()
    )
    prog = prog[prog["count"] >= 5]
    se = prog["std"].fillna(0.0) / np.sqrt(prog["count"])
    ax1.errorbar(
        prog["step_id"],
        prog["mean"],
        yerr=se,
        marker="o",
        capsize=3,
        color="#2563eb",
    )
    ax1.invert_yaxis()
    ax1.set_ylim(1.0, 0.0)
    ax1.set_xlabel("Step Index (step_id)")
    ax1.set_ylabel("Mean Touch Y ± SE (0 = Top, 1 = Bottom)")
    ax1.set_title("Vertical Tap Progression Across Episode Steps")
    ax1.grid(alpha=0.3)

    fig.suptitle(
        "Exploratory Spatial Interaction Bias on Mobile UIs (Tap Coordinates, Not Visual Gaze)",
        fontsize=11,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path = figs_dir / "spatial_tap_bias.png"
    plt.savefig(out_path, dpi=180)
    plt.close()
    print(f"[11_spatial_bias_plot] Saved exploratory spatial bias plot -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    make_spatial_plot(load_config(args.config))


if __name__ == "__main__":
    main()
