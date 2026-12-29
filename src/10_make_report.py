"""Step 10: Compile results tables, figures, paired bootstrap CIs, and Go/No-Go decision into results/report.md."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from utils import load_config, load_json, resolve_path


def make_report(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    report_path = resolve_path(cfg["results"]["report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)

    episodes_df = pd.read_parquet(processed_dir / "episodes.parquet")
    steps_df = pd.read_parquet(processed_dir / "steps_tagged.parquet")
    meta = load_json(processed_dir / "feature_meta.json")
    ablation_df = pd.read_csv(tables_dir / "ablation.csv")
    boot_df = pd.read_csv(tables_dir / "paired_bootstrap.csv")
    cs_df = pd.read_csv(tables_dir / "cold_start_buckets.csv")
    ece_df = pd.read_csv(tables_dir / "calibration_ece.csv")
    pins_df = pd.read_csv(tables_dir / "stable_pins.csv")
    seg_df = pd.read_csv(tables_dir / "segmentation.csv")
    proj_method = str(seg_df["projection_method"].iloc[0]) if "projection_method" in seg_df.columns else "UMAP"
    eff_df = pd.read_csv(tables_dir / "efficiency.csv")
    prefix_df = pd.read_csv(tables_dir / "prefix_curve.csv")
    xai_stab = load_json(tables_dir / "xai_stability.json")
    ui_configs = load_json(tables_dir / "sample_ui_configs.json")
    bandit_df = pd.read_csv(tables_dir / "bandit_replay.csv")

    # Pre-specified Go / No-Go Gate check
    a1_row = ablation_df[ablation_df["run"] == "A1_behavior_only"].iloc[0]
    a4_row = ablation_df[ablation_df["run"] == "A4_bui_net_sum"].iloc[0]
    margin = float(a4_row["hit3_mean"]) - float(a1_row["hit3_mean"])
    threshold = float(cfg["results"]["go_nogo_hit3_margin"])

    short_a1 = prefix_df[(prefix_df["mode"] == "A1_behavior_only") & (prefix_df["prefix_len"] <= 3)]["hit3_mean"].mean()
    short_a4 = prefix_df[(prefix_df["mode"] == "A4_bui_net_sum") & (prefix_df["prefix_len"] <= 3)]["hit3_mean"].mean()
    short_gain = float(short_a4 - short_a1) if pd.notna(short_a1) and pd.notna(short_a4) else 0.0

    gate_pass = (margin >= threshold) and (short_gain >= margin * 0.8)
    gate_verdict = "GO — proceed to full BUI-Net build" if gate_pass else "NO-GO / REVISIT — gain below +0.03 Hit@3 threshold"

    lines = [
        "# BUI-Net Mini-Experiment Report (Leakage-Fixed & Revised)",
        "",
        "## 1. Dataset Summary",
        f"- **Episodes:** {len(episodes_df):,}",
        f"- **Steps:** {len(steps_df):,}",
        f"- **Prefix-Target Samples:** {meta['n_samples']:,} (train={meta['split_counts']['train']:,}, val={meta['split_counts']['val']:,}, test={meta['split_counts']['test']:,})",
        f"- **Semantic Tags ({meta['n_tags']}):** {', '.join(meta['tag_names'])}",
        "- **Leakage Control:** All features for predicting step `k+1` are computed strictly from steps `1..k` (context length bucket uses prefix length `k`, not full episode length).",
        "",
        "## 2. Ablation Results (3 seeds, mean ± std; B2 & B3 are post hoc)",
        "",
        ablation_df.to_markdown(index=False),
        "",
        f"**Pre-specified A4 vs. A1 Hit@3 Delta:** `{margin:+.4f}` (threshold: `+{threshold:.2f}`)",
        f"**Short-Prefix (k ≤ 3) Hit@3 Delta:** `{short_gain:+.4f}`",
        "",
        "*Note on Macro-F1:* All rows use `macro_f1_present` (averaging over classes present in `y_test`), which explains why `A1` moved from `0.235` (10-class average including absent classes) to `0.290` with unchanged Hit@1/Hit@3.",
        "",
        "### Paired Episode-Level Bootstrap (95% CI, 10,000 resamples)",
        "",
        boot_df.to_markdown(index=False),
        "",
        "### Cold-Start Bucket Breakdown (Prefix Length)",
        "",
        cs_df.to_markdown(index=False),
        "",
        "### Calibration Error (ECE) & StablePins Evaluation",
        "",
        ece_df.to_markdown(index=False),
        "",
        pins_df.to_markdown(index=False),
        "",
        "## 3. Segmentation Quality",
        "*Goal purity is the fraction of samples in each cluster belonging to that cluster's majority goal category.*",
        "",
        seg_df.to_markdown(index=False),
        "",
        "## 4. Model Efficiency",
        "",
        eff_df.groupby("mode", as_index=False)[["n_params", "train_time_s", "inference_ms_per_sample", "best_val_ce"]]
        .mean()
        .round(4)
        .to_markdown(index=False),
        "",
        "## 5. Explainability (Tree Surrogate via TreeSHAP)",
        "*Note: Explanations describe a LightGBM tree surrogate fit on prefix semantic features, not the BUI-Net neural network directly.*",
        f"- **Top-5 Feature Jaccard Stability Across Seeds:** `{xai_stab['mean_top5_jaccard_overlap']:.4f}`",
        "",
        "### Sample UI-Config & Explanation",
        "```json",
        json.dumps(ui_configs[0] if ui_configs else {}, indent=2),
        "```",
        "",
        "## 6. Offline Contextual Bandit Replay (LinUCB)",
        "",
        bandit_df.to_markdown(index=False),
        "",
        "## 7. Generated Research Figures",
        "- `results/figures/tag_distribution.png` — Semantic UI tag distribution",
        "- `results/figures/training_curves.png` — Representation training curves (mean ± std)",
        f"- `results/figures/umap.png` — Semantic embedding persona clusters ({proj_method} 2D projection)",
        "- `results/figures/persona_profiles.png` — Persona cluster tag-affinity heatmap",
        "- `results/figures/ablation_comparison.png` — Ablation study bar chart (B0–B3, A1–A5)",
        "- `results/figures/hit_vs_prefix.png` — Cold-start Hit@3 vs. prefix length",
        "- `results/figures/confusion_matrix.png` — A4 BUI-Net normalized confusion matrix",
        "- `results/figures/shap_summary.png` — Global TreeSHAP feature importance (tree surrogate)",
        "- `results/figures/bandit_replay.png` — Offline LinUCB contextual bandit replay",
        "- `results/figures/spatial_tap_bias.png` — Exploratory spatial interaction bias on mobile UIs (tap density & vertical progression, not visual gaze)",
        "",
        "## 8. Pre-Specified Go / No-Go Decision",
        f"**Verdict:** {gate_verdict}",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"[10_make_report] Wrote {report_path}")
    print(f"[10_make_report] {gate_verdict}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    make_report(load_config(args.config))


if __name__ == "__main__":
    main()
