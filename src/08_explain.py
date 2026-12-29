"""Step 8: SHAP explanations, seed-stability check, and UI-config JSON generation."""

from __future__ import annotations

import argparse

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np

from utils import ensure_dirs, load_config, load_json, resolve_path, save_json


def _tree_shap_contrib(booster: lgb.Booster, X: np.ndarray, n_classes: int) -> np.ndarray:
    """Compute exact TreeSHAP contributions via LightGBM native C++ pred_contrib=True.

    Returns array of shape (N, n_classes, n_features).
    """
    raw_contrib = booster.predict(X, pred_contrib=True)
    n_samples = X.shape[0]
    n_feat_plus_bias = X.shape[1] + 1
    reshaped = raw_contrib.reshape(n_samples, n_classes, n_feat_plus_bias)
    return reshaped[:, :, :-1]


def format_shap_explanation(shap_row: np.ndarray, feature_names: list[str], tag: str) -> str:
    """shap_row: TreeSHAP values of ONE sample for the pinned tag's output (tree surrogate)."""
    i = int(np.argmax(shap_row))
    if shap_row[i] <= 0:
        return f"'{tag}' was pinned, but no single feature raised its score."
    return (
        f"'{tag}' was pinned. The largest push toward it came from "
        f"{feature_names[i]} (SHAP {shap_row[i]:+.3f})."
    )


def explain(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(tables_dir, figs_dir)

    raw = np.load(processed_dir / "samples.npz", allow_pickle=False)
    meta = load_json(processed_dir / "feature_meta.json")
    seg_npz = np.load(processed_dir / "segments.npz")
    a4_preds = np.load(processed_dir / "a4_test_predictions.npz")

    tag_names: list[str] = meta["tag_names"]
    n_tags = len(tag_names)

    # Build human-interpretable tabular features for XAI attribution
    X_sem = np.hstack(
        [
            raw["content_vec"],
            raw["context_vec"].astype(np.float32),
            raw["prefix_len"].reshape(-1, 1).astype(np.float32),
            raw["last_tag"].reshape(-1, 1).astype(np.float32),
        ]
    )
    feat_names = (
        meta["content_feature_names"]
        + ["device_type_id", "api_level_id", "length_bucket", "aspect_ratio_bucket", "prefix_len", "last_tag_id"]
    )

    splits = raw["split"]
    train_m = splits == "train"
    val_m = splits == "val"
    test_m = splits == "test"

    y_all = raw["target_tag"]
    X_tr, X_va, X_te = X_sem[train_m], X_sem[val_m], X_sem[test_m]
    y_tr, y_va = y_all[train_m], y_all[val_m]

    lgbm_params = dict(cfg["prediction"]["lgbm_params"])
    top5_per_seed: list[list[str]] = []
    mean_abs_shap_sum = np.zeros(len(feat_names), dtype=np.float64)

    n_explain = min(500, len(X_te))
    X_explain = X_te[:n_explain]
    first_shap = None

    for seed in cfg["seeds"]:
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=n_tags,
            random_state=int(seed),
            **lgbm_params,
        )
        clf.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(20, verbose=False)],
        )
        shap_vals = _tree_shap_contrib(clf.booster_, X_explain, n_tags)
        if first_shap is None:
            first_shap = shap_vals
        # Global importance: mean(|SHAP|) over samples and classes
        imp = np.abs(shap_vals).mean(axis=(0, 1))
        mean_abs_shap_sum += imp
        top5_idx = np.argsort(-imp)[:5]
        top5_per_seed.append([feat_names[i] for i in top5_idx])

    # Pairwise Jaccard overlap of top-5 SHAP features across seeds
    overlaps = []
    for i in range(len(top5_per_seed)):
        for j in range(i + 1, len(top5_per_seed)):
            s1, s2 = set(top5_per_seed[i]), set(top5_per_seed[j])
            overlaps.append(len(s1 & s2) / max(len(s1 | s2), 1))
    stability = float(np.mean(overlaps)) if overlaps else 1.0

    save_json(
        {
            "top5_per_seed": top5_per_seed,
            "mean_top5_jaccard_overlap": round(stability, 4),
        },
        tables_dir / "xai_stability.json",
    )
    print(f"[08_explain] Top-5 SHAP seed stability (Jaccard): {stability:.4f}")

    # Plot top-15 global SHAP feature importances
    global_imp = mean_abs_shap_sum / max(len(cfg["seeds"]), 1)
    top_k = min(15, len(feat_names))
    top_idx = np.argsort(-global_imp)[:top_k][::-1]

    plt.figure(figsize=(8, 5.5))
    plt.barh([feat_names[i] for i in top_idx], global_imp[top_idx], color="#3b82f6")
    plt.xlabel("Mean |SHAP value| (across classes & seeds)")
    plt.title("BUI-Net Global Feature Importance (TreeSHAP)")
    plt.tight_layout()
    plt.savefig(figs_dir / "shap_summary.png", dpi=180)
    plt.close()

    # Generate 3 sample UI-config JSONs with templated SHAP explanations
    test_indices = np.where(test_m)[0]
    a4_probs = a4_preds["probs"]
    personas_test = seg_npz["persona_names"][test_m]
    ep_ids_test = raw["episode_id"][test_m]

    sample_indices = np.linspace(0, min(n_explain - 1, len(test_indices) - 1), num=min(3, len(test_indices)), dtype=int)
    ui_configs: list[dict] = []

    for idx in sample_indices:
        probs_i = a4_probs[idx]
        order = np.argsort(-probs_i)
        top_tags = [tag_names[int(c)] for c in order[:2]]
        low_tags = [tag_names[int(c)] for c in order[-2:]]
        primary_c = int(order[0])
        primary_tag = tag_names[primary_c]

        # Extract sample's TreeSHAP drivers for the pinned tag from the tree surrogate
        shap_i = first_shap[idx, primary_c, :]
        mean_elems = float(X_explain[idx, feat_names.index("mean_ui_elements_norm")]) * 50.0
        scroll_rate = float(X_explain[idx, feat_names.index("scroll_rate")])
        density = "compact" if (mean_elems > 25 or scroll_rate > 0.5) else "standard"

        explanations = [
            format_shap_explanation(shap_i, feat_names, primary_tag),
            f"Density set to {density} because: prefix screens averaged {mean_elems:.1f} elements "
            f"with a {scroll_rate:.0%} scroll rate.",
        ]

        ui_configs.append(
            {
                "episode_id": str(ep_ids_test[idx]),
                "segment": str(personas_test[idx]),
                "ui_config": {
                    "density": density,
                    "nav_pin": top_tags,
                    "hidden": low_tags,
                    "content_emphasis": primary_tag,
                },
                "explanation": explanations,
            }
        )

    save_json(ui_configs, tables_dir / "sample_ui_configs.json")
    print(f"[08_explain] Saved SHAP plot and 3 sample UI-config JSONs -> {tables_dir / 'sample_ui_configs.json'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    explain(load_config(args.config))


if __name__ == "__main__":
    main()
