"""Step 6: User/Episode segmentation via K-Means & GMM + UMAP visualization."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from utils import ensure_dirs, load_config, load_json, resolve_path


def _goal_category(goal: str) -> str:
    g = goal.lower()
    if any(k in g for k in ("setting", "wifi", "bluetooth", "dark", "brightness", "volume", "battery")):
        return "settings"
    if any(k in g for k in ("search", "find", "google", "look up", "browser", "chrome")):
        return "search"
    if any(k in g for k in ("play", "music", "video", "youtube", "song", "photo", "camera")):
        return "media"
    if any(k in g for k in ("message", "email", "mail", "call", "text", "send", "contact")):
        return "communication"
    if any(k in g for k in ("shop", "buy", "cart", "amazon", "order", "price")):
        return "shopping"
    if any(k in g for k in ("alarm", "clock", "timer", "calendar", "weather", "map")):
        return "utility"
    return "general"


def _cluster_purity(labels: np.ndarray, true_cats: list[str]) -> float:
    df = pd.DataFrame({"cluster": labels, "cat": true_cats})
    majority_sum = sum(grp["cat"].value_counts().iloc[0] for _, grp in df.groupby("cluster"))
    return float(majority_sum) / max(len(df), 1)


def segment(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(tables_dir, figs_dir)

    seed = int(cfg["seeds"][0])
    n_clusters = int(cfg["segmentation"]["n_clusters"])

    raw = np.load(processed_dir / "samples.npz", allow_pickle=False)
    meta = load_json(processed_dir / "feature_meta.json")
    tag_names: list[str] = meta["tag_names"]
    n_tags = len(tag_names)

    emb_npz = np.load(processed_dir / "embeddings" / f"A4_bui_net_sum_seed{seed}.npz")
    emb = emb_npz["embedding"]
    content_vec = raw["content_vec"]
    goals = [str(g) for g in raw["goal_info"]]
    goal_cats = [_goal_category(g) for g in goals]

    # Fit clustering on test split (or subsample if huge) for clean evaluation, then predict all
    test_mask = raw["split"] == "test"
    X_eval = emb[test_mask] if test_mask.sum() >= 50 else emb
    cats_eval = [c for c, m in zip(goal_cats, test_mask) if m] if test_mask.sum() >= 50 else goal_cats

    kmeans = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    km_all = kmeans.fit_predict(emb)
    km_eval = km_all[test_mask] if test_mask.sum() >= 50 else km_all

    gmm = GaussianMixture(
        n_components=n_clusters,
        covariance_type=cfg["segmentation"].get("gmm_covariance_type", "diag"),
        random_state=seed,
    )
    gmm_all = gmm.fit_predict(emb)
    gmm_eval = gmm_all[test_mask] if test_mask.sum() >= 50 else gmm_all

    # Name each K-Means cluster by its dominant content tag
    persona_names: dict[int, str] = {}
    for cid in range(n_clusters):
        mask_c = km_all == cid
        if mask_c.sum() == 0:
            persona_names[cid] = f"persona_{cid}"
            continue
        mean_tag_aff = content_vec[mask_c, :n_tags].mean(axis=0)
        top_tag = tag_names[int(np.argmax(mean_tag_aff))]
        persona_names[cid] = f"{top_tag}-focused (C{cid})"

    majority_cat_rate = float(pd.Series(cats_eval).value_counts().iloc[0]) / max(len(cats_eval), 1)

    metrics_rows = []
    for algo, preds in [("KMeans", km_eval), ("GMM", gmm_eval)]:
        n_unique = len(set(preds))
        sil = float(silhouette_score(X_eval, preds)) if n_unique > 1 else 0.0
        dbi = float(davies_bouldin_score(X_eval, preds)) if n_unique > 1 else 0.0
        pur = _cluster_purity(preds, cats_eval)
        metrics_rows.append(
            {
                "algorithm": algo,
                "n_clusters": n_clusters,
                "silhouette": round(sil, 4),
                "davies_bouldin": round(dbi, 4),
                "goal_purity": round(pur, 4),
                "majority_goal_baseline": round(majority_cat_rate, 4),
            }
        )
        print(f"[06_segment] {algo:6s} | silhouette={sil:.4f} | DBI={dbi:.4f} | purity={pur:.4f}")

    seg_df = pd.DataFrame(metrics_rows)

    # Save segment assignments for downstream predictor/explainer
    np.savez_compressed(
        processed_dir / "segments.npz",
        kmeans_cluster=km_all.astype(np.int64),
        gmm_cluster=gmm_all.astype(np.int64),
        persona_names=np.array([persona_names[int(c)] for c in km_all]),
    )

    # 2D projection plot (UMAP with TSNE fallback)
    max_pts = min(3000, len(X_eval))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X_eval), size=max_pts, replace=False)
    X_plot = X_eval[idx]
    c_plot = km_eval[idx]

    proj_name = "UMAP"
    try:
        import umap

        reducer = umap.UMAP(n_components=2, random_state=seed)
        coords = reducer.fit_transform(X_plot)
    except Exception:
        proj_name = "t-SNE"
        coords = TSNE(n_components=2, random_state=seed, perplexity=min(30, max_pts - 1)).fit_transform(X_plot)

    seg_df["projection_method"] = proj_name
    seg_df.to_csv(tables_dir / "segmentation.csv", index=False)

    plt.figure(figsize=(8, 6))
    for cid in range(n_clusters):
        m = c_plot == cid
        if m.any():
            plt.scatter(coords[m, 0], coords[m, 1], s=10, alpha=0.65, label=persona_names[cid])
    plt.title(f"BUI-Net Semantic Embedding Personas ({proj_name})")
    plt.xlabel(f"{proj_name}-1")
    plt.ylabel(f"{proj_name}-2")
    plt.legend(markerscale=2, fontsize=8, frameon=True)
    plt.tight_layout()
    plt.savefig(figs_dir / "umap.png", dpi=180)
    plt.close()
    print(f"[06_segment] Saved {proj_name} plot -> {figs_dir / 'umap.png'}")

    # Persona tag-affinity heatmap
    prof_mat = np.zeros((n_clusters, n_tags), dtype=np.float32)
    for cid in range(n_clusters):
        mc = km_all == cid
        if mc.any():
            prof_mat[cid] = content_vec[mc, :n_tags].mean(axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    im = ax.imshow(prof_mat, aspect="auto", cmap="YlGnBu")
    ax.set_xticks(range(n_tags))
    ax.set_xticklabels(tag_names, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(n_clusters))
    ax.set_yticklabels([persona_names[c] for c in range(n_clusters)], fontsize=8)
    ax.set_title("Persona Cluster Tag-Affinity Profiles")
    fig.colorbar(im, ax=ax, label="Mean Tag Affinity")
    plt.tight_layout()
    plt.savefig(figs_dir / "persona_profiles.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    segment(load_config(args.config))


if __name__ == "__main__":
    main()
