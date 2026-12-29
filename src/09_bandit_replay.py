"""Step 9 (Stretch): Offline LinUCB contextual bandit replay on 128-d semantic embeddings."""

from __future__ import annotations

import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import ensure_dirs, load_config, load_json, resolve_path


def run_bandit_replay(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(tables_dir, figs_dir)

    seed = int(cfg["seeds"][0])
    alpha = float(cfg["bandit"]["alpha"])
    top_k = int(cfg["bandit"]["top_k"])

    raw = np.load(processed_dir / "samples.npz", allow_pickle=False)
    meta = load_json(processed_dir / "feature_meta.json")
    n_arms = int(meta["n_tags"])

    emb = np.load(processed_dir / "embeddings" / f"A4_bui_net_sum_seed{seed}.npz")["embedding"]
    splits = raw["split"]
    train_m = splits == "train"
    test_m = splits == "test"

    y_train = raw["target_tag"][train_m]
    y_test = raw["target_tag"][test_m]
    X_test = emb[test_m]

    # Reduce dimensionality slightly or use L2-normalized embedding for fast LinUCB
    norms = np.linalg.norm(X_test, axis=1, keepdims=True) + 1e-8
    X_test = X_test / norms
    d = X_test.shape[1]

    # Static popularity baseline (top-k global tags from train)
    pop_counts = np.bincount(y_train, minlength=n_arms)
    static_topk = set(np.argsort(-pop_counts)[:top_k].tolist())

    # Disjoint LinUCB per arm
    A_inv = [np.eye(d, dtype=np.float64) for _ in range(n_arms)]
    b = [np.zeros(d, dtype=np.float64) for _ in range(n_arms)]

    linucb_hits = 0
    static_hits = 0
    linucb_curve: list[float] = []
    static_curve: list[float] = []

    n_steps = min(len(X_test), 3000)
    for t in range(n_steps):
        x = X_test[t].astype(np.float64)
        true_arm = int(y_test[t])

        scores = np.zeros(n_arms, dtype=np.float64)
        for a in range(n_arms):
            theta = A_inv[a] @ b[a]
            ucb = float(theta @ x + alpha * np.sqrt(x @ A_inv[a] @ x))
            scores[a] = ucb

        chosen_topk = np.argsort(-scores)[:top_k]
        reward_linucb = 1.0 if true_arm in chosen_topk else 0.0
        reward_static = 1.0 if true_arm in static_topk else 0.0

        linucb_hits += int(reward_linucb)
        static_hits += int(reward_static)
        linucb_curve.append(linucb_hits / (t + 1))
        static_curve.append(static_hits / (t + 1))

        # Update chosen top-1 arm (bandit feedback)
        chosen_arm = int(chosen_topk[0])
        r_top1 = 1.0 if chosen_arm == true_arm else 0.0
        # Sherman-Morrison rank-1 update of A_inv
        Ax = A_inv[chosen_arm] @ x
        denom = 1.0 + float(x @ Ax)
        A_inv[chosen_arm] = A_inv[chosen_arm] - np.outer(Ax, Ax) / denom
        b[chosen_arm] += r_top1 * x

    summary_df = pd.DataFrame(
        [
            {"policy": f"LinUCB (top-{top_k})", "steps": n_steps, "cumulative_hit_rate": round(linucb_curve[-1], 4)},
            {"policy": f"Static Popular (top-{top_k})", "steps": n_steps, "cumulative_hit_rate": round(static_curve[-1], 4)},
        ]
    )
    summary_df.to_csv(tables_dir / "bandit_replay.csv", index=False)

    plt.figure(figsize=(7.5, 4.5))
    plt.plot(linucb_curve, label=f"LinUCB on BUI-Net (final={linucb_curve[-1]:.3f})")
    plt.plot(static_curve, linestyle="--", label=f"Static Popular (final={static_curve[-1]:.3f})")
    plt.xlabel("Replay Step")
    plt.ylabel(f"Cumulative Hit@{top_k}")
    plt.title("Offline Contextual Bandit Replay (LinUCB vs. Static Pinning)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figs_dir / "bandit_replay.png", dpi=180)
    plt.close()

    print(
        f"[09_bandit_replay] LinUCB Hit@{top_k}={linucb_curve[-1]:.4f} vs "
        f"Static={static_curve[-1]:.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    run_bandit_replay(load_config(args.config))


if __name__ == "__main__":
    main()
