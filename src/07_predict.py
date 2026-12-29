"""Step 7: LightGBM Next-Interaction Prediction, Baselines (B0, B1, B2, B3), Ablation (A1-A5), Paired Bootstrap & Prefix Curves."""

from __future__ import annotations

import argparse

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from bui_improve import Reranker, StablePins, ece, ensemble_weights
from utils import ensure_dirs, load_config, load_json, resolve_path


def hit_at(p: np.ndarray, y: np.ndarray, m: int) -> np.ndarray:
    top = np.argsort(-p, axis=1)[:, :m]
    return (top == y[:, None]).any(axis=1).astype(np.float64)


def ndcg3_vec(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    top = np.argsort(-p, axis=1)[:, :3]
    return ((top == y[:, None]) / np.log2(np.arange(2, 5))).sum(axis=1)


def macro_f1_present(p: np.ndarray, y: np.ndarray) -> float:
    """Macro-F1 averaged over classes present in y (matches unified evaluation)."""
    pred = p.argmax(axis=1)
    f1s = []
    for c in np.unique(y):
        tp = int(((pred == c) & (y == c)).sum())
        fp_fn = int((pred == c).sum() + (y == c).sum())
        f1s.append((2.0 * tp) / max(fp_fn, 1))
    return float(np.mean(f1s))


def _eval_probs(probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    return {
        "hit1": float(hit_at(probs, y_true, 1).mean()),
        "hit3": float(hit_at(probs, y_true, 3).mean()),
        "ndcg3": float(ndcg3_vec(probs, y_true).mean()),
        "macro_f1": macro_f1_present(probs, y_true),
    }


def paired_bootstrap(
    a: np.ndarray,
    b: np.ndarray,
    episode_ids: np.ndarray,
    n: int = 10000,
    seed: int = 0,
) -> tuple[float, tuple[float, float]]:
    """95% CI for mean(a - b), resampling whole episodes."""
    rng = np.random.default_rng(seed)
    ids, inv = np.unique(episode_ids, return_inverse=True)
    s = np.bincount(inv, weights=a - b)
    c = np.bincount(inv)
    idx = rng.integers(0, len(ids), (n, len(ids)))
    d = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    ci = np.percentile(d, [2.5, 97.5])
    return float((a - b).mean()), (float(round(ci[0], 4)), float(round(ci[1], 4)))


class BackoffMarkov:
    """Order-2 Markov smoothed toward order-1, then popularity. Fit on train only."""

    def __init__(self, n_classes: int, alpha: float = 2.0) -> None:
        self.n_classes = n_classes
        self.alpha = alpha
        self.c0 = np.ones(n_classes, dtype=np.float64)
        self.c1: dict[int, np.ndarray] = {}
        self.c2: dict[tuple[int, int], np.ndarray] = {}

    def fit(self, episodes: list[list[int]]) -> "BackoffMarkov":
        for seq in episodes:
            for i, y in enumerate(seq):
                self.c0[y] += 1.0
                if i >= 1:
                    if seq[i - 1] not in self.c1:
                        self.c1[seq[i - 1]] = np.zeros(self.n_classes, dtype=np.float64)
                    self.c1[seq[i - 1]][y] += 1.0
                if i >= 2:
                    key = (seq[i - 2], seq[i - 1])
                    if key not in self.c2:
                        self.c2[key] = np.zeros(self.n_classes, dtype=np.float64)
                    self.c2[key][y] += 1.0
        return self

    def _smooth(self, c: np.ndarray | None, prior: np.ndarray) -> np.ndarray:
        if c is None:
            return prior
        return (c + self.alpha * prior) / (c.sum() + self.alpha)

    def predict(self, prefix: list[int]) -> np.ndarray:
        p = self.c0 / self.c0.sum()
        p = self._smooth(self.c1.get(prefix[-1]), p)
        if len(prefix) >= 2:
            p = self._smooth(self.c2.get((prefix[-2], prefix[-1])), p)
        return p

    def predict_prefixes(self, prefixes: list[list[int]]) -> np.ndarray:
        return np.array([self.predict(pref) for pref in prefixes], dtype=np.float64)


def _blend(p_neural: np.ndarray, p_markov: np.ndarray, w: float) -> np.ndarray:
    return w * p_neural + (1.0 - w) * p_markov


def _best_weight(p_neural: np.ndarray, p_markov: np.ndarray, y_val: np.ndarray) -> float:
    """Choose blend weight w on VALIDATION data by log-loss."""
    ws = np.linspace(0.0, 1.0, 21)
    nll = [
        -np.log(_blend(p_neural, p_markov, float(w))[np.arange(len(y_val)), y_val] + 1e-12).mean()
        for w in ws
    ]
    return float(ws[int(np.argmin(nll))])


def _baseline_popularity(y_train: np.ndarray, n_classes: int, n_test: int) -> np.ndarray:
    counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
    probs = counts / max(counts.sum(), 1.0)
    return np.tile(probs, (n_test, 1))


def _baseline_repeat_last(last_test: np.ndarray, n_classes: int) -> np.ndarray:
    probs = np.full((len(last_test), n_classes), 1e-6, dtype=np.float64)
    probs[np.arange(len(last_test)), last_test] = 1.0
    probs /= probs.sum(axis=1, keepdims=True)
    return probs


def _baseline_markov1(
    last_train: np.ndarray,
    y_train: np.ndarray,
    last_test: np.ndarray,
    n_classes: int,
) -> np.ndarray:
    trans = np.ones((n_classes, n_classes), dtype=np.float64) * 1e-3
    for prev_t, next_t in zip(last_train, y_train):
        trans[int(prev_t), int(next_t)] += 1.0
    trans /= trans.sum(axis=1, keepdims=True)
    return trans[last_test]


def _extract_prefixes(seq_tag: np.ndarray, prefix_len: np.ndarray, max_len: int) -> list[list[int]]:
    prefixes: list[list[int]] = []
    for i in range(len(prefix_len)):
        k = min(int(prefix_len[i]), max_len)
        prefixes.append((seq_tag[i, :k] - 1).tolist())
    return prefixes


def run_ablation(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    models_dir = processed_dir / "models"
    ensure_dirs(tables_dir, figs_dir, models_dir)

    raw = np.load(processed_dir / "samples.npz", allow_pickle=False)
    meta = load_json(processed_dir / "feature_meta.json")
    n_classes = int(meta["n_tags"])
    max_len = int(meta["max_seq_len"])

    splits = raw["split"]
    train_mask = splits == "train"
    val_mask = splits == "val"
    test_mask = splits == "test"

    y_all = raw["target_tag"]
    y_train, y_val, y_test = y_all[train_mask], y_all[val_mask], y_all[test_mask]
    prefix_test = raw["prefix_len"][test_mask]
    ep_test = raw["episode_id"][test_mask]

    seg_npz = np.load(processed_dir / "segments.npz")
    seg_all = seg_npz["kmeans_cluster"].reshape(-1, 1).astype(np.float32)

    ablation_rows: list[dict] = []

    def _add_deterministic_row(name: str, probs: np.ndarray) -> None:
        m = _eval_probs(probs, y_test)
        ablation_rows.append(
            {
                "run": name,
                "hit1_mean": round(m["hit1"], 4),
                "hit1_std": 0.0,
                "hit3_mean": round(m["hit3"], 4),
                "hit3_std": 0.0,
                "ndcg3_mean": round(m["ndcg3"], 4),
                "ndcg3_std": 0.0,
                "macro_f1_mean": round(m["macro_f1"], 4),
                "macro_f1_std": 0.0,
            }
        )

    # B0: Popularity & Repeat-last
    b0_probs = _baseline_popularity(y_train, n_classes, len(y_test))
    _add_deterministic_row("B0_popularity", b0_probs)

    b_rep_probs = _baseline_repeat_last(raw["last_tag"][test_mask], n_classes)
    _add_deterministic_row("B0b_repeat_last", b_rep_probs)

    # B1: 1st-order Markov
    b1_probs = _baseline_markov1(raw["last_tag"][train_mask], y_train, raw["last_tag"][test_mask], n_classes)
    _add_deterministic_row("B1_markov", b1_probs)

    # B2 (post hoc): Order-2 BackoffMarkov fit on full train episodes
    steps_df = pd.read_parquet(processed_dir / "steps_tagged.parquet")
    episodes_df = pd.read_parquet(processed_dir / "episodes.parquet")
    train_ep_ids = set(episodes_df[episodes_df["split"] == "train"]["episode_id"])
    train_eps = [
        grp.sort_values("step_id")["tag_id"].astype(int).tolist()
        for _, grp in steps_df[steps_df["episode_id"].isin(train_ep_ids)].groupby("episode_id", sort=False)
    ]
    b2_model = BackoffMarkov(n_classes=n_classes, alpha=2.0).fit(train_eps)
    val_prefixes = _extract_prefixes(raw["seq_tag"][val_mask], raw["prefix_len"][val_mask], max_len)
    test_prefixes = _extract_prefixes(raw["seq_tag"][test_mask], prefix_test, max_len)
    b2_val_probs = b2_model.predict_prefixes(val_prefixes)
    b2_test_probs = b2_model.predict_prefixes(test_prefixes)
    _add_deterministic_row("B2_markov2_posthoc", b2_test_probs)

    modes = [
        "A1_behavior_only",
        "A2_plus_content",
        "A3_plus_context",
        "A4_bui_net_sum",
        "A5_bui_net_concat",
    ]

    lgbm_params = dict(cfg["prediction"]["lgbm_params"])
    prefix_records: list[dict] = []
    prefix_buckets = cfg["features"]["prefix_lengths"]

    mode_val_probs: dict[str, list[np.ndarray]] = {}
    mode_test_probs: dict[str, list[np.ndarray]] = {}

    for mode in modes:
        seed_metrics: list[dict[str, float]] = []
        seed_val_probs: list[np.ndarray] = []
        seed_test_probs: list[np.ndarray] = []

        for seed in cfg["seeds"]:
            emb_path = processed_dir / "embeddings" / f"{mode}_seed{seed}.npz"
            emb = np.load(emb_path)["embedding"]
            X = np.hstack([emb, seg_all]) if mode in ("A4_bui_net_sum", "A5_bui_net_concat") else emb
            X_train, X_val, X_test = X[train_mask], X[val_mask], X[test_mask]

            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=n_classes,
                random_state=int(seed),
                **lgbm_params,
            )
            clf.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(20, verbose=False)],
            )

            def _align_probs(X_in: np.ndarray) -> np.ndarray:
                p = clf.predict_proba(X_in)
                if p.shape[1] != n_classes:
                    full_p = np.zeros((len(X_in), n_classes), dtype=np.float64)
                    for j, cls_id in enumerate(clf.classes_):
                        full_p[:, int(cls_id)] = p[:, j]
                    return full_p
                return p

            p_val = _align_probs(X_val)
            p_test = _align_probs(X_test)

            m = _eval_probs(p_test, y_test)
            seed_metrics.append(m)
            seed_val_probs.append(p_val)
            seed_test_probs.append(p_test)

            if mode == "A4_bui_net_sum" and int(seed) == int(cfg["seeds"][0]):
                clf.booster_.save_model(str(models_dir / "lgbm_a4.txt"))
                np.savez_compressed(
                    processed_dir / "a4_test_predictions.npz",
                    probs=p_test,
                    y_test=y_test,
                    X_test=X_test,
                )

        mode_val_probs[mode] = seed_val_probs
        mode_test_probs[mode] = seed_test_probs

        row = {"run": mode}
        for k in ("hit1", "hit3", "ndcg3", "macro_f1"):
            vals = [sm[k] for sm in seed_metrics]
            row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{k}_std"] = round(float(np.std(vals)), 4)
        ablation_rows.append(row)
        print(
            f"[07_predict] {mode:18s} | Hit@1={row['hit1_mean']:.4f}±{row['hit1_std']:.4f} | "
            f"Hit@3={row['hit3_mean']:.4f}±{row['hit3_std']:.4f} | NDCG@3={row['ndcg3_mean']:.4f}"
        )

        if mode in ("A1_behavior_only", "A4_bui_net_sum"):
            for k_len in prefix_buckets:
                pm = prefix_test == k_len
                if pm.sum() < 5:
                    continue
                hit3_vals = [_eval_probs(sp[pm], y_test[pm])["hit3"] for sp in seed_test_probs]
                prefix_records.append(
                    {
                        "mode": mode,
                        "prefix_len": int(k_len),
                        "n_samples": int(pm.sum()),
                        "hit3_mean": float(np.mean(hit3_vals)),
                        "hit3_std": float(np.std(hit3_vals)),
                    }
                )

    # B3 (post hoc): Blend best neural model (by val Hit@3) with B2 BackoffMarkov
    best_neural_mode = max(
        modes,
        key=lambda md: np.mean([_eval_probs(vp, y_val)["hit3"] for vp in mode_val_probs[md]]),
    )
    b3_seed_metrics = []
    b3_weights = []
    b3_test_probs_list = []
    for p_val, p_test in zip(mode_val_probs[best_neural_mode], mode_test_probs[best_neural_mode]):
        w = _best_weight(p_val, b2_val_probs, y_val)
        b3_weights.append(w)
        p_blend = _blend(p_test, b2_test_probs, w)
        b3_test_probs_list.append(p_blend)
        b3_seed_metrics.append(_eval_probs(p_blend, y_test))

    b3_row = {"run": f"B3_blend_posthoc({best_neural_mode[:2]})"}
    for k in ("hit1", "hit3", "ndcg3", "macro_f1"):
        vals = [sm[k] for sm in b3_seed_metrics]
        b3_row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        b3_row[f"{k}_std"] = round(float(np.std(vals)), 4)
    ablation_rows.append(b3_row)
    print(
        f"[07_predict] {b3_row['run']:22s} | w_mean={np.mean(b3_weights):.2f} | "
        f"Hit@1={b3_row['hit1_mean']:.4f} | Hit@3={b3_row['hit3_mean']:.4f}"
    )

    # B4 (v2): Gradient-boosted Reranker with recency + OOF Markov features
    reranker = Reranker(n_classes=n_classes, max_seq_len=max_len, seed=int(cfg["seeds"][0])).fit(train_eps)
    b4_val_probs = reranker.predict_from_prefixes(val_prefixes)
    b4_test_probs = reranker.predict_from_prefixes(test_prefixes)
    _add_deterministic_row("B4_reranker_v2", b4_test_probs)

    # B5 (v2): Validation-tuned Ensemble (Reranker + BackoffMarkov + A4_bui_net_sum)
    b5_seed_metrics = []
    b5_test_probs_list = []
    b5_weights_list = []
    for p_val, p_test in zip(mode_val_probs["A4_bui_net_sum"], mode_test_probs["A4_bui_net_sum"]):
        w_ens = ensemble_weights([b4_val_probs, b2_val_probs, p_val], y_val)
        b5_weights_list.append(w_ens)
        p_ens = w_ens[0] * b4_test_probs + w_ens[1] * b2_test_probs + w_ens[2] * p_test
        b5_test_probs_list.append(p_ens)
        b5_seed_metrics.append(_eval_probs(p_ens, y_test))

    b5_row = {"run": "B5_ensemble_v2"}
    for k in ("hit1", "hit3", "ndcg3", "macro_f1"):
        vals = [sm[k] for sm in b5_seed_metrics]
        b5_row[f"{k}_mean"] = round(float(np.mean(vals)), 4)
        b5_row[f"{k}_std"] = round(float(np.std(vals)), 4)
    ablation_rows.append(b5_row)
    mean_w_ens = np.mean(b5_weights_list, axis=0)
    print(
        f"[07_predict] B5_ensemble_v2         | w={np.round(mean_w_ens, 2).tolist()} | "
        f"Hit@1={b5_row['hit1_mean']:.4f} | Hit@3={b5_row['hit3_mean']:.4f}"
    )

    # Calibration Error (ECE)
    ece_rows = [
        {"model": "B1_markov", "ece": round(ece(b1_probs, y_test), 4)},
        {"model": "B2_markov2_posthoc", "ece": round(ece(b2_test_probs, y_test), 4)},
        {"model": "A1_behavior_only", "ece": round(float(np.mean([ece(p, y_test) for p in mode_test_probs["A1_behavior_only"]])), 4)},
        {"model": "A4_bui_net_sum", "ece": round(float(np.mean([ece(p, y_test) for p in mode_test_probs["A4_bui_net_sum"]])), 4)},
        {"model": "B4_reranker_v2", "ece": round(ece(b4_test_probs, y_test), 4)},
        {"model": "B5_ensemble_v2", "ece": round(float(np.mean([ece(p, y_test) for p in b5_test_probs_list])), 4)},
    ]
    pd.DataFrame(ece_rows).to_csv(tables_dir / "calibration_ece.csv", index=False)

    # StablePins evaluation (separate from raw model accuracy)
    p_ens_mean = np.mean(np.stack(b5_test_probs_list, axis=0), axis=0)
    p_a4_mean = np.mean(np.stack(mode_test_probs["A4_bui_net_sum"], axis=0), axis=0)
    pin_rows = []
    for m_label, p_mat in [("A4_bui_net_sum", p_a4_mean), ("B5_ensemble_v2", p_ens_mean)]:
        for margin in (0.0, 0.12):
            sp = StablePins(k=3, margin=margin)
            prev_ep = None
            hits = 0
            total_changes = 0
            n_eps_test = 0
            for i in range(len(y_test)):
                if ep_test[i] != prev_ep:
                    sp.pins = []
                    prev_ep = ep_test[i]
                    n_eps_test += 1
                res = sp.update(p_mat[i])
                total_changes += res["changed"]
                if int(y_test[i]) in res["pins"]:
                    hits += 1
            pin_rows.append(
                {
                    "model": m_label,
                    "policy": "raw_top3" if margin == 0.0 else f"stable_pins(margin={margin})",
                    "hit3": round(hits / max(len(y_test), 1), 4),
                    "pin_changes_per_ep": round(total_changes / max(n_eps_test, 1), 2),
                }
            )
    pd.DataFrame(pin_rows).to_csv(tables_dir / "stable_pins.csv", index=False)

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(tables_dir / "ablation.csv", index=False)

    # Paired episode-level bootstrap CIs (per-sample scores averaged across seeds first)
    def _mean_per_sample_metric(probs_list: list[np.ndarray], metric_fn) -> np.ndarray:
        return np.mean(np.stack([metric_fn(p, y_test) for p in probs_list], axis=0), axis=0)

    a1_h1 = _mean_per_sample_metric(mode_test_probs["A1_behavior_only"], lambda p, y: hit_at(p, y, 1))
    a1_h3 = _mean_per_sample_metric(mode_test_probs["A1_behavior_only"], lambda p, y: hit_at(p, y, 3))
    a1_nd = _mean_per_sample_metric(mode_test_probs["A1_behavior_only"], ndcg3_vec)

    a4_h1 = _mean_per_sample_metric(mode_test_probs["A4_bui_net_sum"], lambda p, y: hit_at(p, y, 1))
    a4_h3 = _mean_per_sample_metric(mode_test_probs["A4_bui_net_sum"], lambda p, y: hit_at(p, y, 3))
    a4_nd = _mean_per_sample_metric(mode_test_probs["A4_bui_net_sum"], ndcg3_vec)

    bn_h1 = _mean_per_sample_metric(mode_test_probs[best_neural_mode], lambda p, y: hit_at(p, y, 1))
    bn_h3 = _mean_per_sample_metric(mode_test_probs[best_neural_mode], lambda p, y: hit_at(p, y, 3))
    bn_nd = _mean_per_sample_metric(mode_test_probs[best_neural_mode], ndcg3_vec)

    b1_h1, b1_h3, b1_nd = hit_at(b1_probs, y_test, 1), hit_at(b1_probs, y_test, 3), ndcg3_vec(b1_probs, y_test)
    b2_h1, b2_h3, b2_nd = hit_at(b2_test_probs, y_test, 1), hit_at(b2_test_probs, y_test, 3), ndcg3_vec(b2_test_probs, y_test)
    b3_h1 = _mean_per_sample_metric(b3_test_probs_list, lambda p, y: hit_at(p, y, 1))
    b3_h3 = _mean_per_sample_metric(b3_test_probs_list, lambda p, y: hit_at(p, y, 3))
    b3_nd = _mean_per_sample_metric(b3_test_probs_list, ndcg3_vec)

    b5_h1 = _mean_per_sample_metric(b5_test_probs_list, lambda p, y: hit_at(p, y, 1))
    b5_h3 = _mean_per_sample_metric(b5_test_probs_list, lambda p, y: hit_at(p, y, 3))
    b5_nd = _mean_per_sample_metric(b5_test_probs_list, ndcg3_vec)

    boot_rows = []
    comparisons = [
        ("A4_bui_net_sum vs A1_behavior_only", a4_h1, a1_h1, a4_h3, a1_h3, a4_nd, a1_nd),
        ("A4_bui_net_sum vs B1_markov", a4_h1, b1_h1, a4_h3, b1_h3, a4_nd, b1_nd),
        ("A4_bui_net_sum vs B2_markov2_posthoc", a4_h1, b2_h1, a4_h3, b2_h3, a4_nd, b2_nd),
        (f"{best_neural_mode} vs B1_markov", bn_h1, b1_h1, bn_h3, b1_h3, bn_nd, b1_nd),
        (f"{best_neural_mode} vs B2_markov2_posthoc", bn_h1, b2_h1, bn_h3, b2_h3, bn_nd, b2_nd),
        ("B3_blend_posthoc vs B2_markov2_posthoc", b3_h1, b2_h1, b3_h3, b2_h3, b3_nd, b2_nd),
        ("B5_ensemble_v2 vs B1_markov", b5_h1, b1_h1, b5_h3, b1_h3, b5_nd, b1_nd),
        ("B5_ensemble_v2 vs A1_behavior_only", b5_h1, a1_h1, b5_h3, a1_h3, b5_nd, a1_nd),
        ("B5_ensemble_v2 vs A4_bui_net_sum", b5_h1, a4_h1, b5_h3, a4_h3, b5_nd, a4_nd),
    ]
    for label, ah1, bh1, ah3, bh3, andc, bndc in comparisons:
        for m_name, a_vec, b_vec in [("Hit@1", ah1, bh1), ("Hit@3", ah3, bh3), ("NDCG@3", andc, bndc)]:
            diff, (lo, hi) = paired_bootstrap(a_vec, b_vec, ep_test, n=10000, seed=0)
            boot_rows.append(
                {
                    "comparison": label,
                    "metric": m_name,
                    "diff_mean": round(diff, 4),
                    "ci95_low": lo,
                    "ci95_high": hi,
                }
            )
    pd.DataFrame(boot_rows).to_csv(tables_dir / "paired_bootstrap.csv", index=False)

    # Cold-start bucket breakdown (short <=3, medium 4-7, long >=8)
    cs_rows = []
    buckets = [
        ("short (k<=3)", prefix_test <= 3),
        ("medium (4<=k<=7)", (prefix_test >= 4) & (prefix_test <= 7)),
        ("long (k>=8)", prefix_test >= 8),
    ]
    for b_name, b_mask in buckets:
        if b_mask.sum() == 0:
            continue
        for m_label, plist in [
            ("B1_markov", [b1_probs]),
            ("B2_markov2_posthoc", [b2_test_probs]),
            ("A1_behavior_only", mode_test_probs["A1_behavior_only"]),
            ("A4_bui_net_sum", mode_test_probs["A4_bui_net_sum"]),
        ]:
            h1_v = float(np.mean([hit_at(p[b_mask], y_test[b_mask], 1).mean() for p in plist]))
            h3_v = float(np.mean([hit_at(p[b_mask], y_test[b_mask], 3).mean() for p in plist]))
            cs_rows.append(
                {
                    "bucket": b_name,
                    "n_samples": int(b_mask.sum()),
                    "model": m_label,
                    "hit1": round(h1_v, 4),
                    "hit3": round(h3_v, 4),
                }
            )
    pd.DataFrame(cs_rows).to_csv(tables_dir / "cold_start_buckets.csv", index=False)

    prefix_df = pd.DataFrame(prefix_records)
    prefix_df.to_csv(tables_dir / "prefix_curve.csv", index=False)

    if not prefix_df.empty:
        plt.figure(figsize=(7.5, 5))
        for mode_label, label_txt in [
            ("A1_behavior_only", "A1 Behavior-only"),
            ("A4_bui_net_sum", "A4 BUI-Net (Full Sum)"),
        ]:
            sub = prefix_df[prefix_df["mode"] == mode_label].sort_values("prefix_len")
            if not sub.empty:
                plt.errorbar(
                    sub["prefix_len"],
                    sub["hit3_mean"],
                    yerr=sub["hit3_std"],
                    marker="o",
                    capsize=3,
                    label=label_txt,
                )
        plt.xlabel("Prefix Length (k steps)")
        plt.ylabel("Hit@3")
        plt.title("Cold-Start Evaluation: Hit@3 vs. Prefix Length")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig(figs_dir / "hit_vs_prefix.png", dpi=180)
        plt.close()

    # Ablation comparison bar chart
    metrics_to_plot = [
        ("hit1_mean", "hit1_std", "Hit@1"),
        ("hit3_mean", "hit3_std", "Hit@3"),
        ("ndcg3_mean", "ndcg3_std", "NDCG@3"),
        ("macro_f1_mean", "macro_f1_std", "Macro-F1"),
    ]
    x = np.arange(len(ablation_df))
    width = 0.2
    plt.figure(figsize=(12, 5))
    for i, (m_col, s_col, label) in enumerate(metrics_to_plot):
        plt.bar(
            x + (i - 1.5) * width,
            ablation_df[m_col],
            width=width,
            yerr=ablation_df[s_col],
            capsize=2,
            label=label,
        )
    plt.xticks(x, ablation_df["run"], rotation=25, ha="right", fontsize=8)
    plt.ylabel("Score")
    plt.ylim(0, 1.05)
    plt.title("BUI-Net Ablation Comparison (3 Seeds, Mean ± Std)")
    plt.grid(axis="y", alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(figs_dir / "ablation_comparison.png", dpi=180)
    plt.close()

    # Normalized confusion matrix for A4 (seed 0)
    a4_path = processed_dir / "a4_test_predictions.npz"
    if a4_path.exists():
        a4_data = np.load(a4_path)
        y_pred_a4 = np.argmax(a4_data["probs"], axis=1)
        cm = confusion_matrix(a4_data["y_test"], y_pred_a4, labels=list(range(n_classes)))
        cm_norm = cm.astype(np.float64) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        tag_names = meta["tag_names"]
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(range(n_classes))
        ax.set_xticklabels(tag_names, rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(n_classes))
        ax.set_yticklabels(tag_names, fontsize=8)
        ax.set_xlabel("Predicted Tag")
        ax.set_ylabel("True Next Tag")
        ax.set_title("A4 BUI-Net Normalized Confusion Matrix")
        fig.colorbar(im, ax=ax, label="Recall")
        plt.tight_layout()
        plt.savefig(figs_dir / "confusion_matrix.png", dpi=180)
        plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    run_ablation(load_config(args.config))


if __name__ == "__main__":
    main()
