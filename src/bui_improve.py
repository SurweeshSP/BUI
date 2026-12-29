"""Version 2 improvements: Recency features, OOF Markov features, Reranker, Ensemble, ECE, and StablePins."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import KFold


def _recency_and_time_since(prefix: list[int], n_classes: int, decay: float = 0.6) -> np.ndarray:
    """Compute exponentially decayed recency weights, repeat-last indicator, and normalized time-since-last-seen."""
    k = len(prefix)
    recency = np.zeros(n_classes, dtype=np.float64)
    last_seen = np.full(n_classes, float(k + 1), dtype=np.float64)

    for idx, tag in enumerate(prefix):
        age = k - 1 - idx
        recency[tag] += decay ** age
        last_seen[tag] = float(age)

    if recency.sum() > 0:
        recency /= recency.sum()
    time_since_norm = last_seen / max(float(k + 1), 1.0)
    is_repeat = 1.0 if (k >= 2 and prefix[-1] == prefix[-2]) else 0.0
    last_one_hot = np.zeros(n_classes, dtype=np.float64)
    if k >= 1:
        last_one_hot[prefix[-1]] = 1.0

    return np.concatenate([recency, time_since_norm, last_one_hot, [float(k), is_repeat]])


def markov_fit(episodes: list[list[int]], n_classes: int = 10, alpha: float = 2.0) -> dict:
    """Fit order-1 and order-2 smoothed Markov counts on a list of episodes."""
    c0 = np.ones(n_classes, dtype=np.float64)
    c1: dict[int, np.ndarray] = {}
    c2: dict[tuple[int, int], np.ndarray] = {}
    for seq in episodes:
        for i, y in enumerate(seq):
            c0[y] += 1.0
            if i >= 1:
                c1.setdefault(seq[i - 1], np.zeros(n_classes, dtype=np.float64))[y] += 1.0
            if i >= 2:
                c2.setdefault((seq[i - 2], seq[i - 1]), np.zeros(n_classes, dtype=np.float64))[y] += 1.0
    return {"c0": c0, "c1": c1, "c2": c2, "n_classes": n_classes, "alpha": alpha}


def markov_predict(model: dict, prefix: list[int]) -> np.ndarray:
    alpha = model["alpha"]
    p = model["c0"] / model["c0"].sum()
    c1 = model["c1"].get(prefix[-1])
    if c1 is not None:
        p = (c1 + alpha * p) / (c1.sum() + alpha)
    if len(prefix) >= 2:
        c2 = model["c2"].get((prefix[-2], prefix[-1]))
        if c2 is not None:
            p = (c2 + alpha * p) / (c2.sum() + alpha)
    return p


def build_reranker_rows(
    episodes: list[list[int]],
    markov_model: dict,
    n_classes: int = 10,
    max_seq_len: int = 20,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) rows in exact prefix order matching 03_features.py."""
    X_list = []
    y_list = []
    for seq in episodes:
        for k in range(1, min(len(seq), max_seq_len + 1)):
            pref = seq[:k]
            rec_feats = _recency_and_time_since(pref, n_classes=n_classes)
            mkv_feats = markov_predict(markov_model, pref)
            X_list.append(np.concatenate([rec_feats, mkv_feats]))
            y_list.append(seq[k])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.int64)


class Reranker:
    """Gradient-boosted reranker trained with out-of-fold Markov features to avoid self-leakage."""

    def __init__(self, n_classes: int = 10, max_seq_len: int = 20, seed: int = 42) -> None:
        self.n_classes = n_classes
        self.max_seq_len = max_seq_len
        self.seed = seed
        self.clf: lgb.LGBMClassifier | None = None
        self.full_markov: dict | None = None

    def fit(self, train_episodes: list[list[int]], n_folds: int = 5) -> "Reranker":
        kf = KFold(n_splits=min(n_folds, max(len(train_episodes), 2)), shuffle=True, random_state=self.seed)
        X_oof, y_oof = [], []
        for tr_idx, val_idx in kf.split(train_episodes):
            tr_eps = [train_episodes[i] for i in tr_idx]
            va_eps = [train_episodes[i] for i in val_idx]
            mkv_fold = markov_fit(tr_eps, n_classes=self.n_classes)
            Xf, yf = build_reranker_rows(va_eps, mkv_fold, n_classes=self.n_classes, max_seq_len=self.max_seq_len)
            if len(Xf) > 0:
                X_oof.append(Xf)
                y_oof.append(yf)

        X_tr = np.vstack(X_oof)
        y_tr = np.concatenate(y_oof)

        self.clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=self.n_classes,
            n_estimators=150,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=15,
            random_state=self.seed,
            n_jobs=-1,
            verbose=-1,
        )
        self.clf.fit(X_tr, y_tr)
        self.full_markov = markov_fit(train_episodes, n_classes=self.n_classes)
        return self

    def predict_from_prefixes(self, prefixes: list[list[int]]) -> np.ndarray:
        assert self.clf is not None and self.full_markov is not None
        X = np.array(
            [
                np.concatenate(
                    [
                        _recency_and_time_since(pref, n_classes=self.n_classes),
                        markov_predict(self.full_markov, pref),
                    ]
                )
                for pref in prefixes
            ],
            dtype=np.float32,
        )
        p = self.clf.predict_proba(X)
        if p.shape[1] != self.n_classes:
            full_p = np.zeros((len(X), self.n_classes), dtype=np.float64)
            for j, cls_id in enumerate(self.clf.classes_):
                full_p[:, int(cls_id)] = p[:, j]
            return full_p
        return p


def ensemble_weights(val_probs_list: list[np.ndarray], y_val: np.ndarray) -> np.ndarray:
    """Find convex combination weights minimizing validation log-loss."""
    m = len(val_probs_list)
    idx = np.arange(len(y_val))

    def loss_fn(raw_w: np.ndarray) -> float:
        e = np.exp(raw_w - np.max(raw_w))
        w = e / e.sum()
        p = sum(wi * pi for wi, pi in zip(w, val_probs_list))
        return float(-np.log(p[idx, y_val] + 1e-12).mean())

    res = minimize(loss_fn, np.zeros(m), method="Nelder-Mead")
    e = np.exp(res.x - np.max(res.x))
    return (e / e.sum()).astype(np.float64)


def ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) on top-1 predicted confidence."""
    conf = probs.max(axis=1)
    acc = (probs.argmax(axis=1) == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    n = len(y_true)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi) if lo > 0 else (conf >= lo) & (conf <= hi)
        if mask.any():
            err += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(err)


class StablePins:
    """Hysteresis pin manager: replaces a pin only when a newcomer beats the weakest pin by margin.

    Never hides any items (all non-pinned items remain reachable in standard navigation).
    """

    def __init__(self, k: int = 3, margin: float = 0.12) -> None:
        self.k = k
        self.margin = margin
        self.pins: list[int] = []

    def update(self, probs: np.ndarray) -> dict:
        if not self.pins:
            self.pins = np.argsort(-probs)[: self.k].tolist()
            return {"pins": list(self.pins), "changed": 0}

        changes = 0
        current = list(self.pins)
        candidates = [int(c) for c in np.argsort(-probs) if int(c) not in current]
        for cand in candidates:
            weakest = min(current, key=lambda c: probs[c])
            if probs[cand] > probs[weakest] + self.margin:
                current[current.index(weakest)] = cand
                changes += 1
            else:
                break
        self.pins = current
        return {"pins": list(self.pins), "changed": changes}
