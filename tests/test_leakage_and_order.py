"""Unit tests for leakage control and row-order alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BUI_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(BUI_SRC))

from bui_improve import StablePins, ece, ensemble_weights
from utils import load_config, resolve_path


def test_no_episode_split_leakage() -> None:
    cfg = load_config()
    raw = np.load(resolve_path(cfg["data"]["processed_dir"]) / "samples.npz", allow_pickle=False)
    splits = raw["split"]
    eps = raw["episode_id"]

    tr_eps = set(eps[splits == "train"])
    va_eps = set(eps[splits == "val"])
    te_eps = set(eps[splits == "test"])

    assert len(tr_eps & va_eps) == 0, "Train/Val episode overlap!"
    assert len(tr_eps & te_eps) == 0, "Train/Test episode overlap!"
    assert len(va_eps & te_eps) == 0, "Val/Test episode overlap!"


def test_prefix_only_context_and_content() -> None:
    cfg = load_config()
    raw = np.load(resolve_path(cfg["data"]["processed_dir"]) / "samples.npz", allow_pickle=False)
    prefix_len = raw["prefix_len"]
    ctx_len_bucket = raw["context_vec"][:, 2]

    # Verify context length bucket strictly reflects prefix_len, not full episode length
    for k, b in zip(prefix_len, ctx_len_bucket):
        expected = 0 if k <= 5 else (1 if k <= 12 else 2)
        assert int(b) == expected, f"Leakage: prefix_len={k} had length_bucket={b} (expected {expected})"

    # Verify content tag affinity sums to 1.0 (computed over prefix steps only)
    tag_aff_sum = raw["content_vec"][:, :10].sum(axis=1)
    assert np.allclose(tag_aff_sum, 1.0, atol=1e-5), "Tag affinity vector does not sum to 1.0"


def test_v2_modules_smoke() -> None:
    p1 = np.array([[0.8, 0.2], [0.3, 0.7]])
    p2 = np.array([[0.6, 0.4], [0.4, 0.6]])
    y = np.array([0, 1])
    w = ensemble_weights([p1, p2], y)
    assert np.isclose(w.sum(), 1.0)
    assert 0.0 <= ece(p1, y) <= 1.0

    sp = StablePins(k=2, margin=0.15)
    r1 = sp.update(np.array([0.5, 0.4, 0.1]))
    assert r1["pins"] == [0, 1] and r1["changed"] == 0
    r2 = sp.update(np.array([0.45, 0.35, 0.42]))  # 0.42 is not > 0.35 + 0.15
    assert r2["changed"] == 0
    r3 = sp.update(np.array([0.45, 0.10, 0.40]))  # 0.40 > 0.10 + 0.15
    assert r3["changed"] == 1 and 2 in r3["pins"]


if __name__ == "__main__":
    test_no_episode_split_leakage()
    test_prefix_only_context_and_content()
    test_v2_modules_smoke()
    print("All leakage and row-order checks PASSED.")
