"""Step 3: Feature engineering (behavior sequences, tag-affinity vectors, context, leakage-free splits)."""

from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from utils import load_config, load_json, resolve_path, save_json


def _assign_splits(episodes_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Use official splits if >=50% episodes are covered; otherwise group-split by goal_info."""
    ep = episodes_df.copy()
    has_official = (ep["official_split"].isin(["train", "val", "test"])).mean()
    if has_official >= 0.50:
        # Fill any missing with train/val/test proportionally
        missing = ~ep["official_split"].isin(["train", "val", "test"])
        if missing.any():
            ep.loc[missing, "official_split"] = "train"
        ep["split"] = ep["official_split"]
        print("[03_features] Using official AitW splits.")
        return ep

    seed = int(cfg["seeds"][0])
    train_r = float(cfg["features"]["train_ratio"])
    val_r = float(cfg["features"]["val_ratio"])
    test_r = float(cfg["features"]["test_ratio"])

    groups = ep["goal_info"].fillna("").astype(str)
    gss1 = GroupShuffleSplit(n_splits=1, test_size=(val_r + test_r), random_state=seed)
    train_idx, rest_idx = next(gss1.split(ep, groups=groups))

    rest_df = ep.iloc[rest_idx]
    rest_groups = rest_df["goal_info"].fillna("").astype(str)
    rel_test = test_r / (val_r + test_r)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_rel, test_rel = next(gss2.split(rest_df, groups=rest_groups))

    ep["split"] = "train"
    ep.iloc[rest_idx[val_rel], ep.columns.get_loc("split")] = "val"
    ep.iloc[rest_idx[test_rel], ep.columns.get_loc("split")] = "test"
    print(
        "[03_features] Group-split by goal_info: "
        + str(ep["split"].value_counts().to_dict())
    )
    return ep


def _scroll_dir(dy: float, dx: float) -> int:
    dist = math.hypot(dy, dx)
    if dist <= 0.05:
        return 0  # tap / no scroll
    if abs(dy) >= abs(dx):
        return 1 if dy < 0 else 2  # up / down
    return 3 if dx < 0 else 4  # left / right


def _length_bucket(ep_len: int) -> int:
    if ep_len <= 5:
        return 0  # short
    if ep_len <= 12:
        return 1  # medium
    return 2  # long


def build_features(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    episodes_df = pd.read_parquet(processed_dir / "episodes.parquet")
    steps_df = pd.read_parquet(processed_dir / "steps_tagged.parquet")
    tags_meta = load_json(processed_dir / "tags.json")
    tag_names: list[str] = tags_meta["tag_names"]
    n_tags = len(tag_names)

    episodes_df = _assign_splits(episodes_df, cfg)
    split_map = dict(zip(episodes_df["episode_id"], episodes_df["split"]))

    # Vocabularies
    activities = sorted(steps_df["current_activity"].fillna("").unique().tolist())
    act_to_id = {a: i + 1 for i, a in enumerate(activities)}  # 0 = pad

    ui_types = sorted(steps_df["touched_ui_type"].fillna("").unique().tolist())
    ui_type_to_id = {u: i for i, u in enumerate(ui_types)}
    n_ui_types = max(len(ui_types), 1)

    devices = sorted(episodes_df["device_type"].fillna("unknown").unique().tolist())
    device_to_id = {d: i for i, d in enumerate(devices)}

    api_levels = sorted(episodes_df["android_api_level"].fillna(-1).astype(int).unique().tolist())
    api_to_id = {a: i for i, a in enumerate(api_levels)}

    # Action types mapped to compact 0..N (0 = pad)
    raw_actions = sorted(steps_df["action_type"].fillna(-1).astype(int).unique().tolist())
    action_to_id = {a: i + 1 for i, a in enumerate(raw_actions)}

    # Density terciles based on training steps
    train_eps = set(episodes_df[episodes_df["split"] == "train"]["episode_id"])
    train_ui_counts = steps_df[steps_df["episode_id"].isin(train_eps)]["n_ui_elements"]
    q33, q67 = np.quantile(train_ui_counts, [0.333, 0.667]) if len(train_ui_counts) > 0 else (10.0, 25.0)

    def _density_label(n_elem: int) -> int:
        if n_elem <= q33:
            return 0
        if n_elem <= q67:
            return 1
        return 2

    max_len = int(cfg["features"]["max_seq_len"])

    # Pre-allocate lists
    s_ep_id: list[str] = []
    s_goal: list[str] = []
    s_split: list[str] = []
    s_prefix_len: list[int] = []
    s_target_tag: list[int] = []
    s_last_tag: list[int] = []
    s_target_density: list[int] = []

    seq_action: list[np.ndarray] = []
    seq_tag: list[np.ndarray] = []
    seq_page: list[np.ndarray] = []
    seq_scroll: list[np.ndarray] = []
    seq_pos: list[np.ndarray] = []

    content_vecs: list[np.ndarray] = []
    context_vecs: list[np.ndarray] = []

    # Content vector = [tag_affinity (n_tags), ui_type_pref (n_ui_types), mean_ui_elements_norm, scroll_rate, back_rate]
    content_dim = n_tags + n_ui_types + 3

    for ep_id, grp in steps_df.groupby("episode_id", sort=False):
        grp = grp.sort_values("step_id")
        n_steps = len(grp)
        if n_steps < 2:
            continue

        split = split_map.get(ep_id, "train")
        goal = str(grp["goal_info"].iloc[0])
        dev_id = device_to_id.get(str(grp["device_type"].iloc[0]), 0)
        api_id = api_to_id.get(int(grp["android_api_level"].iloc[0]), 0)
        h = int(grp["image_height"].iloc[0])
        w = int(grp["image_width"].iloc[0])
        aspect_b = 0 if (h == 0 or w == 0 or h >= w) else 1  # portrait vs landscape

        actions = [action_to_id.get(int(a), 0) for a in grp["action_type"].tolist()]
        tags = grp["tag_id"].astype(int).tolist()
        pages = [act_to_id.get(str(p), 0) for p in grp["current_activity"].fillna("").tolist()]
        ui_t = [ui_type_to_id.get(str(u), 0) for u in grp["touched_ui_type"].fillna("").tolist()]
        n_elems = grp["n_ui_elements"].astype(int).tolist()

        dy_list = (grp["lift_y"] - grp["touch_y"]).tolist()
        dx_list = (grp["lift_x"] - grp["touch_x"]).tolist()
        scrolls = [_scroll_dir(dy, dx) for dy, dx in zip(dy_list, dx_list)]
        raw_acts = grp["action_type"].astype(int).tolist()

        for t in range(1, min(n_steps, max_len + 1)):
            # Prefix = [0 .. t-1], target = step t (all features strictly prefix-only)
            ctx = np.array([dev_id, api_id, _length_bucket(t), aspect_b], dtype=np.int64)
            p_start = max(0, t - max_len)
            p_len = t - p_start

            a_arr = np.zeros(max_len, dtype=np.int64)
            t_arr = np.zeros(max_len, dtype=np.int64)
            p_arr = np.zeros(max_len, dtype=np.int64)
            sc_arr = np.zeros(max_len, dtype=np.int64)
            pos_arr = np.zeros(max_len, dtype=np.int64)

            a_arr[:p_len] = actions[p_start:t]
            # Shift tag IDs by +1 in sequence so 0 is padding
            t_arr[:p_len] = [x + 1 for x in tags[p_start:t]]
            p_arr[:p_len] = pages[p_start:t]
            sc_arr[:p_len] = scrolls[p_start:t]
            pos_arr[:p_len] = np.arange(1, p_len + 1)

            # Content vector from full prefix [0..t-1]
            c_vec = np.zeros(content_dim, dtype=np.float32)
            for idx in range(t):
                c_vec[tags[idx]] += 1.0
                c_vec[n_tags + ui_t[idx]] += 1.0
            c_vec[:n_tags] /= float(t)
            c_vec[n_tags : n_tags + n_ui_types] /= float(t)
            c_vec[n_tags + n_ui_types] = float(np.mean(n_elems[:t])) / 50.0
            c_vec[n_tags + n_ui_types + 1] = float(sum(1 for s in scrolls[:t] if s > 0)) / float(t)
            c_vec[n_tags + n_ui_types + 2] = float(sum(1 for a in raw_acts[:t] if a == 5)) / float(t)

            s_ep_id.append(ep_id)
            s_goal.append(goal)
            s_split.append(split)
            s_prefix_len.append(t)
            s_target_tag.append(tags[t])
            s_last_tag.append(tags[t - 1])
            s_target_density.append(_density_label(n_elems[t]))

            seq_action.append(a_arr)
            seq_tag.append(t_arr)
            seq_page.append(p_arr)
            seq_scroll.append(sc_arr)
            seq_pos.append(pos_arr)
            content_vecs.append(c_vec)
            context_vecs.append(ctx)

    out_npz = processed_dir / "samples.npz"
    np.savez_compressed(
        out_npz,
        episode_id=np.array(s_ep_id),
        goal_info=np.array(s_goal),
        split=np.array(s_split),
        prefix_len=np.array(s_prefix_len, dtype=np.int64),
        target_tag=np.array(s_target_tag, dtype=np.int64),
        last_tag=np.array(s_last_tag, dtype=np.int64),
        target_density=np.array(s_target_density, dtype=np.int64),
        seq_action=np.stack(seq_action),
        seq_tag=np.stack(seq_tag),
        seq_page=np.stack(seq_page),
        seq_scroll=np.stack(seq_scroll),
        seq_pos=np.stack(seq_pos),
        content_vec=np.stack(content_vecs),
        context_vec=np.stack(context_vecs),
    )

    content_feature_names = (
        [f"tag_aff_{t}" for t in tag_names]
        + [f"ui_type_{u or 'none'}" for u in ui_types]
        + ["mean_ui_elements_norm", "scroll_rate", "back_rate"]
    )

    meta = {
        "n_samples": len(s_ep_id),
        "n_tags": n_tags,
        "tag_names": tag_names,
        "n_actions_vocab": len(action_to_id) + 1,
        "n_pages_vocab": len(act_to_id) + 1,
        "n_scroll_vocab": 5,
        "max_seq_len": max_len,
        "content_dim": content_dim,
        "content_feature_names": content_feature_names,
        "context_cardinalities": [len(devices), len(api_levels), 3, 2],
        "density_terciles": [float(q33), float(q67)],
        "split_counts": {
            s: int(sum(1 for x in s_split if x == s)) for s in ("train", "val", "test")
        },
    }
    save_json(meta, processed_dir / "feature_meta.json")
    episodes_df.to_parquet(processed_dir / "episodes.parquet", index=False)
    print(f"[03_features] Saved {len(s_ep_id):,} prefix-target samples -> {out_npz}")
    print(f"[03_features] Split counts: {meta['split_counts']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    build_features(load_config(args.config))


if __name__ == "__main__":
    main()
