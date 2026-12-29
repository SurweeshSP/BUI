"""Step 1: Ingest AitW TFRecord shards into episodes.parquet and steps.parquet (skipping screenshots)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from tfrecord_reader import iter_tfrecord_raw, parse_tf_example
from utils import ensure_dirs, load_config, resolve_path


def _get_str(parsed: dict, key: str, default: str = "") -> str:
    if key not in parsed:
        return default
    kind, vals = parsed[key]
    if not vals:
        return default
    v = vals[0]
    return v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)


def _get_int(parsed: dict, key: str, default: int = -1) -> int:
    if key not in parsed:
        return default
    _, vals = parsed[key]
    return int(vals[0]) if vals else default


def _get_floats(parsed: dict, key: str) -> list[float]:
    if key not in parsed:
        return []
    _, vals = parsed[key]
    return [float(x) for x in vals]


def _get_str_list(parsed: dict, key: str) -> list[str]:
    if key not in parsed:
        return []
    _, vals = parsed[key]
    return [
        v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else str(v)
        for v in vals
    ]


def _find_touched_element(
    touch_yx: list[float],
    texts: list[str],
    ui_types: list[str],
    positions: list[float],
) -> tuple[str, str]:
    """Match normalized touch (y, x) to the smallest UI bounding box containing it (or nearest)."""
    if not texts or len(touch_yx) < 2 or len(positions) < 4:
        return ("", "")

    ty, tx = touch_yx[0], touch_yx[1]
    if ty < 0 or tx < 0:
        return ("", "")

    n_boxes = min(len(texts), len(positions) // 4)
    best_idx = -1
    best_area = float("inf")

    # AitW positions are [y, x, height, width] in normalized [0, 1] coordinates
    for i in range(n_boxes):
        y, x, h, w = positions[4 * i : 4 * i + 4]
        if y <= ty <= y + max(h, 1e-4) and x <= tx <= x + max(w, 1e-4):
            area = max(h, 1e-4) * max(w, 1e-4)
            if area < best_area:
                best_area = area
                best_idx = i

    if best_idx == -1:
        # Fallback to nearest box center within 0.15 radius
        best_dist = 0.15 ** 2
        for i in range(n_boxes):
            y, x, h, w = positions[4 * i : 4 * i + 4]
            cy, cx = y + h * 0.5, x + w * 0.5
            d2 = (ty - cy) ** 2 + (tx - cx) ** 2
            if d2 < best_dist:
                best_dist = d2
                best_idx = i

    if best_idx == -1:
        return ("", "")

    t_text = texts[best_idx].strip()
    t_type = ui_types[best_idx].strip() if best_idx < len(ui_types) else ""
    return (t_text, t_type)


def _load_official_splits(splits_dir: Path) -> dict[str, str]:
    ep_to_split: dict[str, str] = {}
    if not splits_dir.exists():
        return ep_to_split
    for p in splits_dir.glob("*.json"):
        split_name = p.stem.lower()
        if "train" in split_name:
            canon = "train"
        elif "val" in split_name or "dev" in split_name:
            canon = "val"
        elif "test" in split_name:
            canon = "test"
        else:
            continue
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                for item in data:
                    ep_to_split[str(item)] = canon
            elif isinstance(data, dict):
                # Some split files map subset -> list of episode_ids
                for v in data.values():
                    if isinstance(v, list):
                        for item in v:
                            ep_to_split[str(item)] = canon
        except Exception:
            continue
    return ep_to_split


def ingest(cfg: dict) -> None:
    local_dir = resolve_path(cfg["data"]["local_dir"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    ensure_dirs(processed_dir)

    shards = sorted(p for p in (local_dir / "general").glob("general-*") if p.is_file() and p.stat().st_size > 100)
    if not shards:
        raise FileNotFoundError(f"No shards found in {local_dir / 'general'}. Run 00_probe_schema.py first.")

    max_episodes = cfg["data"].get("max_episodes")
    min_steps = int(cfg["data"].get("min_episode_steps", 3))
    ep_to_split = _load_official_splits(local_dir / "splits")

    rows: list[dict] = []
    seen_episodes: set[str] = set()
    stop = False

    for shard in tqdm(shards, desc="[01_ingest] Reading shards"):
        if stop:
            break
        for raw in iter_tfrecord_raw(shard):
            parsed = parse_tf_example(raw, skip_keys={"image/encoded"})
            ep_id = _get_str(parsed, "episode_id")
            if not ep_id:
                continue

            if max_episodes is not None:
                if ep_id not in seen_episodes and len(seen_episodes) >= max_episodes:
                    continue
            seen_episodes.add(ep_id)

            touch_yx = _get_floats(parsed, "results/yx_touch")
            lift_yx = _get_floats(parsed, "results/yx_lift")
            ty = touch_yx[0] if len(touch_yx) >= 2 else -1.0
            tx = touch_yx[1] if len(touch_yx) >= 2 else -1.0
            ly = lift_yx[0] if len(lift_yx) >= 2 else -1.0
            lx = lift_yx[1] if len(lift_yx) >= 2 else -1.0

            ui_texts = _get_str_list(parsed, "image/ui_annotations_text")
            ui_types = _get_str_list(parsed, "image/ui_annotations_ui_types")
            ui_pos = _get_floats(parsed, "image/ui_annotations_positions")
            touched_text, touched_type = _find_touched_element(touch_yx, ui_texts, ui_types, ui_pos)

            rows.append(
                {
                    "episode_id": ep_id,
                    "step_id": _get_int(parsed, "step_id", 0),
                    "episode_length": _get_int(parsed, "episode_length", 0),
                    "goal_info": _get_str(parsed, "goal_info"),
                    "action_type": _get_int(parsed, "results/action_type", -1),
                    "touch_y": ty,
                    "touch_x": tx,
                    "lift_y": ly,
                    "lift_x": lx,
                    "type_action": _get_str(parsed, "results/type_action"),
                    "current_activity": _get_str(parsed, "current_activity"),
                    "device_type": _get_str(parsed, "device_type", "unknown"),
                    "android_api_level": _get_int(parsed, "android_api_level", -1),
                    "image_height": _get_int(parsed, "image/height", 0),
                    "image_width": _get_int(parsed, "image/width", 0),
                    "n_ui_elements": len(ui_texts) if ui_texts else len(ui_pos) // 4,
                    "touched_text": touched_text,
                    "touched_ui_type": touched_type,
                }
            )

    steps_df = pd.DataFrame(rows)
    if steps_df.empty:
        raise RuntimeError("No records parsed from TFRecord shards.")

    steps_df = steps_df.sort_values(["episode_id", "step_id"]).reset_index(drop=True)

    # Filter short episodes
    ep_counts = steps_df.groupby("episode_id")["step_id"].transform("count")
    steps_df = steps_df[ep_counts >= min_steps].reset_index(drop=True)

    episodes_df = (
        steps_df.groupby("episode_id", as_index=False)
        .agg(
            goal_info=("goal_info", "first"),
            episode_length=("step_id", "count"),
            reported_length=("episode_length", "first"),
            device_type=("device_type", "first"),
            android_api_level=("android_api_level", "first"),
            image_height=("image_height", "first"),
            image_width=("image_width", "first"),
            mean_ui_elements=("n_ui_elements", "mean"),
        )
    )
    episodes_df["official_split"] = episodes_df["episode_id"].map(ep_to_split).fillna("")

    steps_path = processed_dir / "steps.parquet"
    episodes_path = processed_dir / "episodes.parquet"
    steps_df.to_parquet(steps_path, index=False)
    episodes_df.to_parquet(episodes_path, index=False)

    print(
        f"[01_ingest] Saved {len(episodes_df):,} episodes and {len(steps_df):,} steps "
        f"(avg {len(steps_df) / max(len(episodes_df), 1):.2f} steps/ep) -> {processed_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    ingest(load_config(args.config))


if __name__ == "__main__":
    main()
