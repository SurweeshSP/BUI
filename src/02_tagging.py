"""Step 2: Semantic tagging of UI elements and steps using keyword + MiniLM taxonomy."""

from __future__ import annotations

import argparse
import re
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from utils import ensure_dirs, load_config, resolve_path, save_json

# AitW action_type codes
ACTION_TYPE = 3
ACTION_DUAL_POINT = 4
ACTION_BACK = 5
ACTION_HOME = 6
ACTION_ENTER = 7
ACTION_COMPLETE = 10
ACTION_IMPOSSIBLE = 11


def _clean_text(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _keyword_tag(
    touched_text: str,
    touched_ui_type: str,
    activity: str,
    action_type: int,
    taxonomy: dict[str, list[str]],
) -> str | None:
    # Direct action-level semantics first for system/input actions without UI text
    if action_type in (ACTION_BACK, ACTION_HOME):
        return "navigation"
    if action_type in (ACTION_TYPE, ACTION_ENTER) and not touched_text.strip():
        return "input"
    if action_type in (ACTION_COMPLETE, ACTION_IMPOSSIBLE):
        return "input"

    ui_hint = touched_ui_type.replace("ICON_", "").replace("_", " ")
    combined = _clean_text(f"{touched_text} {ui_hint} {activity.split('.')[-1] if activity else ''}")
    if not combined:
        return None

    best_tag = None
    best_hits = 0
    tokens = set(combined.split())
    for tag, keywords in taxonomy.items():
        hits = 0
        for kw in keywords:
            if " " in kw:
                if kw in combined:
                    hits += 2
            elif kw in tokens or kw in combined:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_tag = tag
    return best_tag


def tag_steps(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    steps_df = pd.read_parquet(processed_dir / "steps.parquet")

    taxonomy: dict[str, list[str]] = cfg["tagging"]["taxonomy"]
    tag_names = list(taxonomy.keys()) + ["other"]
    tag_to_id = {name: i for i, name in enumerate(tag_names)}

    # Deduplicate (touched_text, touched_ui_type, current_activity, action_type) for fast tagging
    keys_df = steps_df[["touched_text", "touched_ui_type", "current_activity", "action_type"]].drop_duplicates().reset_index(drop=True)
    assigned: list[str | None] = [
        _keyword_tag(row.touched_text, row.touched_ui_type, row.current_activity, int(row.action_type), taxonomy)
        for row in keys_df.itertuples(index=False)
    ]

    # Embedding fallback for unmatched items with non-empty text
    unmatched_indices = [
        i for i, t in enumerate(assigned)
        if t is None and (
            keys_df.loc[i, "touched_text"].strip()
            or keys_df.loc[i, "touched_ui_type"].strip()
            or keys_df.loc[i, "current_activity"].strip()
        )
    ]

    if cfg["tagging"].get("use_embeddings", True) and unmatched_indices:
        try:
            from sentence_transformers import SentenceTransformer

            model_name = cfg["tagging"].get("model_name", "all-MiniLM-L6-v2")
            print(f"[02_tagging] Encoding {len(unmatched_indices)} unmatched UI items with {model_name}...")
            st_model = SentenceTransformer(model_name)

            proto_texts = [f"{tag}: {', '.join(kws)}" for tag, kws in taxonomy.items()]
            proto_emb = st_model.encode(proto_texts, normalize_embeddings=True, show_progress_bar=False)

            query_texts = [
                f"{keys_df.loc[i, 'touched_text']} {keys_df.loc[i, 'touched_ui_type']} {keys_df.loc[i, 'current_activity'].split('.')[-1]}".strip()
                for i in unmatched_indices
            ]
            query_emb = st_model.encode(query_texts, normalize_embeddings=True, batch_size=256, show_progress_bar=False)

            sims = query_emb @ proto_emb.T
            thresh = float(cfg["tagging"].get("similarity_threshold", 0.28))
            tag_keys = list(taxonomy.keys())
            for row_idx, sim_row in zip(unmatched_indices, sims):
                best_j = int(np.argmax(sim_row))
                if float(sim_row[best_j]) >= thresh:
                    assigned[row_idx] = tag_keys[best_j]
        except Exception as exc:
            print(f"[02_tagging] Embedding fallback skipped ({exc}); using 'other' for unmatched.")

    keys_df["tag"] = [t if t is not None else "other" for t in assigned]
    keys_df["tag_id"] = keys_df["tag"].map(tag_to_id)

    steps_tagged = steps_df.merge(
        keys_df,
        on=["touched_text", "touched_ui_type", "current_activity", "action_type"],
        how="left",
    )
    steps_tagged["tag"] = steps_tagged["tag"].fillna("other")
    steps_tagged["tag_id"] = steps_tagged["tag_id"].fillna(tag_to_id["other"]).astype(int)

    out_steps = processed_dir / "steps_tagged.parquet"
    steps_tagged.to_parquet(out_steps, index=False)

    counts = steps_tagged["tag"].value_counts().to_dict()
    tags_meta: dict[str, Any] = {
        "tag_names": tag_names,
        "tag_to_id": tag_to_id,
        "taxonomy": taxonomy,
        "counts": {k: int(v) for k, v in counts.items()},
    }
    save_json(tags_meta, processed_dir / "tags.json")

    # Save 100-element sample for manual tag audit
    audit_n = min(100, len(steps_tagged))
    audit_df = steps_tagged.sample(n=audit_n, random_state=42)[
        ["episode_id", "step_id", "goal_info", "action_type", "touched_text", "touched_ui_type", "current_activity", "tag"]
    ]
    audit_df.to_csv(processed_dir / "tag_audit_sample.csv", index=False)

    print(f"[02_tagging] Tag distribution: {counts}")
    print(f"[02_tagging] Saved {out_steps}, tags.json, and 100-row tag_audit_sample.csv")

    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(figs_dir)
    sorted_items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels = [k for k, _ in sorted_items]
    vals = [v for _, v in sorted_items]
    plt.figure(figsize=(8, 4.5))
    plt.bar(labels, vals, color="#2563eb")
    plt.xticks(rotation=30, ha="right")
    plt.ylabel("Step Count")
    plt.title("Semantic UI Tag Distribution Across AitW Steps")
    plt.tight_layout()
    plt.savefig(figs_dir / "tag_distribution.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    tag_steps(load_config(args.config))


if __name__ == "__main__":
    main()
