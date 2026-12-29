"""Step 0: Download AitW subset (if needed) and probe schema of 1 TFRecord Example."""

from __future__ import annotations

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from tfrecord_reader import iter_tfrecord_raw, parse_tf_example
from utils import load_config, resolve_path, save_json


def download_subset(cfg: dict, skip_download: bool = False) -> Path:
    local_dir = resolve_path(cfg["data"]["local_dir"])
    if skip_download and local_dir.exists() and any(local_dir.glob("general/general-*")):
        print(f"[00_probe] Skipping download; using {local_dir}")
        return local_dir

    print(f"[00_probe] Syncing {cfg['data']['repo_id']} -> {local_dir} ...")
    snapshot_download(
        repo_id=cfg["data"]["repo_id"],
        repo_type="dataset",
        allow_patterns=cfg["data"]["allow_patterns"],
        local_dir=str(local_dir),
    )
    return local_dir


def probe_first_record(local_dir: Path, out_path: Path) -> dict:
    shards = sorted(p for p in (local_dir / "general").glob("general-*") if p.is_file() and p.stat().st_size > 100)
    if not shards:
        raise FileNotFoundError(f"No non-empty shard files found under {local_dir / 'general'}")

    first_shard = shards[0]
    print(f"[00_probe] Probing first non-empty shard: {first_shard.name} ({len(shards)} non-empty shards total)")

    raw_iter = iter_tfrecord_raw(first_shard)
    raw = next(raw_iter)
    parsed = parse_tf_example(raw)

    summary: dict[str, dict] = {}
    print("\n--- TFRecord Example Schema ---")
    for key in sorted(parsed.keys()):
        kind, vals = parsed[key]
        if key == "image/encoded":
            sample = f"<raw bytes len={len(vals[0]) if vals else 0}>"
        elif kind == "bytes":
            decoded = [v.decode("utf-8", errors="replace") for v in vals[:5]]
            sample = decoded if len(vals) <= 5 else decoded + [f"... (+{len(vals) - 5} more)"]
        else:
            sample = vals[:6] if len(vals) <= 6 else vals[:6] + [f"... (+{len(vals) - 6} more)"]
        print(f"  {key:38s} | {kind:5s} | len={len(vals):4d} | sample={sample}")
        summary[key] = {"kind": kind, "len": len(vals), "sample": str(sample)[:200]}

    splits_dir = local_dir / "splits"
    split_files = [p.name for p in sorted(splits_dir.glob("*.json"))] if splits_dir.exists() else []
    print(f"\n[00_probe] Split files found: {split_files}")

    probe_info = {
        "n_shards": len(shards),
        "first_shard": first_shard.name,
        "split_files": split_files,
        "features": summary,
    }
    save_json(probe_info, out_path)
    print(f"[00_probe] Saved schema probe to {out_path}")
    return probe_info


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    local_dir = download_subset(cfg, skip_download=args.skip_download)
    out_path = resolve_path(cfg["data"]["processed_dir"]) / "schema_probe.json"
    probe_first_record(local_dir, out_path)


if __name__ == "__main__":
    main()
