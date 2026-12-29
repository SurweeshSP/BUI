"""Step 5: Train three-stream encoders across modes & seeds and extract 128-d embeddings."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from utils import ensure_dirs, load_config, load_json, resolve_path, set_seed
from importlib import import_module

encoders_mod = import_module("04_encoders")
BUINetModel = encoders_mod.BUINetModel


def _make_loader(data: dict, mask: np.ndarray, batch_size: int, shuffle: bool) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(data["seq_action"][mask]),
        torch.from_numpy(data["seq_tag"][mask]),
        torch.from_numpy(data["seq_page"][mask]),
        torch.from_numpy(data["seq_scroll"][mask]),
        torch.from_numpy(data["seq_pos"][mask]),
        torch.from_numpy(data["content_vec"][mask]),
        torch.from_numpy(data["context_vec"][mask]),
        torch.from_numpy(data["target_tag"][mask]),
        torch.from_numpy(data["target_density"][mask]),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_and_extract(cfg: dict) -> None:
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    emb_dir = processed_dir / "embeddings"
    tables_dir = resolve_path(cfg["results"]["tables_dir"])
    ensure_dirs(emb_dir, tables_dir)

    meta = load_json(processed_dir / "feature_meta.json")
    raw = np.load(processed_dir / "samples.npz", allow_pickle=False)
    data = {k: raw[k] for k in raw.files}

    splits = data["split"]
    train_mask = splits == "train"
    val_mask = splits == "val"

    mcfg = cfg["model"]
    batch_size = int(mcfg["batch_size"])
    epochs = int(mcfg["epochs"])
    lr = float(mcfg["lr"])
    wd = float(mcfg["weight_decay"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[05_train_embed] Training on device={device}")

    all_loader = _make_loader(data, np.ones(len(splits), dtype=bool), batch_size=512, shuffle=False)
    eff_rows: list[dict] = []
    history_rows: list[dict] = []

    for mode in BUINetModel.VALID_MODES:
        for seed in cfg["seeds"]:
            set_seed(int(seed))
            model = BUINetModel(meta, cfg, mode=mode).to(device)
            n_params = sum(p.numel() for p in model.parameters())

            train_loader = _make_loader(data, train_mask, batch_size=batch_size, shuffle=True)
            val_loader = _make_loader(data, val_mask, batch_size=512, shuffle=False)

            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
            best_val_loss = float("inf")
            best_state = None

            t0 = time.perf_counter()
            for ep in range(1, epochs + 1):
                model.train()
                for batch in train_loader:
                    sa, st, sp, ssc, spos, cv, ctx, y_tag, y_den = [b.to(device) for b in batch]
                    opt.zero_grad()
                    out = model(sa, st, sp, ssc, spos, cv, ctx)
                    loss = F.cross_entropy(out["tag_logits"], y_tag) + 0.25 * F.cross_entropy(
                        out["density_logits"], y_den
                    )
                    if out["content_recon"] is not None:
                        loss = loss + 0.5 * F.mse_loss(out["content_recon"], cv)
                    loss.backward()
                    opt.step()

                # Validation
                model.eval()
                val_loss = 0.0
                n_val = 0
                with torch.no_grad():
                    for batch in val_loader:
                        sa, st, sp, ssc, spos, cv, ctx, y_tag, y_den = [b.to(device) for b in batch]
                        out = model(sa, st, sp, ssc, spos, cv, ctx)
                        l = F.cross_entropy(out["tag_logits"], y_tag, reduction="sum")
                        val_loss += float(l.item())
                        n_val += len(y_tag)
                val_loss /= max(n_val, 1)
                history_rows.append({"mode": mode, "seed": int(seed), "epoch": ep, "val_ce": val_loss})
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

            train_secs = time.perf_counter() - t0
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()

            # Extract embeddings + measure inference latency
            embs: list[np.ndarray] = []
            inf_t0 = time.perf_counter()
            with torch.no_grad():
                for batch in all_loader:
                    sa, st, sp, ssc, spos, cv, ctx, _, _ = [b.to(device) for b in batch]
                    out = model(sa, st, sp, ssc, spos, cv, ctx)
                    embs.append(out["embedding"].cpu().numpy())
            inf_secs = time.perf_counter() - inf_t0
            emb_arr = np.concatenate(embs, axis=0).astype(np.float32)

            out_file = emb_dir / f"{mode}_seed{seed}.npz"
            np.savez_compressed(out_file, embedding=emb_arr)

            ms_per_sample = (inf_secs / max(len(splits), 1)) * 1000.0
            eff_rows.append(
                {
                    "mode": mode,
                    "seed": int(seed),
                    "n_params": int(n_params),
                    "train_time_s": round(train_secs, 2),
                    "inference_ms_per_sample": round(ms_per_sample, 4),
                    "best_val_ce": round(best_val_loss, 4),
                }
            )
            print(
                f"[05_train_embed] {mode} | seed={seed} | params={n_params:,} | "
                f"train={train_secs:.1f}s | val_ce={best_val_loss:.4f} | inf={ms_per_sample:.3f}ms/sample"
            )

    eff_df = pd.DataFrame(eff_rows)
    eff_df.to_csv(tables_dir / "efficiency.csv", index=False)
    print(f"[05_train_embed] Saved efficiency metrics -> {tables_dir / 'efficiency.csv'}")

    hist_df = pd.DataFrame(history_rows)
    hist_df.to_csv(tables_dir / "training_history.csv", index=False)
    figs_dir = resolve_path(cfg["results"]["figures_dir"])
    ensure_dirs(figs_dir)
    plt.figure(figsize=(8, 5))
    for mode in BUINetModel.VALID_MODES:
        sub = hist_df[hist_df["mode"] == mode].groupby("epoch")["val_ce"].agg(["mean", "std"]).reset_index()
        plt.plot(sub["epoch"], sub["mean"], marker="o", markersize=3, label=mode)
        if sub["std"].notna().any():
            plt.fill_between(sub["epoch"], sub["mean"] - sub["std"], sub["mean"] + sub["std"], alpha=0.15)
    plt.xlabel("Epoch")
    plt.ylabel("Validation Cross-Entropy Loss")
    plt.title("BUI-Net Representation Training Curves (Mean ± Std across 3 Seeds)")
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(figs_dir / "training_curves.png", dpi=180)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=None)
    args = parser.parse_args()
    train_and_extract(load_config(args.config))


if __name__ == "__main__":
    main()
