"""Step 4: Three-stream semantic encoders and fusion architectures for BUI-Net."""

from __future__ import annotations

import torch
import torch.nn as nn


class BehaviorTransformer(nn.Module):
    """2-layer, 4-head Transformer over enriched behavioral action sequences -> 128-d."""

    def __init__(
        self,
        n_actions: int,
        n_tags_vocab: int,
        n_pages: int,
        n_scroll: int,
        max_seq_len: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.action_emb = nn.Embedding(n_actions, d_model, padding_idx=0)
        self.tag_emb = nn.Embedding(n_tags_vocab, d_model, padding_idx=0)
        self.page_emb = nn.Embedding(n_pages, d_model, padding_idx=0)
        self.scroll_emb = nn.Embedding(n_scroll, d_model)
        self.pos_emb = nn.Embedding(max_seq_len + 1, d_model, padding_idx=0)

        self.input_norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)

    def forward(
        self,
        seq_action: torch.Tensor,
        seq_tag: torch.Tensor,
        seq_page: torch.Tensor,
        seq_scroll: torch.Tensor,
        seq_pos: torch.Tensor,
    ) -> torch.Tensor:
        pad_mask = seq_pos == 0  # True where padded
        x = (
            self.action_emb(seq_action)
            + self.tag_emb(seq_tag)
            + self.page_emb(seq_page)
            + self.scroll_emb(seq_scroll)
            + self.pos_emb(seq_pos)
        )
        x = self.drop(self.input_norm(x))
        h = self.encoder(x, src_key_padding_mask=pad_mask)

        # Masked mean pooling
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return pooled


class ContentAutoencoder(nn.Module):
    """Autoencoder over tag-affinity + component-type preference vectors -> 32-d latent."""

    def __init__(self, input_dim: int, hidden_dim: int = 64, latent_dim: int = 32) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, latent_dim),
            nn.GELU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, content_vec: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(content_vec)
        recon = self.decoder(z)
        return z, recon


class ContextEncoder(nn.Module):
    """Lightweight embedding + MLP encoder for device, API level, length, and orientation -> 32-d."""

    def __init__(
        self,
        cardinalities: list[int],
        emb_dim: int = 16,
        latent_dim: int = 32,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(max(c, 1), emb_dim) for c in cardinalities])
        in_dim = len(cardinalities) * emb_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, latent_dim),
            nn.GELU(),
            nn.LayerNorm(latent_dim),
            nn.Linear(latent_dim, latent_dim),
            nn.GELU(),
        )

    def forward(self, context_vec: torch.Tensor) -> torch.Tensor:
        embs = [emb(context_vec[:, i]) for i, emb in enumerate(self.embeddings)]
        x = torch.cat(embs, dim=-1)
        return self.mlp(x)


class BUINetModel(nn.Module):
    """Unified BUI-Net representation model supporting all ablation fusion modes."""

    VALID_MODES = (
        "A1_behavior_only",
        "A2_plus_content",
        "A3_plus_context",
        "A4_bui_net_sum",
        "A5_bui_net_concat",
    )

    def __init__(self, meta: dict, cfg: dict, mode: str) -> None:
        super().__init__()
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unknown mode {mode}; expected one of {self.VALID_MODES}")
        self.mode = mode
        mcfg = cfg["model"]
        embed_dim = int(mcfg["embed_dim"])
        content_latent = int(mcfg["content_latent_dim"])
        context_latent = int(mcfg["context_latent_dim"])

        self.behavior_enc = BehaviorTransformer(
            n_actions=meta["n_actions_vocab"],
            n_tags_vocab=meta["n_tags"] + 1,
            n_pages=meta["n_pages_vocab"],
            n_scroll=meta["n_scroll_vocab"],
            max_seq_len=meta["max_seq_len"],
            d_model=embed_dim,
            n_layers=int(mcfg["transformer_layers"]),
            n_heads=int(mcfg["transformer_heads"]),
            dropout=float(mcfg["transformer_dropout"]),
        )

        self.use_content = mode in ("A2_plus_content", "A4_bui_net_sum", "A5_bui_net_concat")
        self.use_context = mode in ("A3_plus_context", "A4_bui_net_sum", "A5_bui_net_concat")

        if self.use_content:
            self.content_enc = ContentAutoencoder(
                input_dim=meta["content_dim"],
                hidden_dim=int(mcfg["content_hidden_dim"]),
                latent_dim=content_latent,
            )
            self.content_proj = nn.Linear(content_latent, embed_dim)

        if self.use_context:
            self.context_enc = ContextEncoder(
                cardinalities=meta["context_cardinalities"],
                emb_dim=int(mcfg["context_embed_dim"]),
                latent_dim=context_latent,
            )
            self.context_proj = nn.Linear(context_latent, embed_dim)

        if mode == "A5_bui_net_concat":
            self.concat_proj = nn.Sequential(
                nn.Linear(embed_dim + content_latent + context_latent, embed_dim),
                nn.GELU(),
            )
        else:
            self.behavior_proj = nn.Linear(embed_dim, embed_dim)

        self.fusion_norm = nn.LayerNorm(embed_dim)
        self.tag_head = nn.Linear(embed_dim, meta["n_tags"])
        self.density_head = nn.Linear(embed_dim, 3)

    def forward(
        self,
        seq_action: torch.Tensor,
        seq_tag: torch.Tensor,
        seq_page: torch.Tensor,
        seq_scroll: torch.Tensor,
        seq_pos: torch.Tensor,
        content_vec: torch.Tensor,
        context_vec: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b_emb = self.behavior_enc(seq_action, seq_tag, seq_page, seq_scroll, seq_pos)

        c_recon = None
        c_lat = None
        ctx_lat = None

        if self.use_content:
            c_lat, c_recon = self.content_enc(content_vec)
        if self.use_context:
            ctx_lat = self.context_enc(context_vec)

        if self.mode == "A1_behavior_only":
            fused = self.behavior_proj(b_emb)
        elif self.mode == "A2_plus_content":
            fused = self.behavior_proj(b_emb) + self.content_proj(c_lat)
        elif self.mode == "A3_plus_context":
            fused = self.behavior_proj(b_emb) + self.context_proj(ctx_lat)
        elif self.mode == "A4_bui_net_sum":
            fused = self.behavior_proj(b_emb) + self.content_proj(c_lat) + self.context_proj(ctx_lat)
        else:  # A5_bui_net_concat
            fused = self.concat_proj(torch.cat([b_emb, c_lat, ctx_lat], dim=-1))

        fused = self.fusion_norm(fused)
        return {
            "embedding": fused,
            "tag_logits": self.tag_head(fused),
            "density_logits": self.density_head(fused),
            "content_recon": c_recon,
        }
