# BUI-Net Mini-Experiment — Semantic Adaptive UX on Android-in-the-Wild (AitW)

> **One-line pitch:** Test the single most publishable claim of BUI-Net — *that fusing Behavior + Content + Context embeddings predicts user interface needs better than behavior alone* — on a small, public, reproducible slice of real mobile-UI interaction data, in about one week instead of 36.

---

## 1. Why a mini-experiment

The full BUI-Net plan (11 phases, 36 weeks) needs a custom React app, a live user study and an RL loop before anything can be evaluated. The mini-experiment keeps the **research core (Phase 3–6 + 9)** and replaces the expensive data collection (Phase 2) with an existing dataset.

| Full BUI-Net phase | In mini-experiment? | How |
|---|---|---|
| 1 Literature survey | Light | 1-page related-work table (adaptive UI, user modeling, GUI agents) |
| 2 Data collection | **Replaced** | AitW `general` subset (11 shards) |
| 3 Feature engineering | **Yes** | Behavior / Content / Context features from AitW fields |
| 4 Representation learning | **Yes (core)** | 3 small encoders + fusion → 128-d Semantic Episode Embedding |
| 5 Segmentation | **Yes** | K-Means + GMM, silhouette / Davies-Bouldin |
| 6 Preference prediction | **Yes (reframed)** | LightGBM predicts *which UI content the user needs next* |
| 7 Dynamic UI generator | Mock only | Emit UI-config JSON; no React renderer |
| 8 RL layer | Stretch | Offline contextual bandit (LinUCB) replay |
| 9 XAI | **Yes** | SHAP on the predictor → templated explanations |
| 10 Evaluation | **Yes** | Ablation study + baselines |
| 11 Paper | Draft of Sections 5–8 | Results become the experiments section |

---

## 2. Data: the AitW subset

### 2.1 Download (cleaned-up version of your snippet)

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="leosltl/Android-in-the-Wild",
    repo_type="dataset",
    allow_patterns=[
        "general/general-0000*-of-00321",   # shards 00000–00009
        "general/general-00010-of-00321",   # shard 00010
        "splits/*.json",
    ],
    local_dir="./aitw-general-small",
)
```

This gives **11 of 321 shards (~3.4 % of `general`)** plus the official split files.

### 2.2 What the data contains (verify in Step 0 — schema probe)

AitW is released as TFRecord shards of `tf.train.Example` (usually GZIP-compressed). Fields from the original release that BUI-Net needs:

| AitW field | Meaning |
|---|---|
| `episode_id`, `step_id`, `episode_length` | Session identity and position in session |
| `goal_info` | Natural-language task ("turn on dark mode") |
| `results/action_type` | 3 = TYPE, 4 = DUAL_POINT (tap/scroll), 5 = BACK, 6 = HOME, 7 = ENTER, 10 = DONE, 11 = IMPOSSIBLE |
| `results/yx_touch`, `results/yx_lift` | Normalized touch / lift coordinates |
| `results/type_action` | Typed text |
| `image/ui_annotations_text` / `_ui_types` / `_positions` | OCR text, element type (icon/text) and bounding boxes of on-screen elements |
| `current_activity` | Android activity (proxy for page/app) |
| `device_type`, `android_api_level` | Device context |
| `image/encoded`, `image/height/width` | Screenshot (**skipped** to keep it fast; only size is read) |

> ⚠️ The exact field names and file format in the HF mirror must be confirmed by the schema probe before any code is trusted.

### 2.3 Honest mapping: web-app telemetry → AitW proxies

AitW has **no user IDs and no ground-truth "personalized UI"**. The experiment is explicit about this instead of hiding it.

| BUI-Net concept | AitW proxy |
|---|---|
| User session | **Episode** (`episode_id`) |
| Behavior stream (clicks, scrolls, navigation) | Action sequence: action type, tap-vs-scroll (touch–lift distance), scroll direction, back-presses, typed-text length, step index |
| Page / tab / component metadata | `current_activity` (page), element **type** and **text** from UI annotations under the touch point (component) |
| Tag-based interest vector | Tags per element from a small keyword + sentence-embedding taxonomy (e.g. *settings, search, media, communication, shopping, system*) → per-episode **tag-affinity vector** |
| Context (device, time, session length) | `device_type`, `android_api_level`, screen size, `episode_length` bucket (time-of-day is *not* available) |
| UI configuration target | **Weak labels**: information density (annotation-count tercile) and **next-interaction tag** (what content the user needs next) |

---

## 3. Architecture

```
AitW TFRecord shards (11)
        │  parse (skip screenshots)
        ▼
┌───────────────────────────────┐
│ 1. INGEST & TAG               │  episodes.parquet · steps.parquet
│  ui_annotations → tag taxonomy│
└──────────────┬────────────────┘
               ▼
┌───────────────────────────────┐
│ 2. FEATURE ENGINEERING        │
│  Behavior seq   Content vec   │
│  Context vec                  │
└───┬──────────────┬────────────┘
    ▼              ▼              ▼
┌─────────┐  ┌────────────┐  ┌──────────┐
│Behavior │  │ Content    │  │ Context  │
│Transf.  │  │ Autoencoder│  │ Encoder  │
│(2L,4H)  │  │ (tag aff.) │  │ (MLP)    │
└────┬────┘  └─────┬──────┘  └────┬─────┘
     └─────────────┼──────────────┘
                   ▼
        ┌─────────────────────┐
        │ SEMANTIC FUSION     │  128-d Semantic Episode Embedding
        └─────┬─────────┬─────┘
              ▼         ▼
   ┌──────────────┐  ┌───────────────────────┐
   │ SEGMENTATION │  │ PREFERENCE PREDICTION │  LightGBM
   │ KMeans / GMM │  │ next-tag + density    │
   └──────┬───────┘  └──────────┬────────────┘
          └──────────┬──────────┘
                     ▼
        ┌─────────────────────────┐
        │ DECISION + XAI (SHAP)   │ → UI-config JSON + explanation text
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │ (Stretch) LinUCB replay │ offline bandit, reward = predicted tag was used
        └─────────────────────────┘
```

### 3.1 Model specifications (deliberately small — CPU or a single modest GPU)

| Module | Spec |
|---|---|
| Behavior Transformer | 2 layers, 4 heads, d = 128; input = (action type, semantic tag, page id, step position) embeddings; max 20 steps; mean-pooled → 128-d |
| Content Autoencoder | tag-affinity (≈ 20–30 dims) → 64 → **32** → 64 → reconstruct; latent 32-d |
| Context Encoder | embeddings for device / API level / length bucket → MLP → 32-d |
| Fusion | Variant A: project each to 128 and **sum** (as in the BUI-Net doc). Variant B: concatenate → linear → 128. Compared in the ablation |
| Predictor | LightGBM multiclass on the 128-d embedding (+ segment label) |

---

## 4. Experiment design

### 4.1 Primary task — *Next-Interaction Prediction* (the "preference" proxy)

Given the first *k* steps of an episode, predict the **tag/content category of the element the user will interact with next**. Operationally this is "which section should the interface pin or surface?" — exactly BUI-Net's *content emphasis / feature visibility* output. Top-*k* tags form the UI-config.

### 4.2 Hypotheses

| ID | Hypothesis | Test |
|---|---|---|
| **H1** | Behavior + Content + Context beats Behavior-only | Hit@1, Hit@3, NDCG@3 |
| **H2** | Context and content help most on **short prefixes** (cold-start, k ≤ 3) | Metric vs. prefix length curve |
| **H3** | Semantic embeddings form meaningful clusters (personas) | Silhouette, Davies-Bouldin, cluster purity vs. goal category |
| **H4** | SHAP attributions are stable and human-readable | Top-5 feature overlap across seeds; 3 templated explanations reviewed manually |
| **H5 (stretch)** | A bandit on the embedding beats static top-popular pinning | Cumulative hit-rate in offline replay |

### 4.3 Ablation grid (the core table of the paper)

| Run | Behavior | Content | Context | Fusion |
|---|:-:|:-:|:-:|---|
| B0 Popularity | – | – | – | global tag frequency |
| B1 Markov | last tag only | – | – | 1st-order transitions |
| A1 Behavior-only | ✔ | – | – | – |
| A2 + Content | ✔ | ✔ | – | sum |
| A3 + Context | ✔ | – | ✔ | sum |
| **A4 BUI-Net (full)** | ✔ | ✔ | ✔ | sum |
| A5 BUI-Net (concat) | ✔ | ✔ | ✔ | concat |

All runs: 3 seeds, mean ± std.

### 4.4 Data protocol (avoid leakage)

- Use the official `splits/*.json` where the episodes exist in the 11 shards; otherwise **group-split by goal text** (70 / 15 / 15) — the same instruction recurs across episodes and would otherwise leak.
- Split by **episode**, never by step.
- Tag taxonomy is fixed *before* looking at results.

### 4.5 Metrics

| Category | Metric |
|---|---|
| Prediction | Hit@1/3, NDCG@3, macro-F1 |
| Embedding quality | Silhouette, Davies-Bouldin, UMAP plot |
| Segmentation | Cluster purity vs. goal category, persona size distribution |
| XAI | Seed-stability of top-5 SHAP features, 3 sample explanations |
| Efficiency | Params, train time, inference latency (shows it is real-time-capable) |

---

## 5. Output: UI-config JSON + explanation (Phase 7 / 9 mock)

```json
{
  "episode_id": "…",
  "segment": "analyst-like",
  "ui_config": {
    "density": "compact",
    "nav_pin": ["settings", "search"],
    "hidden": ["shopping"],
    "content_emphasis": "settings"
  },
  "explanation": [
    "Settings pinned because: 62% of this session's interactions were on settings-tagged elements (SHAP +0.41).",
    "Density set to compact because: previous screens had >30 elements and the user scrolled in all steps."
  ]
}
```

---

## 6. Project structure

```
bui-net-mini/
├── README.md
├── configs/
│   └── mini.yaml                 # shards, seeds, dims, tag taxonomy path
├── data/
│   ├── raw/aitw-general-small/   # downloaded shards + splits
│   └── processed/                # episodes.parquet, steps.parquet, tags.json
├── src/
│   ├── 00_probe_schema.py        # print fields of 1 record; confirm format
│   ├── 01_ingest.py              # TFRecord → parquet (no screenshots)
│   ├── 02_tagging.py             # keyword + MiniLM tag taxonomy
│   ├── 03_features.py            # behavior seq, tag-affinity, context vec
│   ├── 04_encoders.py            # Transformer, Autoencoder, ContextEncoder
│   ├── 05_train_embed.py         # self-supervised training + fusion
│   ├── 06_segment.py             # KMeans / GMM + metrics + UMAP
│   ├── 07_predict.py             # LightGBM next-tag + ablation runner
│   ├── 08_explain.py             # SHAP → templated explanations
│   ├── 09_bandit_replay.py       # (stretch) LinUCB
│   └── 10_make_report.py         # tables + figures
├── results/
│   ├── tables/ablation.csv
│   └── figures/ (umap.png, hit_vs_prefix.png, shap_summary.png)
└── notebooks/analysis.ipynb
```

---

## 7. One-week plan

| Day | Work | Output |
|---|---|---|
| 1 | Download, schema probe, ingest to parquet | `episodes.parquet`, dataset stats |
| 2 | Tag taxonomy + feature engineering | Feature tables, tag-affinity vectors |
| 3 | Train the three encoders + fusion | 128-d embeddings |
| 4 | Segmentation + prediction baselines (B0, B1, A1) | First ablation rows |
| 5 | Full ablation (A2–A5, 3 seeds) | `ablation.csv` |
| 6 | SHAP explanations, (stretch) bandit replay | Explanations, figures |
| 7 | Report, limitations, draft paper Sections 5–8 | `report.md` |

**Compute:** laptop CPU is enough for LightGBM, KMeans and SHAP. The small Transformer trains in minutes to under an hour on a single GPU, and in a few hours on CPU. Screenshots are never decoded.

---

## 8. Idea excellence

**What is novel**

1. **Semantic user representation for UI adaptation.** Prior adaptive-UI work conditions on clicks and usage frequency. BUI-Net conditions on a *fusion of behavior, what the content means, and the situation*. The mini-experiment is the first measurable test of that claim.
2. **Three-stream fusion as a testable hypothesis.** The ablation (Behavior → +Content → +Context → Full) isolates the exact gain of each semantic stream — a clean, reviewer-friendly contribution.
3. **Cold-start angle.** Content tags and context are available *before* behavior accumulates, so H2 tests the zero-shot personalization claim from the future-work list on real data.
4. **Explainability built into the loop**, not added afterwards: every predicted UI change ships with a SHAP-grounded sentence.
5. **Bridge between GUI-agent data and adaptive UI.** AitW is normally used to train agents that *operate* UIs. Re-using it to model what a *user needs from* a UI is a new reading of an established benchmark.

**Why the design is sound**

- Small, falsifiable hypotheses with baselines and multi-seed ablations.
- Leakage-aware splits (group by goal, split by episode).
- Everything is reproducible from one public download and one config file.
- Limitations are stated rather than buried (see §10).

---

## 9. Impact

| Level | Impact |
|---|---|
| **Scientific** | Provides first evidence on whether semantic metadata improves interface-need prediction; yields an ablation table, a reusable tag taxonomy and a baseline others can beat. Directly supports the planned paper (Experiments + Results sections). |
| **Practical / product** | If H1–H2 hold, a product team can justify adding lightweight semantic annotations (tags) to components — a low-cost change — to unlock personalization. Real-time inference (small model + GBM) makes it deployable. |
| **Trust & accessibility** | SHAP explanations make adaptation auditable; the "density" and "content emphasis" outputs map naturally to accessibility needs (simplified views, high contrast). |
| **Project de-risking** | Costs about 1/5 of the full timeline and tells you *before* the live-app build whether the semantic idea is worth the 36-week investment (go / no-go gate). |
| **Community** | Release code, taxonomy and results as an open benchmark: "next-interaction prediction on AitW for adaptive UI". |

**Go / no-go gate:** continue to the full BUI-Net build if A4 beats A1 by ≥ 3 points Hit@3 on average across 3 seeds with non-overlapping std, and the gain is larger for short prefixes. If not, report the negative result and revisit the tag taxonomy before collecting live data.

---

## 10. Limitations & threats to validity

- **No real user identity.** Episodes are crowdworker task sessions, so "personas" reflect *task/session styles*, not long-term users. Long-term personalization stays for the live-app study.
- **Weak labels.** Density and next-tag targets are derived, not human-rated UI preferences; UX metrics (task time, satisfaction) cannot be measured here.
- **Task-driven behavior.** Interaction is dominated by the assigned goal, which can inflate the value of goal-linked content tags.
- **Mobile vs. web.** AitW is Android; the framework targets web dashboards. Findings are about the *method*, not directly about web layouts.
- **No time-of-day / dwell time.** Context and attention features are reduced versions.
- **Small subset.** ~3.4 % of `general`; report dataset size and confidence intervals, and check that tag distributions are not skewed by the 11 chosen shards.
- **Tagging noise.** Keyword/embedding tagging is imperfect; a manual audit of ~100 sampled elements should be reported.

---

## 11. Deliverables checklist

- [ ] Schema probe notes and dataset statistics table
- [ ] Tag taxonomy (`tags.json`) with 100-element audit accuracy
- [ ] Three trained encoders + 128-d embeddings
- [ ] Segmentation metrics + UMAP figure
- [ ] **Ablation table (A1–A5 vs. baselines, 3 seeds)**
- [ ] Hit@k vs. prefix-length plot (cold-start result)
- [ ] SHAP summary + 3 sample explanations
- [ ] Sample UI-config JSON outputs
- [ ] (Stretch) LinUCB replay curve
- [ ] 2-page results report and go / no-go decision