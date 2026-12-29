# BUI-Net Mini-Experiment (Semantic Adaptive UX on AitW)

Implementation of the BUI-Net mini-experiment described in `architecture.md` and `BUI-Net_Framework.docx`.

Tests the core hypothesis: **fusing Behavior + Content + Context embeddings predicts user interface needs better than behavior alone**, evaluated on 11 shards (~3.4%) of the `leosltl/Android-in-the-Wild` (`general`) dataset.

## Project Structure

```
BUI/
├── configs/mini.yaml          # Central experiment configuration
├── data/
│   ├── raw/aitw-general-small/
│   └── processed/
├── src/
│   ├── 00_probe_schema.py     # Download & inspect 1 TFRecord Example
│   ├── 01_ingest.py           # TFRecord -> episodes.parquet & steps.parquet (no screenshots)
│   ├── 02_tagging.py          # Keyword + MiniLM semantic tag taxonomy
│   ├── 03_features.py         # Behavior seq, tag-affinity, context vec, episode splits
│   ├── 04_encoders.py         # BehaviorTransformer, ContentAutoencoder, ContextEncoder, Fusion
│   ├── 05_train_embed.py      # Multi-seed representation training + 128-d embeddings
│   ├── 06_segment.py          # K-Means / GMM segmentation + UMAP plot
│   ├── 07_predict.py          # LightGBM ablation (B0, B1, A1-A5) + prefix curves
│   ├── 08_explain.py          # SHAP attributions + UI-config JSON + explanations
│   ├── 09_bandit_replay.py    # Offline LinUCB contextual bandit replay
│   ├── 10_make_report.py      # Summary report & go/no-go gate
│   └── run_all.py             # End-to-end pipeline runner
└── results/
    ├── tables/
    ├── figures/
    └── report.md
```

## Running the Pipeline

From `BUI/`:

```bash
python src/00_probe_schema.py
python src/01_ingest.py
python src/02_tagging.py
python src/03_features.py
python src/05_train_embed.py
python src/06_segment.py
python src/07_predict.py
python src/08_explain.py
python src/09_bandit_replay.py
python src/10_make_report.py
```

Or run everything sequentially:

```bash
python src/run_all.py
```
