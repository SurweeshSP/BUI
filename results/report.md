# BUI-Net Mini-Experiment Report (Leakage-Fixed & Revised)

## 1. Dataset Summary
- **Episodes:** 172
- **Steps:** 1,369
- **Prefix-Target Samples:** 1,197 (train=820, val=181, test=196)
- **Semantic Tags (10):** settings, search, media, communication, shopping, navigation, system, information, input, other
- **Leakage Control:** All features for predicting step `k+1` are computed strictly from steps `1..k` (context length bucket uses prefix length `k`, not full episode length).

## 2. Ablation Results (3 seeds, mean ± std; B2 & B3 are post hoc)

| run                  |   hit1_mean |   hit1_std |   hit3_mean |   hit3_std |   ndcg3_mean |   ndcg3_std |   macro_f1_mean |   macro_f1_std |
|:---------------------|------------:|-----------:|------------:|-----------:|-------------:|------------:|----------------:|---------------:|
| B0_popularity        |      0.551  |     0      |      0.8418 |     0      |       0.7305 |      0      |          0.1015 |         0      |
| B0b_repeat_last      |      0.6173 |     0      |      0.7041 |     0      |       0.6607 |      0      |          0.4084 |         0      |
| B1_markov            |      0.6173 |     0      |      0.9184 |     0      |       0.7986 |      0      |          0.1875 |         0      |
| B2_markov2_posthoc   |      0.6531 |     0      |      0.8827 |     0      |       0.7946 |      0      |          0.201  |         0      |
| A1_behavior_only     |      0.7347 |     0.0167 |      0.8656 |     0.0048 |       0.8158 |      0.0067 |          0.2898 |         0.0087 |
| A2_plus_content      |      0.7279 |     0.0105 |      0.8776 |     0.0042 |       0.8176 |      0.0015 |          0.2789 |         0.0068 |
| A3_plus_context      |      0.7296 |     0.0083 |      0.8861 |     0.0096 |       0.8243 |      0.0079 |          0.3199 |         0.0394 |
| A4_bui_net_sum       |      0.7211 |     0.0173 |      0.8878 |     0.0125 |       0.8209 |      0.0104 |          0.297  |         0.0226 |
| A5_bui_net_concat    |      0.7245 |     0.0167 |      0.8861 |     0.0087 |       0.8217 |      0.0109 |          0.3064 |         0.0113 |
| B3_blend_posthoc(A2) |      0.7347 |     0.0072 |      0.8793 |     0.0064 |       0.8214 |      0.0036 |          0.2749 |         0.0071 |
| B4_reranker_v2       |      0.699  |     0      |      0.8929 |     0      |       0.8173 |      0      |          0.2137 |         0      |
| B5_ensemble_v2       |      0.7347 |     0.0253 |      0.898  |     0.0042 |       0.8321 |      0.0101 |          0.3016 |         0.0227 |

**Pre-specified A4 vs. A1 Hit@3 Delta:** `+0.0222` (threshold: `+0.03`)
**Short-Prefix (k ≤ 3) Hit@3 Delta:** `+0.0299`

*Note on Macro-F1:* All rows use `macro_f1_present` (averaging over classes present in `y_test`), which explains why `A1` moved from `0.235` (10-class average including absent classes) to `0.290` with unchanged Hit@1/Hit@3.

### Paired Episode-Level Bootstrap (95% CI, 10,000 resamples)

| comparison                             | metric   |   diff_mean |   ci95_low |   ci95_high |
|:---------------------------------------|:---------|------------:|-----------:|------------:|
| A4_bui_net_sum vs A1_behavior_only     | Hit@1    |     -0.0136 |    -0.0431 |      0.0129 |
| A4_bui_net_sum vs A1_behavior_only     | Hit@3    |      0.0221 |    -0      |      0.0545 |
| A4_bui_net_sum vs A1_behavior_only     | NDCG@3   |      0.0051 |    -0.0135 |      0.0244 |
| A4_bui_net_sum vs B1_markov            | Hit@1    |      0.1037 |     0.0423 |      0.1685 |
| A4_bui_net_sum vs B1_markov            | Hit@3    |     -0.0306 |    -0.1283 |      0.0395 |
| A4_bui_net_sum vs B1_markov            | NDCG@3   |      0.0223 |    -0.0435 |      0.0744 |
| A4_bui_net_sum vs B2_markov2_posthoc   | Hit@1    |      0.068  |     0.0098 |      0.1315 |
| A4_bui_net_sum vs B2_markov2_posthoc   | Hit@3    |      0.0051 |    -0.0476 |      0.0484 |
| A4_bui_net_sum vs B2_markov2_posthoc   | NDCG@3   |      0.0263 |    -0.0154 |      0.0658 |
| A2_plus_content vs B1_markov           | Hit@1    |      0.1105 |     0.0481 |      0.1755 |
| A2_plus_content vs B1_markov           | Hit@3    |     -0.0408 |    -0.1395 |      0.0326 |
| A2_plus_content vs B1_markov           | NDCG@3   |      0.0191 |    -0.0488 |      0.0739 |
| A2_plus_content vs B2_markov2_posthoc  | Hit@1    |      0.0748 |     0.0186 |      0.139  |
| A2_plus_content vs B2_markov2_posthoc  | Hit@3    |     -0.0051 |    -0.067  |      0.0459 |
| A2_plus_content vs B2_markov2_posthoc  | NDCG@3   |      0.0231 |    -0.0236 |      0.067  |
| B3_blend_posthoc vs B2_markov2_posthoc | Hit@1    |      0.0816 |     0.035  |      0.1404 |
| B3_blend_posthoc vs B2_markov2_posthoc | Hit@3    |     -0.0034 |    -0.0615 |      0.046  |
| B3_blend_posthoc vs B2_markov2_posthoc | NDCG@3   |      0.0269 |    -0.0162 |      0.0687 |
| B5_ensemble_v2 vs B1_markov            | Hit@1    |      0.1173 |     0.059  |      0.1814 |
| B5_ensemble_v2 vs B1_markov            | Hit@3    |     -0.0204 |    -0.1168 |      0.0437 |
| B5_ensemble_v2 vs B1_markov            | NDCG@3   |      0.0336 |    -0.0314 |      0.0828 |
| B5_ensemble_v2 vs A1_behavior_only     | Hit@1    |      0      |    -0.031  |      0.0297 |
| B5_ensemble_v2 vs A1_behavior_only     | Hit@3    |      0.0323 |     0.0018 |      0.0684 |
| B5_ensemble_v2 vs A1_behavior_only     | NDCG@3   |      0.0164 |    -0.0046 |      0.0391 |
| B5_ensemble_v2 vs A4_bui_net_sum       | Hit@1    |      0.0136 |    -0.0017 |      0.0305 |
| B5_ensemble_v2 vs A4_bui_net_sum       | Hit@3    |      0.0102 |     0      |      0.0291 |
| B5_ensemble_v2 vs A4_bui_net_sum       | NDCG@3   |      0.0112 |     0.0017 |      0.0239 |

### Cold-Start Bucket Breakdown (Prefix Length)

| bucket           |   n_samples | model              |   hit1 |   hit3 |
|:-----------------|------------:|:-------------------|-------:|-------:|
| short (k<=3)     |          78 | B1_markov          | 0.641  | 0.8974 |
| short (k<=3)     |          78 | B2_markov2_posthoc | 0.6538 | 0.859  |
| short (k<=3)     |          78 | A1_behavior_only   | 0.7479 | 0.8504 |
| short (k<=3)     |          78 | A4_bui_net_sum     | 0.7308 | 0.8803 |
| medium (4<=k<=7) |          81 | B1_markov          | 0.6173 | 0.9383 |
| medium (4<=k<=7) |          81 | B2_markov2_posthoc | 0.6914 | 0.8889 |
| medium (4<=k<=7) |          81 | A1_behavior_only   | 0.7737 | 0.8724 |
| medium (4<=k<=7) |          81 | A4_bui_net_sum     | 0.7654 | 0.8848 |
| long (k>=8)      |          37 | B1_markov          | 0.5676 | 0.9189 |
| long (k>=8)      |          37 | B2_markov2_posthoc | 0.5676 | 0.9189 |
| long (k>=8)      |          37 | A1_behavior_only   | 0.6216 | 0.8829 |
| long (k>=8)      |          37 | A4_bui_net_sum     | 0.6036 | 0.9099 |

### Calibration Error (ECE) & StablePins Evaluation

| model              |    ece |
|:-------------------|-------:|
| B1_markov          | 0.1053 |
| B2_markov2_posthoc | 0.0681 |
| A1_behavior_only   | 0.0755 |
| A4_bui_net_sum     | 0.0648 |
| B4_reranker_v2     | 0.1948 |
| B5_ensemble_v2     | 0.0732 |

| model          | policy                   |   hit3 |   pin_changes_per_ep |
|:---------------|:-------------------------|-------:|---------------------:|
| A4_bui_net_sum | raw_top3                 | 0.8878 |                 1.42 |
| A4_bui_net_sum | stable_pins(margin=0.12) | 0.8776 |                 0.19 |
| B5_ensemble_v2 | raw_top3                 | 0.9031 |                 1.46 |
| B5_ensemble_v2 | stable_pins(margin=0.12) | 0.8776 |                 0.19 |

## 3. Segmentation Quality
*Goal purity is the fraction of samples in each cluster belonging to that cluster's majority goal category.*

| algorithm   |   n_clusters |   silhouette |   davies_bouldin |   goal_purity |   majority_goal_baseline | projection_method   |
|:------------|-------------:|-------------:|-----------------:|--------------:|-------------------------:|:--------------------|
| KMeans      |            5 |       0.5019 |           0.99   |        0.551  |                      0.5 | t-SNE               |
| GMM         |            5 |       0.4114 |           1.4985 |        0.5663 |                      0.5 | t-SNE               |

## 4. Model Efficiency

| mode              |   n_params |   train_time_s |   inference_ms_per_sample |   best_val_ce |
|:------------------|-----------:|---------------:|--------------------------:|--------------:|
| A1_behavior_only  |     291469 |         9.2967 |                    0.1404 |        0.8691 |
| A2_plus_content   |     304850 |         6.82   |                    0.1619 |        0.8602 |
| A3_plus_context   |     299069 |         3.9167 |                    0.1969 |        0.8728 |
| A4_bui_net_sum    |     312450 |         3.5967 |                    0.1691 |        0.8616 |
| A5_bui_net_concat |     320642 |         4.4933 |                    0.1511 |        0.8623 |

## 5. Explainability (Tree Surrogate via TreeSHAP)
*Note: Explanations describe a LightGBM tree surrogate fit on prefix semantic features, not the BUI-Net neural network directly.*
- **Top-5 Feature Jaccard Stability Across Seeds:** `1.0000`

### Sample UI-Config & Explanation
```json
{
  "episode_id": "1144792202728212675",
  "segment": "input-focused (C3)",
  "ui_config": {
    "density": "compact",
    "nav_pin": [
      "input",
      "search"
    ],
    "hidden": [
      "shopping",
      "settings"
    ],
    "content_emphasis": "input"
  },
  "explanation": [
    "'input' was pinned. The largest push toward it came from tag_aff_other (SHAP +0.500).",
    "Density set to compact because: prefix screens averaged 8.0 elements with a 100% scroll rate."
  ]
}
```

## 6. Offline Contextual Bandit Replay (LinUCB)

| policy                 |   steps |   cumulative_hit_rate |
|:-----------------------|--------:|----------------------:|
| LinUCB (top-3)         |     196 |                0.7551 |
| Static Popular (top-3) |     196 |                0.8418 |

## 7. Generated Research Figures
- `results/figures/tag_distribution.png` — Semantic UI tag distribution
- `results/figures/training_curves.png` — Representation training curves (mean ± std)
- `results/figures/umap.png` — Semantic embedding persona clusters (t-SNE 2D projection)
- `results/figures/persona_profiles.png` — Persona cluster tag-affinity heatmap
- `results/figures/ablation_comparison.png` — Ablation study bar chart (B0–B3, A1–A5)
- `results/figures/hit_vs_prefix.png` — Cold-start Hit@3 vs. prefix length
- `results/figures/confusion_matrix.png` — A4 BUI-Net normalized confusion matrix
- `results/figures/shap_summary.png` — Global TreeSHAP feature importance (tree surrogate)
- `results/figures/bandit_replay.png` — Offline LinUCB contextual bandit replay
- `results/figures/spatial_tap_bias.png` — Exploratory spatial interaction bias on mobile UIs (tap density & vertical progression, not visual gaze)

## 8. Pre-Specified Go / No-Go Decision
**Verdict:** NO-GO / REVISIT — gain below +0.03 Hit@3 threshold
