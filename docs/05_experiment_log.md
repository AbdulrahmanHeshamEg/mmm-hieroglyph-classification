# 05 — Experiment Log (v1)

All results below were generated directly from `MMM (1).zip` (`15,880` images, `456` classes with `>= 5` images, `80/20` stratified split, `HOG` `1,764`-dim features, resampling applied strictly to `X_train`).

## Track 1 — 3-Bucket Imbalance Handling (`SGD Linear SVM`, `head_cap=120`, `tail_target=25`)

| Strategy | Train Samples | Overall Acc | Macro-F1 | Head F1 (`50+`) | Medium F1 (`20–49`) | Tail F1 (`5–19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 12,704 | 0.7941 | 0.6595 | 0.7845 | 0.6115 | 0.6491 |
| `class_weight_balanced` | 12,704 | 0.7736 | 0.7206 | 0.7731 | 0.6653 | 0.7231 |
| `undersample_style` | 8,750 | 0.7903 | 0.6869 | 0.7858 | 0.6383 | 0.6807 |
| **`oversample_smote`** | 18,793 | **0.8016** | **0.7210** | 0.7809 | 0.6235 | **0.7304** |
| `oversample_augment` | 18,793 | 0.7960 | 0.6826 | 0.7770 | 0.6249 | 0.6788 |
| `hybrid_style_augment` | 14,839 | 0.7916 | 0.6974 | **0.7909** | **0.6744** | 0.6871 |

### Reference `LinearSVC` Baseline (same split & features)
- `linear_svc` (`baseline`, `n_tr=12,704`): **Acc = `0.8580`** | **Macro-F1 = `0.7742`** | Head F1 = `0.8444` | Medium F1 = `0.7307` | Tail F1 = `0.7715`.

### Key v1 Takeaways
1. **Why Accuracy alone is misleading:** `class_weight_balanced` lowered Overall Accuracy by `-2.05%` while raising **Macro-F1 by `+6.11%`** and **Tail F1 by `+7.40%`**.
2. **SMOTE vs. Safe Image Augmentation on HOG:** On `HOG` features in-domain, `oversample_smote` achieved the highest Tail F1 (`0.7304`, `+8.13%` over baseline) and Overall Accuracy (`0.8016`). Image-space augmentation (`oversample_augment`) improved Tail F1 by `+2.97%` and combined best with style-stratified undersampling (`hybrid_style_augment` achieved the highest Head F1 `0.7909` and Medium F1 `0.6744`).
3. **Efficiency of Style-Stratified Undersampling:** `undersample_style` cut training data by **31%** (`8,750` vs. `12,704`) while improving Macro-F1 (`+2.74%`) and Tail F1 (`+3.16%`) with virtually zero accuracy drop.

## Track 2 — Leave-One-Style-Out (`LOSO`)

*Ready to run via `experiments/run_track2_loso.py` or `notebooks/MMM_ML_Colab_Starter.ipynb` on Google Colab Pro (comparing `HOG` vs. optional frozen pretrained embeddings).*
