# 05 — Experiment Log

All results below were generated directly from `MMM (1).zip` with resampling/augmentation applied **strictly inside each training fold** (zero data leakage).

---

## Track 1A — 5-Fold Stratified CV (`15,880` images, `456` classes `>= 5` images, `HOG` `1,764`-dim)

### Model 1: `knn_cosine` (`L2 + 1-NN Cosine`) — `Mean ± Std` across 5 folds

| Strategy | Avg Train | Overall Acc | Macro-F1 | Head F1 (`50+`) | Medium F1 (`20–49`) | Tail F1 (`5–19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 12,704 | **0.8690 ± 0.0031** | **0.8024 ± 0.0068** | 0.8567 ± 0.0021 | **0.7737 ± 0.0132** | **0.7994 ± 0.0091** |
| `undersample_random` | 8,733 | 0.8528 ± 0.0035 | 0.7953 ± 0.0083 | 0.8444 ± 0.0028 | 0.7572 ± 0.0196 | 0.7949 ± 0.0105 |
| `undersample_style` | 8,733 | 0.8539 ± 0.0041 | 0.7947 ± 0.0085 | 0.8454 ± 0.0028 | 0.7566 ± 0.0152 | 0.7941 ± 0.0108 |
| `oversample_smote` | 18,793 | 0.8580 ± 0.0034 | 0.7950 ± 0.0112 | 0.8581 ± 0.0052 | 0.7474 ± 0.0183 | 0.7943 ± 0.0126 |
| `oversample_augment` | 18,793 | 0.8669 ± 0.0034 | 0.7946 ± 0.0069 | **0.8597 ± 0.0024** | 0.7697 ± 0.0094 | 0.7892 ± 0.0084 |
| `hybrid_style_smote` | 14,822 | 0.8307 ± 0.0102 | 0.7816 ± 0.0108 | 0.8442 ± 0.0070 | 0.7298 ± 0.0128 | 0.7818 ± 0.0139 |
| `hybrid_style_augment` | 14,822 | 0.8510 ± 0.0035 | 0.7850 ± 0.0074 | 0.8494 ± 0.0036 | 0.7546 ± 0.0107 | 0.7808 ± 0.0090 |

*(Note: `class_weight_balanced` and `oversample_random` are invariant for `1-NN Cosine` and match `baseline` at `0.8690 ± 0.0031`.)*

### Model 2: `sgd_svm` (`L2 + Hinge Loss`, single 80/20 split baseline run)

| Strategy | Train Samples | Overall Acc | Macro-F1 | Head F1 (`50+`) | Medium F1 (`20–49`) | Tail F1 (`5–19`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` | 12,704 | 0.7941 | 0.6595 | 0.7845 | 0.6115 | 0.6491 |
| `class_weight_balanced` | 12,704 | 0.7736 | 0.7206 | 0.7731 | 0.6653 | 0.7231 |
| `undersample_style` | 8,750 | 0.7903 | 0.6869 | 0.7858 | 0.6383 | 0.6807 |
| **`oversample_smote`** | 18,793 | **0.8016** | **0.7210** | 0.7809 | 0.6235 | **0.7304** |
| `oversample_augment` | 18,793 | 0.7960 | 0.6826 | 0.7770 | 0.6249 | 0.6788 |
| `hybrid_style_augment` | 14,839 | 0.7916 | 0.6974 | **0.7909** | **0.6744** | 0.6871 |

*Key insight:* Non-parametric `1-NN Cosine` is naturally resistant to frequency imbalance in-domain, whereas linear margin classifiers (`SGD-SVM`) are heavily biased toward Head classes until rebalanced (`+8.13%` Tail F1 gain with `oversample_smote`).

---

## Track 2 — Leave-One-Style-Out (`LOSO`, `16,015` images, 10 unseen styles, `HOG` + `knn_cosine`)

| Test Style | Baseline Acc | Baseline Macro-F1 | `oversample_smote` Acc | `oversample_smote` Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `ABD` | 0.5499 | 0.2771 | 0.5414 | 0.2686 |
| `BAH` | 0.2000 | 0.1252 | 0.1611 | 0.1053 |
| `BIO` | 0.5447 | 0.2959 | 0.5350 | 0.3058 |
| `DEN` | 0.7086 | 0.4532 | 0.7068 | 0.4472 |
| `GLH` | 0.5308 | 0.1492 | 0.4672 | 0.1592 |
| `MED` | 0.6864 | 0.7396 | 0.6720 | 0.7438 |
| `SPL` | 0.6861 | 0.4234 | 0.6614 | 0.4171 |
| `STH` | 0.6587 | 0.4634 | 0.6332 | 0.4539 |
| `STN` | 0.4297 | 0.1857 | 0.4016 | 0.1928 |
| `UNC` | 0.3746 | 0.2998 | 0.3866 | 0.3094 |
| **Mean ± Std** | **0.5370 ± 0.1635** | **0.3412 ± 0.1852** | **0.5166 ± 0.1682** | **0.3403 ± 0.1856** |

*Key insight:* Under unseen-style `LOSO`, `HOG + 1-NN Cosine` drops from `0.8690` to `0.5370` Accuracy (`0.3412` Macro-F1), proving that cross-domain style shift (`BAH`, `GLH`, `STN`, `UNC`) is the primary bottleneck of hand-crafted `HOG` features.

---

## Pending Colab Pro GPU Runs
1. `Track 1A` (5-Fold CV) & `Track 1B` (Train/Val/Test Tuning) with `linear_svc` and `logreg`.
2. `Track 2` (`LOSO`) comparing `HOG` vs. frozen `ConvNeXt-B` / `DINOv2` embeddings with the exact same `linear_svc`.
