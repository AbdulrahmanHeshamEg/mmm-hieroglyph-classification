# 04 — Models & Evaluation Protocol

## Classical ML Models (`src/models.py`)
Covers all models from the initial exploration plus scalable linear baselines suitable for `456–516` classes:

| Model Key | Estimator | Why Included |
| :--- | :--- | :--- |
| `linear_svc` / `linear_svc_balanced` | `L2 + LinearSVC` | Fast One-vs-Rest linear SVM (scales cleanly to 456+ classes unlike `SVC` One-vs-One's 100k+ pairs) |
| `logreg` / `logreg_balanced` | `L2 + LogisticRegression` | Probabilistic linear baseline with optional class weighting |
| `knn_cosine` / `knn_pca` | `KNeighborsClassifier(k=1)` | Non-parametric nearest-neighbor baseline (cosine & PCA variants) |
| `decision_tree` | `DecisionTreeClassifier` | Demonstrates severe overfitting on high-dimensional visual features |
| `random_forest` / `random_forest_balanced` | `RandomForestClassifier` | Bagged tree ensemble baseline |
| `gaussian_nb` | `PCA(120) + GaussianNB` | Probabilistic generative baseline |
| `adaboost` | `AdaBoostClassifier` | Boosting baseline |
| `svc_linear` | `Scaler + PCA(0.90) + SVC` | Direct compatibility with initial notebook experiments |

## Two Evaluation Tracks

### Track 1 — Stratified In-Domain Split (`experiments/run_track1_imbalance.py`)
- `80/20` stratified split on the `456` classes with `>= 5` images (`15,880` total).
- Compares **Before vs. After** balancing strategies strictly on `X_train`.
- **Reported metrics (`src/evaluate.py`):**
  - `overall_acc` & `overall_macro_f1` & `overall_weighted_f1`
  - `head_macro_f1` / `head_acc` (`50+` images)
  - `medium_macro_f1` / `medium_acc` (`20–49` images)
  - `tail_macro_f1` / `tail_acc` (`5–19` images)

> **Why Bucket Macro-F1 Matters:** Balancing often reduces `overall_acc` by 1–2% while substantially improving `tail_macro_f1`. Tracking all three buckets separately exposes the true tradeoff.

### Track 2 — Leave-One-Style-Out (`experiments/run_track2_loso.py`)
- Trains on 9 writing styles and tests on the 10th unseen style (excluding test classes absent from the 9 training styles).
- Measures true cross-domain generalization across `HOG` vs. optional frozen pretrained embeddings (`timm`).
