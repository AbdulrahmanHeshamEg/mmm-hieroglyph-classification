# 04 — Models & Evaluation Protocol

## Classical ML Models (`src/models.py`)
Covers all models from the initial exploration plus scalable linear baselines suitable for `456–516` classes, with tunable regularization (`C` / `alpha`):

| Model Key | Estimator | Why Included |
| :--- | :--- | :--- |
| `linear_svc` / `linear_svc_balanced` | `L2 + LinearSVC(C=...)` | Fast One-vs-Rest linear SVM (scales cleanly to 456+ classes unlike `SVC` One-vs-One) |
| `sgd_svm` / `sgd_svm_balanced` | `L2 + SGDClassifier(loss='hinge', n_jobs=-1)` | Multi-core linear SVM for rapid local CPU sweeps |
| `logreg` / `logreg_balanced` | `L2 + LogisticRegression(C=...)` | Probabilistic linear baseline with optional class weighting |
| `knn_cosine` / `knn_pca` | `KNeighborsClassifier(k=1)` | Non-parametric nearest-neighbor baseline (cosine & PCA variants) |
| `decision_tree` | `DecisionTreeClassifier` | Demonstrates severe overfitting on high-dimensional visual features |
| `random_forest` / `random_forest_balanced` | `RandomForestClassifier` | Bagged tree ensemble baseline |
| `gaussian_nb` | `PCA(120) + GaussianNB` | Probabilistic generative baseline |
| `adaboost` | `AdaBoostClassifier` | Boosting baseline |
| `svc_linear` | `Scaler + PCA(0.90) + SVC(C=...)` | Direct compatibility with initial notebook experiments |

## Three-Stage Evaluation Protocol

### Track 1A — 5-Fold Stratified Cross-Validation (`experiments/run_track1_imbalance.py`)
- Uses `StratifiedKFold(n_splits=5, shuffle=True)` on the `456` classes with `>= 5` images (`15,880` total).
- Every rare 5-image class is evaluated on all 5 images across folds (never relying on 1 lucky/unlucky test image).
- All resampling and augmentation execute **strictly inside each training fold**.
- Reports **`Mean ± Std`** across all 5 folds for:
  - `overall_acc`, `overall_macro_f1`, `overall_weighted_f1`
  - `head_macro_f1` (`50+` images), `medium_macro_f1` (`20–49` images), `tail_macro_f1` (`5–19` images)

### Track 1B — Strict `Train / Val / Test` Tuning (`experiments/run_track1_tuning.py`)
- Holds out **`20%` untouched Test** first, then splits the remaining `80%` Dev into **`60%` Train / `20%` Val** (stratified).
- Grid-searches `head_cap`, `tail_target`, and regularization `C` strictly on `Val` (selecting by `Val Macro-F1`).
- Refits the winning configuration once on full `80%` Dev and evaluates **once** on the untouched `20%` Test split.

### Track 2 — Leave-One-Style-Out (`experiments/run_track2_loso.py`)
- Trains on 9 writing styles and tests on the 10th unseen style (excluding test classes absent from the 9 training styles).
- Applies the winning Track 1 balancing strategy **strictly inside each 9-style training fold**.
- Compares **`HOG`** vs. **frozen pretrained image embeddings** (`timm`, cached to `.npz`) fed into the exact same classical ML classifier, reporting per-style metrics and overall **`Mean ± Std`** across all 10 styles.
