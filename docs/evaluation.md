# Models & Evaluation Protocol

## Classifiers (`src/models.py`)

| Key | Pipeline |
| :--- | :--- |
| `linear_svc` / `linear_svc_balanced` | `L2 → LinearSVC(C, dual=True)` |
| `sgd_svm` / `sgd_svm_balanced` | `L2 → SGDClassifier(loss="hinge", alpha)` |
| `logreg` / `logreg_balanced` | `L2 → LogisticRegression(C)` |
| `knn_cosine` / `knn_pca` | `1-NN` (cosine distance or `Scaler → PCA(0.95)`) |
| `decision_tree` | `DecisionTreeClassifier(max_depth=25, min_samples_split=5, min_samples_leaf=2)` |
| `random_forest` / `random_forest_balanced` | `RandomForestClassifier(n_estimators=100, max_depth=30)` |
| `gaussian_nb` | `Scaler → PCA(120) → GaussianNB` |
| `adaboost` | `AdaBoostClassifier(DecisionTree(max_depth=3), n_estimators=30)` |
| `svc_linear` | `Scaler → PCA(0.90) → SVC(kernel="linear", C)` |

## Evaluation Tracks

### Track 1A — 5-Fold Stratified CV (`experiments/run_track1_imbalance.py`)
Evaluates all `456` classes (`>= 5` images) across 5 stratified folds, reporting `Mean ± Std` for `overall_acc`, `overall_macro_f1`, `overall_weighted_f1`, and separate `head_macro_f1`, `medium_macro_f1`, and `tail_macro_f1`.

### Track 1B — Train / Val / Test Tuning (`experiments/run_track1_tuning.py`)
Holds out `20%` as an untouched test split, splits the remaining `80%` into `60%` train / `20%` validation (stratified), selects `(head_cap, tail_target, C)` by validation `Macro-F1`, refits once on the full `80%` dev set, and evaluates once on test.

### Track 2 — Leave-One-Style-Out (`experiments/run_track2_loso.py`)
Trains on 9 writing styles and evaluates on the 10th unseen style (filtering test classes absent from training styles), reporting per-style metrics and overall `Mean ± Std` across all 10 styles for both `HOG` and frozen pretrained embeddings.
