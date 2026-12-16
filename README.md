# MMM Egyptian Hieroglyph Classification — Classical ML & Long-Tail Study

An empirical Machine Learning project exploring the **limits of classical ML models** on the **Mystic Multisource Monoglyphs (MMM)** dataset across three structured stages:
1. **Track 1A — 5-Fold Stratified CV (`Mean ± Std`):** Groups classes into **Head (`50+`)**, **Medium (`20–49`)**, and **Tail (`5–19`)** buckets, then evaluates undersampling, oversampling (`ROS`, `SMOTE`), hieroglyph-safe image augmentation, hybrid sampling, and class weighting **strictly inside each training fold** (so 5-image rare classes are never judged on a single test image).
2. **Track 1B — Strict `Train / Val / Test` Tuning (`60 / 20 / 20`):** Tunes `head_cap`, `tail_target`, and regularization `C` strictly on `Val`, then refits the single winner on `Dev (80%)` and evaluates **once** on an untouched `Test (20%)` split.
3. **Track 2 — Cross-Style Generalization (`LOSO`):** Applies the winning Track 1 balancing strategy inside each 9-style training fold and compares hand-crafted **`HOG`** against **frozen pretrained embeddings** (`timm`, no DL training) using the exact same classical ML classifier on Google Colab Pro.

## Repository Structure

```text
mmm-hieroglyph-ml/
├── README.md
├── requirements.txt
├── docs/
│   ├── 01_dataset_analysis.md           # MMM statistics, 10 styles, 3-bucket breakdown
│   ├── 02_preprocessing_and_features.md # Grayscale unification, HOG, Raw+PCA, optional frozen embeddings
│   ├── 03_imbalance_strategies.md       # Leakage-free undersampling, oversampling, safe augmentation
│   ├── 04_models_and_evaluation.md      # Models, 5-Fold CV, Train/Val/Test tuning, LOSO protocol
│   └── 05_experiment_log.md             # Verified experiment results
├── src/
│   ├── config.py                        # Bucket thresholds, HOG params, seeds
│   ├── data_loader.py                   # Direct zip/folder manifest & image reader
│   ├── augmentation.py                  # Hieroglyph-safe image transforms (no vertical flips)
│   ├── features.py                      # HOG (skimage + vectorized NumPy fallback), Raw Gray, optional timm embeddings
│   ├── balancing.py                     # Train-only Head undersamplers, Tail oversamplers, unified dispatcher
│   ├── models.py                        # LinearSVC, SGD-SVM, LogReg, KNN, DT, RF, GNB, AdaBoost, SVC
│   └── evaluate.py                      # Overall + Head / Medium / Tail Macro-F1 & Accuracy
├── experiments/
│   ├── run_track1_imbalance.py          # Track 1A: 5-Fold Stratified CV (Mean +/- Std)
│   ├── run_track1_tuning.py             # Track 1B: Strict Train / Val / Test hyperparameter tuning
│   └── run_track2_loso.py               # Track 2: LOSO with balancing + HOG vs. Frozen Pretrained Embeddings
└── notebooks/
    └── MMM_Hieroglyph_ML_Experiments.ipynb # Google Colab Pro end-to-end experiment notebook
```

## Quickstart

### Local (reads directly from `MMM (1).zip` without manual extraction)
```bash
pip install -r requirements.txt

# Track 1A: 5-Fold Stratified CV (Mean +/- Std)
python experiments/run_track1_imbalance.py --data "d:\AB.H\Downloads\MMM (1).zip" --model linear_svc --folds 5

# Track 1B: Strict Train / Val / Test hyperparameter tuning (head_cap, tail_target, C)
python experiments/run_track1_tuning.py --data "d:\AB.H\Downloads\MMM (1).zip" --model linear_svc --strategy hybrid_style_smote

# Track 2: LOSO with winning Track 1 balancing strategy on HOG
python experiments/run_track2_loso.py --data "d:\AB.H\Downloads\MMM (1).zip" --model linear_svc --strategy oversample_smote --features hog
```

### Google Colab Pro
Open `notebooks/MMM_Hieroglyph_ML_Experiments.ipynb` directly in Colab, upload `MMM.zip` (or mount Google Drive), and run Track 1A, Track 1B, and Track 2 (`HOG` vs. frozen `ConvNeXt-B` / `DINOv2` embeddings with `.npz` caching).
