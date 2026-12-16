# MMM Egyptian Hieroglyph Classification — Classical ML & Long-Tail Study

An empirical Machine Learning project exploring the **limits of classical ML models** on the **Mystic Multisource Monoglyphs (MMM)** dataset across two core challenges:
1. **Track 1 — Long-Tail Class Imbalance:** Grouping classes into **Head (`50+`)**, **Medium (`20–49`)**, and **Tail (`5–19`)** buckets, then evaluating undersampling, oversampling (`ROS`, `SMOTE`), hieroglyph-safe image augmentation, hybrid sampling, and class weighting **strictly on training data**.
2. **Track 2 — Cross-Style Generalization (LOSO):** Evaluating Leave-One-Style-Out generalization on unseen writing styles (printed, handwritten, and stone carvings), with an optional controlled comparison between hand-crafted `HOG` features and frozen pretrained image embeddings (`timm`) fed into the same classical ML classifiers.

## Repository Structure

```text
mmm-hieroglyph-ml/
├── README.md
├── requirements.txt
├── docs/
│   ├── 01_dataset_analysis.md          # MMM statistics, 10 styles, 3-bucket breakdown
│   ├── 02_preprocessing_and_features.md # Grayscale unification, HOG, Raw+PCA, optional frozen embeddings
│   ├── 03_imbalance_strategies.md      # Leakage-free undersampling, oversampling, safe augmentation
│   ├── 04_models_and_evaluation.md     # Classical ML models, Track 1 & Track 2 metrics
│   └── 05_experiment_log.md            # Verified v1 experiment results
├── src/
│   ├── config.py                       # Bucket thresholds, HOG params, seeds
│   ├── data_loader.py                  # Direct zip/folder manifest & image reader
│   ├── augmentation.py                 # Hieroglyph-safe image transforms (no vertical flips)
│   ├── features.py                     # HOG (skimage + NumPy fallback), Raw Gray, optional timm embeddings
│   ├── balancing.py                    # Train-only Head undersamplers & Tail oversamplers
│   ├── models.py                       # LinearSVC, LogReg, KNN, DT, RF, GNB, AdaBoost, SVC
│   └── evaluate.py                     # Overall + Head / Medium / Tail Macro-F1 & Accuracy
├── experiments/
│   ├── run_track1_imbalance.py         # Track 1 CLI runner
│   └── run_track2_loso.py              # Track 2 LOSO CLI runner
└── notebooks/
    └── MMM_ML_Colab_Starter.ipynb      # Google Colab Pro starter notebook
```

## Quickstart

### Local (reads directly from `MMM (1).zip` without manual extraction)
```bash
pip install -r requirements.txt

# Track 1: Before vs After imbalance handling on HOG + LinearSVC
python experiments/run_track1_imbalance.py --data "d:\AB.H\Downloads\MMM (1).zip" --model linear_svc

# Track 2: Leave-One-Style-Out cross-domain stress test
python experiments/run_track2_loso.py --data "d:\AB.H\Downloads\MMM (1).zip" --model linear_svc --features hog
```

### Google Colab Pro
Open `notebooks/MMM_ML_Colab_Starter.ipynb`, mount Google Drive (or upload `MMM (1).zip`), and run Track 1 or Track 2 (including optional frozen embeddings on GPU).
