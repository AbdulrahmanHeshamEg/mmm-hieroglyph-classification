# Egyptian Hieroglyph Classification (MMM) — Classical ML & Long-Tail Study

Empirical evaluation of classical machine learning classifiers on the **Mystic Multisource Monoglyphs (MMM)** dataset (`16,015` images, `516` Gardiner sign classes, `10` writing styles), focusing on:

1. **Long-tail class imbalance (Track 1A):** 5-fold stratified cross-validation (`Mean ± Std`) evaluating Head (`50+`), Medium (`20–49`), and Tail (`5–19`) buckets under undersampling, oversampling (`ROS`, `SMOTE`), hieroglyph-safe image augmentation, hybrid sampling, and class weighting applied strictly to training folds.
2. **Hyperparameter tuning (Track 1B):** Stratified `60 / 20 / 20` (`Train / Val / Test`) grid search over `head_cap`, `tail_target`, and `C` on validation only, with a single final evaluation on the untouched test split.
3. **Cross-style generalization (Track 2):** Leave-One-Style-Out (`LOSO`) evaluation across all 10 unseen writing styles, comparing hand-crafted `HOG` descriptors against frozen pretrained image embeddings (`ConvNeXt-B`, `DINOv2`) under the same linear classifier.

## Structure

```text
├── README.md
├── requirements.txt
├── docs/
│   ├── dataset.md          # Dataset statistics, 10 writing styles, 3-bucket split
│   ├── features.md         # Grayscale preprocessing, HOG, Raw+PCA, frozen embeddings
│   ├── imbalance.md        # Train-only resampling and hieroglyph-safe augmentation
│   ├── evaluation.md       # Classifiers, 5-fold CV, Train/Val/Test, LOSO protocol
│   ├── results.md          # Verified benchmark tables
│   └── project_log.md      # Project evolution, technical decisions, and milestones
├── src/
│   ├── config.py           # Thresholds, HOG parameters, random seeds
│   ├── data_loader.py      # Zip/directory manifest builder and image reader
│   ├── augmentation.py     # Orientation-safe image transforms for rare classes
│   ├── features.py         # HOG (skimage + NumPy fallback), raw pixels, timm embeddings
│   ├── balancing.py        # Head undersampling, Tail oversampling, hybrid dispatcher
│   ├── models.py           # LinearSVC, SGD-SVM, LogReg, KNN, DT, RF, GNB, AdaBoost
│   └── evaluate.py         # Overall and Head/Medium/Tail Macro-F1 & Accuracy
├── experiments/
│   ├── run_track1_imbalance.py
│   ├── run_track1_tuning.py
│   └── run_track2_loso.py
├── notebooks/
│   └── MMM_Hieroglyph_ML_Experiments.ipynb
├── paper/
│   ├── Classical_ML_Egyptian_Hieroglyph_Classification.pdf
│   ├── Classical_ML_Egyptian_Hieroglyph_Classification.typ
│   └── figures/
└── presentation/
    ├── MMM_Hieroglyph_ML_Presentation.pptx
    └── assets/
```

## Usage

Place `MMM.zip` in `data/MMM.zip` (or pass `--data <path>` to any script).

```bash
pip install -r requirements.txt

# Track 1A: 5-fold stratified CV across balancing strategies
python experiments/run_track1_imbalance.py --data data/MMM.zip --model linear_svc --folds 5

# Track 1B: Train / Val / Test tuning
python experiments/run_track1_tuning.py --data data/MMM.zip --model linear_svc --strategy hybrid_style_smote

# Track 2: Leave-One-Style-Out cross-style evaluation
python experiments/run_track2_loso.py --data data/MMM.zip --model linear_svc --strategy oversample_smote --features hog
```
