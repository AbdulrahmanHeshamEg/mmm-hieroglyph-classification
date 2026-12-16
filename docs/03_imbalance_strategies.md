# 03 — Imbalance Strategies & Hieroglyph-Safe Augmentation

## Leakage Prevention Rule
Every resampling or augmentation method in `src/balancing.py` is applied **strictly to `X_train` after splitting**. `X_test` remains 100% untouched real images so evaluation reflects genuine generalization.

## Head Undersampling (Reducing `50+` Classes to `cap`)
- **`undersample_random`:** Randomly drops excess samples above `cap` (default `120`). Fast baseline, but risks dropping rare writing styles within a head class.
- **`undersample_style`:** Style-stratified undersampling that preserves proportional representation across all 10 writing styles (`ABD`, `BAH`, `UNC`, etc.) within each head class.
- **`undersample_cluster`:** Fits `MiniBatchKMeans(n_clusters=cap)` per head class and retains the closest real sample to each cluster centroid to preserve visual diversity.

## Tail Oversampling (Boosting `5–19` Classes to `target`)
- **`oversample_random`:** Randomly duplicates existing rare-class feature vectors up to `target` (default `25`).
- **`oversample_smote`:** Interpolates synthetic feature vectors between `k=3` nearest neighbors (`imblearn.over_sampling.SMOTE` with a pure-NumPy/sklearn fallback). Note: `k_neighbors` is capped at `min_class_count - 1` to handle small classes safely.
- **`oversample_augment` (Image-Space Augmentation):** Generates realistic new training images using `src/augmentation.py`, then extracts HOG features.

## Hieroglyph-Safe Image Augmentation (`src/augmentation.py`)
Hieroglyph classes encode strict orientation and fine stroke geometry, so generic vision augmentations can corrupt labels:
- **Allowed:** Small rotation (`±10°`) with median-border fill (avoids artificial black corners), slight translation (`±8%`), slight zoom (`0.90–1.10×`), brightness/contrast jitter (`0.80–1.25×`), light Gaussian blur (`p=0.20`), and light Gaussian noise (`std=8`).
- **Disallowed:** Vertical flips, `90°`/`180°` rotations, and horizontal flips (disabled by default to avoid reading-direction ambiguity).

## Combined & Algorithm-Level Baselines
- **`class_weight_balanced`:** Re-weights the classifier loss inversely proportional to class frequency without altering dataset size.
- **`hybrid_style_smote` / `hybrid_style_augment`:** Combines Head undersampling + Tail oversampling to test whether shrinking majority dominance while enriching minority classes yields the best `Macro-F1` / `Tail-F1` tradeoff.
