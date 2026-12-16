# Imbalance Handling & Augmentation

All resampling and augmentation routines in `src/balancing.py` run **strictly on training partitions** after splitting. Validation and test partitions contain only unmodified real images.

## Head Undersampling (`50+` classes capped at `head_cap`)
- `undersample_random`: Uniform random downsampling per head class.
- `undersample_style`: Style-stratified downsampling preserving proportional coverage across all writing styles present in each head class.
- `undersample_cluster`: `MiniBatchKMeans` per head class selecting the nearest real sample to each cluster centroid.

## Tail Oversampling (`5–19` classes boosted to `tail_target`)
- `oversample_random`: Random duplication of rare-class training vectors.
- `oversample_smote`: Feature-space linear interpolation (`k_neighbors = min(3, min_class_count - 1)`).
- `oversample_augment`: Image-space synthesis via `src/augmentation.py`, followed by HOG extraction.

## Hieroglyph-Safe Image Augmentation (`src/augmentation.py`)
- **Enabled:** Small rotation (`±10°`) with median-border fill, translation (`±8%`), scale (`0.90–1.10×`), brightness/contrast jitter (`0.80–1.25×`), light Gaussian blur (`p = 0.20`), and Gaussian noise (`std = 8`).
- **Disabled:** Vertical flips, `90°`/`180°` rotations, and horizontal flips (preserves Gardiner sign orientation and reading direction).

## Hybrid & Cost-Sensitive Methods
- `class_weight_balanced`: Inverse-frequency loss weighting with no sample modification.
- `hybrid_style_smote` / `hybrid_style_augment`: Style-stratified head undersampling combined with tail oversampling.
