# Preprocessing & Feature Extraction

## Image Preprocessing (`src/features.py`)
1. **Grayscale unification (`L`):** Converts all folders (including `UNC`) to single-channel grayscale to avoid tripling feature dimensionality on 90% grayscale inputs.
2. **Autocontrast:** Per-image contrast stretching to reduce illumination and background drift between faded stone (`BAH`, `STN`) and digital renders (`UNC`).
3. **Resizing & scaling:** Bilinear resize to `64×64` (preserving aspect ratio since all images are square) and normalization to `[0, 1]`.

## Feature Representations

| Representation | Dimensionality | Notes |
| :--- | :---: | :--- |
| Raw Grayscale + PCA | `4,096 → ~380` | Pixel-space baseline retaining 95% variance |
| HOG | `1,764` | `9` orientation bins, `8×8` px cells, `2×2` cell blocks (`skimage` with vectorized NumPy fallback) |
| Frozen Pretrained Embeddings | `768–1,024` | Single-pass `timm` features (`ConvNeXt-B`, `DINOv2`) with no fine-tuning; used in Track 2 to separate feature quality from classifier limits |

Linear models (`LinearSVC`, `SGD-SVM`, `LogisticRegression`) and cosine `1-NN` apply per-sample L2 normalization (`Normalizer(norm="l2")`) before fitting.
