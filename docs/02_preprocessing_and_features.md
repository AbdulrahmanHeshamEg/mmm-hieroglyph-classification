# 02 — Preprocessing & Feature Extraction

## Image Preprocessing (`src/features.py`)
1. **Unified Grayscale (`L`):** Converts `UNC` (`RGB`) and all other folders (`L`) into a single grayscale channel. Avoids tripling feature dimensionality on 90% grayscale data (a bottleneck in the initial `PR_MMM.ipynb` baseline).
2. **Autocontrast:** Stretches per-image intensity to reduce lighting and background drift between faded stone (`BAH`, `STN`) and bright digital renders (`UNC`).
3. **Resize to `64×64` + `[0, 1]` Normalization:** Preserves aspect ratio cleanly because all MMM images are square (`W == H`).

## Feature Representations

| Representation | Dimensions | Purpose |
| :--- | :---: | :--- |
| **Raw Grayscale + PCA** | `4,096` -> `~380` | Simple pixel-level baseline (mirrors `PR_MMM.ipynb`) |
| **HOG (Primary ML Feature)** | `1,764` | Captures local edge/shape orientation (`9` bins, `8×8` cell, `2×2` block). Implemented via `skimage.feature.hog` with an automatic pure-NumPy fallback. |
| **Frozen Pretrained Embeddings** *(Optional, Track 2)* | `768–1,024` | Extracted once via `timm` (e.g. `convnext_base.fb_in22k_ft_in1k` or `dinov2`) with **no deep learning training**. Used strictly to isolate feature quality vs. classifier limits in LOSO. |

## Why Normalize Features Before Linear ML?
Linear classifiers (`LinearSVC`, `LogisticRegression`) and `KNN` with cosine distance perform significantly better and converge faster when HOG or embedding vectors are **L2-normalized** (`Normalizer(norm="l2")`), keeping all samples on the unit hypersphere.
