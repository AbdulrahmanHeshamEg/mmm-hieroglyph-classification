"""Leakage-free resampling methods for 3-bucket (Head / Medium / Tail) balancing.

IMPORTANT: Every function here must be called strictly on TRAINING data only.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image
from sklearn.cluster import MiniBatchKMeans
from sklearn.neighbors import NearestNeighbors

from .augmentation import augment_hieroglyph

try:
    from imblearn.over_sampling import SMOTE as _ImblearnSMOTE
except ImportError:
    _ImblearnSMOTE = None


def random_undersample_head(
    X: np.ndarray,
    y: np.ndarray,
    cap: int = 120,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly downsample classes exceeding `cap` samples."""
    rng = np.random.default_rng(random_state)
    keep_indices: list[np.ndarray] = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if len(idx) > cap:
            chosen = rng.choice(idx, size=cap, replace=False)
            keep_indices.append(chosen)
        else:
            keep_indices.append(idx)

    final_idx = np.concatenate(keep_indices)
    rng.shuffle(final_idx)
    return X[final_idx], y[final_idx]


def style_stratified_undersample_head(
    X: np.ndarray,
    y: np.ndarray,
    styles: np.ndarray,
    cap: int = 120,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample head classes while preserving proportional writing-style representation."""
    rng = np.random.default_rng(random_state)
    keep_indices: list[np.ndarray] = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if len(idx) <= cap:
            keep_indices.append(idx)
            continue

        cls_styles = styles[idx]
        unique_styles, counts = np.unique(cls_styles, return_counts=True)
        # Allocate at least 1 sample per present style when possible
        proportions = counts / counts.sum()
        alloc = np.maximum(1, np.floor(proportions * cap).astype(int))
        # Adjust exact total to `cap`
        while alloc.sum() > cap:
            largest = int(np.argmax(alloc))
            if alloc[largest] > 1:
                alloc[largest] -= 1
            else:
                break
        while alloc.sum() < cap:
            # Prefer styles with remaining capacity
            slack = counts - alloc
            if slack.max() <= 0:
                break
            alloc[int(np.argmax(slack))] += 1

        chosen_parts: list[np.ndarray] = []
        for s, n_take in zip(unique_styles, alloc):
            s_idx = idx[cls_styles == s]
            take = min(int(n_take), len(s_idx))
            chosen_parts.append(rng.choice(s_idx, size=take, replace=False))
        keep_indices.append(np.concatenate(chosen_parts))

    final_idx = np.concatenate(keep_indices)
    rng.shuffle(final_idx)
    return X[final_idx], y[final_idx]


def cluster_undersample_head(
    X: np.ndarray,
    y: np.ndarray,
    cap: int = 120,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Downsample head classes by selecting the closest real sample to each MiniBatchKMeans cluster."""
    rng = np.random.default_rng(random_state)
    keep_indices: list[np.ndarray] = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if len(idx) <= cap:
            keep_indices.append(idx)
            continue

        X_cls = X[idx]
        km = MiniBatchKMeans(
            n_clusters=cap,
            random_state=random_state,
            batch_size=min(256, len(idx)),
            n_init="auto",
        )
        km.fit(X_cls)
        nn = NearestNeighbors(n_neighbors=1).fit(X_cls)
        _, nearest_local = nn.kneighbors(km.cluster_centers_)
        chosen_local = np.unique(nearest_local.ravel())
        # Top up randomly if two centroids mapped to the same sample
        if len(chosen_local) < cap:
            remaining = np.setdiff1d(np.arange(len(idx)), chosen_local)
            extra = rng.choice(remaining, size=cap - len(chosen_local), replace=False)
            chosen_local = np.concatenate([chosen_local, extra])
        keep_indices.append(idx[chosen_local])

    final_idx = np.concatenate(keep_indices)
    rng.shuffle(final_idx)
    return X[final_idx], y[final_idx]


def random_oversample_tail(
    X: np.ndarray,
    y: np.ndarray,
    target: int = 25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly duplicate samples in classes with fewer than `target` training images."""
    rng = np.random.default_rng(random_state)
    X_parts = [X]
    y_parts = [y]

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if 0 < len(idx) < target:
            n_add = target - len(idx)
            chosen = rng.choice(idx, size=n_add, replace=True)
            X_parts.append(X[chosen])
            y_parts.append(np.full(n_add, cls, dtype=y.dtype))

    X_out = np.vstack(X_parts)
    y_out = np.concatenate(y_parts)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def smote_oversample_tail(
    X: np.ndarray,
    y: np.ndarray,
    target: int = 25,
    k_neighbors: int = 3,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply SMOTE strictly to classes with < `target` samples.

    Uses imbalanced-learn if installed; otherwise runs an exact NumPy/scikit-learn SMOTE fallback.
    """
    classes, counts = np.unique(y, return_counts=True)
    sampling_strategy = {
        int(c): int(target) for c, cnt in zip(classes, counts) if 2 <= cnt < target
    }
    if not sampling_strategy:
        return X.copy(), y.copy()

    min_eligible = min(cnt for c, cnt in zip(classes, counts) if int(c) in sampling_strategy)
    safe_k = max(1, min(k_neighbors, int(min_eligible) - 1))

    if _ImblearnSMOTE is not None:
        sm = _ImblearnSMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=safe_k,
            random_state=random_state,
        )
        X_res, y_res = sm.fit_resample(X, y)
        return X_res.astype(np.float32), y_res

    # Pure NumPy / sklearn NearestNeighbors SMOTE fallback
    rng = np.random.default_rng(random_state)
    X_syn_list: list[np.ndarray] = [X]
    y_syn_list: list[np.ndarray] = [y]

    for cls, target_cnt in sampling_strategy.items():
        X_cls = X[y == cls]
        n_orig = len(X_cls)
        n_add = target_cnt - n_orig
        k_cls = min(safe_k, n_orig - 1)

        nn = NearestNeighbors(n_neighbors=k_cls + 1).fit(X_cls)
        _, neighbors = nn.kneighbors(X_cls)
        neighbors = neighbors[:, 1:]  # exclude self

        base_idx = rng.integers(0, n_orig, size=n_add)
        nbr_choice = rng.integers(0, k_cls, size=n_add)
        nbr_idx = neighbors[base_idx, nbr_choice]
        alphas = rng.random(size=(n_add, 1), dtype=np.float32)

        synthetic = X_cls[base_idx] + alphas * (X_cls[nbr_idx] - X_cls[base_idx])
        X_syn_list.append(synthetic.astype(np.float32))
        y_syn_list.append(np.full(n_add, cls, dtype=y.dtype))

    X_out = np.vstack(X_syn_list)
    y_out = np.concatenate(y_syn_list)
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def augment_oversample_tail(
    X_orig: np.ndarray,
    train_images: list[Image.Image],
    y: np.ndarray,
    feature_fn: Callable[[Image.Image], np.ndarray],
    target: int = 25,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate hieroglyph-safe augmented images for rare training classes and extract features."""
    rng = np.random.default_rng(random_state)
    aug_features: list[np.ndarray] = []
    aug_labels: list[int] = []

    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        if 0 < len(idx) < target:
            n_add = target - len(idx)
            chosen = rng.choice(idx, size=n_add, replace=True)
            for i in chosen:
                aug_img = augment_hieroglyph(train_images[int(i)], rng=rng)
                aug_features.append(feature_fn(aug_img))
                aug_labels.append(int(cls))

    if not aug_features:
        return X_orig.copy(), y.copy()

    X_out = np.vstack([X_orig, np.asarray(aug_features, dtype=np.float32)])
    y_out = np.concatenate([y, np.asarray(aug_labels, dtype=y.dtype)])
    perm = rng.permutation(len(y_out))
    return X_out[perm], y_out[perm]


def apply_balancing_strategy(
    strategy: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    styles_train: np.ndarray,
    head_cap: int = 120,
    tail_target: int = 25,
    random_state: int = 42,
    train_images: list[Image.Image] | None = None,
    feature_fn: Callable[[Image.Image], np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Dispatch any supported train-only balancing strategy.

    Returns:
        (X_resampled, y_resampled, use_balanced_class_weight)
    """
    strat = strategy.lower().strip()

    if strat == "baseline":
        return X_train, y_train, False
    if strat == "class_weight_balanced":
        return X_train, y_train, True
    if strat == "undersample_random":
        X_r, y_r = random_undersample_head(X_train, y_train, cap=head_cap, random_state=random_state)
        return X_r, y_r, False
    if strat == "undersample_style":
        X_r, y_r = style_stratified_undersample_head(
            X_train, y_train, styles_train, cap=head_cap, random_state=random_state
        )
        return X_r, y_r, False
    if strat == "undersample_cluster":
        X_r, y_r = cluster_undersample_head(X_train, y_train, cap=head_cap, random_state=random_state)
        return X_r, y_r, False
    if strat == "oversample_random":
        X_r, y_r = random_oversample_tail(X_train, y_train, target=tail_target, random_state=random_state)
        return X_r, y_r, False
    if strat == "oversample_smote":
        X_r, y_r = smote_oversample_tail(
            X_train, y_train, target=tail_target, k_neighbors=3, random_state=random_state
        )
        return X_r, y_r, False
    if strat == "oversample_augment":
        if train_images is None or feature_fn is None:
            raise ValueError("`oversample_augment` requires `train_images` and `feature_fn`.")
        X_r, y_r = augment_oversample_tail(
            X_train, train_images, y_train, feature_fn=feature_fn, target=tail_target, random_state=random_state
        )
        return X_r, y_r, False
    if strat == "hybrid_style_smote":
        X_u, y_u = style_stratified_undersample_head(
            X_train, y_train, styles_train, cap=head_cap, random_state=random_state
        )
        X_r, y_r = smote_oversample_tail(
            X_u, y_u, target=tail_target, k_neighbors=3, random_state=random_state
        )
        return X_r, y_r, False
    if strat == "hybrid_style_augment":
        if train_images is None or feature_fn is None:
            raise ValueError("`hybrid_style_augment` requires `train_images` and `feature_fn`.")
        # Step 1: style-stratified undersampling of Head classes (keeps Tail untouched)
        rng = np.random.default_rng(random_state)
        keep_idx: list[np.ndarray] = []
        for cls in np.unique(y_train):
            idx = np.where(y_train == cls)[0]
            if len(idx) <= head_cap:
                keep_idx.append(idx)
                continue
            cls_styles = styles_train[idx]
            u_styles, counts = np.unique(cls_styles, return_counts=True)
            alloc = np.maximum(1, np.floor((counts / counts.sum()) * head_cap).astype(int))
            while alloc.sum() > head_cap:
                largest = int(np.argmax(alloc))
                if alloc[largest] > 1:
                    alloc[largest] -= 1
                else:
                    break
            while alloc.sum() < head_cap:
                slack = counts - alloc
                if slack.max() <= 0:
                    break
                alloc[int(np.argmax(slack))] += 1
            parts = [
                rng.choice(idx[cls_styles == s], size=min(int(n), int((cls_styles == s).sum())), replace=False)
                for s, n in zip(u_styles, alloc)
            ]
            keep_idx.append(np.concatenate(parts))
        sel = np.concatenate(keep_idx)
        X_sub = X_train[sel]
        y_sub = y_train[sel]
        imgs_sub = [train_images[int(i)] for i in sel]
        # Step 2: safe image augmentation on Tail classes
        X_r, y_r = augment_oversample_tail(
            X_sub, imgs_sub, y_sub, feature_fn=feature_fn, target=tail_target, random_state=random_state
        )
        return X_r, y_r, False

    raise ValueError(f"Unknown balancing strategy: {strategy}")

