"""Track 1 Experiment: 3-Bucket Imbalance Handling (Before vs After) on Stratified Split.

Evaluates Head (50+), Medium (20-49), and Tail (5-19) performance under:
- baseline (no resampling)
- class_weight='balanced' (algorithm-level)
- undersample_random / undersample_style / undersample_cluster (Head only)
- oversample_random / oversample_smote / oversample_augment (Tail only)
- hybrid_style_smote / hybrid_style_augment (Head undersampling + Tail oversampling)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.balancing import (
    augment_oversample_tail,
    cluster_undersample_head,
    random_oversample_tail,
    random_undersample_head,
    smote_oversample_tail,
    style_stratified_undersample_head,
)
from src.config import DEFAULT_CONFIG
from src.data_loader import build_manifest, load_pil_images
from src.evaluate import evaluate_predictions
from src.features import extract_hog_batch, extract_hog_single
from src.models import build_model


def run_track1(
    data_path: str | Path,
    model_name: str = "linear_svc",
    strategies: list[str] | None = None,
    head_cap: int = DEFAULT_CONFIG.head_undersample_cap,
    tail_target: int = DEFAULT_CONFIG.tail_oversample_target,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    cfg = DEFAULT_CONFIG
    df = build_manifest(data_path, cfg=cfg, filter_min_count=True)
    print(f"[Track 1] Loaded {len(df)} images across {df['label'].nunique()} classes.")
    print("[Track 1] Bucket class counts:", df.groupby("bucket")["label"].nunique().to_dict())

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["label"].values)
    styles_all = df["style"].values

    # Build int_class -> bucket lookup using full-dataset bucket assignment
    class_to_bucket: dict[int, str] = {}
    for lbl, bkt in df[["label", "bucket"]].drop_duplicates().itertuples(index=False):
        class_to_bucket[int(encoder.transform([lbl])[0])] = bkt

    print("[Track 1] Loading images and extracting HOG features...")
    t0 = time.time()
    images = load_pil_images(data_path, df["member_path"].tolist())
    X_all = extract_hog_batch(images, cfg=cfg)
    print(f"[Track 1] HOG shape: {X_all.shape} ({time.time() - t0:.1f}s)")

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=cfg.test_size,
        random_state=cfg.random_state,
        stratify=y_all,
    )

    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    styles_train = styles_all[train_idx]
    train_images = [images[i] for i in train_idx]

    if strategies is None:
        strategies = [
            "baseline",
            "class_weight_balanced",
            "undersample_random",
            "undersample_style",
            "oversample_random",
            "oversample_smote",
            "oversample_augment",
            "hybrid_style_augment",
        ]

    rows: list[dict[str, object]] = []
    for strat in strategies:
        t_start = time.time()
        use_model = model_name

        if strat == "baseline":
            X_tr, y_tr = X_train, y_train
        elif strat == "class_weight_balanced":
            X_tr, y_tr = X_train, y_train
            if model_name in ("linear_svc", "sgd_svm", "logreg", "random_forest"):
                use_model = f"{model_name}_balanced"
        elif strat == "undersample_random":
            X_tr, y_tr = random_undersample_head(X_train, y_train, cap=head_cap, random_state=cfg.random_state)
        elif strat == "undersample_style":
            X_tr, y_tr = style_stratified_undersample_head(
                X_train, y_train, styles_train, cap=head_cap, random_state=cfg.random_state
            )
        elif strat == "undersample_cluster":
            X_tr, y_tr = cluster_undersample_head(X_train, y_train, cap=head_cap, random_state=cfg.random_state)
        elif strat == "oversample_random":
            X_tr, y_tr = random_oversample_tail(X_train, y_train, target=tail_target, random_state=cfg.random_state)
        elif strat == "oversample_smote":
            X_tr, y_tr = smote_oversample_tail(
                X_train, y_train, target=tail_target, k_neighbors=3, random_state=cfg.random_state
            )
        elif strat == "oversample_augment":
            X_tr, y_tr = augment_oversample_tail(
                X_train,
                train_images,
                y_train,
                feature_fn=lambda im: extract_hog_single(im, cfg=cfg),
                target=tail_target,
                random_state=cfg.random_state,
            )
        elif strat == "hybrid_style_smote":
            X_u, y_u = style_stratified_undersample_head(
                X_train, y_train, styles_train, cap=head_cap, random_state=cfg.random_state
            )
            X_tr, y_tr = smote_oversample_tail(
                X_u, y_u, target=tail_target, k_neighbors=3, random_state=cfg.random_state
            )
        elif strat == "hybrid_style_augment":
            # Augment tail first on original training images, then style-stratified undersample head
            X_aug, y_aug = augment_oversample_tail(
                X_train,
                train_images,
                y_train,
                feature_fn=lambda im: extract_hog_single(im, cfg=cfg),
                target=tail_target,
                random_state=cfg.random_state,
            )
            X_tr, y_tr = random_undersample_head(X_aug, y_aug, cap=head_cap, random_state=cfg.random_state)
        else:
            raise ValueError(f"Unknown strategy: {strat}")

        clf = build_model(use_model, random_state=cfg.random_state)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred, class_to_bucket=class_to_bucket)
        elapsed = time.time() - t_start

        row = {
            "model": use_model,
            "strategy": strat,
            "train_samples": len(y_tr),
            "test_samples": len(y_test),
            **metrics,
            "seconds": round(elapsed, 2),
        }
        rows.append(row)
        print(
            f"  [{strat:22s}] n_tr={len(y_tr):5d} | "
            f"Acc={metrics['overall_acc']:.4f} | MacroF1={metrics['overall_macro_f1']:.4f} | "
            f"HeadF1={metrics['head_macro_f1']:.4f} | MedF1={metrics['medium_macro_f1']:.4f} | "
            f"TailF1={metrics['tail_macro_f1']:.4f} ({elapsed:.1f}s)"
        )

    res_df = pd.DataFrame(rows)
    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(output_csv, index=False)
        print(f"[Track 1] Saved results to {output_csv}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1: 3-Bucket Imbalance Experiments.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_CONFIG.default_data_path))
    parser.add_argument("--model", type=str, default="linear_svc")
    parser.add_argument("--head-cap", type=int, default=DEFAULT_CONFIG.head_undersample_cap)
    parser.add_argument("--tail-target", type=int, default=DEFAULT_CONFIG.tail_oversample_target)
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--out", type=str, default="outputs/track1_results.csv")
    args = parser.parse_args()

    run_track1(
        data_path=args.data,
        model_name=args.model,
        strategies=args.strategies,
        head_cap=args.head_cap,
        tail_target=args.tail_target,
        output_csv=Path(args.out),
    )


if __name__ == "__main__":
    main()
