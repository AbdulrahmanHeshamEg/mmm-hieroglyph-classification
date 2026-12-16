"""Track 2 Experiment: Leave-One-Style-Out (LOSO) Cross-Domain Generalization.

Supports:
- Applying the winning Track 1 balancing strategy strictly inside each 9-style training fold
- Comparing hand-crafted HOG features (--features hog) vs. frozen pretrained embeddings
  (--features pretrained --backbone convnext_base.fb_in22k_ft_in1k) using the exact same ML classifier
- Caching extracted features (.npz) so multiple strategies can be tested without re-extracting embeddings
- Reporting per-style metrics and overall Mean +/- Std across all 10 unseen styles
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.balancing import apply_balancing_strategy
from src.config import DEFAULT_CONFIG
from src.data_loader import build_manifest, load_pil_images
from src.evaluate import evaluate_predictions
from src.features import extract_hog_batch, extract_hog_single, extract_pretrained_embeddings
from src.models import build_model


def run_track2_loso(
    data_path: str | Path,
    model_name: str = "linear_svc",
    strategy: str = "baseline",
    feature_type: str = "hog",
    backbone: str = "convnext_base.fb_in22k_ft_in1k",
    head_cap: int = DEFAULT_CONFIG.head_undersample_cap,
    tail_target: int = DEFAULT_CONFIG.tail_oversample_target,
    C: float = 1.0,
    alpha: float = 1e-4,
    cache_path: Path | None = None,
    output_csv: Path | None = None,
) -> pd.DataFrame:
    cfg = DEFAULT_CONFIG
    df = build_manifest(data_path, cfg=cfg, filter_min_count=False)
    print(
        f"[Track 2 LOSO] Loaded {len(df)} images across {df['style'].nunique()} styles | "
        f"features={feature_type} | model={model_name} | strategy={strategy}"
    )

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["label"].values)
    styles = df["style"].values

    needs_images = ("augment" in strategy) or (cache_path is None) or (not cache_path.exists())
    images = load_pil_images(data_path, df["member_path"].tolist()) if needs_images else None

    if cache_path is not None and cache_path.exists():
        print(f"[Track 2 LOSO] Loading cached features from {cache_path}")
        X_all = np.load(cache_path)["X"]
    else:
        assert images is not None
        t0 = time.time()
        if feature_type == "hog":
            X_all = extract_hog_batch(images, cfg=cfg)
        elif feature_type == "pretrained":
            X_all = extract_pretrained_embeddings(images, model_name=backbone)
        else:
            raise ValueError(f"Unsupported feature_type: {feature_type}")
        print(f"[Track 2 LOSO] Extracted ({feature_type}) shape: {X_all.shape} ({time.time() - t0:.1f}s)")
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, X=X_all)
            print(f"[Track 2 LOSO] Cached features to {cache_path}")

    if "augment" in strategy and feature_type != "hog":
        raise ValueError(
            "Image-space augmentation inside LOSO currently supports `feature_type='hog'`. "
            "For `pretrained` embeddings, use feature-space strategies (`oversample_smote`, "
            "`class_weight_balanced`, `undersample_style`, `hybrid_style_smote`)."
        )

    logo = LeaveOneGroupOut()
    rows: list[dict[str, object]] = []

    for fold_idx, (train_idx, test_idx) in enumerate(logo.split(X_all, y_all, groups=styles), start=1):
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]
        styles_train = styles[train_idx]

        # Exclude test classes absent from the 9 training styles
        train_classes = np.unique(y_train)
        mask = np.isin(y_test, train_classes)
        X_test, y_test = X_test[mask], y_test[mask]

        test_style = str(styles[test_idx[0]])
        t_start = time.time()

        train_imgs = [images[int(i)] for i in train_idx] if ("augment" in strategy and images is not None) else None
        X_tr, y_tr, use_bal = apply_balancing_strategy(
            strategy=strategy,
            X_train=X_train,
            y_train=y_train,
            styles_train=styles_train,
            head_cap=head_cap,
            tail_target=tail_target,
            random_state=cfg.random_state + fold_idx,
            train_images=train_imgs,
            feature_fn=(lambda im: extract_hog_single(im, cfg=cfg)) if "augment" in strategy else None,
        )

        use_model = (
            f"{model_name}_balanced"
            if (use_bal and model_name in ("linear_svc", "sgd_svm", "logreg", "random_forest"))
            else model_name
        )
        clf = build_model(use_model, random_state=cfg.random_state + fold_idx, C=C, alpha=alpha)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)
        elapsed = time.time() - t_start

        rows.append(
            {
                "test_style": test_style,
                "feature_type": feature_type if feature_type == "hog" else backbone,
                "model": use_model,
                "strategy": strategy,
                "train_samples": len(y_tr),
                "test_samples": len(y_test),
                "accuracy": metrics["overall_acc"],
                "macro_f1": metrics["overall_macro_f1"],
                "weighted_f1": metrics["overall_weighted_f1"],
                "seconds": round(elapsed, 2),
            }
        )
        print(
            f"  [LOSO {test_style}] n_tr={len(y_tr):5d} | n_test={len(y_test):4d} | "
            f"Acc={metrics['overall_acc']:.4f} | MacroF1={metrics['overall_macro_f1']:.4f} | "
            f"WeightedF1={metrics['overall_weighted_f1']:.4f} ({elapsed:.1f}s)"
        )

        # Incremental checkpoint after each style fold
        if output_csv is not None:
            output_csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows).to_csv(output_csv, index=False)

    res_df = pd.DataFrame(rows)
    print(
        f"[Track 2 LOSO] MEAN +/- STD -> "
        f"Acc={res_df['accuracy'].mean():.4f} +/- {res_df['accuracy'].std(ddof=1):.4f} | "
        f"MacroF1={res_df['macro_f1'].mean():.4f} +/- {res_df['macro_f1'].std(ddof=1):.4f} | "
        f"WeightedF1={res_df['weighted_f1'].mean():.4f} +/- {res_df['weighted_f1'].std(ddof=1):.4f}"
    )

    if output_csv is not None:
        print(f"[Track 2 LOSO] Saved results to {output_csv}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 2: LOSO Cross-Style Generalization.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_CONFIG.default_data_path))
    parser.add_argument("--model", type=str, default="linear_svc")
    parser.add_argument("--strategy", type=str, default="baseline")
    parser.add_argument("--features", choices=["hog", "pretrained"], default="hog")
    parser.add_argument("--backbone", type=str, default="convnext_base.fb_in22k_ft_in1k")
    parser.add_argument("--head-cap", type=int, default=DEFAULT_CONFIG.head_undersample_cap)
    parser.add_argument("--tail-target", type=int, default=DEFAULT_CONFIG.tail_oversample_target)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--cache", type=str, default=None)
    parser.add_argument("--out", type=str, default="outputs/track2_loso_results.csv")
    args = parser.parse_args()

    run_track2_loso(
        data_path=args.data,
        model_name=args.model,
        strategy=args.strategy,
        feature_type=args.features,
        backbone=args.backbone,
        head_cap=args.head_cap,
        tail_target=args.tail_target,
        C=args.C,
        alpha=args.alpha,
        cache_path=Path(args.cache) if args.cache else None,
        output_csv=Path(args.out),
    )


if __name__ == "__main__":
    main()
