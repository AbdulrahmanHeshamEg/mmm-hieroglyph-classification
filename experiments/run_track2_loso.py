"""Track 2 Experiment: Leave-One-Style-Out (LOSO) Cross-Domain Generalization.

Tests model limits on unseen writing styles using either:
- Hand-crafted HOG features (--features hog)
- Optional frozen pretrained image embeddings (--features pretrained --backbone convnext_base.fb_in22k_ft_in1k)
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

from src.config import DEFAULT_CONFIG
from src.data_loader import build_manifest, load_pil_images
from src.evaluate import evaluate_predictions
from src.features import extract_hog_batch, extract_pretrained_embeddings
from src.models import build_model


def run_track2_loso(
    data_path: str | Path,
    model_name: str = "linear_svc",
    feature_type: str = "hog",
    backbone: str = "convnext_base.fb_in22k_ft_in1k",
    output_csv: Path | None = None,
) -> pd.DataFrame:
    cfg = DEFAULT_CONFIG
    df = build_manifest(data_path, cfg=cfg, filter_min_count=False)
    print(f"[Track 2 LOSO] Loaded {len(df)} images across {df['style'].nunique()} styles.")

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["label"].values)
    styles = df["style"].values

    images = load_pil_images(data_path, df["member_path"].tolist())
    t0 = time.time()
    if feature_type == "hog":
        X_all = extract_hog_batch(images, cfg=cfg)
    elif feature_type == "pretrained":
        X_all = extract_pretrained_embeddings(images, model_name=backbone)
    else:
        raise ValueError(f"Unsupported feature_type: {feature_type}")
    print(f"[Track 2 LOSO] Features ({feature_type}) shape: {X_all.shape} ({time.time() - t0:.1f}s)")

    logo = LeaveOneGroupOut()
    rows: list[dict[str, object]] = []

    for train_idx, test_idx in logo.split(X_all, y_all, groups=styles):
        X_train, y_train = X_all[train_idx], y_all[train_idx]
        X_test, y_test = X_all[test_idx], y_all[test_idx]

        # Exclude test classes absent from the 9 training styles
        train_classes = np.unique(y_train)
        mask = np.isin(y_test, train_classes)
        X_test, y_test = X_test[mask], y_test[mask]

        test_style = str(styles[test_idx[0]])
        t_start = time.time()
        clf = build_model(model_name, random_state=cfg.random_state)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        metrics = evaluate_predictions(y_test, y_pred)
        elapsed = time.time() - t_start

        rows.append(
            {
                "test_style": test_style,
                "feature_type": feature_type,
                "model": model_name,
                "train_samples": len(y_train),
                "test_samples": len(y_test),
                "accuracy": metrics["overall_acc"],
                "macro_f1": metrics["overall_macro_f1"],
                "weighted_f1": metrics["overall_weighted_f1"],
                "seconds": round(elapsed, 2),
            }
        )
        print(
            f"  [LOSO {test_style}] n_test={len(y_test):4d} | "
            f"Acc={metrics['overall_acc']:.4f} | MacroF1={metrics['overall_macro_f1']:.4f} | "
            f"WeightedF1={metrics['overall_weighted_f1']:.4f} ({elapsed:.1f}s)"
        )

    res_df = pd.DataFrame(rows)
    print(
        f"[Track 2 LOSO] MEAN -> Acc={res_df['accuracy'].mean():.4f} | "
        f"MacroF1={res_df['macro_f1'].mean():.4f} | WeightedF1={res_df['weighted_f1'].mean():.4f}"
    )

    if output_csv is not None:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(output_csv, index=False)
        print(f"[Track 2 LOSO] Saved results to {output_csv}")
    return res_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 2: LOSO Cross-Style Generalization.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_CONFIG.default_data_path))
    parser.add_argument("--model", type=str, default="linear_svc")
    parser.add_argument("--features", choices=["hog", "pretrained"], default="hog")
    parser.add_argument("--backbone", type=str, default="convnext_base.fb_in22k_ft_in1k")
    parser.add_argument("--out", type=str, default="outputs/track2_loso_results.csv")
    args = parser.parse_args()

    run_track2_loso(
        data_path=args.data,
        model_name=args.model,
        feature_type=args.features,
        backbone=args.backbone,
        output_csv=Path(args.out),
    )


if __name__ == "__main__":
    main()
