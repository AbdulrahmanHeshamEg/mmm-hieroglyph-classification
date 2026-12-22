"""Track 1 Experiment: 5-Fold Stratified CV for 3-Bucket Imbalance Handling (Mean +/- Std).

Evaluates Head (50+), Medium (20-49), and Tail (5-19) performance across 5 stratified folds
so rare classes (e.g., 5 images) are tested on every image across folds rather than 1 image.
All resampling/augmentation runs strictly inside each training fold (zero leakage).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.balancing import apply_balancing_strategy
from src.config import DEFAULT_CONFIG
from src.data_loader import build_manifest, load_pil_images
from src.evaluate import evaluate_predictions
from src.features import extract_hog_batch, extract_hog_single
from src.models import build_model

METRIC_COLS = [
    "overall_acc",
    "overall_macro_f1",
    "overall_weighted_f1",
    "head_macro_f1",
    "medium_macro_f1",
    "tail_macro_f1",
]


def _format_mean_std(series: pd.Series) -> str:
    return f"{series.mean():.4f} +/- {series.std(ddof=1):.4f}"


def run_track1_cv(
    data_path: str | Path,
    model_name: str = "linear_svc",
    strategies: list[str] | None = None,
    n_splits: int = 5,
    head_cap: int = DEFAULT_CONFIG.head_undersample_cap,
    tail_target: int = DEFAULT_CONFIG.tail_oversample_target,
    C: float = 1.0,
    alpha: float = 1e-4,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run n-fold Stratified CV across balancing strategies and return (summary_df, folds_df)."""
    cfg = DEFAULT_CONFIG
    df = build_manifest(data_path, cfg=cfg, filter_min_count=True)
    print(f"[Track 1 | {n_splits}-Fold CV] Loaded {len(df)} images across {df['label'].nunique()} classes.")
    print("[Track 1] Bucket class counts:", df.groupby("bucket")["label"].nunique().to_dict())

    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["label"].values)
    styles_all = df["style"].values

    class_to_bucket: dict[int, str] = {}
    for lbl, bkt in df[["label", "bucket"]].drop_duplicates().itertuples(index=False):
        class_to_bucket[int(encoder.transform([lbl])[0])] = bkt

    print("[Track 1] Loading images and extracting HOG features...")
    t0 = time.time()
    images = load_pil_images(data_path, df["member_path"].tolist())
    X_all = extract_hog_batch(images, cfg=cfg)
    print(f"[Track 1] HOG shape: {X_all.shape} ({time.time() - t0:.1f}s)")

    if strategies is None:
        strategies = [
            "baseline",
            "class_weight_balanced",
            "undersample_random",
            "undersample_style",
            "oversample_random",
            "oversample_smote",
            "oversample_augment",
            "hybrid_style_smote",
            "hybrid_style_augment",
        ]

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=cfg.random_state)
    splits = list(skf.split(X_all, y_all))

    fold_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for strat in strategies:
        strat_rows: list[dict[str, object]] = []
        t_strat = time.time()

        for fold_idx, (train_idx, val_idx) in enumerate(splits, start=1):
            X_train, X_val = X_all[train_idx], X_all[val_idx]
            y_train, y_val = y_all[train_idx], y_all[val_idx]
            styles_train = styles_all[train_idx]
            train_imgs = (
                [images[int(i)] for i in train_idx]
                if "augment" in strat
                else None
            )

            X_tr, y_tr, use_bal = apply_balancing_strategy(
                strategy=strat,
                X_train=X_train,
                y_train=y_train,
                styles_train=styles_train,
                head_cap=head_cap,
                tail_target=tail_target,
                random_state=cfg.random_state + fold_idx,
                train_images=train_imgs,
                feature_fn=(lambda im: extract_hog_single(im, cfg=cfg)) if "augment" in strat else None,
            )

            use_model = (
                f"{model_name}_balanced"
                if (use_bal and model_name in ("linear_svc", "sgd_svm", "logreg", "random_forest"))
                else model_name
            )
            clf = build_model(use_model, random_state=cfg.random_state + fold_idx, C=C, alpha=alpha)
            clf.fit(X_tr, y_tr)
            y_pred = clf.predict(X_val)
            metrics = evaluate_predictions(y_val, y_pred, class_to_bucket=class_to_bucket)

            row = {
                "model": use_model,
                "strategy": strat,
                "fold": fold_idx,
                "train_samples": len(y_tr),
                "val_samples": len(y_val),
                **metrics,
            }
            fold_rows.append(row)
            strat_rows.append(row)

        sdf = pd.DataFrame(strat_rows)
        elapsed = time.time() - t_strat
        summary: dict[str, object] = {
            "model": strat_rows[0]["model"],
            "strategy": strat,
            "n_folds": n_splits,
            "avg_train_samples": int(round(sdf["train_samples"].mean())),
        }
        for col in METRIC_COLS:
            summary[f"{col}_mean"] = float(sdf[col].mean())
            summary[f"{col}_std"] = float(sdf[col].std(ddof=1)) if n_splits > 1 else 0.0
            summary[f"{col}_fmt"] = _format_mean_std(sdf[col]) if n_splits > 1 else f"{sdf[col].mean():.4f}"
        summary["total_seconds"] = round(elapsed, 2)
        summary_rows.append(summary)

        print(
            f"  [{strat:22s}] Acc={summary['overall_acc_fmt']} | "
            f"MacroF1={summary['overall_macro_f1_fmt']} | "
            f"HeadF1={summary['head_macro_f1_fmt']} | "
            f"MedF1={summary['medium_macro_f1_fmt']} | "
            f"TailF1={summary['tail_macro_f1_fmt']} ({elapsed:.1f}s)"
        )

        # Incremental checkpoint after every strategy so progress is never lost
        if output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(fold_rows).to_csv(
                output_dir / f"track1_{model_name}_{n_splits}fold_details.csv", index=False
            )
            pd.DataFrame(summary_rows).to_csv(
                output_dir / f"track1_{model_name}_{n_splits}fold_summary.csv", index=False
            )

    folds_df = pd.DataFrame(fold_rows)
    summary_df = pd.DataFrame(summary_rows)

    if output_dir is not None:
        print(f"[Track 1] Saved fold details to {output_dir / f'track1_{model_name}_{n_splits}fold_details.csv'}")
        print(f"[Track 1] Saved Mean +/- Std summary to {output_dir / f'track1_{model_name}_{n_splits}fold_summary.csv'}")

    return summary_df, folds_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 1: 5-Fold Stratified CV Imbalance Study.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_CONFIG.default_data_path))
    parser.add_argument("--model", type=str, default="linear_svc")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--head-cap", type=int, default=DEFAULT_CONFIG.head_undersample_cap)
    parser.add_argument("--tail-target", type=int, default=DEFAULT_CONFIG.tail_oversample_target)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    run_track1_cv(
        data_path=args.data,
        model_name=args.model,
        strategies=args.strategies,
        n_splits=args.folds,
        head_cap=args.head_cap,
        tail_target=args.tail_target,
        C=args.C,
        alpha=args.alpha,
        output_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
