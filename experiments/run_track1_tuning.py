"""Track 1 Hyperparameter Tuning with Strict Train / Val / Test Separation.

Protocol:
1. Split dataset (456 classes, >=5 images) into 80% Dev and 20% untouched Test (stratified).
2. Split 80% Dev into 75% Train (60% overall) and 25% Val (20% overall) (stratified).
3. Grid-search `head_cap`, `tail_target`, and `C` (or `alpha`) strictly on Val.
4. Refit the single best configuration on full 80% Dev and evaluate ONCE on untouched Test.
"""

from __future__ import annotations

import argparse
import itertools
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

from src.balancing import apply_balancing_strategy
from src.config import DEFAULT_CONFIG
from src.data_loader import build_manifest, load_pil_images
from src.evaluate import evaluate_predictions
from src.features import extract_hog_batch, extract_hog_single
from src.models import build_model


def run_track1_tuning(
    data_path: str | Path,
    model_name: str = "linear_svc",
    strategy: str = "hybrid_style_smote",
    head_caps: list[int] | None = None,
    tail_targets: list[int] | None = None,
    C_values: list[float] | None = None,
    output_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    cfg = DEFAULT_CONFIG
    df = build_manifest(data_path, cfg=cfg, filter_min_count=True)
    encoder = LabelEncoder()
    y_all = encoder.fit_transform(df["label"].values)
    styles_all = df["style"].values

    class_to_bucket: dict[int, str] = {}
    for lbl, bkt in df[["label", "bucket"]].drop_duplicates().itertuples(index=False):
        class_to_bucket[int(encoder.transform([lbl])[0])] = bkt

    print(f"[Tuning] Loaded {len(df)} images across {df['label'].nunique()} classes.")
    images = load_pil_images(data_path, df["member_path"].tolist())
    X_all = extract_hog_batch(images, cfg=cfg)

    # 1. Hold out 20% untouched Test set
    indices = np.arange(len(df))
    dev_idx, test_idx = train_test_split(
        indices, test_size=0.20, random_state=cfg.random_state, stratify=y_all
    )
    # 2. Split 80% Dev into 60% Train / 20% Val (25% of 80% = 20%)
    train_idx, val_idx = train_test_split(
        dev_idx, test_size=0.25, random_state=cfg.random_state, stratify=y_all[dev_idx]
    )
    print(f"[Tuning] Split sizes -> Train: {len(train_idx)} | Val: {len(val_idx)} | Untouched Test: {len(test_idx)}")

    if head_caps is None:
        head_caps = [80, 120, 180]
    if tail_targets is None:
        tail_targets = [15, 25, 35]
    if C_values is None:
        C_values = [0.5, 1.0, 2.0]

    # Collapse unused hyperparameters so we don't repeat identical runs
    uses_head = any(k in strategy for k in ("undersample", "hybrid"))
    uses_tail = any(k in strategy for k in ("oversample", "hybrid"))
    eff_head_caps = head_caps if uses_head else [cfg.head_undersample_cap]
    eff_tail_targets = tail_targets if uses_tail else [cfg.tail_oversample_target]

    X_train, y_train = X_all[train_idx], y_all[train_idx]
    X_val, y_val = X_all[val_idx], y_all[val_idx]
    styles_train = styles_all[train_idx]
    train_imgs = [images[int(i)] for i in train_idx] if "augment" in strategy else None

    val_rows: list[dict[str, object]] = []
    for h_cap, t_tgt, c_val in itertools.product(eff_head_caps, eff_tail_targets, C_values):
        t0 = time.time()
        X_tr, y_tr, use_bal = apply_balancing_strategy(
            strategy=strategy,
            X_train=X_train,
            y_train=y_train,
            styles_train=styles_train,
            head_cap=h_cap,
            tail_target=t_tgt,
            random_state=cfg.random_state,
            train_images=train_imgs,
            feature_fn=(lambda im: extract_hog_single(im, cfg=cfg)) if "augment" in strategy else None,
        )
        use_model = (
            f"{model_name}_balanced"
            if (use_bal and model_name in ("linear_svc", "sgd_svm", "logreg", "random_forest"))
            else model_name
        )
        alpha_val = 1.0 / (c_val * 1e4) if model_name == "sgd_svm" else 1e-4
        clf = build_model(use_model, random_state=cfg.random_state, C=c_val, alpha=alpha_val)
        clf.fit(X_tr, y_tr)
        y_pred = clf.predict(X_val)
        metrics = evaluate_predictions(y_val, y_pred, class_to_bucket=class_to_bucket)

        row = {
            "model": use_model,
            "strategy": strategy,
            "head_cap": h_cap,
            "tail_target": t_tgt,
            "C": c_val,
            "train_samples": len(y_tr),
            **metrics,
            "seconds": round(time.time() - t0, 2),
        }
        val_rows.append(row)
        print(
            f"  [VAL cap={h_cap:3d}, tgt={t_tgt:2d}, C={c_val:4.2f}] "
            f"Acc={metrics['overall_acc']:.4f} | MacroF1={metrics['overall_macro_f1']:.4f} | "
            f"TailF1={metrics['tail_macro_f1']:.4f} ({row['seconds']:.1f}s)"
        )

    val_df = pd.DataFrame(val_rows).sort_values("overall_macro_f1", ascending=False).reset_index(drop=True)
    best = val_df.iloc[0].to_dict()
    print(
        f"\n[Tuning] Best on Val -> head_cap={int(best['head_cap'])}, "
        f"tail_target={int(best['tail_target'])}, C={float(best['C'])} "
        f"(Val MacroF1={best['overall_macro_f1']:.4f})"
    )

    # 3. Refit winner on full 80% Dev and evaluate ONCE on untouched 20% Test
    X_dev, y_dev = X_all[dev_idx], y_all[dev_idx]
    X_test, y_test = X_all[test_idx], y_all[test_idx]
    styles_dev = styles_all[dev_idx]
    dev_imgs = [images[int(i)] for i in dev_idx] if "augment" in strategy else None

    X_dev_res, y_dev_res, use_bal = apply_balancing_strategy(
        strategy=strategy,
        X_train=X_dev,
        y_train=y_dev,
        styles_train=styles_dev,
        head_cap=int(best["head_cap"]),
        tail_target=int(best["tail_target"]),
        random_state=cfg.random_state,
        train_images=dev_imgs,
        feature_fn=(lambda im: extract_hog_single(im, cfg=cfg)) if "augment" in strategy else None,
    )
    use_model = (
        f"{model_name}_balanced"
        if (use_bal and model_name in ("linear_svc", "sgd_svm", "logreg", "random_forest"))
        else model_name
    )
    best_C = float(best["C"])
    best_alpha = 1.0 / (best_C * 1e4) if model_name == "sgd_svm" else 1e-4
    final_clf = build_model(use_model, random_state=cfg.random_state, C=best_C, alpha=best_alpha)
    final_clf.fit(X_dev_res, y_dev_res)
    y_test_pred = final_clf.predict(X_test)
    test_metrics = evaluate_predictions(y_test, y_test_pred, class_to_bucket=class_to_bucket)

    final_result = {
        "model": use_model,
        "strategy": strategy,
        "best_head_cap": int(best["head_cap"]),
        "best_tail_target": int(best["tail_target"]),
        "best_C": best_C,
        "dev_train_samples": len(y_dev_res),
        "test_samples": len(y_test),
        **test_metrics,
    }
    print(
        f"[FINAL UNTOUCHED TEST] Acc={test_metrics['overall_acc']:.4f} | "
        f"MacroF1={test_metrics['overall_macro_f1']:.4f} | "
        f"HeadF1={test_metrics['head_macro_f1']:.4f} | "
        f"MedF1={test_metrics['medium_macro_f1']:.4f} | "
        f"TailF1={test_metrics['tail_macro_f1']:.4f}"
    )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        val_df.to_csv(output_dir / f"tuning_{model_name}_{strategy}_val.csv", index=False)
        pd.DataFrame([final_result]).to_csv(
            output_dir / f"tuning_{model_name}_{strategy}_final_test.csv", index=False
        )

    return val_df, final_result


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 1 Strict Train/Val/Test Hyperparameter Tuning.")
    parser.add_argument("--data", type=str, default=str(DEFAULT_CONFIG.default_data_path))
    parser.add_argument("--model", type=str, default="linear_svc")
    parser.add_argument("--strategy", type=str, default="hybrid_style_smote")
    parser.add_argument("--head-caps", type=int, nargs="+", default=[80, 120, 180])
    parser.add_argument("--tail-targets", type=int, nargs="+", default=[15, 25, 35])
    parser.add_argument("--C-values", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--out-dir", type=str, default="outputs")
    args = parser.parse_args()

    run_track1_tuning(
        data_path=args.data,
        model_name=args.model,
        strategy=args.strategy,
        head_caps=args.head_caps,
        tail_targets=args.tail_targets,
        C_values=args.C_values,
        output_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
