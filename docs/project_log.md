# Project Log

This document records how the project evolved from initial exploration to the final paper, including key technical decisions, rejected shortcuts, execution milestones, and AI tool usage.

## 1. Project Evolution & Direction

The project started with a review of the Mystic Multisource Monoglyphs (MMM) paper (Golyadkin et al., 2025) and an audit of two initial exploratory notebooks. The first notebook flattened raw RGB pixels, applied PCA, and tested KNN, Linear SVM, and Gaussian Naive Bayes on a single random split. The second extracted HOG features, tested Linear SVM, Decision Tree, and Random Forest, and ran exploratory Leave-One-Style-Out (LOSO) checks.

Reviewing those early notebooks surfaced three structural problems:
- Random train-test splits mixed the same writing styles into both training and test sets, making in-domain scores look artificially high (~87%) compared to unseen-style generalization (~35% Macro-F1).
- Reporting overall Accuracy alone masked poor performance on rare Gardiner signs across 456 to 516 classes.
- Early scripts mixed preprocessing assumptions (converting grayscale folders to RGB) and had evaluation inconsistencies across experiments.

Based on this audit, we defined a focused two-track classical machine learning study:
- **Track 1 (In-Domain Long-Tail Imbalance):** Retained the 456 classes with at least 5 images (15,880 images, 99.16% of MMM) and grouped them into three frequency tiers: Head (50+ images, 53 classes), Medium (20 to 49 images, 65 classes), and Tail (5 to 19 images, 338 classes). Evaluated train-only undersampling, oversampling, hieroglyph-safe augmentation, hybrid sampling, and class weighting under 5-fold stratified cross-validation (`Mean +/- Std`), paired with a separate `60 / 20 / 20` (`Train / Val / Test`) hyperparameter tuning pipeline.
- **Track 2 (Cross-Style Generalization via LOSO):** Evaluated all 10 writing styles across the full 16,015 images by training on 9 styles and testing on the held-out 10th style. Compared hand-crafted `HOG` features against frozen pretrained `ConvNeXt-B` and `DINOv2` embeddings using the exact same `LinearSVC` classifier to separate feature representation limits from classifier limits.

## 2. Key Technical Decisions & Rejected Shortcuts

- **Did not chase SOTA deep learning or generative synthesis (SDXL / ControlNet):** The original MMM paper already benchmarked fine-tuned deep backbones and diffusion-based synthesis. Our goal was to measure where classical ML works and where it breaks down, not to replicate a heavy GPU fine-tuning study.
- **Rejected single random splits and Accuracy-only reporting:** On a single 80/20 split, a 5-image Tail class is judged on one test sample, and overall Accuracy is dominated by the 53 Head classes. We moved Track 1 to 5-fold stratified CV (`Mean +/- Std`) and tracked Overall Accuracy, Macro-F1, Head F1, Medium F1, and Tail F1 separately in every run.
- **Rejected converting grayscale inputs to 3-channel RGB:** Nine of the ten MMM folders are 8-bit grayscale (`L`), and only `UNC` is `RGB`. Converting all images to RGB tripled raw feature dimensions on 90% of the dataset without adding visual information. We unified all inputs to single-channel grayscale with per-image autocontrast.
- **Rejected standard One-vs-One `SVC`:** With 456 classes, One-vs-One `SVC` fits 103,740 binary classifiers internally, making 5-fold CV and tuning impractical. We switched to One-vs-Rest `LinearSVC` (`dual=True`) on L2-normalized features, with multi-core `SGDClassifier` as a fast linear reference.
- **Rejected orientation-breaking image augmentations:** Vertical flips, 90/180-degree rotations, and horizontal flips can corrupt Gardiner sign identity or reading direction. Tail augmentation was restricted to mild rotations (`+/- 10 deg`) with median-border fill, small shifts (`+/- 8%`), slight scaling (`0.90-1.10x`), brightness/contrast jitter, and light blur/noise, applied strictly inside each training fold to prevent data leakage.
- **Rejected replacing `LinearSVC` with a PyTorch GPU surrogate:** When `LinearSVC` proved CPU-bound across 456 classes on Colab, we declined to swap it for a PyTorch GPU linear approximation. Keeping true `scikit-learn` `LinearSVC` preserved methodological consistency across the classical ML benchmark, while other model families ran in parallel locally.

## 3. Execution Milestones

### v1: Modular Pipeline & Initial Verification
- Organized the codebase into reusable modules (`src/config.py`, `src/data_loader.py`, `src/augmentation.py`, `src/features.py`, `src/balancing.py`, `src/models.py`, `src/evaluate.py`) and experiment runners under `experiments/`.
- Built a direct `.zip` manifest reader and a vectorized pure-NumPy HOG fallback so experiments run identically with or without `scikit-image`.
- Verified the train-only resampling pipeline on `HOG + SGD-SVM`, confirming that class weighting and SMOTE lift Tail F1 even when overall Accuracy dips slightly.

### v2: 5-Fold Stratified CV, Strict Tuning & LOSO Caching
- Upgraded `experiments/run_track1_imbalance.py` from a single split to 5-fold stratified CV reporting `Mean +/- Std` across all buckets.
- Added `experiments/run_track1_tuning.py` to grid-search `head_cap`, `tail_target`, and `C` strictly on validation (20%) while holding out an untouched final test split (20%).
- Unified all resampling methods behind `apply_balancing_strategy` and extended `experiments/run_track2_loso.py` to support train-only balancing and `.npz` feature caching.

### Colab Pro & Parallel Local Execution
- Published `MMM.zip` as a GitHub Release (`v0.1`) so the Colab notebook (`notebooks/MMM_Hieroglyph_ML_Experiments.ipynb`) downloads the dataset automatically without manual uploads.
- Added incremental CSV checkpointing after every strategy and LOSO fold, persisting outputs and cached embeddings directly to Google Drive so long runs on the Colab Pro NVIDIA L4 runtime survived disconnects.
- Completed Track 2 LOSO on Colab Pro comparing `HOG`, frozen `ConvNeXt-B`, and frozen `DINOv2` under `LinearSVC`, alongside `LinearSVC` 5-fold CV runs.
- In parallel, ran 5-fold stratified CV and LOSO locally for `KNN Cosine`, `GaussianNB`, `RandomForest`, and `DecisionTree`.
- All verified numerical tables are consolidated in `docs/results.md`.

### Final Paper, Presentation & Repository Hygiene
- Removed hardcoded local paths and temporary build scripts, kept internal notes gitignored under `.agent_notes/`, and squashed the git history into clean commits.
- Compiled the final Typst paper (`paper/Classical_ML_Egyptian_Hieroglyph_Classification.pdf`) with updated Track 1 and Track 2 figures, and added the final slides (`presentation/MMM_Hieroglyph_ML_Presentation.pptx`).

## 4. AI Utilization & Key Steering Prompts

AI tools were used as research and engineering aids under direct author supervision:
- **Antigravity & Gemini:** Code structuring, experiment execution scripts, Colab automation, debugging, and documentation drafting.
- **Semantic Scholar & Consensus:** Literature search and citation verification.
- **Paperpal:** Grammar and academic phrasing review for the paper.

Key human steering directions that shaped the final outcome:
1. Focusing the study on the boundaries of classical ML rather than competing with fine-tuned SOTA vision models.
2. Designing the three-tier frequency split (Head, Medium, Tail) and restricting rare-class image augmentation to angle, shift, lighting, and noise transforms that preserve sign meaning.
3. Enforcing 5-fold stratified CV (`Mean +/- Std`) and strict `Train / Val / Test` separation so tuning never touched the test split.
4. Keeping `LinearSVC` as the exact linear benchmark on Colab Pro while running the remaining classical model families in parallel locally.
5. Enforcing repository hygiene by separating public documentation from internal tracking notes and removing local paths, helper scripts, and noisy commit history.
