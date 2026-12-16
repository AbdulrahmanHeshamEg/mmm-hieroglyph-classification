// Mansoura Journal for Computer and Information Sciences (MJCIS) Style — Preliminary Research Paper

#set document(
  title: "Evaluating Classical Machine Learning Limits on Long-Tailed, Cross-Style Egyptian Hieroglyph Classification",
  author: "Faculty of Computers and Information, Mansoura University",
)

#set page(
  paper: "a4",
  margin: (top: 2.1cm, bottom: 2.0cm, left: 1.75cm, right: 1.75cm),
  header: context {
    if counter(page).get().first() == 1 {
      align(center)[
        #set text(size: 8pt, fill: rgb("#495057"), style: "italic")
        Preliminary Research Paper — Formatted per Mansoura Journal for Computer and Information Sciences (MJCIS) Style
        #v(-4pt)
        #line(length: 100%, stroke: 0.4pt + rgb("#adb5bd"))
      ]
    } else {
      grid(
        columns: (1fr, auto),
        align(left)[#text(size: 7.5pt, fill: rgb("#495057"), style: "italic")[Evaluating Classical ML Limits on Long-Tailed, Cross-Style Egyptian Hieroglyph Classification]],
        align(right)[#text(size: 7.5pt, fill: rgb("#495057"))[MJCIS Style — Preliminary Draft]]
      )
      v(-4pt)
      line(length: 100%, stroke: 0.4pt + rgb("#ced4da"))
    }
  },
  footer: context [
    #line(length: 100%, stroke: 0.4pt + rgb("#ced4da"))
    #v(-4pt)
    #grid(
      columns: (1fr, auto),
      align(left)[#text(size: 7.5pt, fill: rgb("#6c757d"))[Faculty of Computers and Information, Mansoura University, Egypt]],
      align(right)[#text(size: 7.5pt, fill: rgb("#495057"))[Page #counter(page).display("1 of 1", both: true)]]
    )
  ],
)

#set text(
  font: "Times New Roman",
  size: 9.5pt,
  lang: "en",
  fill: rgb("#111111"),
)

#set par(
  justify: true,
  leading: 0.58em,
  spacing: 0.65em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.65em)
  set text(size: 10.5pt, weight: "bold", fill: rgb("#102a43"))
  block(breakable: false)[
    #if it.numbering != none [#upper(counter(heading).display()) #h(0.4em)]#upper(it.body)
  ]
  v(0.25em)
}
#show heading.where(level: 2): it => {
  v(0.45em)
  set text(size: 9.5pt, weight: "bold", style: "italic", fill: rgb("#1f3b5c"))
  block(breakable: false)[
    #counter(heading).display() #h(0.35em) #it.body
  ]
  v(0.15em)
}

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 8.2pt, fill: rgb("#333333"))
  set par(justify: true, leading: 0.45em)
  it
}

// ---------------- TITLE & AUTHOR HEADER (FULL WIDTH) ----------------
#align(center)[
  #v(0.2em)
  #text(size: 15pt, weight: "bold", fill: rgb("#102a43"))[
    Evaluating Classical Machine Learning Limits on Long-Tailed, Cross-Style Egyptian Hieroglyph Classification
  ]
  #v(0.55em)
  #text(size: 10pt, weight: "bold")[
    [Author 1 Name]#super[1], [Author 2 Name]#super[1], [Author 3 Name]#super[1]
  ]
  #v(0.2em)
  #text(size: 8.8pt, style: "italic", fill: rgb("#343a40"))[
    #super[1]Department of Computer Science / Machine Learning Course Project, Faculty of Computers and Information, Mansoura University, Mansoura, Egypt \
    Corresponding author: [author\@std.mans.edu.eg]
  ]
]

#v(0.5em)

// ---------------- ABSTRACT & KEYWORDS (FULL WIDTH) ----------------
#block(
  width: 100%,
  inset: (x: 10pt, y: 8pt),
  fill: rgb("#f8f9fa"),
  stroke: (top: 1pt + rgb("#102a43"), bottom: 1pt + rgb("#102a43")),
)[
  #text(size: 9.5pt, weight: "bold", fill: rgb("#102a43"))[Abstract — ]
  #text(size: 9pt)[
    Automated classification of ancient Egyptian hieroglyphs poses two compounded challenges: severe long-tailed class imbalance across hundreds of Gardiner signs and substantial stylistic domain shift across diverse writing media, including printed texts, handwritten manuscripts, and weathered stone carvings. Although recent benchmarks rely heavily on fine-tuned deep neural networks, the empirical boundaries of lightweight classical machine learning (ML) pipelines under both long-tailed and unseen-style regimes remain underexplored. This preliminary study presents a structured, leakage-free experimental framework on the Mystic Multisource Monoglyphs (MMM) dataset (16,015 images across 516 Gardiner classes and 10 writing styles). Our methodology is organized into two complementary tracks. In Track 1 (Long-Tail Imbalance), we filter ultra-rare classes (< 5 images) to retain 456 classes (15,880 images), partition them into Head (50+ images, 53 classes), Medium (20–49, 65 classes), and Tail (5–19, 338 classes) buckets, and evaluate strictly train-only balancing strategies—including style-stratified undersampling, SMOTE, hieroglyph-safe image augmentation, hybrid sampling, and cost-sensitive weighting—across classical ML classifiers. Preliminary verification using Histogram of Oriented Gradients (HOG) with linear SVM confirms that overall accuracy obscures rare-class failure: cost-sensitive weighting decreases overall accuracy by 2.05% while boosting Tail F1 by +7.40%, SMOTE raises Tail F1 by +8.13% (0.6491 to 0.7304), and style-stratified undersampling reduces training size by 31% while improving Macro-F1 (+2.74%). In Track 2 (Cross-Style Generalization), we stress-test classical classifiers under a Leave-One-Style-Out (LOSO) protocol and isolate the feature-representation bottleneck by comparing hand-crafted HOG features against frozen pretrained visual embeddings fed into identical classical classifiers. This paper establishes the research formulation, methodology, verified preliminary benchmarks, and validation roadmap for the complete study.
  ]
  #v(0.4em)
  #text(size: 8.8pt, weight: "bold", fill: rgb("#102a43"))[Keywords: ]
  #text(size: 8.8pt, style: "italic")[
    Egyptian Hieroglyph Classification; Long-Tailed Learning; Classical Machine Learning; Class Imbalance; Cross-Style Generalization; Leave-One-Style-Out (LOSO).
  ]
]

#v(0.6em)

// ---------------- TWO-COLUMN MAIN BODY ----------------
#show: rest => columns(2, gutter: 0.55cm, rest)

= Introduction

Digitizing ancient Egyptian hieroglyphs is a foundational step toward computational Egyptology, enabling automated indexing, statistical linguistic analysis, and accessible archival preservation @golyadkin2025mmm. Unlike modern printed scripts, hieroglyphic signs—standardized under the Gardiner sign list—exhibit extreme visual diversity driven by historical period, scribe idiosyncrasy, and physical medium. The same semantic sign may appear as a crisp digital Unicode glyph, an ink-drawn manuscript stroke, or a heavily eroded temple relief.

Recent computer vision research has addressed hieroglyph classification primarily through fine-tuned deep learning architectures @barucci2021hieroglyphs @golyadkin2025mmm. While such models achieve strong performance, they require substantial GPU resources and large fine-tuning budgets. In contrast, classical machine learning (ML) pipelines combining hand-crafted descriptors (such as Histogram of Oriented Gradients, HOG @dalal2005hog) with linear or ensemble classifiers remain attractive for resource-constrained settings, interpretability, and educational benchmarking. Yet the true empirical limits of classical ML on multi-style, long-tailed hieroglyph datasets are frequently misrepresented by two common methodological pitfalls: (1) evaluating exclusively on random in-domain splits where training and test sets share identical writing styles, and (2) reporting overall accuracy alone, which hides systematic failure on rare classes @he2009imbalanced @zhang2023longtail.

To investigate these boundaries systematically, this preliminary study formulates three research questions:
- *RQ1 (Long-Tail Behavior):* How do classical ML classifiers perform across Head, Medium, and Tail Gardiner sign frequencies, and to what extent does overall accuracy mask rare-class degradation?
- *RQ2 (Leakage-Free Balancing):* Among train-only resampling, hieroglyph-safe augmentation, hybrid sampling, and cost-sensitive weighting, which strategy maximizes Tail F1 with minimal loss on Head classes?
- *RQ3 (Cross-Style Bottleneck):* Under Leave-One-Style-Out (LOSO) evaluation on unseen writing styles, is performance collapse caused by the classical classifier itself or by the representational limits of hand-crafted features compared to frozen pretrained visual embeddings?

Our preliminary contributions are fourfold: (1) a three-bucket frequency evaluation protocol (`Head`, `Medium`, `Tail`) on the MMM dataset; (2) a strictly leakage-free balancing pipeline introducing *style-stratified Head undersampling* and *hieroglyph-safe image augmentation*; (3) verified initial benchmarks demonstrating the accuracy-versus-Macro-F1 trade-off; and (4) a controlled two-track roadmap isolating classical classifier limits from feature representation limits.

= Related Work

== Automated Egyptian Hieroglyph Recognition

Early automated recognition systems relied on hand-crafted shape descriptors and retrieval-based classical models. Franken and van Gemert @franken2013hieroglyph introduced the widely used Glyph dataset and combined HOG-style shape descriptors with language-model-assisted retrieval to recognize carved signs from a single monument. Later work shifted toward convolutional neural networks (CNNs); for example, Barucci et al. @barucci2021hieroglyphs proposed deep CNN architectures tailored to segmented hieroglyphs and demonstrated clear gains over earlier hand-crafted pipelines on relatively homogeneous corpora.

More recently, Golyadkin et al. @golyadkin2025mmm introduced the *Mystic Multisource Monoglyphs (MMM)* dataset—spanning 10 distinct writing styles across printed, handwritten, and stone-carved sources—and evaluated near-state-of-the-art fine-tuned backbones (e.g., ConvNeXt, SwinV2, ResNet, and EfficientNet). Their study revealed substantial performance drops under cross-style evaluation, underscoring the severity of domain shift. However, their benchmark focused exclusively on fine-tuned deep neural networks, leaving the systematic evaluation of classical ML pipelines and long-tail resampling strategies on MMM unexplored.

== Long-Tailed Learning and Resampling Pitfalls

Real-world visual recognition datasets naturally follow long-tailed distributions where a few frequent classes dominate the sample count while hundreds of rare classes contain only a handful of examples @zhang2023longtail. Classical remedies fall into three categories @he2009imbalanced: (1) *undersampling* majority classes, (2) *oversampling* minority classes via replication or synthetic interpolation such as SMOTE @chawla2002smote, and (3) *cost-sensitive learning* via inverse-frequency class weights.

A critical methodological hazard in imbalanced learning is *data leakage*: applying oversampling or synthetic generation before train-test splitting places near-duplicate samples across both partitions, producing artificially inflated accuracy @vandewiele2021leakage. Our pipeline enforces strict train-only resampling inside every fold to guarantee unbiased evaluation.

== Cross-Style Generalization and Frozen Probing

When visual models encounter unseen domains, hand-crafted gradient descriptors such as HOG @dalal2005hog are sensitive to surface texture, stone erosion, and background contrast. Self-supervised vision transformers such as DINOv2 @oquab2024dinov2 learn geometry- and structure-aware representations without task-specific fine-tuning. Feeding frozen pretrained embeddings into the *same* classical linear classifiers provides a clean scientific control to separate classifier capacity from feature invariance.

= Dataset and Problem Formulation

== The MMM Dataset Structure

We conduct our study on the Mystic Multisource Monoglyphs (MMM) dataset @golyadkin2025mmm, comprising *16,015* square PNG images across *516* unique Gardiner classes and *10* stylistic sources grouped into three media categories (Table 1). Nine sources are stored in single-channel grayscale (`L`), whereas only `UNC` (synthetic Unicode typography) is stored in 3-channel `RGB`. Image dimensions vary widely (from `5×5` to `273×273` pixels), reflecting diverse source resolutions.

#figure(
  placement: auto,
  caption: [Overview of the 10 writing styles in the MMM dataset @golyadkin2025mmm, grouped by physical medium.],
  table(
    columns: (auto, auto, auto, auto, auto),
    inset: 3.5pt,
    align: (left, left, right, right, center),
    stroke: (x: none, y: 0.4pt + rgb("#adb5bd")),
    fill: (_, row) => if row == 0 { rgb("#e9ecef") } else { none },
    [*Medium*], [*Style*], [*Images*], [*Classes*], [*Mode*],
    [Printed], [`UNC`], [2,755], [515], [`RGB`],
    [Printed], [`MED`], [1,387], [142], [`L`],
    [Printed], [`DEN`], [1,129], [218], [`L`],
    [Handwritten], [`ABD`], [2,934], [242], [`L`],
    [Handwritten], [`SPL`], [1,010], [115], [`L`],
    [Handwritten], [`BIO`], [929], [157], [`L`],
    [Handwritten], [`STH`], [627], [118], [`L`],
    [Physical], [`GLH`], [4,030], [171], [`L`],
    [Physical], [`STN`], [854], [150], [`L`],
    [Physical], [`BAH`], [360], [103], [`L`],
    [*Total*], [*10*], [*16,015*], [*516*], [—],
  ),
)

== Three-Bucket Long-Tail Partitioning

Class frequencies in MMM are heavily skewed: the most frequent signs (`X1`: 1,027 images; `N35`: 1,022) outnumber rare signs by three orders of magnitude, while 60 classes contain fewer than 5 images (including `Y9` with a single image). To enable reliable 5-fold stratified evaluation while preserving 99.16% of the corpus, Track 1 retains the *456* classes with $n >= 5$ images (*15,880* images) and partitions them into three frequency regimes (Fig. 1):
- *Head (`50+` images):* 53 classes (11.6% of classes, dominating total sample volume).
- *Medium (`20–49` images):* 65 classes (14.3% of classes).
- *Tail (`5–19` images):* 338 classes (*74.1%* of all evaluated classes).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig1_dataset_distribution.png", width: 96%),
  caption: [Empirical structure of the MMM dataset: (a) log-scale long-tail frequency curve across all 516 Gardiner classes showing the Head, Medium, Tail, and Excluded regimes; (b) image distribution across the 10 writing styles grouped by physical medium.],
)

= Proposed Methodology

== Preprocessing and Feature Extraction

To remove redundant 3-channel overhead from grayscale sources, all images are unified to single-channel grayscale (`L`), contrast-normalized, and resized to `64×64` pixels. We evaluate three feature representations:
1. *Raw Pixels + PCA (Reference):* Flattened normalized pixel vectors compressed via Principal Component Analysis (95% explained variance).
2. *HOG (Primary Classical Representation):* Histogram of Oriented Gradients @dalal2005hog producing a 1,764-dimensional L2-normalized shape descriptor that captures local stroke orientation while suppressing global illumination shifts.
3. *Frozen Pretrained Embeddings (Track 2 Control):* Single-pass feature extraction from a frozen vision backbone (e.g., DINOv2 @oquab2024dinov2 or ConvNeXt) with *no* fine-tuning, used strictly to isolate feature-extraction limits from classical classifier limits under domain shift.

== Leakage-Free Imbalance Handling (Track 1)

All resampling and augmentation operations are executed *exclusively on training partitions* ($X_"train"$) to prevent data leakage @vandewiele2021leakage. Test folds remain 100% unmodified. We compare five families of balancing strategies:
- *Head Undersampling (`head_cap`):* Capping Head classes using Random Undersampling, Cluster-based selection, and our proposed *Style-Stratified Undersampling*, which downsamples majority classes proportionally across the 10 styles so rare media (such as `BAH`) are never erased by chance.
- *Feature-Space Oversampling (`tail_target`):* Random Oversampling (ROS) and SMOTE @chawla2002smote with adaptive $k$-neighbors for low-count Tail classes.
- *Hieroglyph-Safe Image Augmentation:* Visual oversampling of Tail images using semantically valid perturbations: mild rotation ($plus.minus 10 degree$) with background-matched border fill, small translation ($plus.minus 8\%$), slight scaling (0.90–1.10×), gentle brightness/contrast shifts, and mild erosion/noise. Vertical flips and 90°/180° rotations are strictly forbidden because they alter Gardiner sign identity.
- *Hybrid Sampling:* Combining style-stratified Head undersampling with Tail augmentation or SMOTE.
- *Algorithm-Level Weighting:* Applying inverse-frequency `class_weight="balanced"` directly in the classifier objective without altering training sample counts.

== Classical Classifiers and Evaluation Protocol

We benchmark scalable classical models suitable for 456+ classes: `LinearSVC` (`dual=True`, One-vs-Rest), `SGD` Linear SVM (hinge loss), `Logistic Regression`, `K-Nearest Neighbors` (Cosine and Euclidean+PCA), `Random Forest`, `Decision Tree`, and `Gaussian Naive Bayes`. Note that standard `SVC(kernel="linear")` uses One-vs-One decomposition, requiring $binom(456, 2) = 103,740$ binary classifiers; replacing it with One-vs-Rest `LinearSVC` / `SGD` yields orders-of-magnitude speedups.

Every experiment reports five metrics: *Overall Accuracy*, *Macro-F1*, and bucket-specific *Head F1*, *Medium F1*, and *Tail F1*. The full validation protocol proceeds in two tracks:
- *Track 1 (In-Domain Long-Tail):* 5-Fold Stratified Cross-Validation reporting `Mean ± Std`, paired with a dedicated `Train / Validation / Test` split to tune `head_cap`, `tail_target`, and regularization `C` without touching the held-out test set.
- *Track 2 (Cross-Style Stress Test — LOSO):* Training on 9 styles and testing on the 10th unseen style (evaluating both *Real-Only* and *Real + UNC* regimes), applying the best Track 1 balancing strategy and comparing `HOG` against frozen pretrained embeddings.

= Preliminary Findings and Experimental Roadmap

To verify our pipeline end-to-end before running the full 5-fold cross-validation suite, we conducted a preliminary v1 benchmark on the 456-class MMM split (80/20 stratified, `HOG` 1,764-d features, `SGD` Linear SVM, `head_cap=120`, `tail_target=25`). Table 2 and Fig. 2 summarize the verified baseline-versus-balanced results.

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_track1_preliminary.png", width: 92%),
  caption: [Preliminary Track 1 comparison (`HOG` + `SGD` Linear SVM, train-only balancing). Cost-sensitive weighting and SMOTE substantially raise Macro-F1 and Tail F1 even when Overall Accuracy decreases slightly.],
)

#figure(
  placement: auto,
  caption: [Preliminary Track 1 v1 results (`HOG` + `SGD` Linear SVM, 456 classes, 15,880 images, leakage-free train-only balancing). Best values in *bold*.],
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 3pt,
    align: (left, right, right, right, right, right),
    stroke: (x: none, y: 0.4pt + rgb("#adb5bd")),
    fill: (_, row) => if row == 0 { rgb("#e9ecef") } else { none },
    [*Strategy*], [*Train $N$*], [*Acc*], [*Mac-F1*], [*Head*], [*Tail*],
    [`baseline`], [12,704], [0.7941], [0.6595], [0.7845], [0.6491],
    [`class_weight`], [12,704], [0.7736], [0.7206], [0.7731], [0.7231],
    [`under_style`], [8,750], [0.7903], [0.6869], [0.7858], [0.6807],
    [`over_smote`], [18,793], [*0.8016*], [*0.7210*], [0.7809], [*0.7304*],
    [`over_augment`], [18,793], [0.7960], [0.6826], [0.7770], [0.6788],
    [`hybrid_st_aug`], [14,839], [0.7916], [0.6974], [*0.7909*], [0.6871],
  ),
)

Three key insights already emerge from these preliminary runs:
1. *Accuracy hides long-tail gains:* `class_weight` lowers Overall Accuracy by `-2.05%` yet elevates Macro-F1 by `+6.11%` and Tail F1 by `+7.40%`.
2. *SMOTE vs. Visual Augmentation on HOG:* In feature space, `over_smote` achieves the highest Tail F1 (`0.7304`, `+8.13%` over baseline) and Macro-F1 (`0.7210`), while `hybrid_st_aug` achieves the strongest Head F1 (`0.7909`) and Medium F1 (`0.6744`).
3. *Efficiency of Style-Stratified Undersampling:* `under_style` cuts training samples by *31%* (12,704 to 8,750) while improving Macro-F1 (`+2.74%`) and Tail F1 (`+3.16%`) with negligible accuracy loss. Furthermore, a reference `LinearSVC` baseline on the same split reaches `0.8580` Accuracy and `0.7742` Macro-F1, confirming strong in-domain classical performance.

In contrast, exploratory Leave-One-Style-Out (LOSO) stress tests using `HOG + PCA(0.90) + Linear SVM` revealed severe cross-style collapse: mean accuracy dropped to `59.50%` and mean Macro-F1 fell to `35.17%`, with the sharpest failures on eroded stone reliefs (`BAH`: `35.83%`) and clean digital fonts (`UNC`: `31.03%`). This stark gap between in-domain (`~86%`) and cross-style (`~35%` Macro-F1) performance motivates our upcoming Track 2 ablation comparing `HOG` against frozen pretrained embeddings on identical classical classifiers.

= Conclusion and Future Work

This preliminary paper established a rigorous, leakage-free framework for probing the boundaries of classical ML on long-tailed, multi-style Egyptian hieroglyph classification. Verified initial experiments on MMM confirm that overall accuracy misrepresents rare-class performance and that train-only balancing—particularly SMOTE, cost-sensitive weighting, and style-stratified undersampling—substantially improves Tail F1 (`+3.16%` to `+8.13%`).

In the next phase of this study, we will complete: (1) full 5-Fold Stratified Cross-Validation (`Mean ± Std`) across all classical models with validation-only hyperparameter tuning; (2) Track 2 LOSO evaluation comparing `HOG` against frozen pretrained visual embeddings (`DINOv2` / `ConvNeXt`) under `Real-Only` and `Real + UNC` regimes; and (3) per-sign confusion analysis on visually similar Gardiner pairs.

#heading(level: 1, numbering: none)[Declaration of AI-Assisted Technologies]

During the preparation of this preliminary manuscript, AI-assisted research and writing tools (Semantic Scholar, Consensus, Paperpal, and conversational LLMs) were used strictly for literature discovery, structural organization, and language editing. All experimental pipelines, code verification, quantitative results, and scientific interpretations were reviewed and verified by the authors, who take full responsibility for the content of this work.

#show bibliography: set heading(numbering: none)
#bibliography("references.bib", style: "ieee", title: "References")
