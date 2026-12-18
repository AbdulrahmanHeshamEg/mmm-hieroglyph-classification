// Mansoura Journal for Computer and Information Sciences (MJCIS) Style — Preliminary Draft

#set document(
  title: "Classical Machine Learning for Egyptian Hieroglyph Classification Across Diverse Writing Styles",
  author: ("Abdulrahman Ehab", "Abdulrahman Hesham", "Bishoy Nabil"),
)

#set page(
  paper: "a4",
  margin: (top: 2.0cm, bottom: 2.0cm, left: 1.8cm, right: 1.8cm),
  header: context {
    if counter(page).get().first() > 1 {
      grid(
        columns: (1fr, auto),
        align(left)[#text(size: 8pt, style: "italic")[Classical Machine Learning for Egyptian Hieroglyph Classification Across Diverse Writing Styles]],
        align(right)[#text(size: 8pt)[#counter(page).display()]]
      )
      v(-5pt)
      line(length: 100%, stroke: 0.4pt + black)
    }
  },
  footer: context {
    if counter(page).get().first() == 1 {
      align(center)[#text(size: 8pt)[1]]
    }
  },
)

#set text(
  font: "Times New Roman",
  size: 9.5pt,
  lang: "en",
  fill: black,
)

#set par(
  justify: true,
  leading: 0.55em,
  spacing: 0.6em,
)

#set heading(numbering: "1.1")
#show heading.where(level: 1): it => {
  v(0.65em)
  set text(size: 10pt, weight: "bold", fill: black)
  block(breakable: false)[
    #if it.numbering != none [#counter(heading).display(). #h(0.25em)]#upper(it.body)
  ]
  v(0.2em)
}
#show heading.where(level: 2): it => {
  v(0.4em)
  set text(size: 9.5pt, weight: "bold", style: "italic", fill: black)
  block(breakable: false)[
    #counter(heading).display() #h(0.25em) #it.body
  ]
  v(0.15em)
}

#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: it => {
  set text(size: 8.3pt, fill: black)
  set par(justify: true, leading: 0.45em)
  it
}

// ---------------- TITLE & EQUAL AUTHORS ----------------
#align(center)[
  #text(size: 14.5pt, weight: "bold")[
    Classical Machine Learning for Egyptian Hieroglyph \
    Classification Across Diverse Writing Styles
  ]
  #v(0.55em)
  #text(size: 10pt)[
    Abdulrahman Ehab#super[\*], Abdulrahman Hesham#super[\*], Bishoy Nabil#super[\*]
  ]
  #v(0.2em)
  #text(size: 8.8pt, style: "italic")[
    Faculty of Computers and Information, Mansoura University, Mansoura, Egypt
  ]
]

#v(0.45em)
#line(length: 100%, stroke: 0.5pt + black)
#v(0.35em)

// ---------------- ABSTRACT & KEYWORDS (SHORT, CLEAR, HIGH-LEVEL) ----------------
#text(size: 9pt)[
  *Abstract.* Egyptian hieroglyph recognition is normally evaluated with fine-tuned deep neural networks, leaving the practical limits of classical machine learning largely unmeasured. Using the multi-style MMM dataset (16,015 images, 516 Gardiner classes, 10 writing styles), we evaluate classical classifiers under both severe long-tail imbalance (Track 1: 5-fold stratified CV across Head, Medium, and Tail tiers) and unseen writing styles (Track 2: 10-style Leave-One-Style-Out). In-domain, `1-NN Cosine` (`0.8690` Acc, `0.8024` Macro-F1) and `LinearSVC` (`0.8520` Acc) lead on HOG features, while train-only SMOTE lifts rare-class Tail F1 by up to `+9.77%` on Random Forest and `+8.13%` on SGD-SVM without test leakage. Across unseen styles, replacing HOG with frozen pretrained embeddings (`ConvNeXt-B`, `DINOv2`) under the exact same `LinearSVC` raises mean LOSO accuracy from `57.87%` to `63.00%` and Macro-F1 from `32.78%` to `38.14%`, yet eroded stone (`BAH`) and digital renders (`UNC`) remain near `28–34%`, pinpointing the boundary of classical ML without domain-specific fine-tuning.
]

#v(0.35em)
#text(size: 8.8pt)[
  *Keywords:* #emph[Egyptian Hieroglyph Classification; Long-Tailed Learning; Classical Machine Learning; Class Imbalance; Cross-Style Generalization; Leave-One-Style-Out (LOSO).]
]

#v(0.35em)
#line(length: 100%, stroke: 0.5pt + black)
#v(0.55em)

// ---------------- TWO-COLUMN MAIN BODY ----------------
#show: rest => columns(2, gutter: 0.55cm, rest)

= Introduction

Digitizing ancient Egyptian hieroglyphs supports computational Egyptology, text indexing, and cultural preservation @golyadkin2025mmm. Unlike printed modern alphabets, Gardiner signs vary sharply across time periods, scribes, and physical surfaces. One sign can appear as a clean digital glyph, an ink stroke on paper, or a worn relief carved in stone.

Most recent work treats hieroglyph recognition with fine-tuned deep neural networks @barucci2021hieroglyphs @golyadkin2025mmm. Those models perform well but require heavy GPU training. Classical pipelines based on hand-crafted features like Histogram of Oriented Gradients (HOG) @dalal2005hog and linear or tree-based classifiers remain lightweight and easy to inspect. However, classical results on multi-style datasets are often misleading for two reasons: random train-test splits mix the same writing styles into both sets, and overall accuracy hides poor performance on rare signs @he2009imbalanced @zhang2023longtail.

This preliminary study addresses three direct questions:
- *RQ1:* How do classical classifiers behave across Head, Medium, and Tail sign frequencies, and how much does overall accuracy mask Tail errors?
- *RQ2:* Which train-only balancing method best lifts Tail F1 with the least drop on Head classes?
- *RQ3:* Under unseen writing styles (LOSO), is the drop caused by the classical classifier or by HOG features compared to frozen pretrained embeddings?

We contribute a three-tier frequency evaluation protocol on MMM, a leakage-free balancing pipeline with style-stratified undersampling and hieroglyph-safe augmentation, verified baseline benchmarks, and a two-track plan for full cross-style testing.

= Related Work

== Egyptian Hieroglyph Classification

Early recognition systems paired hand-crafted shape features with retrieval or classical classifiers. Franken and van Gemert @franken2013hieroglyph built the Glyph dataset from a single monument and combined HOG-like descriptors with language-model context. Later studies adopted convolutional neural networks; Barucci et al. @barucci2021hieroglyphs trained dedicated CNNs on segmented glyphs and outperformed earlier classical pipelines on relatively uniform data.

Golyadkin et al. @golyadkin2025mmm introduced the Mystic Multisource Monoglyphs (MMM) dataset covering 10 writing styles across printed, handwritten, and stone-carved sources. They benchmarked fine-tuned backbones (ConvNeXt, SwinV2, ResNet, EfficientNet) and showed sharp accuracy drops on unseen styles. Because their study focused only on fine-tuned deep networks, the behavior of classical ML and long-tail resampling on MMM remains open.

== Class Imbalance and Data Leakage

Visual datasets in the wild follow long-tailed distributions where a few frequent classes dominate while most classes have very few images @zhang2023longtail. Standard ML remedies include majority undersampling, minority oversampling such as SMOTE @chawla2002smote, and cost-sensitive class weights @he2009imbalanced. A frequent mistake is applying oversampling before splitting the data, which leaks near-duplicate samples into the test set and produces inflated scores @vandewiele2021leakage. Every resampling step in our pipeline runs strictly on the training split.

== Domain Shift and Frozen Features

Hand-crafted gradient features like HOG @dalal2005hog are sensitive to stone noise, background texture, and contrast changes across media. Self-supervised vision models such as DINOv2 @oquab2024dinov2 capture shape structure without task fine-tuning. Passing frozen embeddings into the same classical classifiers lets us test whether cross-style failure comes from the features or the classifier.

= Dataset and Problem Setup

The MMM dataset @golyadkin2025mmm contains 16,015 square PNG images across 516 Gardiner classes and 10 writing styles (Table 1). Nine styles are grayscale (`L`), while `UNC` (digital Unicode glyphs) is stored in `RGB`. Image sizes range from `5×5` to `273×273` pixels.

#figure(
  placement: auto,
  caption: [Summary of the 10 writing styles in MMM @golyadkin2025mmm.],
  table(
    columns: (auto, auto, auto, auto, auto),
    inset: 3.2pt,
    align: (left, left, right, right, center),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Medium*], [*Style*], [*Images*], [*Classes*], [*Mode*],
    table.hline(stroke: 0.5pt),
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
    table.hline(stroke: 0.5pt),
    [*Total*], [*10*], [*16,015*], [*516*], [—],
    table.hline(stroke: 0.8pt),
  ),
)

Class counts are heavily skewed: `X1` (1,027 images) and `N35` (1,022) dominate, while 60 classes have fewer than 5 images (including `Y9` with 1 image). To support 5-fold stratified evaluation while keeping 99.16% of the dataset, Track 1 keeps the 456 classes with $n >= 5$ images (15,880 images) and splits them into three tiers (Fig. 1):
- *Head (50+ images):* 53 classes (11.6% of classes).
- *Medium (20–49 images):* 65 classes (14.3% of classes).
- *Tail (5–19 images):* 338 classes (74.1% of classes).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig1_dataset_distribution.png", width: 94%),
  caption: [MMM dataset structure: (a) log-scale class frequency curve across all 516 signs with Head, Medium, Tail, and Excluded regions; (b) image counts across the 10 writing styles.],
)

= Methodology

== Preprocessing and Features

All images are converted to single-channel grayscale (`L`), contrast-normalized, and resized to `64×64`. Unifying to grayscale avoids tripling feature size on the nine grayscale folders. We consider three representations:
1. *Raw Pixels + PCA:* Flattened pixels compressed to 95% variance as a simple reference.
2. *HOG:* 1,764-dimensional L2-normalized gradient descriptors @dalal2005hog capturing local stroke angles.
3. *Frozen Pretrained Embeddings (Track 2):* Single-pass features from a frozen backbone (DINOv2 @oquab2024dinov2 or ConvNeXt) with no fine-tuning, used only as a controlled feature comparison.

== Train-Only Imbalance Strategies (Track 1)

Every balancing method runs strictly on $X_"train"$ while test data stays untouched @vandewiele2021leakage:
- *Head Undersampling:* Random, cluster-based, and *style-stratified undersampling*, which caps Head classes proportionally across styles so smaller media like `BAH` are not dropped by chance.
- *Feature Oversampling:* Random oversampling and SMOTE @chawla2002smote with adaptive $k$-neighbors for small Tail classes.
- *Hieroglyph-Safe Augmentation:* Mild rotation ($plus.minus 10 degree$) with background-matched fill, small shifts ($plus.minus 8\%$), scaling (0.90–1.10×), and light brightness/noise changes. Vertical flips and 90°/180° rotations are disallowed because they change sign meaning.
- *Hybrid and Class Weights:* Combining style-stratified undersampling with Tail augmentation/SMOTE, or setting `class_weight="balanced"` directly in the model.

== Classifiers and Validation Plan

We test classical models that scale cleanly to 456 classes: `LinearSVC` (One-vs-Rest), `SGD` Linear SVM, `Logistic Regression`, `KNN` (Cosine and PCA-Euclidean), `Random Forest`, `Decision Tree`, and `Gaussian Naive Bayes`. Using One-vs-Rest `LinearSVC` avoids the $binom(456, 2) = 103,740$ binary pairs built internally by standard One-vs-One `SVC`.

We report five metrics in all runs: Overall Accuracy, Macro-F1, Head F1, Medium F1, and Tail F1. The full study runs two tracks:
- *Track 1 (In-Domain Long-Tail):* 5-Fold Stratified CV (`Mean ± Std`), plus a separate `Train / Val / Test` split to tune `head_cap`, `tail_target`, and `C` without touching the test set.
- *Track 2 (Cross-Style LOSO):* Training on 9 styles and testing on the held-out 10th style (`Real-Only` vs. `Real + UNC`), comparing `HOG` against frozen embeddings on the same classical models.

= Experimental Results

== Track 1: In-Domain Long-Tail Evaluation (5-Fold CV)

Table 2 summarizes 5-fold stratified cross-validation (`Mean ± Std`) across five classical model families on HOG (`1,764`-dim) features covering all 456 classes with $n >= 5$ images (15,880 total), alongside the best train-only balancing strategies. Fig. 2 illustrates how train-only balancing shifts Overall Accuracy, Macro-F1, and Tail F1 on Random Forest (5-fold CV) and SGD Linear SVM (80/20 stratified split).

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_track1_preliminary.png", width: 94%),
  caption: [Track 1 train-only balancing impact on HOG features: (a) Random Forest (5-fold CV), where SMOTE lifts Tail F1 by +9.77% and style-stratified undersampling raises Accuracy by +2.06% with 31% fewer samples; (b) SGD Linear SVM (80/20 split), where SMOTE and class weighting lift Tail F1 by +8.13% and +7.40%.],
)

#figure(
  placement: top,
  scope: "parent",
  caption: [Track 1A 5-fold stratified CV results (`HOG`, 456 classes, `Mean ± Std`). Best overall values in *bold*.],
  table(
    columns: (auto, auto, auto, auto, auto, auto, auto),
    inset: 3pt,
    align: (left, left, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Model*], [*Strategy*], [*Acc*], [*Mac-F1*], [*Head*], [*Med*], [*Tail*],
    table.hline(stroke: 0.5pt),
    [`knn_cosine`], [`baseline`], [*0.8690 ± .003*], [*0.8024 ± .007*], [*0.8567*], [*0.7737*], [*0.7994*],
    [`knn_cosine`], [`over_smote`], [0.8580 ± .003], [0.7950 ± .011], [0.8581], [0.7474], [0.7943],
    [`linear_svc`], [`baseline`], [0.8520 ± .003], [0.7652 ± .016], [0.8294], [0.7019], [0.7673],
    [`linear_svc`], [`class_weight`], [0.8522 ± .004], [0.7761 ± .013], [0.8449], [0.7511], [0.7701],
    [`linear_svc`], [`under_rand`], [0.8528 ± .003], [0.7760 ± .016], [0.8281], [0.7239], [0.7778],
    [`gaussian_nb`], [`baseline`], [0.7799 ± .005], [0.6952 ± .019], [0.7615], [0.6612], [0.6914],
    [`rand_forest`], [`baseline`], [0.7754 ± .003], [0.6314 ± .018], [0.7680], [0.5687], [0.6221],
    [`rand_forest`], [`class_weight`], [0.4828 ± .014], [0.4312 ± .021], [0.4932], [0.3077], [0.4452],
    [`rand_forest`], [`under_style`], [0.7960 ± .006], [0.6732 ± .016], [0.7641], [0.6354], [0.6662],
    [`rand_forest`], [`over_smote`], [0.7870 ± .003], [0.7013 ± .013], [0.7719], [0.5478], [0.7198],
    [`dec_tree`], [`baseline`], [0.4542 ± .006], [0.1514 ± .004], [0.4521], [0.1923], [0.0965],
    table.hline(stroke: 0.8pt),
  ),
)

Four consistent findings answer RQ1 and RQ2:
1. *Classifier sensitivity to imbalance differs sharply:* Non-parametric `knn_cosine` (`1-NN`) is naturally robust in-domain (`0.8690` Acc, `0.7994` Tail F1) because nearest-neighbor lookup is unaffected by majority counts. By contrast, parametric linear and tree ensembles (`SGD-SVM`, `Random Forest`) suffer large Head–Tail gaps until rebalanced.
2. *SMOTE produces the largest Tail F1 gains:* On 5-fold `Random Forest`, `over_smote` lifts Tail F1 by `+9.77%` (`0.6221` → `0.7198`) and Macro-F1 by `+6.99%` (`0.6314` → `0.7013`). On `SGD-SVM`, `over_smote` raises Tail F1 by `+8.13%` (`0.6491` → `0.7304`) while improving overall accuracy (`0.8016`).
3. *Style-stratified undersampling improves both speed and accuracy:* On `Random Forest`, `under_style` cuts training samples by 31% (`12,704` → `8,749`) while lifting Accuracy by `+2.06%` (`0.7960`) and Macro-F1 by `+4.18%`.
4. *Class weighting can help linear models but hurt deep trees:* `class_weight="balanced"` lifts `LinearSVC` Medium F1 by `+4.92%` (`0.7019` → `0.7511`) and `SGD-SVM` Tail F1 by `+7.40%`, but `balanced_subsample` severely degrades 456-class `Random Forest` (`0.4828` Acc).

== Track 2: Cross-Style Generalization (10-Style LOSO)

To answer RQ3, Table 3 and Fig. 3 compare five Track 2 pipelines across all 10 unseen writing styles (16,015 images), including an apples-to-apples comparison on the exact same `LinearSVC` (`C=1.0`) classifier using hand-crafted `HOG` (`1,764`-dim) versus frozen pretrained `ConvNeXt-B` (`1,024`-dim) and `DINOv2` (`768`-dim) embeddings with zero fine-tuning.

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig3_track2_loso.png", width: 94%),
  caption: [Track 2 (LOSO) per-style accuracy across all 10 unseen writing styles under the exact same `LinearSVC` classifier, comparing hand-crafted `HOG` against frozen `ConvNeXt-B` and `DINOv2` embeddings.],
)

#figure(
  placement: top,
  scope: "parent",
  caption: [Track 2 Leave-One-Style-Out (`LOSO`) results across all 10 unseen styles (`Acc / Macro-F1`). Best per-row values in *bold*.],
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 2.8pt,
    align: (left, center, center, center, center, center),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Style*], [`HOG`+`KNN`], [`HOG`+`GNB`], [`HOG`+`LSVC`], [`ConvNeXt`+`LSVC`], [`DINOv2`+`LSVC`],
    table.hline(stroke: 0.5pt),
    [`ABD`], [0.550 / 0.277], [0.669 / 0.259], [0.707 / 0.289], [*0.774* / 0.424], [0.762 / *0.432*],
    [`BAH`], [0.200 / 0.125], [0.208 / 0.083], [*0.328* / 0.136], [0.283 / 0.108], [0.322 / *0.166*],
    [`BIO`], [0.545 / 0.296], [0.487 / 0.223], [0.560 / 0.286], [0.555 / 0.323], [*0.611 / 0.391*],
    [`DEN`], [0.709 / *0.453*], [0.581 / 0.242], [0.641 / 0.344], [0.733 / 0.445], [*0.751* / 0.443],
    [`GLH`], [0.531 / 0.149], [0.574 / 0.185], [0.691 / 0.247], [*0.733* / 0.313], [0.705 / *0.346*],
    [`MED`], [0.686 / *0.740*], [0.498 / 0.508], [0.699 / 0.702], [*0.707* / 0.494], [0.660 / 0.416],
    [`SPL`], [0.686 / 0.423], [0.569 / 0.342], [0.672 / 0.377], [*0.801 / 0.572*], [0.776 / 0.543],
    [`STH`], [0.659 / 0.463], [0.544 / 0.337], [0.633 / 0.457], [*0.825* / 0.544], [*0.825 / 0.601*],
    [`STN`], [0.430 / 0.186], [0.532 / 0.205], [0.557 / 0.226], [*0.589 / 0.284*], [0.548 / 0.237],
    [`UNC`], [*0.375 / 0.300*], [0.208 / 0.137], [0.298 / 0.213], [0.300 / 0.215], [0.335 / 0.240],
    table.hline(stroke: 0.5pt),
    [*Mean*], [0.537 / 0.341], [0.487 / 0.252], [0.579 / 0.328], [*0.630* / 0.372], [0.630 / *0.381*],
    [*Std*], [±.164 / ±.185], [±.155 / ±.120], [±.150 / ±.160], [±.198 / ±.149], [±.178 / ±.138],
    table.hline(stroke: 0.8pt),
  ),
)

Two clear conclusions emerge from Track 2:
1. *Feature representation drives a major share of the cross-style gap:* Keeping the classifier fixed (`LinearSVC`), replacing `HOG` (`0.5787` Acc, `0.3278` Macro-F1) with frozen `ConvNeXt-B` (`0.6300` Acc, `0.3723` Macro-F1) or self-supervised `DINOv2` (`0.6296` Acc, `0.3814` Macro-F1) yields `+5.1%` Accuracy and `+5.4%` Macro-F1, with gains up to `+19.1%` on `STH` (`0.633` → `0.825`) and `+12.9%` on `SPL` (`0.672` → `0.801`). `DINOv2` achieves the highest Macro-F1 and lowest cross-style variance, outperforming `ConvNeXt-B` on eroded stone (`BAH`: `0.322` vs. `0.283`) and handwritten `BIO` (`0.611` vs. `0.555`).
2. *Clear ceiling of frozen-feature classical ML:* Even with foundation-model embeddings, linear classifiers plateau near `63%` Accuracy and `38%` Macro-F1, with severe domain shift persisting on `BAH` (`28–32%`) and `UNC` (`30–34%`). Reaching the `80–94%` range reported in @golyadkin2025mmm therefore requires domain-specific fine-tuning or explicit domain adaptation rather than classical classifiers alone.

= Conclusion and Future Work

This study establishes a leakage-free benchmark of classical machine learning limits on the long-tailed, multi-style MMM hieroglyph dataset. Across 5-fold stratified CV (Track 1), `1-NN Cosine` (`0.8690` Acc, `0.8024` Macro-F1) and `LinearSVC` (`0.8520` Acc) lead on HOG features, while train-only SMOTE and style-stratified undersampling substantially lift rare-class Tail F1 (`+8.13%` on `SGD-SVM`, `+9.77%` on `Random Forest`). Under 10-style LOSO (Track 2), swapping `HOG` for frozen `DINOv2` or `ConvNeXt-B` features under the same `LinearSVC` raises mean accuracy from `57.87%` to `63.00%` and Macro-F1 from `32.78%` to `38.14%`, while confirming that heavy stone erosion (`BAH`) and digital-to-real contrast shifts (`UNC`) remain beyond frozen-feature linear boundaries. Future work will complete validation-only hyperparameter sweeps (`head_cap`, `tail_target`, `C`), evaluate `Real-Only` vs. `Real + UNC` LOSO ablations, and analyze top confused Gardiner sign pairs.

#heading(level: 1, numbering: none)[Project Note and AI Utilization]

This preliminary study is conducted as a Machine Learning research project at the Faculty of Computers and Information, Mansoura University. During preparation, AI tools were utilized as research aids: Semantic Scholar and Consensus for literature lookup and reference verification, Paperpal for grammar and academic phrasing checks, and conversational AI assistants for structural outlining, editing, and partial code implementation. The experimental pipelines, reported numbers, and interpretations were reviewed by the authors, who hold full responsibility for the work.

#show bibliography: set heading(numbering: none)
#bibliography("references.bib", style: "ieee", title: "References")
