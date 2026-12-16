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
  *Abstract.* Egyptian hieroglyph recognition is normally evaluated with fine-tuned deep neural networks, leaving the practical limits of classical machine learning largely unmeasured. Using the multi-style MMM dataset, this preliminary study investigates how classical classifiers behave under severe class imbalance and unseen writing styles. We group signs into three frequency tiers to compare train-only balancing strategies against an unmodified baseline, then test cross-style generalization by holding out entire writing styles during evaluation. Early results show that overall accuracy hides rare-sign errors, while train-only balancing improves rare-class performance without leaking test data.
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

= Preliminary Verification Results

To verify the pipeline end-to-end before running full 5-fold cross-validation, we ran an initial 80/20 stratified check on the 456 classes using `HOG` + `SGD` Linear SVM (`head_cap=120`, `tail_target=25`). Table 2 and Fig. 2 show the verified results.

#figure(
  placement: top,
  scope: "parent",
  image("figures/fig2_track1_preliminary.png", width: 90%),
  caption: [Preliminary Track 1 results (`HOG` + `SGD` Linear SVM, train-only balancing). Class weighting and SMOTE raise Macro-F1 and Tail F1 even when overall accuracy drops slightly.],
)

#figure(
  placement: auto,
  caption: [Preliminary Track 1 results (`HOG` + `SGD` Linear SVM, 456 classes, 15,880 images). Best values in *bold*.],
  table(
    columns: (auto, auto, auto, auto, auto, auto),
    inset: 3pt,
    align: (left, right, right, right, right, right),
    stroke: none,
    table.hline(stroke: 0.8pt),
    [*Strategy*], [*Train $N$*], [*Acc*], [*Mac-F1*], [*Head*], [*Tail*],
    table.hline(stroke: 0.5pt),
    [`baseline`], [12,704], [0.7941], [0.6595], [0.7845], [0.6491],
    [`class_weight`], [12,704], [0.7736], [0.7206], [0.7731], [0.7231],
    [`under_style`], [8,750], [0.7903], [0.6869], [0.7858], [0.6807],
    [`over_smote`], [18,793], [*0.8016*], [*0.7210*], [0.7809], [*0.7304*],
    [`over_augment`], [18,793], [0.7960], [0.6826], [0.7770], [0.6788],
    [`hybrid_st_aug`], [14,839], [0.7916], [0.6974], [*0.7909*], [0.6871],
    table.hline(stroke: 0.8pt),
  ),
)

Three patterns stand out from this initial run:
1. *Accuracy hides Tail gains:* `class_weight` drops overall accuracy by 2.05% while raising Macro-F1 by +6.11% and Tail F1 by +7.40%.
2. *SMOTE vs. Augmentation:* `over_smote` reaches the top Tail F1 (0.7304, +8.13%) and Macro-F1 (0.7210), whereas `hybrid_st_aug` leads on Head F1 (0.7909) and Medium F1 (0.6744).
3. *Compact training via style-stratified undersampling:* `under_style` cuts training samples by 31% while raising Macro-F1 (+2.74%) and Tail F1 (+3.16%). On the same split, a reference `LinearSVC` baseline reaches 0.8580 Accuracy and 0.7742 Macro-F1.

By contrast, an exploratory LOSO check with `HOG + PCA(0.90) + Linear SVM` dropped to 59.50% mean accuracy and 35.17% mean Macro-F1, with the sharpest failures on eroded stone (`BAH`: 35.83%) and clean digital fonts (`UNC`: 31.03%). This gap between in-domain and unseen-style scores motivates Track 2.

= Conclusion and Next Steps

This preliminary paper defines a leakage-free framework to test classical ML limits on long-tailed, multi-style Egyptian hieroglyphs. Early checks on MMM confirm that overall accuracy hides rare-class behavior and that train-only balancing clearly improves Tail F1. Next, we will complete full 5-Fold Stratified CV (`Mean ± Std`) across all classical models with validation-only tuning, run Track 2 LOSO comparing `HOG` against frozen pretrained embeddings (`Real-Only` vs. `Real + UNC`), and analyze top confused Gardiner sign pairs.

#heading(level: 1, numbering: none)[Project Note and AI Utilization]

This preliminary study is conducted as a Machine Learning research project at the Faculty of Computers and Information, Mansoura University. During preparation, AI tools were utilized strictly as research aids: Semantic Scholar and Consensus for literature lookup and reference verification, Paperpal for grammar and academic phrasing checks, and conversational AI assistants for structural outlining and editing support. All code, experimental pipelines, reported numbers, and interpretations were verified by the authors, who hold full responsibility for the work.

#show bibliography: set heading(numbering: none)
#bibliography("references.bib", style: "ieee", title: "References")
