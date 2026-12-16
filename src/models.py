"""Classical ML model factory covering initial notebook baselines and scalable extensions."""

from __future__ import annotations

from sklearn.decomposition import PCA
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier


def build_model(name: str, random_state: int = 42) -> Pipeline:
    """Return a scikit-learn Pipeline for the requested classical ML model."""
    key = name.lower().strip()

    if key == "linear_svc":
        return make_pipeline(
            Normalizer(norm="l2"),
            LinearSVC(C=1.0, random_state=random_state, dual=True),
        )
    if key == "linear_svc_balanced":
        return make_pipeline(
            Normalizer(norm="l2"),
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=random_state,
                dual=True,
            ),
        )
    if key == "sgd_svm":
        return make_pipeline(
            Normalizer(norm="l2"),
            SGDClassifier(
                loss="hinge",
                alpha=1e-4,
                max_iter=1000,
                random_state=random_state,
                n_jobs=-1,
            ),
        )
    if key == "sgd_svm_balanced":
        return make_pipeline(
            Normalizer(norm="l2"),
            SGDClassifier(
                loss="hinge",
                alpha=1e-4,
                class_weight="balanced",
                max_iter=1000,
                random_state=random_state,
                n_jobs=-1,
            ),
        )
    if key == "logreg":
        return make_pipeline(
            Normalizer(norm="l2"),
            LogisticRegression(
                C=5.0,
                max_iter=500,
                random_state=random_state,
            ),
        )
    if key == "logreg_balanced":
        return make_pipeline(
            Normalizer(norm="l2"),
            LogisticRegression(
                C=5.0,
                class_weight="balanced",
                max_iter=500,
                random_state=random_state,
            ),
        )
    if key == "knn_cosine":
        return make_pipeline(
            Normalizer(norm="l2"),
            KNeighborsClassifier(n_neighbors=1, metric="cosine", n_jobs=-1),
        )
    if key == "knn_pca":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=0.95, random_state=random_state),
            KNeighborsClassifier(n_neighbors=1, n_jobs=-1),
        )
    if key == "decision_tree":
        return make_pipeline(
            DecisionTreeClassifier(
                criterion="gini",
                max_depth=25,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=random_state,
            )
        )
    if key == "random_forest":
        return make_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                max_depth=30,
                random_state=random_state,
                n_jobs=-1,
            )
        )
    if key == "random_forest_balanced":
        return make_pipeline(
            RandomForestClassifier(
                n_estimators=100,
                max_depth=30,
                class_weight="balanced_subsample",
                random_state=random_state,
                n_jobs=-1,
            )
        )
    if key == "gaussian_nb":
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=120, random_state=random_state),
            GaussianNB(),
        )
    if key == "adaboost":
        stump = DecisionTreeClassifier(max_depth=3, random_state=random_state)
        return make_pipeline(
            AdaBoostClassifier(
                estimator=stump,
                n_estimators=30,
                random_state=random_state,
            )
        )
    if key == "svc_linear":
        # Kept for direct comparison with the initial notebook (slower One-vs-One)
        return make_pipeline(
            StandardScaler(),
            PCA(n_components=0.90, random_state=random_state),
            SVC(kernel="linear", C=1.0, random_state=random_state),
        )

    raise ValueError(f"Unknown model name: {name}")
