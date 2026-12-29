"""Reproducible raw-flux and morphology-based candidate classifiers."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from transit_features import TransitFeatures


def candidate_models(seed=42):
    """All population-level transformations are fit on training data only."""
    return {
        "raw_logistic": Pipeline([
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed)),
        ]),
        "morphology_forest": Pipeline([
            ("features", TransitFeatures()),
            ("model", RandomForestClassifier(
                n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                random_state=seed, n_jobs=1,
            )),
        ]),
    }
