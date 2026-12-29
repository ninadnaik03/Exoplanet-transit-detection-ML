"""Compact transit-morphology features for equally spaced flux samples."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def normalize_curve(curve):
    """Interpolate missing samples and center/scale a single curve robustly."""
    curve = np.asarray(curve, dtype=float)
    finite = np.isfinite(curve)
    if finite.sum() < 2 or np.isinf(curve).any():
        raise ValueError("A curve needs at least two finite samples and no infinities")
    positions = np.arange(len(curve))
    filled = np.interp(positions, positions[finite], curve[finite])
    center = np.median(filled)
    scale = 1.4826 * np.median(np.abs(filled - center))
    if scale == 0:
        scale = np.std(filled)
    return (filled - center) / scale if scale > 0 else np.zeros_like(filled)


def _longest_run(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return int(np.max(ends - starts)) if len(starts) else 0


class TransitFeatures(TransformerMixin, BaseEstimator):
    """Summarize dip depth, duration proxies, variability and multiscale box minima.

    These are candidate-ranking descriptors, not physical transit parameter estimates.
    """

    names = (
        "missing_fraction", "lower_q01", "lower_q05", "upper_q95",
        "rms", "median_step", "dip_fraction", "longest_dip_fraction",
        "box_min_2", "box_min_5", "box_min_10",
    )

    def fit(self, X, y=None):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] < 8:
            raise ValueError("Expected a matrix of curves with at least eight samples")
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Curve length must match training data")
        output = []
        for curve in X:
            z = normalize_curve(curve)
            dips = z < -2
            q01, q05, q95 = np.quantile(z, [0.01, 0.05, 0.95])
            row = [
                1 - np.isfinite(curve).mean(), q01, q05, q95,
                np.sqrt(np.mean(z**2)), np.median(np.abs(np.diff(z))),
                dips.mean(), _longest_run(dips) / len(z),
            ]
            for width in (2, 5, 10):
                width = min(width, len(z))
                row.append(np.convolve(z, np.ones(width) / width, mode="valid").min())
            output.append(row)
        return np.asarray(output).reshape(-1, len(self.names))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names, dtype=object)
