"""Input validation and reproducible splits for the exoTrain/exoTest format."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class LightCurves:
    flux: np.ndarray
    labels: np.ndarray
    columns: tuple[str, ...]


def load_curves(path: str | Path) -> LightCurves:
    """Map original labels 1 (non-transit) and 2 (transit) to 0 and 1."""
    frame = pd.read_csv(path)
    if "LABEL" not in frame or len(frame.columns) < 9 or frame.empty:
        raise ValueError("Expected LABEL, at least eight flux columns and nonempty rows")
    y = pd.to_numeric(frame["LABEL"], errors="raise").to_numpy()
    if not np.isin(y, [1, 2]).all():
        raise ValueError("LABEL must contain only 1 (non-transit) or 2 (transit)")
    columns = tuple(c for c in frame.columns if c != "LABEL")
    flux = frame.loc[:, list(columns)].apply(pd.to_numeric, errors="raise").to_numpy(dtype=float)
    if np.isinf(flux).any() or np.any(np.isfinite(flux).sum(axis=1) < 2):
        raise ValueError("Each curve needs at least two finite samples and no infinities")
    return LightCurves(flux, (y == 2).astype(int), columns)


def split_curves(data: LightCurves, test: LightCurves | None = None, seed: int = 42):
    """Return train, validation and test pairs; never use supplied test rows for fitting."""
    if test is not None and data.columns != test.columns:
        raise ValueError("Training and test flux columns must match in order")
    indexes = np.arange(len(data.labels))
    if test is None:
        indexes, held_out = train_test_split(
            indexes, test_size=0.2, stratify=data.labels, random_state=seed
        )
        final = data.flux[held_out], data.labels[held_out]
        validation_fraction = 0.25
    else:
        final = test.flux, test.labels
        validation_fraction = 0.2

    fit, val = train_test_split(
        indexes, test_size=validation_fraction, stratify=data.labels[indexes], random_state=seed
    )
    splits = (data.flux[fit], data.labels[fit]), (data.flux[val], data.labels[val]), final
    if any(len(np.unique(labels)) != 2 for _, labels in splits):
        raise ValueError("Both classes are required in each split; collect more positive examples")
    return splits
