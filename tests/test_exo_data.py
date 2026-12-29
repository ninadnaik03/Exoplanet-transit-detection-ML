import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from exo_data import LightCurves, load_curves, split_curves


class DataTests(unittest.TestCase):
    def test_label_mapping_and_missing_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.csv"
            frame = pd.DataFrame(np.ones((2, 8)), columns=[f"FLUX.{i}" for i in range(8)])
            frame["LABEL"] = [1, 2]
            frame.iloc[0, 0] = np.nan
            frame.to_csv(path, index=False)
            result = load_curves(path)
            np.testing.assert_array_equal(result.labels, [0, 1])
            self.assertTrue(np.isnan(result.flux[0, 0]))
            frame["LABEL"] = [1, 3]
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "LABEL"):
                load_curves(path)

    def test_disjoint_reproducible_splits_and_external_holdout(self):
        x = np.repeat(np.arange(100)[:, None], 8, axis=1)
        y = np.tile([0, 1], 50)
        columns = tuple(map(str, range(8)))
        data = LightCurves(x, y, columns)
        splits = split_curves(data)
        ids = [set(part[:, 0]) for part, _ in splits]
        self.assertEqual(len(set.union(*ids)), 100)
        self.assertEqual(sum(map(len, ids)), 100)
        for (a, _), (b, _) in zip(splits, split_curves(data)):
            np.testing.assert_array_equal(a, b)
        external = LightCurves(x + 100, y, columns)
        np.testing.assert_array_equal(split_curves(data, external)[2][0], external.flux)
        with self.assertRaisesRegex(ValueError, "columns"):
            split_curves(data, LightCurves(x, y, columns[::-1]))
