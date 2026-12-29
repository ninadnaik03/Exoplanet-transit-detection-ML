import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from evaluate import run


class EvaluateTests(unittest.TestCase):
    def test_offline_benchmark(self):
        rng = np.random.default_rng(2)
        flux = rng.normal(1, 0.03, (100, 32))
        labels = np.where(np.arange(100) % 5 == 0, 2, 1)
        flux[labels == 2, 10:15] -= 0.4
        frame = pd.DataFrame(flux, columns=[f"FLUX.{i}" for i in range(32)])
        frame.insert(0, "LABEL", labels)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.csv"
            frame.to_csv(path, index=False)
            result = run(path)
        self.assertEqual(result["sizes"], dict(train=60, validation=20, test=20))
        self.assertIn(result["selected_by_validation_ap"], result["models"])
        self.assertEqual(len(result["models"]), 2)
        json.dumps(result, allow_nan=False)
        for model in result["models"].values():
            self.assertEqual(model["test"]["threshold"], model["validation"]["threshold"])
