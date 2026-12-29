import unittest
import numpy as np

from exo_models import candidate_models


class ModelTests(unittest.TestCase):
    def test_both_models_handle_missing_flux_and_return_probabilities(self):
        rng = np.random.default_rng(7)
        curves = 1 + rng.normal(0, 0.01, (40, 32))
        labels = np.tile([0, 1], 20)
        curves[labels == 1, 12:17] -= 0.4
        curves[:, 0] = np.nan
        for name, model in candidate_models().items():
            with self.subTest(model=name):
                model.fit(curves[:30], labels[:30])
                probabilities = model.predict_proba(curves[30:])
                self.assertEqual(probabilities.shape, (10, 2))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                self.assertGreater(probabilities[1::2, 1].mean(), probabilities[::2, 1].mean())
