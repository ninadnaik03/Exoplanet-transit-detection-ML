import unittest
import numpy as np

from transit_features import TransitFeatures, normalize_curve


class TransitTests(unittest.TestCase):
    def test_constant_and_missing_samples(self):
        curve = np.ones(100)
        curve[25] = np.nan
        np.testing.assert_allclose(normalize_curve(curve), 0)
        features = TransitFeatures().fit_transform([curve])
        self.assertTrue(np.isfinite(features).all())
        self.assertAlmostEqual(features[0, 0], 0.01)

    def test_dip_morphology_is_scale_invariant(self):
        curve = np.ones(100)
        curve[20:30] = 0.7
        transform = TransitFeatures().fit([curve])
        original = transform.transform([curve])[0]
        scaled = transform.transform([curve * 50 + 3])[0]
        np.testing.assert_allclose(original, scaled, atol=1e-12)
        self.assertGreater(original[7], 0)
        self.assertLess(original[9], 0)
        with self.assertRaisesRegex(ValueError, "length"):
            transform.transform([curve[:-1]])
