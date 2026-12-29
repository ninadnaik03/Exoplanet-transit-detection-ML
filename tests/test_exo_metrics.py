import unittest
from exo_metrics import select_threshold, summarize


class MetricsTests(unittest.TestCase):
    def test_validation_threshold_favors_recall(self):
        y, scores = [0, 0, 1, 1], [0.1, 0.2, 0.3, 0.4]
        threshold = select_threshold(y, scores)
        self.assertEqual(threshold, 0.3)
        self.assertEqual(summarize(y, scores, threshold)["confusion"], dict(tn=2, fp=0, fn=0, tp=2))
        self.assertEqual(summarize(y, scores, 0.5)["recall"], 0)
