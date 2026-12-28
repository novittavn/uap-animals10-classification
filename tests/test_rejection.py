import unittest

import numpy as np

from rejection import (MIN_ALIGNMENT, MIN_CONFIDENCE, checked_probabilities,
                       feature_alignment, rejection_reason)


class RejectionTest(unittest.TestCase):
    def test_thresholds_and_visual_override(self):
        for key, threshold in MIN_CONFIDENCE.items():
            with self.subTest(key=key):
                self.assertIsNone(rejection_reason(key, threshold, MIN_ALIGNMENT))
                self.assertTrue(rejection_reason(key, threshold - .001, 1))
                self.assertTrue(rejection_reason(key, 1, MIN_ALIGNMENT - .001))
        self.assertIsNone(rejection_reason("cnn", .50, .2))
        self.assertTrue(rejection_reason("mobilenetv2", .50, .2))

    def test_centered_direction(self):
        weights = np.array([[2, 0], [5, 5]])
        self.assertAlmostEqual(feature_alignment([2, 0], weights, 0), 1)
        self.assertAlmostEqual(feature_alignment([2, 0], weights, 1), -1)
        self.assertAlmostEqual(feature_alignment([0, 1], weights, 0), 0)
        self.assertEqual(feature_alignment([0, 0], weights, 0), 0)

    def test_invalid_data_is_an_error(self):
        with self.assertRaises(ValueError):
            feature_alignment([np.nan, 0], np.ones((2, 2)), 0)
        for output in ([np.nan, .1], [.1, .3], [-.1, 1.1], [1.0]):
            with self.assertRaises(ValueError):
                checked_probabilities(output, 2)
