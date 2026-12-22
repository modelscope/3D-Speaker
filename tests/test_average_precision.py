import unittest

from speakerlab.utils.utils import average_precision


class AveragePrecisionTest(unittest.TestCase):

    def test_equal_scores_share_one_threshold(self):
        for labels in ([1, 0], [0, 1]):
            with self.subTest(labels=labels):
                self.assertAlmostEqual(average_precision([0.5, 0.5], labels), 0.5)

    def test_interpolation_with_ties(self):
        # At recall 1/2 precision is 1, then the tied group reaches 2/3.
        for labels in ([1, 0, 1, 0], [1, 1, 0, 0]):
            with self.subTest(labels=labels):
                self.assertAlmostEqual(
                    average_precision([0.9, 0.6, 0.6, 0.1], labels), 5 / 6)

    def test_distinct_scores_keep_interpolated_precision(self):
        self.assertAlmostEqual(
            average_precision([0.9, 0.6, 0.3], [0, 1, 1]), 2 / 3)
