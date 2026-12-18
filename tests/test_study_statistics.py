import unittest
import numpy as np
import csv
import os


class TestStudyStatistics(unittest.TestCase):

    def setUp(self):
        self.study_hours = np.array(
            [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
        )

        self.quiz_marks = np.array(
            [42, 48, 55, 62, 68, 74, 81, 88]
        )

    def test_mean(self):
        self.assertAlmostEqual(
            np.mean(self.study_hours), 2.8125
        )

    def test_population_variance(self):
        self.assertAlmostEqual(
            np.var(self.study_hours), 1.55859375
        )

    def test_dot_product(self):
        self.assertEqual(
            np.dot(self.study_hours, self.quiz_marks), 1606
        )

    def test_correlation(self):
        correlation = np.corrcoef(
            self.study_hours, self.quiz_marks
        )[0, 1]

        self.assertGreater(correlation, 0.99)

    def test_constant_vector(self):
        constant_hours = np.array([5, 5, 5, 5, 5, 5, 5, 5])

        self.assertEqual(np.std(constant_hours), 0)

        # Correlation is undefined for a constant vector.
        self.assertTrue(np.isnan(
            np.corrcoef(constant_hours, self.quiz_marks)[0, 1]
        ))

    def test_outlier_effect(self):
        outlier_hours = np.array(
            [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 25.0]
        )

        self.assertGreater(
            np.mean(outlier_hours), np.mean(self.study_hours)
        )

        self.assertGreater(
            np.var(outlier_hours), np.var(self.study_hours)
        )

    def test_gradient_descent_losses(self):
        csv_path = "outputs/gradient_descent_losses.csv"

        self.assertTrue(os.path.exists(csv_path))

        with open(csv_path, "r") as file:
            rows = list(csv.DictReader(file))

        self.assertEqual(len(rows), 51)

        for column in ["LR_0.01", "LR_0.1", "LR_0.5"]:
            initial_loss = float(rows[0][column])
            final_loss = float(rows[-1][column])

            self.assertLess(final_loss, initial_loss)


if __name__ == "__main__":
    unittest.main()