import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from benchmark import load_data, neural_net


class DataTest(unittest.TestCase):
    def test_features(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "train.csv"
            path.write_text("Id,Class,AB,EJ\na,0,,A\nb,1,2,B\n")
            x, y, names = load_data(path)
            self.assertEqual(names, ["AB", "EJ"])
            self.assertTrue(np.isnan(x[0, 0]))
            self.assertEqual(y.tolist(), [0, 1])
            path.write_text("Id,Class,AB,EJ\na,0,1,A\na,1,2,B\n")
            with self.assertRaises(ValueError):
                load_data(path)

    def test_mlp(self):
        x = np.eye(8)
        p = neural_net(x, np.arange(8) % 2, x[:2], 42)
        self.assertEqual(p.shape, (2,))
        self.assertTrue(np.all((p >= 0) & (p <= 1)))
