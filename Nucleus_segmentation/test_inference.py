import unittest

import numpy as np
import torch

from inference import load_model, probability, segment
from postprocess import fast_repair_cell_zero_deduction, postproc_v5


class InferenceTest(unittest.TestCase):
    def test_checkpoint(self):
        model = load_model("cpu")
        with torch.inference_mode():
            output = model(torch.zeros(1, 1, 64, 64))
        self.assertEqual(output.shape, (1, 1, 64, 64))
        self.assertTrue(torch.isfinite(output).all())

    def test_tile_blending_and_padding(self):
        model = torch.nn.Conv2d(1, 1, 1)
        torch.nn.init.zeros_(model.weight)
        torch.nn.init.zeros_(model.bias)
        em = np.zeros((75, 1153), np.uint8)
        np.testing.assert_allclose(probability(model, em, 1), 0.5)
        self.assertTrue(segment(model, em).all())
        with self.assertRaises(ValueError):
            segment(model, em.astype(float))

    def test_interpolation(self):
        cell = np.zeros((11, 50, 50), bool)
        cell[1:10, 5:40, 5:40] = True
        raw = cell.copy()
        raw[5] = False
        fixed, _, _ = postproc_v5(raw, ~raw.any((1, 2)), fast_repair_cell_zero_deduction(cell))
        np.testing.assert_array_equal(fixed, cell)
