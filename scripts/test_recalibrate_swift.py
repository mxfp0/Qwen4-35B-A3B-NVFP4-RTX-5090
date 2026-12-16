import unittest

try:
    import torch
    from recalibrate_swift import down_scales, fit_attention
except ModuleNotFoundError as error:
    if error.name not in ("torch", "safetensors"):
        raise
    raise unittest.SkipTest("requires torch and safetensors") from error


class RecalibrateTest(unittest.TestCase):
    def test_down_scales(self):
        old = torch.tensor([2., 2., 2., 1., 2., 2.])
        peaks = torch.tensor([0., 8., 8., 8., 5376 * 2., 100.])
        counts = torch.tensor([0, 31, 32, 500, 5, 64])
        new = down_scales(old, peaks, counts)
        torch.testing.assert_close(new, torch.tensor([2., 2., 2./32, 1., 4., 0.5]))
        self.assertTrue((new * 2688 >= peaks).all())

    def test_peak_matches_cuda_rounding(self):
        new = down_scales(torch.tensor([0.02306547574698925]), torch.tensor([9792.]), torch.tensor([4]))
        self.assertEqual(new.item(), 3.642857313156128)

    def test_invalid_activation(self):
        for value in (float('nan'), -1., float('inf')):
            with self.assertRaises(ValueError):
                down_scales(torch.ones(1), torch.tensor([value]), torch.tensor([32]))

    def test_keep_original_on_tie(self):
        weight = torch.ones(8, 32, dtype=torch.bfloat16)
        inputs = torch.ones(8192, 32, dtype=torch.bfloat16)
        self.assertEqual(fit_attention(weight, inputs), (None, 0., 0.))
        with self.assertRaises(ValueError):
            fit_attention(weight, inputs[:4096])
