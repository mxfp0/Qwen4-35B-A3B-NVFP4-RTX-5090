import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("requires the PyTorch runtime") from error

from correct_mxfp8 import correct, dequantize


class CorrectMXFP8Test(unittest.TestCase):
    def test_rounding_at_scale_boundary(self):
        weight = torch.zeros(1, 96, dtype=torch.bfloat16)
        weight[0, :4] = torch.tensor([448, 215, -432, 0.001953125])
        weight[0, 32:36] = torch.tensor([450, 215, -432, 0.001953125])
        expected = torch.zeros_like(weight, dtype=torch.float32)
        expected[0, :4] = torch.tensor([448, 208, -448, 0.001953125])
        expected[0, 32:36] = torch.tensor([448, 208, -448, 0])
        torch.testing.assert_close(dequantize(weight), expected, atol=0, rtol=0)

    def test_corrected_rows_reduce_holdout_projection_error(self):
        rng = torch.Generator().manual_seed(1031)
        weight = torch.randn(24, 160, generator=rng).mul(0.04).bfloat16()
        original = weight.clone()
        features = torch.randn(16, 160, generator=rng)
        noise = torch.randn(256, 160, generator=rng).mul(0.25)
        inputs = (torch.randn(256, 16, generator=rng) @ features / 4 + noise).bfloat16()
        candidate = correct(weight, inputs[:96])
        held_out = inputs[96:].float()

        def loss(encoded):
            error = held_out @ (dequantize(encoded) - weight.float()).T
            return error.square().mean()

        self.assertEqual(candidate.dtype, torch.bfloat16)
        self.assertEqual(candidate.shape, weight.shape)
        self.assertTrue(torch.equal(weight, original))
        self.assertLess(loss(candidate).item(), loss(weight).item() * 0.5)
        decoded = dequantize(candidate)
        torch.testing.assert_close(dequantize(decoded.bfloat16()), decoded, atol=0, rtol=0)

    def test_zero_activations_preserve_original_weights(self):
        weight = torch.arange(64, dtype=torch.bfloat16).reshape(2, 32)
        self.assertTrue(torch.equal(correct(weight, torch.zeros(4, 32)), weight))


if __name__ == "__main__":
    unittest.main()
