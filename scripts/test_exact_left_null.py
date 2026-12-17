import unittest

import numpy as np
import torch

from exact_left_null_mxfp8 import dequantize_mxfp8, eln_optimize, mxfp8_scales_torch


class ExactLeftNullTest(unittest.TestCase):
    def test_eln_reduces_subspace_error_with_zero_roundtrip_drift(self):
        rng = np.random.default_rng(42)
        rows, cols = 128, 128
        w_base = rng.normal(0.0, 0.05, size=(rows, cols)).astype(np.float32)
        # Inject a small low-rank steering delta (~0.2% rel Frobenius)
        u_true = rng.normal(0.0, 1.0, size=(rows, 4)).astype(np.float32)
        v_true = rng.normal(0.0, 1.0, size=(4, cols)).astype(np.float32)
        dw = (u_true @ v_true) * 1e-4
        w_ft = torch.from_numpy(w_base + dw).to(torch.bfloat16).float().numpy()
        w_base_bf16 = torch.from_numpy(w_base).to(torch.bfloat16).float().numpy()
        q_init = dequantize_mxfp8(torch.from_numpy(w_ft).to(torch.bfloat16)).numpy()

        scales_before = mxfp8_scales_torch(torch.from_numpy(q_init))
        q_opt_bf16, stats = eln_optimize(q_init, w_ft, w_base_bf16, rank=4, gamma=20.0, max_iters=40)
        scales_after = mxfp8_scales_torch(q_opt_bf16.float())

        self.assertTrue(torch.equal(scales_before, scales_after), "UE8M0 block scales changed")
        self.assertLess(stats["mxfp8_rt_err"], 1e-6)
        self.assertLess(stats["eL_dW_after"], stats["eL_dW_before"] * 0.5)
        self.assertGreater(stats["flips_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
