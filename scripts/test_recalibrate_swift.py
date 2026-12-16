from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

try:
    import torch
    from safetensors.torch import save_file
    from recalibrate_swift import SPLITS, down_scales, fit_attention, load_traces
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

    def test_check_window_cannot_change_selection(self):
        weight = torch.ones(1, 32, dtype=torch.bfloat16)
        weight[0, :2] = 1.04
        # The candidate cancels rounding error on equal inputs but increases
        # error when the two features have opposite signs.
        candidate = weight.clone()
        candidate[0, 0] = 1.125
        train = torch.ones(3, 32)
        selection = torch.ones(1, 32)
        check = selection.clone()
        check[0, 0] = -1
        with patch("recalibrate_swift.correct", return_value=candidate) as fit:
            kept, before, after = fit_attention(weight, train, selection, check)
            fit.assert_called_once_with(weight, train)
            self.assertIs(kept, candidate)
            self.assertGreater(after, before)
            self.assertIsNone(fit_attention(weight, train, check, selection)[0])

    def test_expanded_splits(self):
        counts = [32, 16, 8]
        with tempfile.TemporaryDirectory() as temp:
            samples = Path(temp)
            for idx, (name, count) in enumerate(zip(SPLITS, counts, strict=True)):
                path = samples / name
                path.mkdir()
                experts = [{"expert": expert, "count": count if expert < 8 else 0, "down_amax": 0.}
                           for expert in range(256)]
                stats = {"tokens": count, "expert_mode": "w4a16", "tokens_sha256": str(idx) * 64,
                         "layers": [{"layer": i, "experts": experts} for i in range(40)]}
                (path / "experts.json").write_text(json.dumps(stats))
                save_file({"projection": torch.ones(count, 32, dtype=torch.bfloat16)},
                          path / "attention.safetensors")

            with ExitStack() as stack:
                stats, traces = load_traces(stack, samples, {"projection"})
                self.assertEqual(stats["tokens"], counts[0])
                inputs = [trace.get_tensor("projection") for trace in traces]
                self.assertEqual([len(x) for x in inputs], counts)
                self.assertEqual(fit_attention(torch.ones(8, 32, dtype=torch.bfloat16), *inputs),
                                 (None, 0., 0.))

            file = samples / "check" / "experts.json"
            stats = json.loads(file.read_text())
            stats["tokens_sha256"] = "0" * 64
            file.write_text(json.dumps(stats))
            with ExitStack() as stack, self.assertRaisesRegex(ValueError, "distinct tokens_sha256"):
                load_traces(stack, samples, {"projection"})
