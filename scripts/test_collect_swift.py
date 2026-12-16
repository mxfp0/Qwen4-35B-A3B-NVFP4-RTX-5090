"""CPU calibration tests for the pinned Hyperflare image."""

from types import SimpleNamespace
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

try:
    import torch
    import torch.nn.functional as F
    from hyperflare_recipes.reference.qwen38_quant import Nvfp4Projection, nvfp4_linear_reference
except ModuleNotFoundError as error:
    if error.name not in ("torch", "hyperflare_recipes"):
        raise
    torch = None

if torch is not None:
    from collect_swift import collect, PleRows, RoutedExperts, PLE_PREFIX, TEXT_PREFIX, prepare_batches


@unittest.skipIf(torch is None, "run inside the pinned Hyperflare image")
class CollectSwiftTest(unittest.TestCase):
    def test_reject_stale_trace(self):
        with TemporaryDirectory() as output:
            (Path(output) / "attention.safetensors").touch()
            with self.assertRaisesRegex(ValueError, "empty directory"):
                collect(SimpleNamespace(output=Path(output)))

    def test_padding_is_excluded_from_attended_keys_and_samples(self):
        model = SimpleNamespace(
            config=SimpleNamespace(eos_token_id=9, hc_count=2),
            embed_tokens=lambda ids: ids.to(torch.bfloat16).unsqueeze(-1),
            rotary_emb=lambda hidden, ids: (ids, ids),
        )
        reference = SimpleNamespace(model=model, device=torch.device("cpu"))
        batches = list(prepare_batches(reference, [[1], [2, 3, 4], [5, 6]], 6, 6))
        self.assertEqual(len(batches), 2)
        first, second = batches
        self.assertEqual(first.ids.tolist(), [[2, 3, 4], [5, 6, 9]])
        self.assertEqual(first.attention_rows.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(second.attention_rows.tolist(), [0])
        self.assertEqual((first.causal[1, 0, 1] == 0).tolist(), [True, True, False])
        self.assertEqual(first.positions[0][:, 1].tolist(), [[0, 1, 2]] * 3)

    def test_fp8_ple_gathers_rows_in_original_order_across_planes(self):
        prefix = f"{PLE_PREFIX}.ngram_embedding"
        physical = torch.arange(8).view(4, 2).to(torch.float8_e4m3fn)
        tensors = {f"{prefix}.weight_scale": torch.tensor([0.3])}
        tensors.update({f"{prefix}.shard_{i}.weight": rows for i, rows in enumerate(physical.split(2))})
        geometry = SimpleNamespace(ple_rows_per_plane=2, ple_embedding_width=2)
        reference = SimpleNamespace(manifest=SimpleNamespace(geometry=geometry, tensors=tensors),
                                    reader=SimpleNamespace(mapped=tensors.__getitem__))
        ids = torch.tensor([[[3, 0], [1, 3]]])
        expected = physical.to(torch.bfloat16)[ids] * tensors[f"{prefix}.weight_scale"].bfloat16()
        torch.testing.assert_close(PleRows(reference)(ids), expected)

    def test_expert_arithmetic_and_sampling_match_reference(self):
        prefix = f"{TEXT_PREFIX}.layers.0.mlp.experts"
        rng = torch.Generator().manual_seed(7)
        source = torch.rand((3, 16), generator=rng).to(torch.bfloat16)
        indexes = torch.tensor([[0, 1], [0, 1], [1, 0]])
        weights = torch.full((3, 2), 0.5, dtype=torch.bfloat16)
        valid = torch.tensor([0, 2])
        geometry = SimpleNamespace(num_experts=2, hidden_size=16, moe_intermediate_size=16)
        for mode in ("w4a16", "w4a4"):
            with self.subTest(mode=mode):
                tensors = {}
                projections = {}
                for expert in range(2):
                    for projection in ("gate", "up", "down"):
                        stem = f"{prefix}.{expert}.{projection}_proj"
                        packed = torch.randint(0, 256, (16, 8), dtype=torch.uint8, generator=rng)
                        block_scale = torch.full((16, 1), 0.5).to(torch.float8_e4m3fn)
                        scale = torch.tensor(0.125)
                        input_scale = torch.tensor(1 / 2048) if mode == "w4a4" else None
                        tensors.update({f"{stem}.weight": packed, f"{stem}.weight_scale": block_scale,
                                        f"{stem}.weight_scale_2": scale, f"{stem}.input_scale": input_scale})
                        projections[expert, projection] = Nvfp4Projection(packed, block_scale, scale, input_scale)
                reference = SimpleNamespace(manifest=SimpleNamespace(geometry=geometry),
                                            reader=SimpleNamespace(mapped=tensors.__getitem__),
                                            device=torch.device("cpu"))
                collector = RoutedExperts(reference, 0, mode, 3)
                collector.valid = valid
                output = collector(source, indexes, weights)
                expected = torch.zeros_like(source)
                for expert in range(2):
                    gate = nvfp4_linear_reference(source[valid], projections[expert, "gate"])
                    up = nvfp4_linear_reference(source[valid], projections[expert, "up"])
                    down_input = (F.silu(gate) * up).to(torch.bfloat16)
                    down = nvfp4_linear_reference(down_input, projections[expert, "down"])
                    expected[valid] += down.bfloat16() * 0.5
                    stats = collector.summary()[expert]
                    self.assertEqual(stats["count"], 2)
                    self.assertEqual(stats["gate_up_amax"], source[valid].abs().amax().item())
                    self.assertEqual(stats["down_amax"], down_input.abs().amax().item())
                    rows = collector.gate_up[expert, :2, 0].argsort()
                    order = source[valid, 0].argsort()
                    torch.testing.assert_close(collector.gate_up[expert, rows], source[valid][order])
                    torch.testing.assert_close(collector.down[expert, rows], down_input[order])
                    self.assertEqual(collector.down[expert, 2].count_nonzero().item(), 0)
                torch.testing.assert_close(output, expected)


if __name__ == "__main__":
    unittest.main()
