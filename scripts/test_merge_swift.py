import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

from merge_swift import (
    INDEX, LAYER_TYPES, NVIDIA_SHARDS, PREFIX, SWIFT_SHARDS, TOKENIZER,
    attention_keys, merge,
)


def write_shard(path, rows):
    header = {}
    payload = bytearray()
    for key, value in rows.items():
        if isinstance(value, bytes):
            value = ("BF16", [len(value) // 2], value)
        dtype, shape, data = value
        start = len(payload)
        payload.extend(data)
        header[key] = {"dtype": dtype, "shape": shape,
                       "data_offsets": [start, len(payload)]}
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class MergeSwiftTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.nvidia, self.swift, self.output = (Path(temp.name) / p for p in ("n", "s", "out"))
        for path in (self.nvidia, self.swift, self.output):
            path.mkdir()
        self.geometry = {"num_hidden_layers": 40, "layer_types": LAYER_TYPES * 10}
        self.attention = attention_keys()
        self.kept = {
            "model.visual.patch_embed.proj.weight",
            "model.mtp.layers.0.self_attn.k_proj.weight",
            f"{PREFIX}embed_tokens.weight",
            f"{PREFIX}layers.0.mlp.experts.1.gate_proj.weight",
            f"{PREFIX}layers.0.mlp.experts.1.gate_proj.weight_scale",
            f"{PREFIX}layers.2.ple.value_proj.weight",
            f"{PREFIX}layers.0.linear_attn.norm.weight",
            f"{PREFIX}layers.3.self_attn.indexer.index_qk_proj.weight",
            "lm_head.weight",
        }
        self.identical = min(self.attention)
        self.nvidia_index = self.write_model(self.nvidia, sorted(NVIDIA_SHARDS), b"\x00\x01")
        self.swift_index = self.write_model(self.swift, sorted(SWIFT_SHARDS), b"\x02\x03")

    def write_model(self, root, shards, value, extra=None):
        index = {}
        for name in TOKENIZER:
            (root / name).write_bytes(name.encode())
        (root / "config.json").write_text(json.dumps({"text_config": self.geometry}))
        rows = {name: {} for name in shards}
        for i, key in enumerate(sorted(self.attention | self.kept)):
            name = shards[i % len(shards)]
            index[key] = name
            rows[name][key] = value if key != self.identical else b"\x04\x05"
        for i, (key, tensor) in enumerate((extra or {}).items()):
            name = shards[i % len(shards)]
            index[key] = name
            rows[name][key] = tensor
        for name, tensors in rows.items():
            write_shard(root / name, tensors)
        (root / INDEX).write_text(json.dumps({"weight_map": index}))
        return index

    def assert_overlay(self, mode, base, donor, base_shards, donor_shards, donor_value, extra=None):
        extra = extra or {}
        before = {name: (base / name).read_bytes() for name in base_shards}
        donor_before = {name: (donor / name).read_bytes() for name in donor_shards}
        report = merge(self.nvidia, self.swift, self.output, mode)
        self.assertEqual(base_shards, {path.name for path in self.output.iterdir()})
        self.assertEqual(sum(r["selected_tensors"] for r in report["shards"].values()),
                         130 + len(extra))
        self.assertEqual(sum(r["changed_tensors"] for r in report["shards"].values()),
                         129 + len(extra))
        for name, original in before.items():
            after = (self.output / name).read_bytes()
            self.assertEqual((base / name).read_bytes(), original)
            header_end = 8 + struct.unpack("<Q", original[:8])[0]
            self.assertEqual(original[:header_end], after[:header_end])
            self.assertEqual(len(original), len(after))
            self.assertEqual(report["shards"][name]["sha256"], hashlib.sha256(after).hexdigest())
            header = json.loads(original[8:header_end])
            for key, info in header.items():
                start, end = [header_end + offset for offset in info["data_offsets"]]
                if key in self.attention and key != self.identical:
                    self.assertEqual(after[start:end], donor_value, key)
                else:
                    self.assertEqual(after[start:end], extra.get(key, original[start:end]), key)
        for name, original in donor_before.items():
            self.assertEqual((donor / name).read_bytes(), original)
        return report

    def test_attention(self):
        self.assert_overlay("attention", self.nvidia, self.swift, NVIDIA_SHARDS, SWIFT_SHARDS,
                            b"\x02\x03")

    def test_reverse(self):
        self.assert_overlay("reverse", self.swift, self.nvidia, SWIFT_SHARDS, NVIDIA_SHARDS,
                            b"\x00\x01")

    def write_calibrated(self, global_scale=0.25, donor_shape=None):
        self.geometry.update(hidden_size=32, moe_intermediate_size=16, num_experts=1)
        self.kept = {key for key in self.kept if ".mlp.experts." not in key}
        base, donor, expected = {}, {}, {}
        for layer in range(40):
            for projection in ("gate", "up", "down"):
                stem = f"{PREFIX}layers.{layer}.mlp.experts.0.{projection}_proj."
                rows, cols = (32, 16) if projection == "down" else (16, 32)
                base[stem + "input_scale"] = ("F32", [], struct.pack("<f", 0.125))
                base[stem + "weight_scale_2"] = ("F32", [], struct.pack("<f", 4))
                donor[stem + "weight_global_scale"] = ("F32", [1], struct.pack("<f", global_scale))
                for dest, source, dtype, shape in (
                    ("weight", "weight_packed", "U8", [rows, cols // 2]),
                    ("weight_scale", "weight_scale", "F8_E4M3", [rows, cols // 16]),
                ):
                    size = shape[0] * shape[1]
                    source_shape = donor_shape if donor_shape and source == "weight_packed" else shape
                    base[stem + dest] = (dtype, shape, b"\x12" * size)
                    payload = hashlib.shake_128((stem + source).encode()).digest(size)
                    donor[stem + source] = (dtype, source_shape, payload)
                    expected[stem + dest] = payload
        self.write_model(self.nvidia, sorted(NVIDIA_SHARDS), b"\x00\x01", base)
        self.write_model(self.swift, sorted(SWIFT_SHARDS), b"\x02\x03", donor)
        return expected

    @patch("merge_swift.EXPERT_COUNT", 1)
    def test_calibrated(self):
        expected = self.write_calibrated()
        report = self.assert_overlay("calibrated", self.nvidia, self.swift, NVIDIA_SHARDS,
                                     SWIFT_SHARDS, b"\x02\x03", expected)
        self.assertEqual(report["expert_projections"], 120)
        self.assertEqual(report["max_global_scale_error"], 0)

    @patch("merge_swift.EXPERT_COUNT", 1)
    def test_calibrated_rejects_bad_global_scale(self):
        for value, reason in ((0.5, "incompatible expert global scales"),
                              (float("nan"), "positive and finite"),
                              (0, "positive and finite")):
            with self.subTest(value=value):
                self.write_calibrated(value)
                with self.assertRaisesRegex(ValueError, reason):
                    merge(self.nvidia, self.swift, self.output, "calibrated", dry_run=True)
                self.assertEqual(list(self.output.iterdir()), [])

    @patch("merge_swift.EXPERT_COUNT", 1)
    def test_calibrated_rejects_wrong_packed_geometry(self):
        self.write_calibrated(donor_shape=[256])
        with self.assertRaisesRegex(ValueError, "invalid expert tensor geometry"):
            merge(self.nvidia, self.swift, self.output, "calibrated", dry_run=True)

    def test_rejects_tokenizer_mismatch(self):
        (self.swift / TOKENIZER[0]).write_text("different")
        with self.assertRaisesRegex(ValueError, "tokenizer mismatch"):
            merge(self.nvidia, self.swift, self.output, "attention")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_rejects_traversal_in_index(self):
        self.swift_index[self.identical] = "../weights.safetensors"
        (self.swift / INDEX).write_text(json.dumps({"weight_map": self.swift_index}))
        with self.assertRaisesRegex(ValueError, "invalid shard name"):
            merge(self.nvidia, self.swift, self.output, "attention")

    def test_rejects_bad_range(self):
        path = self.swift / self.swift_index[self.identical]
        data = path.read_bytes()
        header_end = 8 + struct.unpack("<Q", data[:8])[0]
        header = json.loads(data[8:header_end])
        header[self.identical]["data_offsets"] = [0, 0]
        encoded = json.dumps(header).encode()
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + data[header_end:])
        with self.assertRaisesRegex(ValueError, "invalid tensor geometry"):
            merge(self.nvidia, self.swift, self.output, "attention")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_rejects_missing_attention_key(self):
        del self.swift_index[self.identical]
        (self.swift / INDEX).write_text(json.dumps({"weight_map": self.swift_index}))
        with self.assertRaisesRegex(ValueError, "missing attention projection keys"):
            merge(self.nvidia, self.swift, self.output, "attention")

    def test_cleans_up_on_failed_copy(self):
        with patch("merge_swift.shutil.copyfile", side_effect=OSError("test I/O failure")):
            with self.assertRaisesRegex(OSError, "test I/O failure"):
                merge(self.nvidia, self.swift, self.output, "attention")
        self.assertEqual(list(self.output.iterdir()), [])

    def test_attention_weights_override(self):
        override = self.output.parent / "custom_attn.safetensors"
        write_shard(override, {key: b"\x06\x07" for key in sorted(self.attention)})
        report = merge(self.nvidia, self.swift, self.output, "attention", attention_weights=override)
        self.assertEqual(report["attention_weights"], str(override.resolve()))
        self.assertEqual(sum(r["changed_tensors"] for r in report["shards"].values()), 130)
        for name in NVIDIA_SHARDS:
            after = (self.output / name).read_bytes()
            header_end = 8 + struct.unpack("<Q", after[:8])[0]
            header = json.loads(after[8:header_end])
            for key, info in header.items():
                start, end = [header_end + offset for offset in info["data_offsets"]]
                if key in self.attention:
                    self.assertEqual(after[start:end], b"\x06\x07", key)

    def test_attention_weights_rejected_in_calibrated_mode(self):
        override = self.output.parent / "custom_attn.safetensors"
        write_shard(override, {key: b"\x06\x07" for key in sorted(self.attention)})
        with self.assertRaisesRegex(ValueError, "only supported with --mode attention"):
            merge(self.nvidia, self.swift, self.output, "calibrated", attention_weights=override)

    def test_attention_weights_rejects_missing_key(self):
        override = self.output.parent / "incomplete_attn.safetensors"
        rows = {key: b"\x06\x07" for key in sorted(self.attention) if key != self.identical}
        write_shard(override, rows)
        with self.assertRaisesRegex(ValueError, "header keys do not match"):
            merge(self.nvidia, self.swift, self.output, "attention", attention_weights=override)


if __name__ == "__main__":
    unittest.main()
