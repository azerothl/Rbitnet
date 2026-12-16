"""Check the MMQ dispatch counters without a GPU or a model download."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_llama_cuda_prefill import (
    MMQ_MODEL_HASHES, measure, validate_mmq, validate_mmq_selection,
)


class MmqCounters(unittest.TestCase):
    def setUp(self):
        names = ("q4k_mmq", "q4k_mmq_fused", "q4k_mmq_down", "q6k_mmq_down")
        self.before = {f"rbitnet_core_gpu_llama_{name}_calls_total": 7 for name in names}
        self.before["rbitnet_core_prefix_cache_hits_total"] = 2

    def after(self, counts):
        return {key: value + delta for (key, value), delta in zip(self.before.items(), counts)}

    def test_exact_profile_and_tail(self):
        for length, expected in (
            (63, (0, 0, 0, 0)),
            (64, (130, 26, 0, 0)),
            (128, (130, 26, 16, 14)),
            (257, (142, 32, 16, 14)),
            (448, (402, 84, 32, 28)),
            (1024, (568, 128, 64, 56)),
        ):
            with self.subTest(length=length):
                validate_mmq(length, self.before, self.after((*expected, 0)))

    def test_rejects_fallback_and_cache_reuse(self):
        for counts in ((260, 52, 32, 28, 0), (142, 32, 16, 0, 0), (142, 32, 16, 14, 1)):
            with self.assertRaises(RuntimeError):
                validate_mmq(256, self.before, self.after(counts))

    def test_1b_counts_including_partial_blocks(self):
        for length, expected in (
            (63, (0, 0, 0, 0)),
            (64, (80, 16, 0, 0)),
            (128, (80, 16, 8, 8)),
            (257, (80, 16, 8, 8)),
            (448, (240, 48, 16, 16)),
            (1024, (320, 64, 32, 32)),
        ):
            with self.subTest(length=length):
                validate_mmq(length, self.before, self.after((*expected, 0)), profile="mmq-1b")

    def test_1b_rejects_wrong_dispatch_and_prefix_reuse(self):
        for counts in ((568, 128, 64, 56, 0), (320, 64, 32, 0, 0), (320, 64, 32, 32, 1)):
            with self.assertRaises(RuntimeError):
                validate_mmq(1024, self.before, self.after(counts), profile="mmq-1b")
        with self.assertRaises(ValueError):
            validate_mmq(63, self.before, self.before, profile="unknown")

    def test_measure_checks_warmup_http_and_sse(self):
        server = Mock(engine="rbitnet")
        server.request.side_effect = [
            {},
            dict(prompt_count_matches=True, completion_tokens=64, text="ok",
                 prefill_ms=100, decode_tokens_per_second=90, wall_ms=800),
            dict(first_content_ms=110, text="ok"),
        ]
        server.metrics.side_effect = [
            self.after((80 * i, 16 * i, 0, 0, 0)) for i in (0, 1, 1, 2, 2, 3)
        ]
        result = measure(server, [{"token_ids": [1] * 64}] * 2, 1, mmq="mmq-1b")
        self.assertEqual(server.metrics.call_count, 6)
        self.assertEqual(result["requests"][0]["mmq_counts"]["q4k_mmq_fused"], 16)


class MmqSelection(unittest.TestCase):
    @patch("benchmark_llama_cuda_prefill.sha256", side_effect=MMQ_MODEL_HASHES.__getitem__)
    def test_only_matching_model_layout_is_accepted(self, _sha):
        small = {"gguf": "mmq-1b"}
        large = {"gguf": "mmq-8b"}
        validate_mmq_selection(["tensor", "mmq-1b"], [small], None)
        validate_mmq_selection(["mmq-8b"], [large], {})
        for selected in ([large], [small, large], []):
            with self.assertRaises(ValueError):
                validate_mmq_selection(["mmq-1b"], selected, None)

    def test_rejects_mixed_modes_and_manifest_overrides(self):
        with self.assertRaisesRegex(ValueError, "separately"):
            validate_mmq_selection(["mmq-1b", "mmq-8b"], [], None)
        with self.assertRaisesRegex(ValueError, "rbitnet_env"):
            validate_mmq_selection(["mmq-1b"], [], {"RBITNET_PREFIX_KV": "1"})
