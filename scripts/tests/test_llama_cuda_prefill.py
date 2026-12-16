"""Check the MMQ dispatch counters without a GPU or a model download."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_llama_cuda_prefill import validate_mmq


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
