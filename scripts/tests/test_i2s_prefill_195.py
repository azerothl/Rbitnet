"""Issue #195: exercise both CLI entry points without inference or a tokenizer."""

import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import unittest


SCRIPTS = Path(__file__).resolve().parents[1]
FIXTURES = SCRIPTS.parent / "docs/benchmarks/2026-11-09-i2s-prefill-batch-195"
RUNNER = SCRIPTS / "bench_i2s_prefill_195.py"
CHECKER = SCRIPTS / "compare_i2s_prefill_195.py"
spec = importlib.util.spec_from_file_location("compare_i2s", CHECKER)
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


def capture(label, block, runs=3):
    data = json.loads((FIXTURES / "before.json").read_text())
    data.update(label=label, capture_id=str(block), protocol={
        "model": "fixture", "temperature": 0, "max_tokens": 32, "warmup": 1, "runs": runs,
    })
    data["rows"] = [r for r in data["rows"] if r["run"] <= runs]
    for row in data["rows"]:
        row.update(label=label, wall_ms=10000, prefill_ms=1000 if label == "A" else 500,
                   decode_ms=1000 if label == "A" else 1050,
                   prompt_sha256=checker.FIXTURES[row["fixture"]][1])
    return data


class CompareTests(unittest.TestCase):
    def test_published_rows_have_no_direct_decode_times(self):
        result = subprocess.run(
            [sys.executable, CHECKER, FIXTURES / "before.json", FIXTURES / "avx512-off.json"],
            text=True, capture_output=True, check=True,
        )
        report = json.loads(result.stdout)
        self.assertAlmostEqual(report["fixtures"]["long"]["prefill_speedup"], 5846 / 4390)
        self.assertIsNone(report["timing_targets_met"])
        self.assertFalse(report["input_hashes_verified"])
        self.assertNotIn("decode_ms", report["fixtures"]["short"]["medians"][0])

    def test_abba_pools_without_counting_warmups_and_checks_exact_boundary(self):
        blocks = [capture(label, n, 2) for n, label in enumerate("ABBA")]
        report = checker.compare(blocks)
        self.assertTrue(report["timing_targets_met"])
        self.assertEqual(report["fixtures"]["long"]["medians"][0]["n"], 4)
        for block in blocks[1:3]:
            for row in block["rows"]:
                row["decode_ms"] += 1
        self.assertFalse(checker.compare(blocks)["timing_targets_met"])

    def test_malformed_or_noncomparable_samples_never_pass(self):
        different = {"text": "Other", "text_sha256": hashlib.sha256(b"Other").hexdigest()}
        for damage in ({"run": 2}, {"run": True}, {"prompt_tokens": 70}, {"completion_tokens": 31},
                       {"text": ""}, different, {"prompt_sha256": "bad"}, {"decode_ms": -1},
                       {"prefill_ms": float("nan")}, {"wall_ms": 10}):
            blocks = [capture("A", 0), capture("B", 1)]
            blocks[1]["rows"][0].update(damage)
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                checker.compare(blocks)

    def test_matching_labels_do_not_excuse_protocol_mismatches(self):
        for damage in ({"model": "other"}, {"temperature": 0.1}, {"temperature": False},
                       {"warmup": True}, {"warmup": False},
                       {"runs": 4}, {"max_tokens": 31}):
            blocks = [capture("A", 0), capture("B", 1)]
            blocks[1]["protocol"].update(damage)
            with self.subTest(damage=damage), self.assertRaises(ValueError):
                checker.compare(blocks)

    def test_incomplete_or_reused_blocks_are_not_extra_repetitions(self):
        a, b = capture("A", 0, 2), capture("B", 1, 2)
        for blocks in ([a, b], [a, b, b, a], [a, b, a, b]):
            with self.assertRaises(ValueError):
                checker.compare(blocks)
        a, b = capture("A", 0), capture("B", 1)
        b["rows"].pop()
        with self.assertRaises(ValueError):
            checker.compare([a, b])

    def test_capture_counts_only_one_uncached_request(self):
        prompt_file = FIXTURES / "prompts.json"
        prompts = json.loads(prompt_file.read_text())
        requests = []
        counters = dict(inference_prefill_ms_sum=10, inference_decode_ms_sum=12,
                        inference_ttft_ms_sum=9, inference_calls_total=2,
                        completion_tokens_total=64, core_prefix_cache_hits_total=5)

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, payload):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload.encode())

            def do_GET(self):
                self.respond("".join(f"rbitnet_{key} {value}\n" for key, value in counters.items()))

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                prompt = body["messages"][0]["content"]
                requests.append((self.path, body["temperature"], body["max_tokens"], prompt))
                counters["inference_calls_total"] += self.server.calls
                counters["core_prefix_cache_hits_total"] += self.server.hits
                counters["completion_tokens_total"] += 32
                counters["inference_prefill_ms_sum"] += 1
                counters["inference_decode_ms_sum"] += 8
                counters["inference_ttft_ms_sum"] += 1
                time.sleep(0.012)  # Keep HTTP wall time above synthetic phase counters.
                count = 61 if prompt == prompts["short"] else 381
                self.respond(json.dumps({
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {"prompt_tokens": count, "completion_tokens": 32},
                }))

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory() as d:
            cache = Path(d) / "prompts.json"
            original = prompt_file.read_bytes()
            cache.write_bytes(original)
            out = Path(d) / "rows.json"
            url = f"http://127.0.0.1:{server.server_port}"
            command = [sys.executable, "-S", RUNNER, "--base-url", url,
                       "--prompts-cache", cache, "--out", out, "--label", "A"]
            server.calls, server.hits = 1, 0
            subprocess.run(command, check=True, capture_output=True)
            data = json.loads(out.read_text())
            self.assertEqual(cache.read_bytes(), original)
            self.assertEqual(requests, [("/v1/chat/completions", 0, 32, prompt)
                                        for prompt in prompts.values() for _ in range(4)])
            self.assertEqual(len(data["rows"]), 6)
            for row in data["rows"]:
                self.assertEqual(row["decode_ms"], 8)
                self.assertEqual(row["prompt_sha256"], checker.FIXTURES[row["fixture"]][1])
            subprocess.run(command[:-1] + ["B"], check=True, capture_output=True)
            report = checker.compare([data, json.loads(out.read_text())])
            self.assertFalse(report["timing_targets_met"])
            for server.calls, server.hits, reason in ((2, 0, "isolated"), (1, 1, "prefix reuse")):
                failed = subprocess.run(command, capture_output=True, text=True)
                self.assertNotEqual(failed.returncode, 0)
                self.assertIn(reason, failed.stderr)


if __name__ == "__main__":
    unittest.main()
