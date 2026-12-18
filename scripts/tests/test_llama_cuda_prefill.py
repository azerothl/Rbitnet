"""Check the MMQ dispatch and stream validation without a GPU or a model download."""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_llama_cuda_prefill import Server, measure, validate_mmq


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


class StreamingPairs(unittest.TestCase):
    """Exercise the real HTTP client, including silent EOF after the last visible text."""

    def setUp(self):
        metrics = {
            "inference_calls_total": 3, "completion_tokens_total": 192,
            "inference_prefill_ms_sum": 30, "inference_decode_ms_sum": 60,
            "core_prefix_cache_hits_total": 2, "core_gpu_llama_q4k_mmq_calls_total": 390,
            "core_gpu_llama_q4k_mmq_fused_calls_total": 78,
            "core_gpu_llama_q4k_mmq_down_calls_total": 0, "core_gpu_llama_q6k_mmq_down_calls_total": 0,
        }
        self.options = dict(terminals=1, finishes=1, reason="length", text="été", tokens=64, calls=1, hits=0)
        options = self.options

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, content_type, data):
                self.send_response(200)
                self.send_header("Content-Type", content_type)
                self.end_headers()
                self.wfile.write(data.encode())

            def do_GET(self):
                self.respond("text/plain", "".join(f"rbitnet_{k} {v}\n" for k, v in metrics.items()))

            def do_POST(self):
                stream = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["stream"]
                metrics["inference_calls_total"] += options["calls"] if stream else 1
                metrics["completion_tokens_total"] += options["tokens"] if stream else 64
                metrics["core_prefix_cache_hits_total"] += options["hits"] if stream else 0
                metrics["core_gpu_llama_q4k_mmq_calls_total"] += 130
                metrics["core_gpu_llama_q4k_mmq_fused_calls_total"] += 26
                if not stream:
                    metrics["inference_prefill_ms_sum"] += 10
                    metrics["inference_decode_ms_sum"] += 20
                    self.respond("application/json", json.dumps({
                        "choices": [{"message": {"content": "été"}, "finish_reason": "length"}],
                        "usage": {"prompt_tokens": 64, "completion_tokens": 64},
                    }))
                    return
                pieces = [{"delta": {"role": "assistant"}, "finish_reason": None},
                          {"delta": {"content": options["text"]}, "finish_reason": None}]
                pieces += [{"delta": {}, "finish_reason": options["reason"]}] * options["finishes"]
                body = "".join("data: " + json.dumps({"choices": [p]}, ensure_ascii=False) + "\n\n"
                               for p in pieces)
                body += "data: [DONE]\n\n" * options["terminals"]
                self.respond("text/event-stream", body)

        httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        with patch("benchmark_engines.gpu_used_mib", return_value=None):
            self.server = Server({"port": httpd.server_port}, {"id": "test"}, "rbitnet", "gpu", Path("."))

    def pair(self, mmq=True):
        fixture = {"prompt": "Bonjour", "token_ids": list(range(64))}
        return measure(self.server, [fixture, fixture], 1, mmq=mmq)["requests"][0]

    def test_matched_pair_records_stream_evidence(self):
        row = self.pair()
        self.assertTrue(row["sse_text_matches"])
        self.assertTrue(row["sse_done"])
        self.assertEqual(row["sse_completion_tokens"], 64)
        self.assertEqual(row["sse_finish_reason"], "length")
        self.assertEqual(row["sse_mmq_counts"], row["mmq_counts"])

    def test_correct_text_and_mmq_counters_are_not_proof_of_completion(self):
        for key, wrong in (("terminals", 0), ("terminals", 2), ("finishes", 0), ("finishes", 2),
                           ("reason", None), ("reason", "stop"), ("tokens", 63), ("calls", 2)):
            with self.subTest(key=key, wrong=wrong), patch.dict(self.options, {key: wrong}), self.assertRaises(RuntimeError):
                self.pair()

    def test_control_cannot_pass_with_different_text_or_a_warm_prefix(self):
        for key, wrong in (("text", "été!"), ("hits", 1)):
            with self.subTest(key=key), patch.dict(self.options, {key: wrong}), self.assertRaises(RuntimeError):
                self.pair(mmq=False)
