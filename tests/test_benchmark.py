import io
import json
import unittest
from contextlib import redirect_stdout

from llm_bench.cli import main as cli_main
from llm_bench.metrics import RequestSample, percentile, summarize_samples
from llm_bench.pricing import estimate_cost_usd
from llm_bench.runner import run_mock_benchmark


class LlmBenchmarkTests(unittest.TestCase):
    def test_pricing_estimation_matches_catalog(self) -> None:
        # gemini-3.5-flash-lite: $0.10/1M in, $0.40/1M out
        cost = estimate_cost_usd("gemini-3.5-flash-lite", prompt_tokens=1_000_000, completion_tokens=500_000)
        self.assertAlmostEqual(cost, 0.30, places=6)

    def test_percentile_and_summary_metrics(self) -> None:
        samples = [
            RequestSample(0, 100, 50, ttft_ms=20.0, total_latency_ms=120.0),
            RequestSample(1, 100, 50, ttft_ms=40.0, total_latency_ms=240.0),
            RequestSample(2, 100, 50, ttft_ms=60.0, total_latency_ms=360.0),
        ]
        self.assertEqual(percentile([20.0, 40.0, 60.0], 50), 40.0)
        summary = summarize_samples("gemini-3.5-flash-lite", "http://mock", samples, concurrency=2, wall_time_sec=0.5)
        self.assertEqual(summary.successful_requests, 3)
        self.assertEqual(summary.total_completion_tokens, 150)
        self.assertAlmostEqual(summary.aggregate_tok_per_sec, 300.0, places=2)

    def test_mock_sse_streaming_benchmark(self) -> None:
        summary = run_mock_benchmark(model="gemini-3.5-flash-lite", requests=4, concurrency=2, chunks=6)
        self.assertEqual(summary.successful_requests, 4)
        self.assertEqual(summary.failed_requests, 0)
        self.assertGreater(summary.ttft_p50_ms, 0.0)
        self.assertGreater(summary.aggregate_tok_per_sec, 0.0)
        self.assertEqual(summary.total_completion_tokens, 48)

    def test_cli_mock_json_output(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["run", "--mock", "--requests", "2", "--concurrency", "1", "--format", "json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertEqual(data["successful_requests"], 2)


if __name__ == "__main__":
    unittest.main()
