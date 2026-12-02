"""CLI entrypoint for LLM Inference Latency & Cost Benchmark CLI."""

from __future__ import annotations

import argparse
import json
import os
from typing import Optional

from .pricing import MODEL_PRICING
from .runner import benchmark_endpoint, run_mock_benchmark


def _format_table(summary) -> str:
    rows = [
        ("Model", summary.model),
        ("Endpoint", summary.endpoint),
        ("Requests (OK/Total)", f"{summary.successful_requests}/{summary.total_requests}"),
        ("Concurrency", str(summary.concurrency)),
        ("Wall Time (s)", str(summary.wall_time_sec)),
        ("TTFT p50 / p95 / p99 (ms)", f"{summary.ttft_p50_ms} / {summary.ttft_p95_ms} / {summary.ttft_p99_ms}"),
        ("Latency p50 / p95 / p99 (ms)", f"{summary.latency_p50_ms} / {summary.latency_p95_ms} / {summary.latency_p99_ms}"),
        ("Avg TPOT (ms/tok)", str(summary.avg_tpot_ms)),
        ("Aggregate Throughput (tok/s)", str(summary.aggregate_tok_per_sec)),
        ("Est. Cost / 1k req (USD)", f"${summary.estimated_cost_per_1k_requests_usd:.4f}"),
    ]
    width = max(len(k) for k, _ in rows) + 2
    return "\n".join(f"{k:<{width}}: {v}" for k, v in rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llm-bench", description="Benchmark LLM TTFT, throughput, and cost.")
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run a streaming benchmark against an endpoint or local mock server.")
    run_p.add_argument("--model", default="gemini-3.5-flash-lite")
    run_p.add_argument("--endpoint", default="http://127.0.0.1:11434/v1/chat/completions")
    run_p.add_argument("--requests", type=int, default=6)
    run_p.add_argument("--concurrency", type=int, default=2)
    run_p.add_argument("--prompt", default="Explain speculative decoding in 3 bullet points.")
    run_p.add_argument("--api-key-env", default="OPENAI_API_KEY")
    run_p.add_argument("--mock", action="store_true", help="Run against built-in local SSE mock server")
    run_p.add_argument("--format", choices=["table", "json"], default="table")

    sub.add_parser("models", help="List built-in model pricing table.")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "models":
        for name, p in MODEL_PRICING.items():
            print(f"{name:<24} provider={p.provider:<10} in=${p.input_per_1m:.2f}/1M  out=${p.output_per_1m:.2f}/1M")
        return 0

    if args.mock:
        summary = run_mock_benchmark(model=args.model, requests=args.requests, concurrency=args.concurrency)
    else:
        api_key = os.environ.get(args.api_key_env)
        summary = benchmark_endpoint(
            endpoint=args.endpoint,
            model=args.model,
            prompt=args.prompt,
            requests=args.requests,
            concurrency=args.concurrency,
            api_key=api_key,
        )

    if args.format == "json":
        print(json.dumps(summary.to_dict(), indent=2))
    else:
        print(_format_table(summary))
    return 0 if summary.failed_requests == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
