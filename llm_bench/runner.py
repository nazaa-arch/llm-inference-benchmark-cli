"""Streaming SSE benchmark runner + deterministic local mock SSE server."""

from __future__ import annotations

import concurrent.futures
import json
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

from .metrics import BenchmarkSummary, RequestSample, summarize_samples


def _make_mock_sse_handler(chunks: int = 8, ttft_delay_sec: float = 0.015, token_delay_sec: float = 0.004):
    class MockSSEHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

            time.sleep(ttft_delay_sec)
            for idx in range(chunks):
                payload = {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion.chunk",
                    "choices": [{"index": 0, "delta": {"content": f"tok{idx} "}}],
                }
                line = f"data: {json.dumps(payload)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()
                if idx < chunks - 1:
                    time.sleep(token_delay_sec)

            usage_payload = {
                "id": "chatcmpl-mock",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 32, "completion_tokens": chunks * 2},
            }
            self.wfile.write(f"data: {json.dumps(usage_payload)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    return MockSSEHandler


def _execute_openai_sse_request(
    request_id: int,
    url: str,
    model: str,
    prompt: str,
    api_key: Optional[str] = None,
    timeout_sec: float = 30.0,
) -> RequestSample:
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "stream_options": {"include_usage": True},
        }
    ).encode("utf-8")
    headers: Dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
    t_start = time.perf_counter()
    first_token_at: Optional[float] = None
    chunk_tokens = 0
    prompt_tokens = max(1, len(prompt.split()))
    completion_tokens = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        if first_token_at is None:
                            first_token_at = time.perf_counter()
                        chunk_tokens += max(1, len(content.split()))
                usage = event.get("usage")
                if isinstance(usage, dict):
                    prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                    completion_tokens = int(usage.get("completion_tokens", completion_tokens))

        t_end = time.perf_counter()
        if first_token_at is None:
            first_token_at = t_end
        if completion_tokens == 0:
            completion_tokens = chunk_tokens
        return RequestSample(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            ttft_ms=(first_token_at - t_start) * 1000.0,
            total_latency_ms=(t_end - t_start) * 1000.0,
            success=True,
        )
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        t_end = time.perf_counter()
        return RequestSample(
            request_id=request_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=0,
            ttft_ms=0.0,
            total_latency_ms=(t_end - t_start) * 1000.0,
            success=False,
            error=str(exc),
        )


def benchmark_endpoint(
    endpoint: str,
    model: str,
    prompt: str = "Summarize LLM inference optimization techniques.",
    requests: int = 10,
    concurrency: int = 2,
    api_key: Optional[str] = None,
    timeout_sec: float = 30.0,
) -> BenchmarkSummary:
    t0 = time.perf_counter()
    samples: List[RequestSample] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
        futures = [
            pool.submit(_execute_openai_sse_request, idx, endpoint, model, prompt, api_key, timeout_sec)
            for idx in range(requests)
        ]
        for fut in concurrent.futures.as_completed(futures):
            samples.append(fut.result())
    samples.sort(key=lambda s: s.request_id)
    wall_time = time.perf_counter() - t0
    return summarize_samples(model=model, endpoint=endpoint, samples=samples, concurrency=concurrency, wall_time_sec=wall_time)


def run_mock_benchmark(
    model: str = "gemini-3.5-flash-lite",
    requests: int = 6,
    concurrency: int = 2,
    chunks: int = 8,
) -> BenchmarkSummary:
    server = ThreadingHTTPServer(("127.0.0.1", 0), _make_mock_sse_handler(chunks=chunks))
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        endpoint = f"http://127.0.0.1:{port}/v1/chat/completions"
        return benchmark_endpoint(
            endpoint=endpoint,
            model=model,
            requests=requests,
            concurrency=concurrency,
        )
    finally:
        server.shutdown()
        server.server_close()
