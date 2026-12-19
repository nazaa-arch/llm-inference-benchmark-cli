# LLM Inference Latency & Cost Benchmark CLI

[![CI](https://github.com/nazaa-arch/llm-inference-benchmark-cli/actions/workflows/ci.yml/badge.svg)](https://github.com/nazaa-arch/llm-inference-benchmark-cli/actions/workflows/ci.yml) ![Update](https://img.shields.io/badge/label-update%20%7C%202026--12--19-2ea44f) ![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)

Zero-dependency Python CLI untuk mengukur **Time-to-First-Token (TTFT)**, **Time-Per-Output-Token (TPOT)**, throughput (`tok/s`), persentil latensi (`p50`/`p95`/`p99`), dan estimasi biaya antar model atau endpoint OpenAI-compatible & Gemini/Ollama.

## Tujuan

Membantu AI Engineer mengevaluasi performa inferensi LLM secara kuantitatif (latensi streaming SSE, skalabilitas konkurensi, dan efisiensi biaya per 1.000 permintaan).

## Fitur Utama

- **Streaming SSE Benchmark**: Mengukur TTFT nyata dari token delta pertama hingga `[DONE]`.
- **Statistik Persentil**: Menghitung `p50`, `p95`, `p99` untuk TTFT dan total latensi serta rata-rata TPOT (`ms/token`).
- **Kalkulator Biaya Bawaan**: Katalog harga bawaan untuk `gemini-3.5-flash-lite`, `gemini-2.5-pro`, `gpt-4o-mini`, `gpt-4o`, `claude-sonnet`, dan `local-ollama` (`$0.00`).
- **Built-in Mock SSE Server (`--mock`)**: Menjalankan simulasi benchmark deterministik secara lokal tanpa API key.

## Instalasi

```bash
git clone https://github.com/nazaa-arch/llm-inference-benchmark-cli.git
cd llm-inference-benchmark-cli
python --version  # Python 3.10+ (hanya Python stdlib)
```

## Contoh Penggunaan

```bash
# 1. Jalankan benchmark simulasi lokal
python -m llm_bench.cli run --mock --model gemini-3.5-flash-lite --requests 10 --concurrency 4

# 2. Benchmark endpoint OpenAI-compatible (mis. Ollama / vLLM / LiteLLM)
python -m llm_bench.cli run --endpoint http://127.0.0.1:11434/v1/chat/completions --model local-ollama --requests 8 --format json

# 3. Lihat tabel harga model
python -m llm_bench.cli models
```

## Pengujian

```bash
python -m unittest discover -s tests -v
```

## Lisensi

[MIT](LICENSE)
