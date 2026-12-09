# fuad-ocr

A small GPU OCR service: a FastAPI **gateway** that accepts a batch of page images or a short PDF and a **worker**
that runs the [LightOnOCR](https://huggingface.co/lightonai) vision-language model through
[vLLM](https://github.com/vllm-project/vllm). Each page comes back as plain text (markdown) plus text lines with
bounding boxes and confidence, with offsets in UTF-16 code units so a JavaScript client can slice the text directly.

I built it as the OCR backend for a legal-work desktop app (court filings are often scanned PDFs). This repository is a
cleaned-up, self-contained copy of that service. Identifiers and comments are in Portuguese.

## How it works

```
client ──HTTP──> gateway (CPU) ──HTTP + shared secret──> worker adapter (CPU) ──> vLLM (GPU)
                 auth, limits, PDF rasterisation,         PP-OCR text detector,
                 GPU slot scheduling, health, metrics     line alignment, blank-page guard
```

**Gateway** (`src/fuad_ocr`, `python -m fuad_ocr`)

- `POST /v1/ocr` — multipart body with page images, or a `pdf` part; the multipart body is parsed in memory with a
  hard byte limit (nothing is written to temporary files). PDFs are rasterised with `pypdfium2`.
- Authentication: service tokens (`focr_…`, compared in constant time). Optionally, per-user tokens validated against
  a license server that issues EdDSA-signed JWTs (JWKS with caching); disabled unless configured.
- Two listeners: an internal one (service consumers, `/health`, `/metrics`) and a public one (user tokens only).
  Listeners refuse wildcard addresses; a CIDR can be given and is resolved to the container address.
- Fair GPU scheduling: a fixed number of GPU slots with a per-consumer share, `429` + `Retry-After` when full, and a
  per-request deadline that returns finished pages instead of failing the whole batch.
- Health: background probe of the worker, a synthetic **canary page** whose OCR output is compared with the expected
  text, model/weights hash handshake, optional Uptime Kuma push alerts.
- Prometheus metrics (`/metrics`) without page content, tokens or tenant ids; optional error reporting to a
  Sentry-compatible endpoint (for example GlitchTip) through a minimal built-in client.

**Worker adapter** (`src/fuad_ocr/worker`, `python -m fuad_ocr.worker`)

- Calls vLLM with `logprobs`, aligns generated tokens to text lines found by a PP-OCR detector on CPU, and derives a
  per-line confidence.
- Skips blank pages before they reach the model (the model hallucinates a document on an empty page).
- Verifies the SHA-256 manifest of the mounted weights at start-up, and recycles itself when memory grows, only while
  idle.

What it is **not**: there is no retrieval/RAG, no storage of documents and no UI. Page content is never logged or
written to disk.

## Requirements

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- For the worker: a Linux host with an NVIDIA GPU, the NVIDIA Container Toolkit and the model weights

## Run the tests

```bash
uv sync --frozen
uv run pytest -m "not gpu"
```

The suite runs without a GPU (fake worker and fake vLLM, synthetic pages generated in the tests, property-based tests
with Hypothesis). Tests marked `gpu` talk to a real worker and are skipped unless `FUAD_OCR_WORKER_URL_REAL` and
`FUAD_OCR_WORKER_SEGREDO` are set:

```bash
uv run pytest -m gpu tests/test_worker_gpu.py
```

## Run locally

Gateway only (it starts without a worker; `/health` reports the worker as down):

```bash
cp .env.example .env    # edit the placeholders
set -a; . ./.env; set +a
uv run python -m fuad_ocr
```

Full stack on a GPU host (example, see the comments in the file):

```bash
cp .env.example .env && cp .env.worker.example .env.worker   # edit both
mkdir pesos   # put the LightOnOCR weights and their SHA256SUMS manifest here
docker compose -f docker-compose.gpu.yml up --build
```

Configuration is read from `FUAD_OCR_*` environment variables; any missing or invalid value stops start-up, and the
error message names only the variable, never its value. See `src/fuad_ocr/configuracao.py` and
`src/fuad_ocr/worker/configuracao.py`.

## License

Licensed under the [PolyForm Strict License 1.0.0](https://polyformproject.org/licenses/strict/1.0.0); see [LICENSE](LICENSE).
This is a source-available license, not an open-source license: it allows use for noncommercial purposes, but not
distribution or modification. Model weights, vLLM, PaddleOCR and the other third-party dependencies keep their own licenses.
