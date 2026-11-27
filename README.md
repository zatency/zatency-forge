# Zatency Forge

**Enterprise SLM Fine-Tuning, Knowledge Distillation & Quantization Pipeline.**

Compiles domain-tuned Small Language Models (`7B–14B`) from enterprise datasets—enforcing pre-training PII/secret hygiene, dataset deduplication, reproducible QLoRA training manifests, `FP8` / `AWQ` / `GGUF` quantization sizing, and `Zatency Eval` production promotion gates.

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![Zatency](https://img.shields.io/badge/Engineered%20by-Zatency-0f172a.svg)](https://zatency.com)

---

## Architecture Overview

```text
                       ┌──────────────────────────────────────┐
                       │  Domain Instruction Dataset + Config │
                       │  POST /v1/jobs  (QLoRA + FP8/AWQ)    │
                       └──────────────────┬───────────────────┘
                                          │
                                          ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                         Zatency Forge ModelOps Pipeline                         │
│                                                                                 │
│  1. Pre-Training PII Scrubber  ──► Redacts emails, SSNs & keys before GPU runs  │
│  2. SHA-256 Deduplicator       ──► Removes duplicate rows & hashes dataset_sha  │
│  3. QLoRA & Quant Compiler     ──► Generates PEFT manifest, VRAM & vLLM command │
│  4. Eval-Gated Promotion       ──► Blocks STAGING -> PRODUCTION until Eval passes│
└─────────────────────────────────────────┬───────────────────────────────────────┘
                                          │
                                          ▼
                       ┌──────────────────────────────────────┐
                       │  vLLM / TensorRT-LLM / Zatency Edge  │
                       │  (Sub-45ms Domain SLM Runtime)       │
                       └──────────────────────────────────────┘
```

### Core Capabilities
* **Pre-Training PII & Secret Hygiene:** Automatically scrubs emails, SSNs, and API credentials (`sk-...`, `zsk-...`, `AKIA...`) from fine-tuning datasets before weights are trained so models never memorize sensitive data.
* **Deterministic Dataset Fingerprinting:** Deduplicates instruction-response pairs and computes a canonical `dataset_sha256` lineage hash for SOC 2 and EU AI Act model provenance.
* **QLoRA & Quantization Sizing (`FP8`, `AWQ`, `GGUF`):** Calculates exact GPU VRAM footprints, target p99 latency budgets, and ready-to-run `vllm serve` deployment commands.
* **Eval-Gated Model Promotion:** Requires passing `Zatency Eval` groundedness and `100%` red-team security scores before promoting an artifact from `STAGING` to `PRODUCTION`.

---

## Quickstart (30 Seconds)

```bash
git clone https://github.com/zatency/zatency-forge.git
cd zatency-forge
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
ruff check src tests
python -m pytest -v
uvicorn src.main:app --host 0.0.0.0 --port 8087
```

---

## Observability Endpoints
* **`GET /health`** — Service liveness probe and active artifact registry URI.
* **`GET /ready`** — Readiness probe.
* **`GET /metrics`** — Prometheus exposition endpoint (`zatency_forge_jobs_total`).

---

## Open-Core vs. Enterprise Edition

| Capability | Community Edition (Apache 2.0) | Zatency Forge Enterprise |
| :--- | :---: | :---: |
| Pre-training PII scrubber & SHA-256 dataset deduplication | ✅ | ✅ |
| QLoRA manifest compiler, VRAM sizing & `vllm serve` generator | ✅ | ✅ |
| Eval-gated `STAGING` -> `PRODUCTION` model registry | ✅ | ✅ |
| Multi-node PyTorch FSDP / DeepSpeed GPU training orchestrator | Roadmap | ✅ |
| Teacher-to-Student synthetic distillation (`70B` -> `8B` SLM) | — | ✅ |
| NVIDIA TensorRT-LLM & NIM container builder pipeline | — | ✅ |

👉 **[Schedule an Architecture Session at zatency.com](https://zatency.com/contact)**

## License
Licensed under the [Apache License 2.0](LICENSE).
