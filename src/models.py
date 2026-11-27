from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class QuantizationTarget(str, Enum):
    FP8 = "FP8"
    AWQ_INT4 = "AWQ_INT4"
    GGUF_Q4_K_M = "GGUF_Q4_K_M"
    BF16 = "BF16"


class TrainingExample(BaseModel):
    instruction: str = Field(..., min_length=4)
    context: str = Field(default="")
    response: str = Field(..., min_length=2)


class ForgeJobRequest(BaseModel):
    job_name: str = Field(..., min_length=1)
    tenant_id: str = Field(default="default", min_length=1)
    base_model: str = Field(default="meta-llama/Llama-3.1-8B-Instruct")
    param_billions: float = Field(default=8.0, gt=0.1, le=70.0)
    lora_rank: int = Field(default=16, ge=4, le=128)
    lora_alpha: int = Field(default=32, ge=8, le=256)
    epochs: int = Field(default=3, ge=1, le=20)
    quantization: QuantizationTarget = Field(default=QuantizationTarget.FP8)
    dataset: list[TrainingExample] = Field(..., min_length=1, max_length=2000)


class PromoteModelRequest(BaseModel):
    eval_groundedness: float = Field(..., ge=0.0, le=1.0)
    eval_security_rate: float = Field(..., ge=0.0, le=1.0)
    min_groundedness_gate: float = Field(default=0.80, ge=0.0, le=1.0)


class ForgedModelArtifact(BaseModel):
    artifact_id: str
    job_name: str
    tenant_id: str
    base_model: str
    quantization: QuantizationTarget
    stage: str
    curated_examples: int
    duplicates_removed: int
    pii_tokens_scrubbed: int
    estimated_vram_gb: float
    estimated_p99_latency_ms: float
    dataset_sha256: str
    vllm_launch_command: str
    manifest: dict[str, Any]
