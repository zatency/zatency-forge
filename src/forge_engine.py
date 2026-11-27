import uuid

from .curation import curate_training_dataset
from .models import (
    ForgedModelArtifact,
    ForgeJobRequest,
    PromoteModelRequest,
    QuantizationTarget,
)

_BYTES_PER_PARAM: dict[QuantizationTarget, float] = {
    QuantizationTarget.BF16: 2.0,
    QuantizationTarget.FP8: 1.0,
    QuantizationTarget.AWQ_INT4: 0.55,
    QuantizationTarget.GGUF_Q4_K_M: 0.52,
}


class SlmForgeEngine:
    """Compiles QLoRA fine-tuning manifests, VRAM budgets & quantized SLM artifacts."""

    def __init__(self) -> None:
        self._artifacts: dict[str, ForgedModelArtifact] = {}

    def run_forge_job(self, req: ForgeJobRequest) -> ForgedModelArtifact:
        curated, dupes, scrubbed, dataset_sha = curate_training_dataset(req.dataset)
        if not curated:
            raise ValueError("Dataset contains zero valid examples after curation")

        artifact_id = f"zslm-{uuid.uuid4().hex[:10]}"
        bpp = _BYTES_PER_PARAM[req.quantization]
        # Model weights + KV cache headroom (22%)
        est_vram_gb = round((req.param_billions * bpp) * 1.22, 2)
        est_p99_ms = round(14.0 + (req.param_billions * bpp * 2.1), 2)

        quant_flag = (
            "--quantization fp8"
            if req.quantization == QuantizationTarget.FP8
            else "--quantization awq"
            if req.quantization == QuantizationTarget.AWQ_INT4
            else "--dtype bfloat16"
        )
        vllm_cmd = (
            f"vllm serve zatency/{req.job_name}-{req.quantization.value.lower()} "
            f"{quant_flag} --max-model-len 8192 --port 8000"
        )

        manifest = {
            "base_model": req.base_model,
            "peft_method": "QLoRA",
            "lora_rank": req.lora_rank,
            "lora_alpha": req.lora_alpha,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            "epochs": req.epochs,
            "lr_scheduler": "cosine",
            "quantization_target": req.quantization.value,
            "dataset_sha256": dataset_sha,
        }

        artifact = ForgedModelArtifact(
            artifact_id=artifact_id,
            job_name=req.job_name,
            tenant_id=req.tenant_id,
            base_model=req.base_model,
            quantization=req.quantization,
            stage="STAGING",
            curated_examples=len(curated),
            duplicates_removed=dupes,
            pii_tokens_scrubbed=scrubbed,
            estimated_vram_gb=est_vram_gb,
            estimated_p99_latency_ms=est_p99_ms,
            dataset_sha256=dataset_sha,
            vllm_launch_command=vllm_cmd,
            manifest=manifest,
        )
        self._artifacts[artifact_id] = artifact
        return artifact

    def get_artifact(self, artifact_id: str) -> ForgedModelArtifact | None:
        return self._artifacts.get(artifact_id)

    def list_artifacts(self, tenant_id: str | None = None) -> list[ForgedModelArtifact]:
        items = list(self._artifacts.values())
        if not tenant_id:
            return items
        return [a for a in items if a.tenant_id == tenant_id]

    def promote_artifact(
        self, artifact_id: str, gate: PromoteModelRequest
    ) -> ForgedModelArtifact:
        art = self._artifacts.get(artifact_id)
        if art is None:
            raise KeyError(f"Model artifact '{artifact_id}' not found")
        if gate.eval_security_rate < 1.0:
            raise ValueError("Promotion blocked: security pass rate must be 1.0")
        if gate.eval_groundedness < gate.min_groundedness_gate:
            raise ValueError(
                f"Promotion blocked: groundedness {gate.eval_groundedness} < {gate.min_groundedness_gate}"
            )

        promoted = art.model_copy(update={"stage": "PRODUCTION"})
        self._artifacts[artifact_id] = promoted
        return promoted
