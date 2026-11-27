import time
import uuid

from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, Counter, generate_latest

from .auth import verify_forge_auth
from .config import settings
from .forge_engine import SlmForgeEngine
from .models import ForgedModelArtifact, ForgeJobRequest, PromoteModelRequest

app = FastAPI(
    title="Zatency Forge",
    version=settings.version,
    description="Enterprise SLM fine-tuning, knowledge distillation, and quantization pipeline.",
)

forge = SlmForgeEngine()

JOBS_EXECUTED = Counter(
    "zatency_forge_jobs_total", "Total SLM fine-tuning & quantization jobs compiled", ["quantization"]
)


@app.middleware("http")
async def tracing_and_security_headers(request: Request, call_next):
    req_id = request.headers.get("X-Request-ID") or f"zfg-req-{uuid.uuid4().hex[:10]}"
    t0 = time.perf_counter()
    response: Response = await call_next(request)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    response.headers["X-Request-ID"] = req_id
    response.headers["X-Response-Time-Ms"] = str(elapsed_ms)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
async def health() -> dict:
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.version,
        "registry": settings.artifact_registry_uri,
    }


@app.get("/ready")
async def readiness() -> dict:
    return {"status": "ready"}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/v1/jobs",
    response_model=ForgedModelArtifact,
    dependencies=[Depends(verify_forge_auth)],
)
async def submit_forge_job(payload: ForgeJobRequest) -> ForgedModelArtifact:
    try:
        artifact = forge.run_forge_job(payload)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    JOBS_EXECUTED.labels(quantization=artifact.quantization.value).inc()
    return artifact


@app.get(
    "/v1/models",
    response_model=list[ForgedModelArtifact],
    dependencies=[Depends(verify_forge_auth)],
)
async def list_forged_models(tenant_id: str | None = None) -> list[ForgedModelArtifact]:
    return forge.list_artifacts(tenant_id=tenant_id)


@app.post(
    "/v1/models/{artifact_id}/promote",
    response_model=ForgedModelArtifact,
    dependencies=[Depends(verify_forge_auth)],
)
async def promote_model_to_production(
    artifact_id: str, gate: PromoteModelRequest
) -> ForgedModelArtifact:
    try:
        return forge.promote_artifact(artifact_id, gate)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=str(exc)) from exc
