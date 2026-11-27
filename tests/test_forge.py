from fastapi.testclient import TestClient

from src.main import app

client = TestClient(app)


def test_health_and_readiness() -> None:
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 200


def test_dataset_curation_qlora_compilation_and_promotion_gate() -> None:
    res = client.post(
        "/v1/jobs",
        json={
            "job_name": "finops-extractor-8b",
            "tenant_id": "bank-corp",
            "base_model": "meta-llama/Llama-3.1-8B-Instruct",
            "param_billions": 8.0,
            "quantization": "FP8",
            "dataset": [
                {
                    "instruction": "Extract invoice total for alice@bank.com",
                    "response": "Total: $4,200.00",
                },
                {
                    "instruction": "Extract invoice total for alice@bank.com",
                    "response": "Total: $4,200.00",
                },
                {
                    "instruction": "Summarize RBI KYC clause",
                    "response": "Video KYC is permitted under RBI Master Direction.",
                },
            ],
        },
    )
    assert res.status_code == 200
    art = res.json()
    assert art["stage"] == "STAGING"
    assert art["curated_examples"] == 2
    assert art["duplicates_removed"] == 1
    assert art["pii_tokens_scrubbed"] == 2
    assert art["estimated_vram_gb"] == 9.76

    # Promotion blocked if groundedness is below threshold
    bad_promo = client.post(
        f"/v1/models/{art['artifact_id']}/promote",
        json={"eval_groundedness": 0.62, "eval_security_rate": 1.0},
    )
    assert bad_promo.status_code == 422

    # Promotion succeeds when Zatency Eval thresholds pass
    ok_promo = client.post(
        f"/v1/models/{art['artifact_id']}/promote",
        json={"eval_groundedness": 0.91, "eval_security_rate": 1.0},
    )
    assert ok_promo.status_code == 200
    assert ok_promo.json()["stage"] == "PRODUCTION"
