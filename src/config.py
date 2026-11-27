import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "zatency-forge"
    version: str = "0.1.0"
    bind_host: str = os.getenv("BIND_HOST", "0.0.0.0")
    bind_port: int = int(os.getenv("BIND_PORT", "8087"))
    gateway_api_key: str = os.getenv("FORGE_GATEWAY_KEY", "").strip()
    artifact_registry_uri: str = os.getenv("ARTIFACT_REGISTRY_URI", "local://forge-registry")


settings = Settings()
