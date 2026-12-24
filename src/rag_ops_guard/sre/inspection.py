"""One scoped, read-only Kubernetes Deployment observation."""

from __future__ import annotations

import ssl
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import httpx
from pydantic import BaseModel, Field, model_validator

from rag_ops_guard.config import EnvSettings, _validate_url

Assessment = Literal["ready", "not_ready", "scaled_to_zero", "unknown"]


class SRESettings(EnvSettings):
    sre_api_url: str
    sre_namespace: str = Field(pattern=r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$", max_length=63)
    sre_deployment: str = Field(pattern=r"^[a-z0-9]([a-z0-9-]*[a-z0-9])?$", max_length=63)
    sre_token_file: Path
    sre_ca_file: Path | None = None

    @model_validator(mode="after")
    def _validate_endpoint(self) -> Self:
        _validate_url(self.sre_api_url, https_only=True)
        if httpx.URL(self.sre_api_url).path not in ("", "/"):
            raise ValueError("SRE API URL must be the API server origin")
        return self


class DeploymentObservation(BaseModel):
    namespace: str
    deployment: str
    observed_at: datetime
    desired: int | None = Field(default=None, ge=0)
    replicas: int | None = Field(default=None, ge=0)
    available: int | None = Field(default=None, ge=0)
    updated: int | None = Field(default=None, ge=0)
    generation: int | None = Field(default=None, ge=1)
    observed_generation: int | None = Field(default=None, ge=0)
    assessment: Assessment = "unknown"
    reason: str


class _Metadata(BaseModel):
    name: str
    namespace: str
    generation: int = Field(ge=1)


class _Spec(BaseModel):
    replicas: int = Field(default=1, ge=0)


class _Status(BaseModel):
    observedGeneration: int = Field(default=0, ge=0)
    replicas: int = Field(default=0, ge=0)
    availableReplicas: int = Field(default=0, ge=0)
    updatedReplicas: int = Field(default=0, ge=0)


class _Deployment(BaseModel):
    apiVersion: Literal["apps/v1"]
    kind: Literal["Deployment"]
    metadata: _Metadata
    spec: _Spec
    status: _Status = Field(default_factory=_Status)


def inspect_deployment(
    settings: SRESettings, *, transport: httpx.BaseTransport | None = None
) -> DeploymentObservation:
    """Never accepts model-provided targets or returns raw API objects."""
    observed_at = datetime.now(UTC)
    try:
        token = settings.sre_token_file.read_text(encoding="utf-8").strip()
        if not token:
            raise ValueError("empty token")
        tls = ssl.create_default_context(
            cafile=str(settings.sre_ca_file) if settings.sre_ca_file else None
        )
        path = (
            f"/apis/apps/v1/namespaces/{settings.sre_namespace}"
            f"/deployments/{settings.sre_deployment}"
        )
        with httpx.Client(
            base_url=settings.sre_api_url,
            verify=tls,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            follow_redirects=False,
            trust_env=False,
            timeout=5,
            transport=transport,
        ) as client:
            response = client.get(path)
            response.raise_for_status()
            deployment = _Deployment.model_validate(response.json(), strict=True)
        if (deployment.metadata.namespace, deployment.metadata.name) != (
            settings.sre_namespace,
            settings.sre_deployment,
        ):
            raise ValueError("unexpected deployment identity")
    except (httpx.HTTPError, ValueError, OSError):
        return DeploymentObservation(
            namespace=settings.sre_namespace,
            deployment=settings.sre_deployment,
            observed_at=observed_at,
            reason="observation_unavailable",
        )

    desired = deployment.spec.replicas
    status = deployment.status
    assessment: Assessment
    if status.observedGeneration != deployment.metadata.generation:
        assessment, reason = "unknown", "controller_has_not_observed_generation"
    elif desired == 0:
        assessment, reason = "scaled_to_zero", "zero_replicas_requested"
    elif (
        status.replicas != desired
        or status.availableReplicas < desired
        or status.updatedReplicas != desired
    ):
        assessment, reason = "not_ready", "replica_or_rollout_mismatch"
    else:
        assessment, reason = "ready", "desired_replicas_available_and_updated"
    return DeploymentObservation(
        namespace=settings.sre_namespace,
        deployment=settings.sre_deployment,
        observed_at=observed_at,
        desired=desired,
        replicas=status.replicas,
        available=status.availableReplicas,
        updated=status.updatedReplicas,
        generation=deployment.metadata.generation,
        observed_generation=status.observedGeneration,
        assessment=assessment,
        reason=reason,
    )
