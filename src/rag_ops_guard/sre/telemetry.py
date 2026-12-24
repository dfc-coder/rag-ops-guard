"""Read scoped, pre-aggregated Prometheus workload telemetry; no model-generated queries."""

from __future__ import annotations

import math
import ssl
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Self

import httpx
from pydantic import BaseModel, Field, model_validator

from rag_ops_guard.config import EnvSettings, _validate_url
from rag_ops_guard.sre.inspection import SRESettings

Metric = Literal["requests_per_second", "error_ratio", "p95_seconds", "cpu_to_requests_ratio"]
MetricReason = Literal["ok", "missing_or_stale", "invalid_response", "unavailable"]
TelemetryAssessment = Literal["within_thresholds", "anomaly_detected", "unknown"]
SignalState = Literal["normal", "abnormal", "unknown"]

# A recording rule is an explicit, operator-reviewed mapping, not a model-provided query.
_RECORDS: dict[Metric, str] = {
    "requests_per_second": "rag_ops:http_requests:rate5m",
    "error_ratio": "rag_ops:http_5xx:ratio5m",
    "p95_seconds": "rag_ops:http_latency_seconds:p95_5m",
    "cpu_to_requests_ratio": "rag_ops:cpu_to_requests:ratio5m",
}


class PrometheusSettings(EnvSettings):
    sre_prometheus_url: str
    sre_prometheus_token_file: Path | None = None
    sre_prometheus_ca_file: Path | None = None
    sre_prometheus_freshness_seconds: int = Field(default=90, ge=15, le=300)
    sre_min_requests_per_second: float = Field(default=1.0, gt=0, allow_inf_nan=False)
    sre_request_rate_limit: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    sre_error_ratio_limit: float = Field(default=0.05, ge=0, le=1)
    sre_p95_seconds_limit: float = Field(default=0.5, gt=0, allow_inf_nan=False)
    sre_cpu_to_requests_limit: float = Field(default=0.85, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _validate_endpoint(self) -> Self:
        _validate_url(self.sre_prometheus_url)
        url = httpx.URL(self.sre_prometheus_url)
        if url.path not in ("", "/"):
            raise ValueError("Prometheus URL must be the API server origin")
        if url.scheme == "http" and (
            url.host not in ("127.0.0.1", "::1") or self.sre_prometheus_token_file is not None
        ):
            raise ValueError("Prometheus needs HTTPS except unauthenticated literal loopback")
        return self


class MetricReading(BaseModel):
    value: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    reason: MetricReason


class TelemetryObservation(BaseModel):
    evaluated_at: datetime
    readings: dict[Metric, MetricReading]
    assessment: TelemetryAssessment
    findings: list[str] = Field(default_factory=list)
    signals: dict[str, SignalState] = Field(default_factory=dict)
    limits: dict[str, float] = Field(default_factory=dict)
    reason: str


def _query(record: str, scope: SRESettings, freshness_seconds: int) -> str:
    # The namespace and Deployment are validated DNS labels from operator settings.
    selector = f'{record}{{namespace="{scope.sre_namespace}",deployment="{scope.sre_deployment}"}}'
    # Filter the actual recording-rule sample timestamp, not the instant-query evaluation time.
    return f"{selector} and (time() - timestamp({selector}) <= {freshness_seconds})"


def _read(
    client: httpx.Client,
    metric: Metric,
    scope: SRESettings,
    evaluation: float,
    freshness_seconds: int,
) -> MetricReading:
    try:
        response = client.get(
            "/api/v1/query",
            params={
                "query": _query(_RECORDS[metric], scope, freshness_seconds),
                "time": str(evaluation),
                "timeout": "3s",
                "limit": "2",
            },
        )
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError):
        return MetricReading(reason="unavailable")

    try:
        if payload["status"] != "success" or payload.get("warnings") or payload.get("infos"):
            raise ValueError("incomplete query response")
        data = payload["data"]
        if data["resultType"] != "vector" or not isinstance(data["result"], list):
            raise ValueError("expected vector result")
        samples = data["result"]
        if not samples:
            return MetricReading(reason="missing_or_stale")
        if len(samples) != 1:
            raise ValueError("expected one scoped series")
        sample = samples[0]
        labels = sample["metric"]
        if (labels["namespace"], labels["deployment"]) != (
            scope.sre_namespace,
            scope.sre_deployment,
        ):
            raise ValueError("unexpected scope")
        # Match the fixed recording rule and reject ambiguous labels.
        if set(labels) - {"namespace", "deployment", "__name__"}:
            raise ValueError("unexpected series labels")
        if "__name__" in labels and labels["__name__"] != _RECORDS[metric]:
            raise ValueError("unexpected series name")
        timestamp, raw_value = sample["value"]
        if not isinstance(timestamp, (float, int)) or isinstance(timestamp, bool):
            raise ValueError("invalid timestamp")
        if not math.isfinite(timestamp) or abs(timestamp - evaluation) > 1:
            raise ValueError("unexpected evaluation time")
        if not isinstance(raw_value, str):
            raise ValueError("expected Prometheus string sample")
        value = float(raw_value)
        if not math.isfinite(value) or value < 0 or (metric == "error_ratio" and value > 1):
            raise ValueError("invalid metric domain")
        return MetricReading(value=value, reason="ok")
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return MetricReading(reason="invalid_response")


def unavailable_telemetry(*, reason: str = "configuration_unavailable") -> TelemetryObservation:
    return TelemetryObservation(
        evaluated_at=datetime.now(UTC),
        readings={metric: MetricReading(reason="unavailable") for metric in _RECORDS},
        assessment="unknown",
        signals={
            "high_error_ratio": "unknown",
            "high_p95_latency": "unknown",
            "high_cpu_to_requests_ratio": "unknown",
        },
        reason=reason,
    )


def collect_telemetry(
    scope: SRESettings,
    settings: PrometheusSettings,
    *,
    transport: httpx.BaseTransport | None = None,
) -> TelemetryObservation:
    """Four bounded instant queries on the same evaluation time and workload."""
    evaluated_at = datetime.now(UTC)
    try:
        headers = {"Accept": "application/json"}
        if settings.sre_prometheus_token_file is not None:
            token = settings.sre_prometheus_token_file.read_text(encoding="utf-8").strip()
            if not token:
                raise ValueError("empty Prometheus token")
            headers["Authorization"] = f"Bearer {token}"
        tls = ssl.create_default_context(
            cafile=str(settings.sre_prometheus_ca_file) if settings.sre_prometheus_ca_file else None
        )
        with httpx.Client(
            base_url=settings.sre_prometheus_url,
            verify=tls,
            headers=headers,
            follow_redirects=False,
            trust_env=False,
            timeout=5,
            transport=transport,
        ) as client:
            readings = {
                metric: _read(
                    client,
                    metric,
                    scope,
                    evaluated_at.timestamp(),
                    settings.sre_prometheus_freshness_seconds,
                )
                for metric in _RECORDS
            }
    except (httpx.HTTPError, ValueError, OSError):
        return unavailable_telemetry(reason="connection_unavailable")

    return assess_telemetry(readings, settings, evaluated_at)


def assess_telemetry(
    readings: dict[Metric, MetricReading],
    settings: PrometheusSettings,
    evaluated_at: datetime,
) -> TelemetryObservation:
    limits = {
        "min_requests_per_second": settings.sre_min_requests_per_second,
        "error_ratio": settings.sre_error_ratio_limit,
        "p95_seconds": settings.sre_p95_seconds_limit,
        "cpu_to_requests_ratio": settings.sre_cpu_to_requests_limit,
    }
    rate = readings["requests_per_second"].value
    enough_traffic = rate is not None and rate >= settings.sre_min_requests_per_second
    signals: dict[str, SignalState] = {}
    if settings.sre_request_rate_limit is not None:
        limits["request_rate"] = settings.sre_request_rate_limit
        signals["high_request_rate"] = _signal(rate, settings.sre_request_rate_limit)
    checks: tuple[tuple[Metric, float, bool, str], ...] = (
        ("error_ratio", settings.sre_error_ratio_limit, enough_traffic, "high_error_ratio"),
        ("p95_seconds", settings.sre_p95_seconds_limit, enough_traffic, "high_p95_latency"),
        (
            "cpu_to_requests_ratio",
            settings.sre_cpu_to_requests_limit,
            True,
            "high_cpu_to_requests_ratio",
        ),
    )
    for metric, limit, eligible, finding in checks:
        reading = readings[metric].value
        signals[finding] = _signal(reading if eligible else None, limit)

    findings = [name for name, state in signals.items() if state == "abnormal"]
    complete = all(item.value is not None for item in readings.values())
    assessment: TelemetryAssessment
    if findings:
        assessment, reason = "anomaly_detected", "threshold_exceeded"
    elif not complete:
        assessment, reason = "unknown", "incomplete_telemetry"
    elif not enough_traffic:
        assessment, reason = "unknown", "insufficient_request_volume"
    else:
        assessment, reason = "within_thresholds", "all_observed_signals_within_limits"
    return TelemetryObservation(
        evaluated_at=evaluated_at,
        readings=readings,
        assessment=assessment,
        findings=findings,
        signals=signals,
        limits=limits,
        reason=reason,
    )


def _signal(value: float | None, limit: float) -> SignalState:
    if value is None:
        return "unknown"
    return "abnormal" if value > limit else "normal"
