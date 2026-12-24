"""Shared read-only observation for one-shot inspection and monitoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from rag_ops_guard.sre import inspection
from rag_ops_guard.sre import telemetry as prom_telemetry

SnapshotAssessment = Literal["anomaly_detected", "unknown", "within_thresholds"]


@dataclass(frozen=True)
class Snapshot:
    deployment: inspection.DeploymentObservation
    telemetry: prom_telemetry.TelemetryObservation | None = None

    @property
    def signals(self) -> dict[str, prom_telemetry.SignalState]:
        state: prom_telemetry.SignalState = "unknown"
        if self.deployment.assessment == "not_ready":
            state = "abnormal"
        elif self.deployment.assessment == "ready" or (
            self.deployment.assessment == "scaled_to_zero" and self.deployment.replicas == 0
        ):
            state = "normal"
        return {
            "replica_or_rollout_mismatch": state,
            **(self.telemetry.signals if self.telemetry else {}),
        }

    @property
    def assessment(self) -> SnapshotAssessment:
        # Preserve the one-shot inspection contract: zero requested is not an anomaly.
        if self.deployment.assessment == "not_ready" or (
            self.telemetry and self.telemetry.assessment == "anomaly_detected"
        ):
            return "anomaly_detected"
        if self.deployment.assessment == "unknown" or (
            self.telemetry and self.telemetry.assessment == "unknown"
        ):
            return "unknown"
        return "within_thresholds"

    @property
    def complete_and_normal(self) -> bool:
        return self.assessment == "within_thresholds" and all(
            state == "normal" for state in self.signals.values()
        )

    def report(self) -> dict[str, object]:
        result: dict[str, object] = {
            "observation": self.deployment.model_dump(mode="json"),
            "diagnosis": None,
        }
        if self.telemetry is not None:
            result["telemetry"] = self.telemetry.model_dump(mode="json")
            result["assessment"] = self.assessment
        return result

    def diagnostic_evidence(self) -> dict[str, object]:
        evidence: dict[str, object] = self.deployment.model_dump(
            include={
                "desired",
                "replicas",
                "available",
                "updated",
                "generation",
                "observed_generation",
                "assessment",
                "reason",
            },
            mode="json",
        )
        if self.telemetry is not None:
            evidence["telemetry"] = self.telemetry.model_dump(mode="json")
        return evidence


def configured_prometheus() -> prom_telemetry.PrometheusSettings | None:
    try:
        return prom_telemetry.PrometheusSettings.from_env()
    except (ValueError, OSError):
        return None


def observe(
    scope: inspection.SRESettings,
    *,
    metrics: bool = False,
    prometheus: prom_telemetry.PrometheusSettings | None = None,
) -> Snapshot:
    deployment = inspection.inspect_deployment(scope)
    metrics_report = None
    if metrics:
        metrics_report = (
            prom_telemetry.collect_telemetry(scope, prometheus)
            if prometheus is not None
            else prom_telemetry.unavailable_telemetry()
        )
    return Snapshot(deployment, metrics_report)
