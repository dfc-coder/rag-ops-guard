from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from rag_ops_guard import cli
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import ModelTurn
from rag_ops_guard.sre import observation
from rag_ops_guard.sre.inspection import DeploymentObservation, SRESettings
from rag_ops_guard.sre.monitor import Monitor, WatchSettings
from rag_ops_guard.sre.observation import Snapshot
from rag_ops_guard.sre.telemetry import (
    Metric,
    MetricReading,
    PrometheusSettings,
    assess_telemetry,
)
from tests.unit.test_agent_runtime import Model


def _snapshot(
    *,
    state: str = "ready",
    error: float | None = 0.01,
    p95: float | None = 0.2,
    cpu: float | None = 0.6,
    rate: float | None = 25,
    metrics: bool = True,
    replicas: int = 3,
) -> Snapshot:
    now = datetime.now(UTC)
    deployment = DeploymentObservation(
        namespace="internal-namespace",
        deployment="internal-deployment",
        observed_at=now,
        desired=0 if state == "scaled_to_zero" else 3,
        replicas=replicas,
        available=1 if state == "not_ready" else replicas,
        updated=replicas,
        assessment=state,
        reason="test",
    )
    if not metrics:
        return Snapshot(deployment)
    values: dict[Metric, float | None] = {
        "requests_per_second": rate,
        "error_ratio": error,
        "p95_seconds": p95,
        "cpu_to_requests_ratio": cpu,
    }
    readings = {
        name: MetricReading(value=value, reason="ok" if value is not None else "missing_or_stale")
        for name, value in values.items()
    }
    prom = PrometheusSettings(sre_prometheus_url="https://metrics.test")
    return Snapshot(deployment, assess_telemetry(readings, prom, now))


def test_one_incident_only_after_consecutive_same_finding() -> None:
    monitor = Monitor(WatchSettings(confirm_cycles=3, recover_cycles=2))
    assert monitor.update(_snapshot(cpu=1.1))["transition"] == "none"
    assert monitor.update(_snapshot(error=0.2))["transition"] == "none"
    assert monitor.update(_snapshot(cpu=1.1))["transition"] == "none"
    assert monitor.update(_snapshot(cpu=1.1))["transition"] == "none"
    opened = monitor.update(_snapshot(cpu=1.1))
    assert opened["transition"] == "opened"
    assert opened["confirmed_findings"] == ["high_cpu_to_requests_ratio"]
    assert opened["incident_id"]
    for _ in range(5):
        repeated = monitor.update(_snapshot(cpu=1.1))
        assert repeated["incident_id"] == opened["incident_id"]
        assert repeated["transition"] == "none"

    # New sustained evidence enriches the same incident, not a new one.
    for _ in range(2):
        assert monitor.update(_snapshot(cpu=1.1, p95=1.0))["transition"] == "none"
    updated = monitor.update(_snapshot(cpu=1.1, p95=1.0))
    assert updated["transition"] == "updated"
    assert updated["incident_id"] == opened["incident_id"]
    assert updated["confirmed_findings"] == ["high_cpu_to_requests_ratio", "high_p95_latency"]


def test_unknown_breaks_confirmation_and_never_resolves_incident() -> None:
    monitor = Monitor(WatchSettings(confirm_cycles=2, recover_cycles=2))
    monitor.update(_snapshot(p95=1.0))
    assert monitor.update(_snapshot(p95=None))["abnormal_streaks"] == {}
    assert monitor.update(_snapshot(p95=1.0))["transition"] == "none"
    opened = monitor.update(_snapshot(p95=1.0))
    assert opened["transition"] == "opened"
    assert monitor.update(_snapshot())["recovery_streak"] == 1
    gap = monitor.update(_snapshot(error=None))
    assert gap["transition"] == "none"
    assert gap["incident_open"] is True
    assert gap["recovery_streak"] == 0
    # Low traffic leaves HTTP signal state unknown even with finite readings.
    low = monitor.update(_snapshot(rate=0.1))
    assert low["signals"]["high_p95_latency"] == "unknown"
    assert low["incident_id"] == opened["incident_id"]
    assert low["recovery_streak"] == 0
    assert monitor.update(_snapshot())["recovery_streak"] == 1
    resolved = monitor.update(_snapshot())
    assert resolved["transition"] == "resolved"
    assert resolved["incident_id"] == opened["incident_id"]
    assert resolved["incident_open"] is False
    assert monitor.update(_snapshot())["incident_id"] is None
    monitor.update(_snapshot(p95=1.0))
    reopened = monitor.update(_snapshot(p95=1.0))
    assert reopened["transition"] == "opened"
    assert reopened["incident_id"] != opened["incident_id"]


def test_kubernetes_unknown_and_zero_requested_are_not_recovery() -> None:
    monitor = Monitor(WatchSettings(confirm_cycles=1, recover_cycles=2))
    opened = monitor.update(_snapshot(state="not_ready", metrics=False))
    assert opened["transition"] == "opened"
    assert monitor.update(_snapshot(state="unknown", metrics=False))["recovery_streak"] == 0
    assert monitor.update(_snapshot(state="scaled_to_zero", metrics=False))["recovery_streak"] == 0
    assert (
        monitor.update(_snapshot(state="scaled_to_zero", metrics=False, replicas=0))[
            "recovery_streak"
        ]
        == 1
    )
    assert monitor.update(_snapshot(state="ready", metrics=False))["transition"] == "resolved"


@pytest.fixture
def scope(tmp_path: Path) -> SRESettings:
    token = tmp_path / "token"
    token.write_text("test-token")
    return SRESettings(
        sre_api_url="https://cluster.test",
        sre_namespace="internal-namespace",
        sre_deployment="internal-deployment",
        sre_token_file=token,
    )


def test_watch_diagnoses_only_on_opening_and_keeps_polling(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    samples = iter(
        [
            _snapshot(),
            _snapshot(p95=1),
            _snapshot(p95=1),
            _snapshot(p95=1, cpu=1.0),
            _snapshot(cpu=1.0, p95=1),
            _snapshot(p95=None),
            _snapshot(),
            _snapshot(),
            _snapshot(error=0.2),
            _snapshot(error=0.2),
        ]
    )
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(
        observation,
        "configured_prometheus",
        lambda: PrometheusSettings(sre_prometheus_url="https://metrics.test"),
    )
    monkeypatch.setattr(observation, "observe", lambda *args, **kwargs: next(samples))
    monkeypatch.setattr(Settings, "from_env", lambda: Settings())
    model = Model([ModelTurn(content="First incident."), ModelTurn(content="Second incident.")])
    monkeypatch.setattr(cli, "build_agent", lambda s: build_agent(s, model=model))
    sleeps: list[int] = []
    monkeypatch.setattr(cli.time, "sleep", sleeps.append)

    assert cli._watch(True, metrics=True, interval=120, confirm=2, recover=2, cycles=10) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert len(rows) == 10
    assert [row["monitor"]["transition"] for row in rows] == [
        "none",
        "none",
        "opened",
        "none",
        "updated",
        "none",
        "none",
        "resolved",
        "none",
        "opened",
    ]
    assert [i for i, row in enumerate(rows) if row["diagnosis"] is not None] == [2, 9]
    assert len(model.messages) == 2
    assert not model.bound
    assert "high_p95_latency" in model.messages[0][-1].content
    assert "internal-namespace" not in model.messages[0][-1].content
    assert "internal-deployment" not in model.messages[0][-1].content
    assert "test-token" not in model.messages[0][-1].content
    assert sleeps == [120] * 9


def test_watch_failed_diagnosis_does_not_retry_or_drop_observation(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(
        observation, "observe", lambda *a, **kw: _snapshot(state="not_ready", metrics=False)
    )
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    assert cli._watch(True, metrics=False, interval=15, confirm=1, recover=2, cycles=3) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["monitor"]["transition"] == "opened"
    assert rows[0]["diagnosis"]["status"] == "failed"
    assert rows[0]["observation"]["available"] == 1
    assert all(row["diagnosis"] is None for row in rows[1:])
    assert all(row["monitor"]["incident_open"] for row in rows)


def test_watch_without_opt_in_never_loads_model_or_knowledge(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(
        observation, "observe", lambda *a, **kw: _snapshot(state="not_ready", metrics=False)
    )
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    monkeypatch.setenv("RAG_OPS_EMBEDDING_DIMENSION", "invalid")
    assert cli._watch(False, metrics=False, interval=15, confirm=1, recover=2, cycles=2) == 0
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert all(row["diagnosis"] is None for row in rows)
    assert rows[0]["monitor"]["transition"] == "opened"


def test_watch_rejects_interval_that_can_repeat_recording_sample(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings
) -> None:
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(
        observation,
        "configured_prometheus",
        lambda: PrometheusSettings(
            sre_prometheus_url="https://metrics.test", sre_prometheus_freshness_seconds=90
        ),
    )

    def never_observe(*args: object, **kwargs: object) -> Snapshot:
        pytest.fail("invalid interval must not start polling")

    monkeypatch.setattr(observation, "observe", never_observe)
    with pytest.raises(ValueError, match="interval must exceed"):
        cli._watch(False, metrics=True, interval=90, confirm=2, recover=2, cycles=1)


def test_watch_interrupt_returns_without_traceback(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(observation, "observe", lambda *a, **kw: _snapshot(metrics=False))

    def interrupt(_: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli.time, "sleep", interrupt)
    assert cli._watch(False, metrics=False, interval=15, confirm=3, recover=2, cycles=None) == 130
    assert len(capsys.readouterr().out.splitlines()) == 1


def test_watch_cli_arguments_and_missing_metrics(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    import sys

    import rag_ops_guard.sre.inspection as inspection

    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(inspection, "inspect_deployment", lambda _: _snapshot().deployment)
    monkeypatch.setattr(observation, "configured_prometheus", lambda: None)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    monkeypatch.setattr(
        sys, "argv", ["rag-ops", "sre", "watch", "--metrics", "--diagnose", "--cycles", "1"]
    )
    assert cli.main() == 0
    row = json.loads(capsys.readouterr().out)
    assert row["observation"]["assessment"] == "ready"
    assert row["telemetry"]["assessment"] == "unknown"
    assert row["assessment"] == "unknown"
    assert row["monitor"]["incident_open"] is False
    assert row["diagnosis"] is None
