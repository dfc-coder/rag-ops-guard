from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from rag_ops_guard import cli
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import ModelTurn
from rag_ops_guard.sre.inspection import DeploymentObservation, SRESettings, inspect_deployment
from tests.unit.test_agent_runtime import Model


@pytest.fixture
def settings(tmp_path: Path) -> SRESettings:
    token = tmp_path / "token"
    token.write_text("test-token")
    return SRESettings(
        sre_api_url="https://cluster.test",
        sre_namespace="lab",
        sre_deployment="demo",
        sre_token_file=token,
    )


@pytest.mark.parametrize(
    ("desired", "available", "updated", "observed", "expected"),
    [
        (3, 3, 3, 2, "ready"),
        (3, 1, 3, 2, "not_ready"),
        (3, 3, 1, 2, "not_ready"),
        (3, 3, 3, 1, "unknown"),
        (0, 0, 0, 2, "scaled_to_zero"),
    ],
)
def test_scoped_read_only_observation(
    settings: SRESettings, desired: int, available: int, updated: int, observed: int, expected: str
) -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.path == "/apis/apps/v1/namespaces/lab/deployments/demo"
        assert request.headers["Authorization"] == "Bearer test-token"
        calls.append(request.method)
        return httpx.Response(
            200,
            json={
                "apiVersion": "apps/v1",
                "kind": "Deployment",
                "metadata": {"name": "demo", "namespace": "lab", "generation": 2},
                "spec": {
                    "replicas": desired,
                    "template": {"metadata": {"annotations": {"private": "untrusted"}}},
                },
                "status": {
                    "observedGeneration": observed,
                    "replicas": desired,
                    "availableReplicas": available,
                    "updatedReplicas": updated,
                },
            },
        )

    report = inspect_deployment(settings, transport=httpx.MockTransport(respond))
    assert report.assessment == expected
    assert report.desired == desired
    assert calls == ["GET"]
    assert "untrusted" not in report.model_dump_json()
    assert "test-token" not in report.model_dump_json()


@pytest.mark.parametrize("status", [302, 401, 403, 404, 503])
def test_failed_observation_never_follows_redirect_or_claims_health(
    settings: SRESettings, status: int
) -> None:
    calls: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(status, headers={"Location": "https://other.test"})

    report = inspect_deployment(settings, transport=httpx.MockTransport(respond))
    assert report.assessment == "unknown"
    assert report.desired is None
    assert len(calls) == 1


@pytest.mark.parametrize("assessment", ["ready", "unknown", "scaled_to_zero"])
def test_sre_non_anomalous_or_unknown_never_loads_generation_or_knowledge(
    monkeypatch: pytest.MonkeyPatch,
    settings: SRESettings,
    assessment: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import rag_ops_guard.sre.inspection as inspection

    monkeypatch.setattr(SRESettings, "from_env", lambda: settings)
    report = DeploymentObservation(
        namespace="lab",
        deployment="demo",
        observed_at=datetime.now(UTC),
        assessment=assessment,
        reason="test",
    )
    monkeypatch.setattr(inspection, "inspect_deployment", lambda _: report)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    monkeypatch.setenv("RAG_OPS_EMBEDDING_DIMENSION", "invalid")
    monkeypatch.setenv("RAG_OPS_RERANKER_BASE_URL", "invalid")
    monkeypatch.setenv("RAG_OPS_SRE_PROMETHEUS_URL", "invalid")
    assert cli._inspect(True) == (2 if assessment == "unknown" else 0)
    assert json.loads(capsys.readouterr().out)["diagnosis"] is None


def test_sre_deficit_keeps_observation_even_if_model_fails_or_is_not_requested(
    monkeypatch: pytest.MonkeyPatch, settings: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    import rag_ops_guard.sre.inspection as inspection

    monkeypatch.setattr(SRESettings, "from_env", lambda: settings)
    report = DeploymentObservation(
        namespace="lab",
        deployment="demo",
        observed_at=datetime.now(UTC),
        desired=3,
        available=1,
        updated=3,
        assessment="not_ready",
        reason="replica_or_rollout_mismatch",
    )
    monkeypatch.setattr(inspection, "inspect_deployment", lambda _: report)
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    assert cli._inspect(False) == 1
    assert json.loads(capsys.readouterr().out)["diagnosis"] is None
    assert cli._inspect(True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["observation"]["available"] == 1
    assert result["diagnosis"]["status"] == "failed"


def test_sre_diagnosis_uses_shared_runtime_and_only_counts(
    monkeypatch: pytest.MonkeyPatch, settings: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    import rag_ops_guard.sre.inspection as inspection

    monkeypatch.setattr(SRESettings, "from_env", lambda: settings)
    report = DeploymentObservation(
        namespace="internal-namespace",
        deployment="internal-app",
        observed_at=datetime.now(UTC),
        desired=3,
        available=1,
        updated=3,
        assessment="not_ready",
        reason="replica_or_rollout_mismatch",
    )
    monkeypatch.setattr(inspection, "inspect_deployment", lambda _: report)
    monkeypatch.setattr(Settings, "from_env", lambda: Settings())
    model = Model([ModelTurn(content="Replica deficit; cause unknown.")])
    monkeypatch.setattr(cli, "build_agent", lambda s: build_agent(s, model=model))
    assert cli._inspect(True) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["diagnosis"]["status"] == "completed"
    assert "replica" in model.messages[0][-1].content
    assert "internal-namespace" not in model.messages[0][-1].content
    assert "internal-app" not in model.messages[0][-1].content
    assert not model.bound
