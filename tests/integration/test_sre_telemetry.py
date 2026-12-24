from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from rag_ops_guard import cli
from rag_ops_guard.app import build_agent
from rag_ops_guard.config import Settings
from rag_ops_guard.ports.interfaces import ModelTurn
from rag_ops_guard.sre import inspection, telemetry
from rag_ops_guard.sre.inspection import DeploymentObservation, SRESettings
from rag_ops_guard.sre.telemetry import PrometheusSettings, collect_telemetry
from tests.unit.test_agent_runtime import Model

RECORDS = {
    "rag_ops:http_requests:rate5m": "20",
    "rag_ops:http_5xx:ratio5m": "0.01",
    "rag_ops:http_latency_seconds:p95_5m": "0.20",
    "rag_ops:cpu_to_requests:ratio5m": "0.6",
}


@pytest.fixture
def scope(tmp_path: Path) -> SRESettings:
    token = tmp_path / "kube-token"
    token.write_text("kube-test-token")
    return SRESettings(
        sre_api_url="https://cluster.test",
        sre_namespace="lab",
        sre_deployment="demo",
        sre_token_file=token,
    )


@pytest.fixture
def prom(tmp_path: Path) -> PrometheusSettings:
    token = tmp_path / "prom-token"
    token.write_text("prom-test-token")
    return PrometheusSettings(
        sre_prometheus_url="https://metrics.test", sre_prometheus_token_file=token
    )


def _sample(request: httpx.Request, value: str) -> dict[str, Any]:
    return {
        "status": "success",
        "data": {
            "resultType": "vector",
            "result": [
                {
                    "metric": {"namespace": "lab", "deployment": "demo"},
                    "value": [float(request.url.params["time"]), value],
                }
            ],
        },
    }


def test_four_scoped_metrics_share_evaluation_time_and_credentials(
    scope: SRESettings, prom: PrometheusSettings
) -> None:
    times: set[str] = set()
    records: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "GET"
        assert request.url.host == "metrics.test"
        assert request.url.path == "/api/v1/query"
        assert request.headers["Authorization"] == "Bearer prom-test-token"
        query = request.url.params["query"]
        record = query.split("{")[0]
        assert record in RECORDS
        selector = record + '{namespace="lab",deployment="demo"}'
        assert query == f"{selector} and (time() - timestamp({selector}) <= 90)"
        assert request.url.params["timeout"] == "3s"
        assert request.url.params["limit"] == "2"
        records.append(record)
        times.add(request.url.params["time"])
        return httpx.Response(200, json=_sample(request, RECORDS[record]))

    report = collect_telemetry(scope, prom, transport=httpx.MockTransport(respond))
    assert report.assessment == "within_thresholds"
    assert report.readings["requests_per_second"].value == 20
    assert len(times) == 1
    assert records == list(RECORDS)
    assert "prom-test-token" not in report.model_dump_json()
    assert "kube-test-token" not in report.model_dump_json()


@pytest.mark.parametrize(
    ("changes", "expected", "findings"),
    [
        ({"rag_ops:http_5xx:ratio5m": "0.1"}, "anomaly_detected", ["high_error_ratio"]),
        ({"rag_ops:http_latency_seconds:p95_5m": "1.2"}, "anomaly_detected", ["high_p95_latency"]),
        (
            {"rag_ops:cpu_to_requests:ratio5m": "1.3"},
            "anomaly_detected",
            ["high_cpu_to_requests_ratio"],
        ),
        ({"rag_ops:http_requests:rate5m": "0"}, "unknown", []),
        (
            {"rag_ops:http_requests:rate5m": "0.1", "rag_ops:http_5xx:ratio5m": "1"},
            "unknown",
            [],
        ),
        (
            {"rag_ops:http_requests:rate5m": "0", "rag_ops:cpu_to_requests:ratio5m": "1.2"},
            "anomaly_detected",
            ["high_cpu_to_requests_ratio"],
        ),
    ],
)
def test_signal_thresholds_and_low_traffic(
    scope: SRESettings,
    prom: PrometheusSettings,
    changes: dict[str, str],
    expected: str,
    findings: list[str],
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        record = request.url.params["query"].split("{")[0]
        return httpx.Response(200, json=_sample(request, changes.get(record, RECORDS[record])))

    report = collect_telemetry(scope, prom, transport=httpx.MockTransport(respond))
    assert report.assessment == expected
    assert report.findings == findings


@pytest.mark.parametrize(
    "problem",
    [
        "missing",
        "duplicate",
        "wrong_scope",
        "stale_time",
        "nan",
        "negative",
        "invalid_ratio",
        "warning",
        "scalar",
        "unauthorized",
    ],
)
def test_partial_telemetry_never_becomes_a_healthy_zero(
    scope: SRESettings, prom: PrometheusSettings, problem: str
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        record = request.url.params["query"].split("{")[0]
        payload = _sample(request, RECORDS[record])
        if record == "rag_ops:http_5xx:ratio5m":
            sample = payload["data"]["result"][0]
            if problem == "missing":
                payload["data"]["result"] = []
            elif problem == "duplicate":
                payload["data"]["result"].append(sample)
            elif problem == "wrong_scope":
                sample["metric"]["namespace"] = "other"
            elif problem == "stale_time":
                sample["value"][0] -= 300
            elif problem == "nan":
                sample["value"][1] = "NaN"
            elif problem == "negative":
                sample["value"][1] = "-1"
            elif problem == "invalid_ratio":
                sample["value"][1] = "1.1"
            elif problem == "warning":
                payload["warnings"] = ["partial result"]
            elif problem == "scalar":
                payload["data"]["resultType"] = "scalar"
            elif problem == "unauthorized":
                return httpx.Response(403)
        return httpx.Response(200, json=payload)

    report = collect_telemetry(scope, prom, transport=httpx.MockTransport(respond))
    assert report.assessment == "unknown"
    assert report.readings["error_ratio"].value is None
    assert report.readings["requests_per_second"].value == 20


@pytest.mark.parametrize(
    "url", ["http://metrics.test", "https://metrics.test/path", "https://a:b@metrics.test"]
)
def test_metrics_endpoint_requires_explicit_safe_origin(url: str) -> None:
    with pytest.raises(ValidationError):
        PrometheusSettings(sre_prometheus_url=url)


def test_loopback_does_not_allow_credentials(tmp_path: Path) -> None:
    PrometheusSettings(sre_prometheus_url="http://127.0.0.1:9090")
    with pytest.raises(ValidationError):
        PrometheusSettings(
            sre_prometheus_url="http://127.0.0.1:9090", sre_prometheus_token_file=tmp_path / "token"
        )


def test_never_follows_redirect_and_preserves_unknown(
    scope: SRESettings, prom: PrometheusSettings
) -> None:
    hosts: list[str] = []

    def respond(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return httpx.Response(302, headers={"Location": "https://other.test"})

    report = collect_telemetry(scope, prom, transport=httpx.MockTransport(respond))
    assert report.assessment == "unknown"
    assert hosts == ["metrics.test"] * 4


@pytest.mark.parametrize(
    ("replicas_ok", "error", "expected_exit"),
    [(True, "0.01", 0), (True, "0.1", 1), (False, "0.01", 1)],
)
def test_inspect_correlates_deployment_and_prometheus_with_optional_diagnosis(
    monkeypatch: pytest.MonkeyPatch,
    scope: SRESettings,
    prom: PrometheusSettings,
    capsys: pytest.CaptureFixture[str],
    replicas_ok: bool,
    error: str,
    expected_exit: int,
) -> None:
    deployment_report = DeploymentObservation(
        namespace=scope.sre_namespace,
        deployment=scope.sre_deployment,
        observed_at=datetime.now(UTC),
        desired=3,
        available=3 if replicas_ok else 1,
        updated=3,
        assessment="ready" if replicas_ok else "not_ready",
        reason="test",
    )
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(inspection, "inspect_deployment", lambda _: deployment_report)
    monkeypatch.setattr(PrometheusSettings, "from_env", lambda: prom)

    def respond(request: httpx.Request) -> httpx.Response:
        record = request.url.params["query"].split("{")[0]
        return httpx.Response(
            200,
            json=_sample(
                request, error if record == "rag_ops:http_5xx:ratio5m" else RECORDS[record]
            ),
        )

    real_collect = collect_telemetry
    monkeypatch.setattr(
        telemetry,
        "collect_telemetry",
        lambda s, p: real_collect(s, p, transport=httpx.MockTransport(respond)),
    )
    monkeypatch.setenv("RAG_OPS_EMBEDDING_DIMENSION", "invalid")
    monkeypatch.setattr(Settings, "from_env", lambda: Settings())
    model = Model([ModelTurn(content="Known values; investigate before intervention.")])
    monkeypatch.setattr(cli, "build_agent", lambda s: build_agent(s, model=model))

    assert cli._inspect(True, metrics=True) == expected_exit
    result = json.loads(capsys.readouterr().out)
    assert result["observation"]["available"] == deployment_report.available
    assert result["telemetry"]["readings"]["requests_per_second"]["value"] == 20
    assert (result["diagnosis"] is not None) == (expected_exit == 1)
    if model.messages:
        goal = model.messages[0][-1].content
        assert "requests_per_second" in goal
        assert "metrics.test" not in goal and "prom-test-token" not in goal
        assert '"namespace"' not in goal and '"deployment"' not in goal
        assert not model.bound


def test_bad_prometheus_config_preserves_deployment_and_does_not_load_model(
    monkeypatch: pytest.MonkeyPatch, scope: SRESettings, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(SRESettings, "from_env", lambda: scope)
    monkeypatch.setattr(
        inspection,
        "inspect_deployment",
        lambda _: DeploymentObservation(
            namespace="lab",
            deployment="demo",
            observed_at=datetime.now(UTC),
            assessment="ready",
            reason="test",
        ),
    )
    monkeypatch.setenv("RAG_OPS_SRE_PROMETHEUS_URL", "not-a-url")
    monkeypatch.setenv("RAG_OPS_LLM_PROVIDER", "invalid")
    assert cli._inspect(True, metrics=True) == 2
    result = json.loads(capsys.readouterr().out)
    assert result["observation"]["assessment"] == "ready"
    assert result["telemetry"]["assessment"] == "unknown"
    assert result["diagnosis"] is None


def test_lab_rule_names_match_adapter_contract() -> None:
    import yaml

    path = Path(__file__).resolve().parents[2] / "lab/prometheus/workload.rules.yml"
    rules = yaml.safe_load(path.read_text())["groups"][0]["rules"]
    assert [rule["record"] for rule in rules] == list(RECORDS)
    assert all("namespace" in rule["expr"] and "deployment" in rule["expr"] for rule in rules)


def test_anomaly_with_missing_signals_is_still_visible(
    scope: SRESettings, prom: PrometheusSettings
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        record = request.url.params["query"].split("{")[0]
        payload = _sample(
            request, "1.1" if record == "rag_ops:cpu_to_requests:ratio5m" else RECORDS[record]
        )
        if record == "rag_ops:http_latency_seconds:p95_5m":
            payload["data"]["result"] = []
        return httpx.Response(200, json=payload)

    report = collect_telemetry(scope, prom, transport=httpx.MockTransport(respond))
    assert report.assessment == "anomaly_detected"
    assert report.findings == ["high_cpu_to_requests_ratio"]
    assert report.readings["p95_seconds"].reason == "missing_or_stale"


def test_optional_request_rate_limit_detects_traffic_pressure(
    scope: SRESettings, prom: PrometheusSettings
) -> None:
    settings = PrometheusSettings.model_validate(
        {**prom.model_dump(), "sre_request_rate_limit": 10}
    )

    def respond(request: httpx.Request) -> httpx.Response:
        record = request.url.params["query"].split("{")[0]
        return httpx.Response(200, json=_sample(request, RECORDS[record]))

    report = collect_telemetry(scope, settings, transport=httpx.MockTransport(respond))
    assert report.assessment == "anomaly_detected"
    assert report.findings == ["high_request_rate"]
    assert report.limits["request_rate"] == 10
