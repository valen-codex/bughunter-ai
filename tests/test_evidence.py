import json
from datetime import datetime, timezone

import pytest

from bughunter.audit import AuditLogger
from bughunter.errors import EvidenceValidationError
from bughunter.evidence import (
    Evidence,
    EvidenceCorrelator,
    EvidenceGraph,
    EvidenceStore,
    EvidenceType,
    normalize_evidence_target,
)
from bughunter.scope import ScopePolicy, ScopeValidator


STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _scope() -> ScopeValidator:
    return ScopeValidator(ScopePolicy.from_mapping({
        "authorized": True,
        "authorization_reference": "evidence-test-approval",
        "targets": ["https://example.com"],
        "allowed_tools": ["httpx", "subfinder", "nuclei"],
        "authorized_domains": ["example.com"],
        "excluded_domains": ["excluded.example.com"],
    }))


def test_url_and_domain_normalization_share_one_asset_key() -> None:
    assert normalize_evidence_target("HTTP://Example.COM/") == "example.com"
    assert normalize_evidence_target("https://example.com") == "example.com"
    assert normalize_evidence_target("https://example.com/") == "example.com"
    assert normalize_evidence_target("Example.COM.") == "example.com"


def test_evidence_model_is_strict_and_serializable() -> None:
    evidence = Evidence(
        "ev-http",
        "httpx",
        EvidenceType.HTTP_SERVICE,
        "https://Example.COM/",
        "https://example.com/",
        timestamp=STAMP,
        confidence=0.8,
        raw_reference="tool_result:1",
        metadata={"status_code": 200},
    )
    assert evidence.target == "example.com"
    assert evidence.normalized_value == "example.com"
    assert evidence.to_dict()["timestamp"] == "2026-01-01T00:00:00Z"
    with pytest.raises(EvidenceValidationError):
        Evidence("bad id", "httpx", EvidenceType.ASSET, "example.com", "example.com", raw_reference="x")
    with pytest.raises(EvidenceValidationError):
        Evidence("ev-command", "httpx", EvidenceType.ASSET, "example.com", "example.com", raw_reference="x", metadata={"command": "curl"})


def test_store_deduplicates_and_merges_provenance() -> None:
    store = EvidenceStore()
    first = Evidence(
        "ev-first", "httpx", EvidenceType.TECHNOLOGY, "https://example.com", "Nginx",
        timestamp=STAMP, confidence=0.7, raw_reference="httpx:1",
    )
    second = Evidence(
        "ev-second", "nuclei", EvidenceType.TECHNOLOGY, "example.com", "nginx",
        timestamp=STAMP, confidence=0.9, raw_reference="nuclei:2",
    )
    assert store.add(first).evidence_id == "ev-first"
    merged = store.add(second)
    assert len(store.all()) == 1
    assert merged.evidence_id == "ev-first"
    assert merged.confidence == 0.9
    assert merged.metadata["source_tools"] == ["httpx", "nuclei"]
    assert merged.metadata["raw_references"] == ["httpx:1", "nuclei:2"]


def test_graph_connects_asset_service_endpoint_and_parameter() -> None:
    graph = EvidenceGraph()
    for evidence in (
        Evidence("ev-asset", "httpx", EvidenceType.ASSET, "example.com", "example.com", timestamp=STAMP, raw_reference="a"),
        Evidence("ev-service", "httpx", EvidenceType.HTTP_SERVICE, "example.com", "https://example.com", timestamp=STAMP, raw_reference="b"),
        Evidence("ev-endpoint", "katana", EvidenceType.ENDPOINT, "example.com", "https://example.com/api", timestamp=STAMP, raw_reference="c"),
        Evidence("ev-parameter", "arjun", EvidenceType.PARAMETER, "example.com", "q", timestamp=STAMP, raw_reference="d"),
    ):
        graph.add(evidence)
    edge_pairs = {(edge.source_id, edge.target_id) for edge in graph.edges()}
    assert ("ev-asset", "ev-service") in edge_pairs
    assert ("ev-service", "ev-endpoint") in edge_pairs
    assert ("ev-endpoint", "ev-parameter") in edge_pairs
    assert json.loads(json.dumps(graph.to_dict()))["nodes"]


def test_correlator_normalizes_existing_tool_outputs_and_preserves_provenance(tmp_path) -> None:
    audit_path = tmp_path / "evidence.jsonl"
    audit = AuditLogger(audit_path)
    correlator = EvidenceCorrelator(audit=audit, run_id="run-evidence", scope_validator=_scope())
    correlator.ingest_tool_output(
        "subfinder", "example.com",
        {"discovered_domains": ["api.example.com", "outside.test"], "count": 2},
        raw_reference="subfinder:1",
    )
    correlator.ingest_tool_output(
        "httpx", "https://example.com",
        {"results": [{"url": "https://example.com/", "status_code": 200, "technologies": ["Nginx"]}]},
        raw_reference="httpx:2",
    )
    correlator.ingest_tool_output(
        "nuclei", "https://example.com",
        {"findings": [{"template_id": "server-tech", "matched_at": "https://example.com/", "severity": "info"}]},
        raw_reference="nuclei:3",
    )
    types = {item.evidence_type for item in correlator.graph.evidence()}
    values = {item.normalized_value for item in correlator.graph.evidence()}
    assert EvidenceType.SUBDOMAIN in types
    assert EvidenceType.HTTP_SERVICE in types
    assert EvidenceType.VULNERABILITY_SIGNAL in types
    assert "outside.test" not in values
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == [
        "evidence_correlated", "evidence_correlated", "evidence_correlated",
    ]
    assert all(record["generated_evidence_ids"] for record in records)


def test_correlator_covers_all_registered_tool_evidence_shapes() -> None:
    correlator = EvidenceCorrelator()
    outputs = {
        "target_metadata": {"url": "https://example.com", "status": 200},
        "subfinder": {"discovered_domains": ["api.example.com"]},
        "httpx": {"results": [{"url": "https://example.com", "status_code": 200, "technologies": ["nginx"]}]},
        "dnsx": {"records": [{"name": "example.com", "record_type": "A", "values": ["192.0.2.1"]}]},
        "dig": {"record_type": "A", "answers": ["192.0.2.1"]},
        "katana": {"discovered_urls": ["https://example.com/api"]},
        "gau": {"discovered_urls": ["https://example.com/old"]},
        "naabu": {"ports": [{"host": "example.com", "port": 443}]},
        "nuclei": {"findings": [{"template_id": "header", "matched_at": "https://example.com"}]},
        "arjun": {"parameters": [{"name": "q", "method": "GET"}]},
        "ffuf": {"discovered_urls": ["https://example.com/admin"]},
        "dalfox": {"findings": [{"url": "https://example.com/?q=1", "parameter": "q"}]},
    }
    for source_tool, output in outputs.items():
        correlator.ingest_tool_output(source_tool, "https://example.com", output)
    types = {item.evidence_type for item in correlator.graph.evidence()}
    assert types == {
        EvidenceType.ASSET,
        EvidenceType.SUBDOMAIN,
        EvidenceType.DNS_RECORD,
        EvidenceType.HTTP_SERVICE,
        EvidenceType.OPEN_PORT,
        EvidenceType.TECHNOLOGY,
        EvidenceType.ENDPOINT,
        EvidenceType.HISTORICAL_URL,
        EvidenceType.PARAMETER,
        EvidenceType.VULNERABILITY_SIGNAL,
    }


def test_scope_invalid_evidence_is_rejected_and_audited(tmp_path) -> None:
    audit_path = tmp_path / "rejected-evidence.jsonl"
    audit = AuditLogger(audit_path)
    correlator = EvidenceCorrelator(audit=audit, run_id="run-reject", scope_validator=_scope())
    with pytest.raises(EvidenceValidationError, match="approved scope"):
        correlator.ingest_tool_output("httpx", "https://outside.test", {"results": []})
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["event"] == "evidence_rejected"
    assert records[0]["reason"]
    assert correlator.graph.evidence() == ()


def test_correlator_rejects_unsafe_raw_reference_and_malformed_output() -> None:
    correlator = EvidenceCorrelator()
    with pytest.raises(EvidenceValidationError):
        correlator.ingest_tool_output("httpx", "https://example.com", [], raw_reference="curl;id")
    with pytest.raises(EvidenceValidationError):
        correlator.ingest_tool_output("httpx", "https://example.com", {"results": "not-an-array"})
