import json
from datetime import datetime, timezone

import pytest

from bughunter.audit import AuditLogger
from bughunter.evidence import Evidence, EvidenceGraph, EvidenceType
from bughunter.findings import (
    ConfidenceCalculator,
    Finding,
    FindingCandidateEngine,
    FindingStateMachine,
    FindingStatus,
    Severity,
    VerificationResult,
)
from bughunter.llm import build_evidence_analysis_context, validate_evidence_references
from bughunter.reporting import build_report
from bughunter.errors import ActionValidationError, EvidenceValidationError


STAMP = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _evidence(evidence_id, source, evidence_type, value, metadata=None):
    return Evidence(
        evidence_id,
        source,
        evidence_type,
        "https://example.com",
        value,
        timestamp=STAMP,
        confidence=0.8,
        raw_reference=f"{source}:result",
        metadata=metadata or {},
    )


def _candidate() -> Finding:
    return Finding(
        finding_id="finding-test",
        title="Candidate issue",
        vulnerability_type="test_signal",
        severity=Severity.MEDIUM,
        confidence=0.5,
        target="https://example.com",
        affected_component="q",
        description="Evidence-backed candidate.",
        evidence_ids=("ev-one",),
        reproduction_reference="evidence:ev-one",
        remediation="Review the affected component.",
    )


def test_confidence_is_deterministic_and_rewards_corroboration() -> None:
    calculator = ConfidenceCalculator()
    one = [_evidence("ev-one", "httpx", EvidenceType.HTTP_SERVICE, "https://example.com")]
    two = [
        *one,
        _evidence("ev-two", "nuclei", EvidenceType.VULNERABILITY_SIGNAL, "server-tech", {"signal_type": "nuclei"}),
    ]
    assert calculator.calculate(one) == calculator.calculate(one)
    assert calculator.calculate(two) > calculator.calculate(one)
    merged = [_evidence("ev-merged", "httpx", EvidenceType.TECHNOLOGY, "nginx", {"source_tools": ["httpx", "nuclei"]})]
    assert calculator.calculate(merged) > calculator.calculate(one)
    assert calculator.calculate(two, scope_valid=False) == 0.0


def test_candidate_engine_correlates_dalfox_parameter_endpoint_and_port() -> None:
    graph = EvidenceGraph()
    items = [
        _evidence("ev-service", "httpx", EvidenceType.HTTP_SERVICE, "https://example.com"),
        _evidence("ev-endpoint", "katana", EvidenceType.ENDPOINT, "https://example.com/search"),
        _evidence("ev-param", "arjun", EvidenceType.PARAMETER, "q", {"method": "GET"}),
        _evidence("ev-dalfox", "dalfox", EvidenceType.VULNERABILITY_SIGNAL, "q:reflected", {"signal_type": "dalfox", "parameter": "q"}),
        _evidence("ev-port", "naabu", EvidenceType.OPEN_PORT, "example.com:443", {"state": "open"}),
    ]
    for item in items:
        graph.add(item)
    findings = FindingCandidateEngine(graph).generate()
    assert len(findings) == 3
    reflected = next(item for item in findings if item.vulnerability_type == "reflected_input")
    assert reflected.status is FindingStatus.CANDIDATE
    assert set(reflected.evidence_ids) == {"ev-dalfox", "ev-endpoint", "ev-param"} or set(reflected.evidence_ids) == {"ev-dalfox", "ev-param"}
    assert any(item.vulnerability_type == "exposed_service" for item in findings)
    assert all(item.evidence_ids for item in findings)


def test_candidate_engine_correlates_nuclei_signal_and_deduplicates_output() -> None:
    graph = EvidenceGraph()
    signal = _evidence("ev-nuclei", "nuclei", EvidenceType.VULNERABILITY_SIGNAL, "missing-header", {"signal_type": "nuclei", "severity": "high"})
    graph.add(signal)
    first = FindingCandidateEngine(graph).generate()
    second = FindingCandidateEngine(graph).generate()
    assert [item.finding_id for item in first] == [item.finding_id for item in second]
    assert first[0].severity is Severity.HIGH
    assert first[0].evidence_ids == ("ev-nuclei",)


def test_missing_evidence_cannot_create_finding() -> None:
    with pytest.raises(EvidenceValidationError, match="evidence ID"):
        Finding(
            finding_id="finding-missing",
            title="Missing evidence",
            vulnerability_type="invalid",
            severity=Severity.LOW,
            confidence=0.2,
            target="example.com",
            affected_component="example.com",
            description="invalid",
            evidence_ids=(),
            reproduction_reference=None,
            remediation="none",
        )
    with pytest.raises(ValueError, match="directly created"):
        Finding(
            **{**_candidate().__dict__, "status": FindingStatus.VERIFIED},
        )


def test_finding_state_machine_requires_policy_approved_verification_and_audits(tmp_path) -> None:
    audit_path = tmp_path / "finding-state.jsonl"
    audit = AuditLogger(audit_path)
    state = FindingStateMachine(audit=audit, run_id="run-findings", available_evidence_ids={"ev-one", "ev-verify"})
    candidate = _candidate()
    verification_required = state.transition(candidate, FindingStatus.VERIFICATION_REQUIRED, reason="verification needed")
    with pytest.raises(ValueError, match="policy-approved"):
        state.transition(verification_required, FindingStatus.VERIFIED, verification=VerificationResult("v1", ("ev-verify",), False))
    with pytest.raises(ValueError, match="not present"):
        state.transition(verification_required, FindingStatus.VERIFIED, verification=VerificationResult("v2", ("ev-missing",), True))
    verified = state.transition(
        verification_required,
        FindingStatus.VERIFIED,
        verification=VerificationResult("v3", ("ev-verify",), True),
        reason="approved verification evidence",
    )
    reported = state.transition(verified, FindingStatus.REPORTED, reason="report preparation")
    assert reported.status is FindingStatus.REPORTED
    records = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert [record["event"] for record in records] == [
        "finding_state_transition", "finding_state_transition", "finding_state_transition",
    ]
    assert records[-1]["input_evidence_ids"] == ["ev-one", "ev-verify"]


def test_invalid_finding_transition_is_rejected() -> None:
    with pytest.raises(ValueError, match="invalid finding transition"):
        FindingStateMachine().transition(_candidate(), FindingStatus.REPORTED)


def test_llm_can_only_reference_available_evidence_ids() -> None:
    assert validate_evidence_references(["ev-b", "ev-a", "ev-a"], {"ev-a", "ev-b"}) == ("ev-a", "ev-b")
    with pytest.raises(ActionValidationError, match="unknown evidence"):
        validate_evidence_references(["ev-unknown"], {"ev-a"})
    with pytest.raises(ActionValidationError, match="require evidence"):
        validate_evidence_references([], {"ev-a"})
    context = build_evidence_analysis_context([{
        "evidence_id": "ev-a",
        "source_tool": "httpx",
        "evidence_type": "http_service",
        "target": "example.com",
        "normalized_value": "example.com",
        "confidence": 0.8,
        "metadata": {"status_code": 200},
        "raw_output": "must not be forwarded",
    }])
    assert "ev-a" in context
    assert "raw_output" not in context


def test_report_is_structured_and_serializable() -> None:
    graph = EvidenceGraph()
    graph.add(_evidence("ev-report", "httpx", EvidenceType.HTTP_SERVICE, "https://example.com"))
    finding = _candidate()
    report = build_report(graph, [finding], executive_summary="One candidate.")
    payload = report.to_dict()
    assert payload["report_id"].startswith("report-")
    assert payload["affected_assets"] == ["example.com"]
    assert payload["findings"][0]["status"] == "candidate"
    assert json.loads(json.dumps(payload))["evidence"][0]["evidence_id"] == "ev-report"
