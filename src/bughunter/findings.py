"""Deterministic vulnerability candidates and verification state transitions."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import math
from typing import Any

from .audit import AuditLogger
from .errors import EvidenceValidationError
from .evidence import Evidence, EvidenceGraph, EvidenceType, normalize_evidence_target


class Severity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class FindingStatus(str, Enum):
    DISCOVERED = "discovered"
    CANDIDATE = "candidate"
    VERIFICATION_REQUIRED = "verification_required"
    VERIFIED = "verified"
    REJECTED = "rejected"
    REPORTED = "reported"


@dataclass(frozen=True)
class VerificationResult:
    verification_id: str
    evidence_ids: tuple[str, ...]
    policy_approved: bool
    reason: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.verification_id, str) or not self.verification_id.strip():
            raise ValueError("verification_id is required")
        ids = tuple(sorted(set(self.evidence_ids)))
        if not ids or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("verification requires evidence IDs")
        object.__setattr__(self, "evidence_ids", ids)
        if not isinstance(self.policy_approved, bool):
            raise ValueError("policy_approved must be boolean")


@dataclass(frozen=True)
class Finding:
    finding_id: str
    title: str
    vulnerability_type: str
    severity: Severity
    confidence: float
    target: str
    affected_component: str
    description: str
    evidence_ids: tuple[str, ...]
    reproduction_reference: str | None
    remediation: str
    status: FindingStatus = FindingStatus.CANDIDATE

    def __post_init__(self) -> None:
        for field_name in ("finding_id", "title", "vulnerability_type", "affected_component", "description", "remediation"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{field_name} is required")
        try:
            severity = self.severity if isinstance(self.severity, Severity) else Severity(self.severity)
            status = self.status if isinstance(self.status, FindingStatus) else FindingStatus(self.status)
        except ValueError as exc:
            raise ValueError("finding severity or status is unsupported") from exc
        object.__setattr__(self, "severity", severity)
        object.__setattr__(self, "status", status)
        if status is FindingStatus.VERIFIED:
            raise ValueError("findings cannot be directly created as verified")
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise ValueError("finding confidence must be numeric")
        if not math.isfinite(float(self.confidence)) or not 0 <= float(self.confidence) <= 1:
            raise ValueError("finding confidence must be between 0 and 1")
        if not self.evidence_ids or any(not isinstance(item, str) or not item.strip() for item in self.evidence_ids):
            raise EvidenceValidationError("finding requires at least one evidence ID", reason="missing_evidence")
        object.__setattr__(self, "evidence_ids", tuple(sorted(set(self.evidence_ids))))
        object.__setattr__(self, "target", normalize_evidence_target(self.target))
        if self.reproduction_reference is not None:
            if not isinstance(self.reproduction_reference, str):
                raise ValueError("reproduction_reference must be a string or None")
            if not self.reproduction_reference.startswith(("evidence:", "verification:")):
                raise ValueError("reproduction_reference must reference evidence or verification")

    def to_dict(self) -> dict[str, Any]:
        return {
            "finding_id": self.finding_id,
            "title": self.title,
            "vulnerability_type": self.vulnerability_type,
            "severity": self.severity.value,
            "confidence": round(float(self.confidence), 3),
            "target": self.target,
            "affected_component": self.affected_component,
            "description": self.description,
            "evidence_ids": list(self.evidence_ids),
            "reproduction_reference": self.reproduction_reference,
            "remediation": self.remediation,
            "status": self.status.value,
        }


class ConfidenceCalculator:
    SOURCE_RELIABILITY = {
        "target_metadata": 0.75,
        "subfinder": 0.60,
        "httpx": 0.80,
        "dnsx": 0.70,
        "dig": 0.70,
        "katana": 0.65,
        "gau": 0.55,
        "naabu": 0.75,
        "nuclei": 0.90,
        "arjun": 0.70,
        "ffuf": 0.65,
        "dalfox": 0.85,
    }

    def calculate(
        self,
        evidence: Sequence[Evidence],
        *,
        scope_valid: bool = True,
        complete: bool = True,
    ) -> float:
        if not evidence or not scope_valid:
            return 0.0
        source_sets = [
            set(item.metadata.get("source_tools", [item.source_tool]))
            for item in evidence
        ]
        reliability = sum(
            max(self.SOURCE_RELIABILITY.get(source, 0.5) for source in sources)
            for sources in source_sets
        ) / len(evidence)
        unique_sources = len(set().union(*source_sets))
        support_bonus = min(0.15, max(0, len(evidence) - 1) * 0.05)
        corroboration_bonus = min(0.15, max(0, unique_sources - 1) * 0.10)
        completeness_bonus = 0.10 if complete else 0.0
        value = reliability * 0.60 + support_bonus + corroboration_bonus + 0.10 + completeness_bonus
        return round(min(1.0, max(0.0, value)), 3)


class FindingStateMachine:
    ALLOWED_TRANSITIONS = {
        FindingStatus.DISCOVERED: {FindingStatus.CANDIDATE, FindingStatus.REJECTED},
        FindingStatus.CANDIDATE: {FindingStatus.VERIFICATION_REQUIRED, FindingStatus.REJECTED},
        FindingStatus.VERIFICATION_REQUIRED: {FindingStatus.VERIFIED, FindingStatus.REJECTED},
        FindingStatus.VERIFIED: {FindingStatus.REPORTED},
        FindingStatus.REJECTED: set(),
        FindingStatus.REPORTED: set(),
    }

    def __init__(
        self,
        audit: AuditLogger | None = None,
        run_id: str | None = None,
        available_evidence_ids: Collection[str] | None = None,
    ) -> None:
        self.audit = audit
        self.run_id = run_id
        self.available_evidence_ids = frozenset(available_evidence_ids or ())

    def transition(
        self,
        finding: Finding,
        new_status: FindingStatus,
        *,
        verification: VerificationResult | None = None,
        reason: str = "",
    ) -> Finding:
        if not isinstance(new_status, FindingStatus):
            new_status = FindingStatus(new_status)
        if new_status not in self.ALLOWED_TRANSITIONS[finding.status]:
            raise ValueError(f"invalid finding transition: {finding.status.value} -> {new_status.value}")
        evidence_ids = finding.evidence_ids
        if new_status is FindingStatus.VERIFIED:
            if verification is None or not verification.policy_approved:
                raise ValueError("verified findings require an explicit policy-approved verification result")
            if self.available_evidence_ids and not set(verification.evidence_ids).issubset(self.available_evidence_ids):
                raise ValueError("verification references evidence that is not present")
            evidence_ids = tuple(sorted(set(evidence_ids).union(verification.evidence_ids)))
        updated = replace(finding, status=FindingStatus.CANDIDATE, evidence_ids=evidence_ids)
        object.__setattr__(updated, "status", new_status)
        if self.audit is not None and self.run_id is not None:
            self.audit.log(
                self.run_id,
                "finding_state_transition",
                finding_id=finding.finding_id,
                input_evidence_ids=list(evidence_ids),
                from_status=finding.status.value,
                to_status=new_status.value,
                decision=new_status.value,
                reason=reason,
            )
        return updated


class FindingCandidateEngine:
    """Generate only evidence-backed candidates using deterministic rules."""

    def __init__(
        self,
        graph: EvidenceGraph,
        *,
        confidence: ConfidenceCalculator | None = None,
        audit: AuditLogger | None = None,
        run_id: str | None = None,
    ) -> None:
        self.graph = graph
        self.confidence = confidence or ConfidenceCalculator()
        self.audit = audit
        self.run_id = run_id

    def generate(self) -> tuple[Finding, ...]:
        evidence = self.graph.evidence()
        candidates: dict[tuple[str, str, str], set[str]] = {}

        def add(vulnerability_type: str, target: str, component: str, evidence_items: Iterable[Evidence]) -> None:
            ids = {item.evidence_id for item in evidence_items}
            if not ids:
                return
            candidates.setdefault((vulnerability_type, target, component), set()).update(ids)

        by_target: dict[str, list[Evidence]] = {}
        for item in evidence:
            by_target.setdefault(item.target, []).append(item)
        for target, items in by_target.items():
            signals = [item for item in items if item.evidence_type is EvidenceType.VULNERABILITY_SIGNAL]
            parameters = [item for item in items if item.evidence_type is EvidenceType.PARAMETER]
            endpoints = [item for item in items if item.evidence_type in {EvidenceType.ENDPOINT, EvidenceType.HISTORICAL_URL}]
            open_ports = [item for item in items if item.evidence_type is EvidenceType.OPEN_PORT]
            exposures = [item for item in items if item.evidence_type in {EvidenceType.EXPOSURE, EvidenceType.MISCONFIGURATION}]

            for signal in signals:
                signal_type = str(signal.metadata.get("signal_type", "signal"))
                if signal_type == "dalfox":
                    matching_parameters = [item for item in parameters if item.normalized_value in signal.normalized_value]
                    add("reflected_input", target, signal.normalized_value, [signal, *matching_parameters])
                else:
                    add("vulnerability_signal", target, signal.normalized_value, [signal])
            for port in open_ports:
                add("exposed_service", target, port.normalized_value, [port, *[item for item in items if item.evidence_type is EvidenceType.HTTP_SERVICE]])
            for exposure in exposures:
                add(exposure.evidence_type.value, target, exposure.normalized_value, [exposure])
            if parameters and endpoints:
                add("parameter_surface", target, parameters[0].normalized_value, [parameters[0], endpoints[0]])

        findings: list[Finding] = []
        for key in sorted(candidates):
            vulnerability_type, target, component = key
            evidence_ids = tuple(sorted(candidates[key]))
            items = [self.graph.get(item_id) for item_id in evidence_ids]
            severity = self._severity(vulnerability_type, items)
            title, description, remediation = self._text(vulnerability_type, component)
            finding_id = "finding-" + hashlib.sha256(
                ("|".join((vulnerability_type, target, component, *evidence_ids))).encode()
            ).hexdigest()[:20]
            finding = Finding(
                finding_id=finding_id,
                title=title,
                vulnerability_type=vulnerability_type,
                severity=severity,
                confidence=self.confidence.calculate(items, scope_valid=True, complete=True),
                target=target,
                affected_component=component,
                description=description,
                evidence_ids=evidence_ids,
                reproduction_reference=f"evidence:{evidence_ids[0]}",
                remediation=remediation,
            )
            findings.append(finding)
            if self.audit is not None and self.run_id is not None:
                self.audit.log(
                    self.run_id,
                    "finding_decision",
                    finding_id=finding.finding_id,
                    input_evidence_ids=list(evidence_ids),
                    confidence=finding.confidence,
                    decision="candidate",
                    reason="deterministic evidence rule matched",
                )
        return tuple(findings)

    @staticmethod
    def _severity(vulnerability_type: str, evidence: Sequence[Evidence]) -> Severity:
        if vulnerability_type == "reflected_input":
            return Severity.MEDIUM
        if vulnerability_type == "exposed_service":
            return Severity.LOW
        if vulnerability_type in {"exposure", "misconfiguration"}:
            return Severity.MEDIUM
        if any(item.metadata.get("severity") == "high" for item in evidence):
            return Severity.HIGH
        return Severity.MEDIUM

    @staticmethod
    def _text(vulnerability_type: str, component: str) -> tuple[str, str, str]:
        if vulnerability_type == "reflected_input":
            return (
                "Potential reflected input handling issue",
                f"A parameter or endpoint signal is associated with a Dalfox analysis signal for {component}.",
                "Review output encoding and input handling, then perform an explicitly approved verification.",
            )
        if vulnerability_type == "exposed_service":
            return (
                "Exposed network service candidate",
                f"An authorized target exposed an observed service on {component}.",
                "Confirm the service is required, restrict network exposure, and apply current hardening guidance.",
            )
        if vulnerability_type == "parameter_surface":
            return (
                "Discovered HTTP parameter surface",
                f"A parameter was correlated with a discovered endpoint on {component}.",
                "Review parameter handling, validation, and authorization boundaries.",
            )
        return (
            "Potential security issue requiring verification",
            f"Structured evidence indicates a possible {vulnerability_type} involving {component}.",
            "Validate the signal with an approved, non-destructive verification before remediation decisions.",
        )
