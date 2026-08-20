"""Serializable internal assessment report representation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
from typing import Any

from .evidence import Evidence, EvidenceGraph
from .findings import Finding


@dataclass(frozen=True)
class AssessmentReport:
    report_id: str
    generated_at: datetime
    executive_summary: str
    affected_assets: tuple[str, ...]
    findings: tuple[Finding, ...]
    evidence: tuple[Evidence, ...]
    audit_trail: tuple[Mapping[str, Any], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.report_id.strip():
            raise ValueError("report_id is required")
        if not isinstance(self.generated_at, datetime):
            raise ValueError("generated_at must be a datetime")
        if not isinstance(self.executive_summary, str):
            raise ValueError("executive_summary must be a string")
        object.__setattr__(self, "affected_assets", tuple(sorted(set(self.affected_assets))))
        object.__setattr__(self, "findings", tuple(sorted(self.findings, key=lambda item: item.finding_id)))
        object.__setattr__(self, "evidence", tuple(sorted(self.evidence, key=lambda item: item.evidence_id)))
        object.__setattr__(self, "audit_trail", tuple(dict(item) for item in self.audit_trail))

    def to_dict(self) -> dict[str, Any]:
        return {
            "report_id": self.report_id,
            "generated_at": self.generated_at.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "executive_summary": self.executive_summary,
            "affected_assets": list(self.affected_assets),
            "findings": [finding.to_dict() for finding in self.findings],
            "evidence": [item.to_dict() for item in self.evidence],
            "audit_trail": [dict(item) for item in self.audit_trail],
        }


def build_report(
    graph: EvidenceGraph,
    findings: Iterable[Finding],
    *,
    executive_summary: str = "Structured evidence assessment report.",
    audit_trail: Iterable[Mapping[str, Any]] = (),
) -> AssessmentReport:
    evidence = graph.evidence()
    finding_items = tuple(findings)
    assets = tuple(sorted({item.target for item in evidence}))
    material = "|".join((*(item.evidence_id for item in evidence), *(item.finding_id for item in finding_items)))
    report_id = "report-" + hashlib.sha256(material.encode()).hexdigest()[:20]
    return AssessmentReport(
        report_id=report_id,
        generated_at=datetime.now(timezone.utc),
        executive_summary=executive_summary,
        affected_assets=assets,
        findings=finding_items,
        evidence=evidence,
        audit_trail=tuple(audit_trail),
    )
