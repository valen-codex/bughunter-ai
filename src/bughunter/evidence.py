"""Strict normalized evidence storage, correlation, and graph construction."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, TYPE_CHECKING
from urllib.parse import urlsplit

from .actions import ObserveTarget, validate_domain_syntax, validate_target_syntax
from .audit import AuditLogger
from .errors import EvidenceValidationError, ScopeViolation

if TYPE_CHECKING:
    from .scope import ScopeValidator


class EvidenceType(str, Enum):
    ASSET = "asset"
    SUBDOMAIN = "subdomain"
    DNS_RECORD = "dns_record"
    HTTP_SERVICE = "http_service"
    OPEN_PORT = "open_port"
    TECHNOLOGY = "technology"
    ENDPOINT = "endpoint"
    HISTORICAL_URL = "historical_url"
    PARAMETER = "parameter"
    EXPOSURE = "exposure"
    MISCONFIGURATION = "misconfiguration"
    VULNERABILITY_SIGNAL = "vulnerability_signal"


_DOMAIN_TOOLS = frozenset({"subfinder", "dnsx", "dig", "gau"})
_SUPPORTED_SOURCE_TOOLS = frozenset({
    "target_metadata", "subfinder", "httpx", "dnsx", "dig", "katana", "gau",
    "naabu", "nuclei", "arjun", "ffuf", "dalfox",
})
_URL_EVIDENCE_TYPES = frozenset({
    EvidenceType.HTTP_SERVICE,
    EvidenceType.ENDPOINT,
    EvidenceType.HISTORICAL_URL,
})
_FORBIDDEN_METADATA_KEYS = frozenset({
    "api_key",
    "argv",
    "command",
    "cmd",
    "executable",
    "flags",
    "headers",
    "password",
    "payload",
    "proxy",
    "secret",
    "shell",
    "token",
})
_SHELL_METACHARACTERS = frozenset(";&|$><`\n\r")
_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def normalize_evidence_target(value: str) -> str:
    """Normalize URL/domain targets to one scope-independent asset key."""

    if not isinstance(value, str) or not value.strip():
        raise EvidenceValidationError("evidence target must be a non-empty string")
    raw = value.strip()
    if "://" not in raw:
        try:
            return validate_domain_syntax(raw)
        except Exception as exc:
            raise EvidenceValidationError("evidence target is not a valid domain") from exc
    try:
        validate_target_syntax(raw)
    except Exception as exc:
        raise EvidenceValidationError("evidence target is not a valid HTTP(S) URL") from exc
    parsed = urlsplit(raw)
    hostname = (parsed.hostname or "").lower().rstrip(".")
    try:
        port = parsed.port
    except ValueError as exc:
        raise EvidenceValidationError("evidence target has an invalid port") from exc
    default_port = {"http": 80, "https": 443}.get(parsed.scheme.lower())
    port_suffix = "" if port is None or port == default_port else f":{port}"
    path = parsed.path.rstrip("/")
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{hostname}{port_suffix}{path}{query}"


def normalize_evidence_value(evidence_type: EvidenceType, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EvidenceValidationError("normalized evidence value must be a non-empty string")
    raw = " ".join(value.strip().split())
    if evidence_type in _URL_EVIDENCE_TYPES:
        if "://" in raw:
            return normalize_evidence_target(raw)
        base, separator, suffix = raw.partition("/")
        query_base, query_separator, query_suffix = base.partition("?")
        try:
            normalized_base = validate_domain_syntax(query_base)
        except Exception as exc:
            raise EvidenceValidationError("URL evidence value is invalid") from exc
        if query_separator:
            suffix = f"?{query_suffix}" + (f"/{suffix}" if separator else "")
        elif separator:
            suffix = "/" + suffix
        suffix = suffix.rstrip("/")
        return normalized_base + suffix
    if evidence_type in {EvidenceType.ASSET, EvidenceType.SUBDOMAIN}:
        try:
            return validate_domain_syntax(raw)
        except Exception as exc:
            raise EvidenceValidationError("domain evidence value is invalid") from exc
    if evidence_type is EvidenceType.TECHNOLOGY or evidence_type is EvidenceType.PARAMETER:
        return raw.lower()
    if evidence_type is EvidenceType.OPEN_PORT:
        if ":" not in raw:
            raise EvidenceValidationError("open port evidence must contain host and port")
        host, port = raw.rsplit(":", 1)
        try:
            host = normalize_evidence_target(host)
            port_number = int(port)
        except (ValueError, EvidenceValidationError) as exc:
            raise EvidenceValidationError("open port evidence is invalid") from exc
        if not 1 <= port_number <= 65535:
            raise EvidenceValidationError("open port is outside the valid range")
        return f"{host}:{port_number}"
    return raw.lower()


def _validate_metadata(value: Mapping[str, Any]) -> MappingProxyType:
    if not isinstance(value, Mapping):
        raise EvidenceValidationError("evidence metadata must be an object")

    def validate(item: Any, key: str | None = None) -> Any:
        if key is not None and key.lower() in _FORBIDDEN_METADATA_KEYS:
            raise EvidenceValidationError(f"evidence metadata field is not permitted: {key}")
        if isinstance(item, Mapping):
            return {str(child_key): validate(child_value, str(child_key)) for child_key, child_value in item.items()}
        if isinstance(item, (list, tuple)):
            return [validate(child) for child in item]
        if isinstance(item, (str, int, float, bool)) or item is None:
            if isinstance(item, float) and not math.isfinite(item):
                raise EvidenceValidationError("evidence metadata contains a non-finite number")
            return item
        raise EvidenceValidationError("evidence metadata contains a non-serializable value")

    return MappingProxyType(validate(dict(value)))


@dataclass(frozen=True)
class Evidence:
    evidence_id: str
    source_tool: str
    evidence_type: EvidenceType
    target: str
    normalized_value: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    confidence: float = 0.5
    raw_reference: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.evidence_id, str) or not _ID_PATTERN.fullmatch(self.evidence_id):
            raise EvidenceValidationError("evidence_id is invalid")
        if not isinstance(self.source_tool, str) or not self.source_tool.strip() or any(
            character in self.source_tool for character in _SHELL_METACHARACTERS
        ):
            raise EvidenceValidationError("source_tool is invalid")
        if self.source_tool not in _SUPPORTED_SOURCE_TOOLS:
            raise EvidenceValidationError("source_tool is not a registered BugHunter tool")
        try:
            evidence_type = self.evidence_type if isinstance(self.evidence_type, EvidenceType) else EvidenceType(self.evidence_type)
        except ValueError as exc:
            raise EvidenceValidationError("evidence_type is unsupported") from exc
        object.__setattr__(self, "evidence_type", evidence_type)
        object.__setattr__(self, "target", normalize_evidence_target(self.target))
        object.__setattr__(self, "normalized_value", normalize_evidence_value(evidence_type, self.normalized_value))
        if not isinstance(self.timestamp, datetime):
            raise EvidenceValidationError("timestamp must be a datetime")
        if self.timestamp.tzinfo is None:
            object.__setattr__(self, "timestamp", self.timestamp.replace(tzinfo=timezone.utc))
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise EvidenceValidationError("confidence must be numeric")
        if not math.isfinite(float(self.confidence)) or not 0 <= float(self.confidence) <= 1:
            raise EvidenceValidationError("confidence must be between 0 and 1")
        if not isinstance(self.raw_reference, str) or not self.raw_reference.strip():
            raise EvidenceValidationError("raw_reference is required")
        if any(character in self.raw_reference for character in _SHELL_METACHARACTERS):
            raise EvidenceValidationError("raw_reference contains shell metacharacters")
        object.__setattr__(self, "metadata", _validate_metadata(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_tool": self.source_tool,
            "evidence_type": self.evidence_type.value,
            "target": self.target,
            "normalized_value": self.normalized_value,
            "timestamp": self.timestamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
            "confidence": round(float(self.confidence), 3),
            "raw_reference": self.raw_reference,
            "metadata": dict(self.metadata),
        }


def make_evidence_id(evidence_type: EvidenceType, target: str, normalized_value: str) -> str:
    material = f"{evidence_type.value}|{normalize_evidence_target(target)}|{normalized_value}".encode()
    return f"ev-{hashlib.sha256(material).hexdigest()[:20]}"


class EvidenceStore:
    def __init__(self) -> None:
        self._items: dict[str, Evidence] = {}
        self._keys: dict[tuple[EvidenceType, str, str], str] = {}

    def add(self, evidence: Evidence) -> Evidence:
        key = (evidence.evidence_type, evidence.target, evidence.normalized_value)
        existing_id = self._keys.get(key)
        if existing_id is None:
            self._items[evidence.evidence_id] = evidence
            self._keys[key] = evidence.evidence_id
            return evidence
        existing = self._items[existing_id]
        source_tools = set(existing.metadata.get("source_tools", [existing.source_tool]))
        source_tools.add(evidence.source_tool)
        raw_references = set(existing.metadata.get("raw_references", [existing.raw_reference]))
        raw_references.add(evidence.raw_reference)
        merged_metadata = dict(existing.metadata)
        merged_metadata["source_tools"] = sorted(source_tools)
        merged_metadata["raw_references"] = sorted(raw_references)
        merged = replace(
            existing,
            source_tool=min(source_tools),
            timestamp=min(existing.timestamp, evidence.timestamp),
            confidence=max(existing.confidence, evidence.confidence),
            metadata=merged_metadata,
        )
        self._items[existing_id] = merged
        return merged

    def get(self, evidence_id: str) -> Evidence:
        return self._items[evidence_id]

    def all(self) -> tuple[Evidence, ...]:
        return tuple(self._items[evidence_id] for evidence_id in sorted(self._items))

    def ids(self) -> frozenset[str]:
        return frozenset(self._items)


@dataclass(frozen=True, order=True)
class EvidenceEdge:
    source_id: str
    target_id: str
    relation: str = "supports"


class EvidenceGraph:
    def __init__(self) -> None:
        self.store = EvidenceStore()
        self._edges: set[EvidenceEdge] = set()

    def add(self, evidence: Evidence) -> Evidence:
        merged = self.store.add(evidence)
        self._rebuild_edges()
        return merged

    def get(self, evidence_id: str) -> Evidence:
        return self.store.get(evidence_id)

    def evidence(self) -> tuple[Evidence, ...]:
        return self.store.all()

    def edges(self) -> tuple[EvidenceEdge, ...]:
        return tuple(sorted(self._edges))

    def to_dict(self) -> dict[str, Any]:
        return {
            "nodes": [item.to_dict() for item in self.evidence()],
            "edges": [
                {"source_id": edge.source_id, "target_id": edge.target_id, "relation": edge.relation}
                for edge in self.edges()
            ],
        }

    def _rebuild_edges(self) -> None:
        nodes = self.evidence()
        edges: set[EvidenceEdge] = set()
        rank = {
            EvidenceType.ASSET: 0,
            EvidenceType.SUBDOMAIN: 1,
            EvidenceType.DNS_RECORD: 2,
            EvidenceType.OPEN_PORT: 2,
            EvidenceType.HTTP_SERVICE: 3,
            EvidenceType.TECHNOLOGY: 3,
            EvidenceType.ENDPOINT: 4,
            EvidenceType.HISTORICAL_URL: 4,
            EvidenceType.PARAMETER: 5,
            EvidenceType.EXPOSURE: 6,
            EvidenceType.MISCONFIGURATION: 6,
            EvidenceType.VULNERABILITY_SIGNAL: 6,
        }
        for left_index, left in enumerate(nodes):
            for right in nodes[left_index + 1:]:
                if left.target != right.target:
                    continue
                if left.evidence_type is EvidenceType.ASSET:
                    edges.add(EvidenceEdge(left.evidence_id, right.evidence_id))
                elif right.evidence_type is EvidenceType.ASSET:
                    edges.add(EvidenceEdge(right.evidence_id, left.evidence_id))
                elif rank[left.evidence_type] < rank[right.evidence_type]:
                    edges.add(EvidenceEdge(left.evidence_id, right.evidence_id))
                elif rank[right.evidence_type] < rank[left.evidence_type]:
                    edges.add(EvidenceEdge(right.evidence_id, left.evidence_id))
        self._edges = edges


class EvidenceCorrelator:
    """Convert existing structured tool outputs into graph nodes."""

    def __init__(
        self,
        graph: EvidenceGraph | None = None,
        *,
        audit: AuditLogger | None = None,
        run_id: str | None = None,
        scope_validator: ScopeValidator | None = None,
    ) -> None:
        self.graph = graph or EvidenceGraph()
        self.audit = audit
        self.run_id = run_id
        self.scope_validator = scope_validator

    def ingest_tool_output(
        self,
        source_tool: str,
        target: str,
        output: Mapping[str, Any],
        *,
        raw_reference: str | None = None,
    ) -> tuple[Evidence, ...]:
        reference = raw_reference or f"{source_tool}:tool_result"
        try:
            if source_tool not in _SUPPORTED_SOURCE_TOOLS:
                raise EvidenceValidationError("source_tool is not a registered BugHunter tool")
            normalized_target = normalize_evidence_target(target)
            sanitized = self._scope_check(source_tool, target, output)
            generated = self._derive(source_tool, normalized_target, sanitized, reference)
        except (EvidenceValidationError, ScopeViolation) as exc:
            self._audit_rejection(source_tool, target, str(exc))
            if isinstance(exc, EvidenceValidationError):
                raise
            raise EvidenceValidationError(
                str(exc),
                reason="scope_invalid_evidence",
                evidence={"status": "rejected", "reason": "scope_invalid_evidence", "source_tool": source_tool},
            ) from exc
        stored = tuple(self.graph.add(item) for item in generated)
        if self.audit is not None and self.run_id is not None:
            self.audit.log(
                self.run_id,
                "evidence_correlated",
                source_tool=source_tool,
                target=normalized_target,
                generated_evidence_ids=[item.evidence_id for item in stored],
                generated_count=len(stored),
            )
        return stored

    def _scope_check(self, source_tool: str, target: str, output: Mapping[str, Any]) -> Mapping[str, Any]:
        if not isinstance(output, Mapping):
            raise EvidenceValidationError("tool output must be an object")
        list_fields = (
            "results",
            "discovered_domains",
            "records",
            "answers",
            "discovered_urls",
            "ports",
            "findings",
            "parameters",
        )
        for field_name in list_fields:
            if field_name in output and not isinstance(output[field_name], list):
                raise EvidenceValidationError(f"tool output field {field_name} must be an array")
        if self.scope_validator is None:
            return dict(output)
        if source_tool in _DOMAIN_TOOLS:
            self.scope_validator.validate_domain(target)
        else:
            self.scope_validator.validate_target(target)
        return self.scope_validator.filter_tool_output(ObserveTarget(target, tool=source_tool), output)

    def _derive(
        self,
        source_tool: str,
        target: str,
        output: Mapping[str, Any],
        raw_reference: str,
    ) -> list[Evidence]:
        generated: list[Evidence] = [
            self._make(source_tool, EvidenceType.ASSET, target, target, raw_reference, confidence=0.75)
        ]

        def add(evidence_type: EvidenceType, value: str, metadata: Mapping[str, Any] | None = None, confidence: float = 0.6) -> None:
            generated.append(self._make(source_tool, evidence_type, target, value, raw_reference, metadata or {}, confidence))

        if source_tool == "subfinder":
            for domain in _strings(output.get("discovered_domains")):
                try:
                    add(EvidenceType.SUBDOMAIN, domain, {"root_domain": target}, 0.6)
                except EvidenceValidationError:
                    continue
        elif source_tool == "dnsx":
            for record in output.get("records", []) if isinstance(output.get("records"), list) else []:
                if not isinstance(record, Mapping):
                    continue
                name = record.get("name")
                record_type = record.get("record_type")
                values = record.get("values")
                if isinstance(name, str) and isinstance(record_type, str) and isinstance(values, list):
                    value = f"{name} {record_type} {' '.join(str(item) for item in values)}"
                    add(EvidenceType.DNS_RECORD, value, {"record_type": record_type, "values": [str(item) for item in values]}, 0.7)
        elif source_tool == "dig":
            record_type = str(output.get("record_type", "A"))
            for answer in _strings(output.get("answers")):
                add(EvidenceType.DNS_RECORD, f"{target} {record_type} {answer}", {"record_type": record_type}, 0.7)
        elif source_tool in {"target_metadata", "httpx"}:
            results = output.get("results", []) if source_tool == "httpx" else [output]
            if isinstance(results, list):
                for result in results:
                    if not isinstance(result, Mapping):
                        continue
                    service = result.get("url") or result.get("input") or target
                    if not isinstance(service, str):
                        continue
                    metadata: dict[str, Any] = {}
                    if isinstance(result.get("status-code"), int):
                        metadata["status_code"] = result["status-code"]
                    if isinstance(result.get("status_code"), int):
                        metadata["status_code"] = result["status_code"]
                    if isinstance(result.get("title"), str):
                        metadata["title"] = result["title"][:200]
                    add(EvidenceType.HTTP_SERVICE, service, metadata, 0.8)
                    technologies = result.get("tech") or result.get("technologies") or []
                    for technology in _strings(technologies):
                        add(EvidenceType.TECHNOLOGY, technology, {"service": service}, 0.75)
        elif source_tool in {"katana", "ffuf"}:
            for url in _strings(output.get("discovered_urls")):
                add(EvidenceType.ENDPOINT, url, {"discovery": source_tool}, 0.65)
        elif source_tool == "gau":
            for url in _strings(output.get("discovered_urls")):
                add(EvidenceType.HISTORICAL_URL, url, {"discovery": source_tool}, 0.55)
        elif source_tool == "arjun":
            for parameter in output.get("parameters", []) if isinstance(output.get("parameters"), list) else []:
                if isinstance(parameter, Mapping) and isinstance(parameter.get("name"), str):
                    metadata = {"method": parameter.get("method", "GET")}
                    add(EvidenceType.PARAMETER, parameter["name"], metadata, 0.7)
        elif source_tool == "naabu":
            for port in output.get("ports", []) if isinstance(output.get("ports"), list) else []:
                if not isinstance(port, Mapping) or not isinstance(port.get("host"), str) or not isinstance(port.get("port"), int):
                    continue
                metadata = {key: port[key] for key in ("protocol", "state") if isinstance(port.get(key), str)}
                add(EvidenceType.OPEN_PORT, f"{port['host']}:{port['port']}", metadata, 0.75)
        elif source_tool in {"nuclei", "dalfox"}:
            for finding in output.get("findings", []) if isinstance(output.get("findings"), list) else []:
                if not isinstance(finding, Mapping):
                    continue
                if source_tool == "nuclei":
                    value = str(finding.get("template_id", ""))
                    metadata = {"signal_type": "nuclei", "matched_at": finding.get("matched_at", target)}
                else:
                    value = f"{finding.get('parameter', 'unknown')}:{finding.get('type', 'xss')}"
                    metadata = {"signal_type": "dalfox", "url": finding.get("url", target), "parameter": finding.get("parameter", "unknown")}
                if value.strip():
                    if isinstance(finding.get("severity"), str):
                        metadata["severity"] = finding["severity"]
                    add(EvidenceType.VULNERABILITY_SIGNAL, value, metadata, 0.85 if source_tool == "dalfox" else 0.9)
        return generated

    @staticmethod
    def _make(
        source_tool: str,
        evidence_type: EvidenceType,
        target: str,
        value: str,
        raw_reference: str,
        metadata: Mapping[str, Any] | None = None,
        confidence: float = 0.5,
    ) -> Evidence:
        normalized_value = normalize_evidence_value(evidence_type, value)
        return Evidence(
            evidence_id=make_evidence_id(evidence_type, target, normalized_value),
            source_tool=source_tool,
            evidence_type=evidence_type,
            target=target,
            normalized_value=value,
            confidence=confidence,
            raw_reference=raw_reference,
            metadata=metadata or {},
        )

    def _audit_rejection(self, source_tool: str, target: str, reason: str) -> None:
        if self.audit is not None and self.run_id is not None:
            self.audit.log(
                self.run_id,
                "evidence_rejected",
                source_tool=source_tool,
                target=target,
                reason=reason,
            )


def _strings(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item.strip()]
