"""Finding data model and deterministic human / JSON renderers.

Every check in c4nary produces :class:`Finding` objects. Reports sort findings
by ``(severity rank, rule_id, location)`` so the same input always yields the
same byte-for-byte output (invariant §7.4). No timestamps or other
nondeterministic fields ever appear in machine output.
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Iterable, Iterator, TextIO

if TYPE_CHECKING:
    from .coverage import Coverage

# Severity levels. Ordered FAIL < WARN < INFO for sorting (most severe first).
FAIL = "FAIL"
WARN = "WARN"
INFO = "INFO"

_SEVERITY_RANK = {FAIL: 0, WARN: 1, INFO: 2}

# Fail-closed report caps. A crafted input must not turn the scanner into a denial
# of service: past these limits the scan exits with an error instead of emitting a
# partial (and therefore misleading) report.
MAX_REPORT_FINDINGS = 10_000
MAX_REPORT_BYTES = 16 * 1024 * 1024


class ReportBudgetError(RuntimeError):
    """A scan produced more report than the output budget allows."""


# TPL021's detail is constant and its subject names only the trigger set, not the
# injected branch body. Two branches with the same trigger can carry different
# payloads, so they must never collapse into one row: a baseline entry for the
# first would otherwise suppress the others.
NO_COALESCE_RULES = frozenset({"TPL021"})


@dataclass(frozen=True)
class Finding:
    """A single explainable result, tied to a registered rule id."""

    rule_id: str          # e.g. "TPL001"
    severity: str         # FAIL | WARN | INFO
    title: str
    detail: str           # plain-language explanation
    location: str | None  # where (node path / line, metadata key) or None
    artifact: str | None = None
    line: int | None = None
    suppressed: bool = False
    suppression_justification: str | None = None
    # Discriminates repeat occurrences of one rule at one location so a baseline
    # entry suppresses a single finding rather than the whole (rule, location)
    # group. Fingerprint input only; never rendered.
    subject: str | None = None
    # Set by coalesce_repeats: how many identical findings (same rule, artifact,
    # subject, detail) this row stands for, and the line of the last one.
    occurrences: int = 1
    last_line: int | None = None

    def sort_key(self) -> tuple[int, str, str]:
        return (_SEVERITY_RANK.get(self.severity, 99), self.rule_id, self.location or "")


def coalesce_repeats(
    findings: list[Finding], *, threshold: int = 100
) -> list[Finding]:
    """Collapse large runs of exact repeat findings into one row.

    A crafted template can repeat the same construct thousands of times, each on
    its own line. Those findings share ``subject`` (the discriminator that already
    exists for repeat occurrences), so grouping on
    ``(rule_id, artifact, subject, detail)`` is exact, not heuristic. Only
    findings with both a subject and a line are eligible, which leaves metadata
    and repository findings untouched. Groups at or below ``threshold`` are
    returned unchanged so ordinary reports stay byte-identical.

    The grouped finding keeps the first location (so its fingerprint and one
    baseline entry cover the whole group), records the total in ``occurrences``
    and the last line in ``last_line``, and says so in the detail text.

    ``NO_COALESCE_RULES`` are excluded because their detail/subject do not name
    the payload; merging them could hide distinct behavior behind one baseline
    fingerprint. ``occurrences`` already counts same-line repeats from
    ``_dedupe``, so the total is the sum, not the number of rows.
    """

    groups: dict[tuple[str, str | None, str, str], list[int]] = {}
    for index, item in enumerate(findings):
        if item.rule_id in NO_COALESCE_RULES:
            continue
        if item.subject is None or item.line is None:
            continue
        key = (item.rule_id, item.artifact, item.subject, item.detail)
        groups.setdefault(key, []).append(index)

    replacements: dict[int, Finding] = {}
    skipped: set[int] = set()
    for key in sorted(groups, key=lambda k: (k[0], k[1] or "", k[2], k[3])):
        indexes = groups[key]
        total = sum(findings[i].occurrences for i in indexes)
        if total <= threshold:
            continue
        first = min(indexes, key=lambda i: (findings[i].line, findings[i].location or ""))
        last_line = max(
            findings[i].last_line or findings[i].line for i in indexes
        )
        item = findings[first]
        if last_line == item.line:
            repeat = f"This repeats {total} times on line {last_line}."
        else:
            repeat = f"This repeats {total} times (lines {item.line}-{last_line})."
        replacements[first] = replace(
            item,
            occurrences=total,
            last_line=last_line,
            detail=f"{item.detail} {repeat}",
        )
        skipped.update(index for index in indexes if index != first)

    return [
        replacements.get(index, item)
        for index, item in enumerate(findings)
        if index not in skipped
    ]


def sort_findings(findings: list[Finding]) -> list[Finding]:
    """Deterministic stable ordering of findings."""

    return sorted(findings, key=Finding.sort_key)


def check_report_budget(
    findings: list[Finding], *, max_findings: int = MAX_REPORT_FINDINGS
) -> None:
    """Fail closed when a report would contain more than ``max_findings`` rows.

    Every rendered finding counts, including baseline-suppressed ones: a report
    that cannot be produced in full must not be produced at all.
    """

    if len(findings) > max_findings:
        raise ReportBudgetError(
            f"refusing to render {len(findings)} findings: the report budget is "
            f"{max_findings}. Audit the file directly or reduce the target scope; "
            f"suppressed findings still render and still count."
        )


def summarize(findings: list[Finding]) -> dict[str, int]:
    counts = {FAIL: 0, WARN: 0, INFO: 0}
    for f in findings:
        if not f.suppressed and f.severity in counts:
            counts[f.severity] += 1
    return counts


def verdict_line(findings: list[Finding]) -> str:
    """Honest, non-alarmist verdict wording (spec §1)."""

    counts = summarize(findings)
    if counts[FAIL]:
        return (
            "POTENTIALLY DANGEROUS CONSTRUCTS DETECTED - manual review required. "
            "This flags risk indicators; it is not proof the model is malicious."
        )
    if counts[WARN]:
        return (
            "Risk indicators found - review recommended. "
            "These are heuristic flags, not proof of malicious behavior."
        )
    if any(f.suppressed for f in findings):
        return (
            "Detected risk indicators are suppressed by the supplied baseline. "
            "They remain in this report with their review justifications."
        )
    return (
        "No risk indicators detected. "
        "This does not prove the model is safe - only that no known-dangerous "
        "construct was found by these rules."
    )


# --------------------------------------------------------------------------- #
# Renderers
# --------------------------------------------------------------------------- #

_SEVERITY_ORDER = (FAIL, WARN, INFO)


def _human_lines(
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    target: str = "gguf",
) -> Iterator[str]:
    findings = sort_findings(findings)
    counts = summarize(findings)
    if sha256:
        sha_line = sha256
    elif target == "repo":
        sha_line = "(repo scan - no single artifact hash)"
    else:
        sha_line = "(remote scan - whole-file hash unavailable)"
    if template_sha256:
        template_line = template_sha256
    elif target == "repo":
        template_line = "(repo scan - no single template hash)"
    else:
        template_line = "(none)"
    yield f"c4nary scan: {file}"
    yield f"  sha256          {sha_line}"
    yield f"  template_sha256 {template_line}"
    yield ""
    yield verdict_line(findings)
    yield f"  {counts[FAIL]} fail, {counts[WARN]} warn, {counts[INFO]} info"
    suppressed = sum(f.suppressed for f in findings)
    if suppressed:
        yield f"  {suppressed} suppressed by baseline"

    for severity in _SEVERITY_ORDER:
        group = [f for f in findings if f.severity == severity]
        if not group:
            continue
        yield ""
        yield f"[{severity}]"
        for f in group:
            loc = f" ({f.location})" if f.location else ""
            suffix = " [suppressed by baseline]" if f.suppressed else ""
            yield f"  {f.rule_id} {f.title}{loc}{suffix}"
            yield f"      {f.detail}"
            if f.suppression_justification is not None:
                yield f"      baseline justification: {f.suppression_justification}"


def write_human(
    fp: TextIO,
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    target: str = "gguf",
    max_bytes: int = MAX_REPORT_BYTES,
) -> None:
    """Stream the human report to ``fp`` within the byte budget."""

    check_report_budget(findings)
    writer = _ByteBudgetWriter(fp, max_bytes)
    for line in _human_lines(
        file=file,
        sha256=sha256,
        template_sha256=template_sha256,
        findings=findings,
        target=target,
    ):
        writer.write(line + "\n")


def render_human(
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    target: str = "gguf",
) -> str:
    """String-returning compatibility wrapper around :func:`write_human`."""

    buffer = io.StringIO()
    write_human(
        buffer,
        file=file,
        sha256=sha256,
        template_sha256=template_sha256,
        findings=findings,
        target=target,
    )
    return buffer.getvalue()


def findings_to_dicts(findings: list[Finding]) -> list[dict]:
    from .policy import finding_fingerprint

    return [
        {
            "rule_id": f.rule_id,
            "severity": f.severity,
            "title": f.title,
            "detail": f.detail,
            "location": f.location,
            "artifact": f.artifact,
            "line": f.line,
            "occurrences": f.occurrences,
            "last_line": f.last_line,
            "suppressed": f.suppressed,
            "suppression_justification": f.suppression_justification,
            "fingerprint": finding_fingerprint(f),
        }
        for f in sort_findings(findings)
    ]


class _ByteCounter:
    """Counting sink: enforces the budget without retaining the serialized text."""

    def __init__(self, max_bytes: int) -> None:
        self._max_bytes = max_bytes
        self._written = 0

    def write(self, text: str) -> int:
        self._written += len(text.encode("utf-8"))
        if self._written > self._max_bytes:
            raise ReportBudgetError(
                f"refusing to render a report larger than {self._max_bytes} bytes"
            )
        return len(text)

    def flush(self) -> None:
        pass


class _ByteBudgetWriter(_ByteCounter):
    """Text-stream shim that counts UTF-8 bytes and stops past the budget."""

    def __init__(self, fp: TextIO, max_bytes: int) -> None:
        super().__init__(max_bytes)
        self._fp = fp

    def write(self, text: str) -> int:
        super().write(text)
        return self._fp.write(text)

    def flush(self) -> None:
        self._fp.flush()


def check_report_bytes(payload: dict, *, max_bytes: int = MAX_REPORT_BYTES) -> None:
    """Fail closed when a serialized payload would exceed the byte budget."""

    json.dump(payload, _ByteCounter(max_bytes), indent=2, ensure_ascii=True)


def _dump_json(payload: dict, fp: TextIO, max_bytes: int) -> None:
    # Preflight so a direct caller's file is never left with a partial document.
    check_report_bytes(payload, max_bytes=max_bytes)
    json.dump(payload, _ByteBudgetWriter(fp, max_bytes), indent=2, ensure_ascii=True)


def write_json_payload(
    fp: TextIO,
    payload: dict,
    *,
    max_bytes: int = MAX_REPORT_BYTES,
) -> None:
    """Stream an already-built JSON payload (diff/hash) within the byte budget."""

    _dump_json(payload, fp, max_bytes)


def write_text_lines(
    fp: TextIO,
    lines: Iterable[str],
    *,
    max_bytes: int = MAX_REPORT_BYTES,
) -> None:
    """Stream lines joined by newlines, without a trailing newline."""

    writer = _ByteBudgetWriter(fp, max_bytes)
    first = True
    for line in lines:
        if not first:
            writer.write("\n")
        writer.write(line)
        first = False


def write_json(
    fp: TextIO,
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    coverage: "Coverage | None" = None,
    max_bytes: int = MAX_REPORT_BYTES,
) -> None:
    """Stream the deterministic JSON report to ``fp`` within the byte budget."""

    check_report_budget(findings)
    _dump_json(
        _json_payload(
            file=file,
            sha256=sha256,
            template_sha256=template_sha256,
            findings=findings,
            coverage=coverage,
        ),
        fp,
        max_bytes,
    )


def _json_payload(
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    coverage: "Coverage | None" = None,
) -> dict:
    from . import __version__
    from .provenance import rules_bundle_sha256

    return {
        "file": file,
        "sha256": sha256,
        "template_sha256": template_sha256,
        "findings": findings_to_dicts(findings),
        "summary": _summary_lower(findings),
        "verdict": verdict_line(findings),
        "artifacts": artifact_rows(file=file, sha256=sha256, findings=findings),
        "coverage": coverage.to_dict() if coverage is not None else [],
        # Paired with the ruleset digest: the digest says which rules ran, this says
        # which build ran them. The MCP scan tool already returned both.
        "tool_version": __version__,
        "rules_bundle_sha256": rules_bundle_sha256(),
    }


def render_json(
    *,
    file: str,
    sha256: str,
    template_sha256: str | None,
    findings: list[Finding],
    coverage: "Coverage | None" = None,
) -> str:
    """String-returning compatibility wrapper around :func:`write_json`."""

    buffer = io.StringIO()
    write_json(
        buffer,
        file=file,
        sha256=sha256,
        template_sha256=template_sha256,
        findings=findings,
        coverage=coverage,
    )
    return buffer.getvalue()


def _summary_lower(findings: list[Finding]) -> dict[str, int]:
    counts = summarize(findings)
    return {
        "fail": counts[FAIL],
        "warn": counts[WARN],
        "info": counts[INFO],
        "suppressed": sum(f.suppressed for f in findings),
    }


def artifact_rows(
    *,
    file: str,
    sha256: str,
    findings: list[Finding],
) -> list[dict[str, str | None]]:
    rows: list[dict[str, str | None]] = [{"uri": file, "sha256": sha256 or None}]
    rows.extend(
        {"uri": artifact, "sha256": None}
        for artifact in sorted({
            finding.artifact
            for finding in findings
            if finding.artifact is not None and finding.artifact != file
        })
    )
    return rows
