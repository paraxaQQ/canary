"""Standalone Jinja chat-template target for ``canary scan ... --as template``.

The Jinja2 AST rules already exist. They were reachable only through a GGUF's
embedded ``tokenizer.chat_template`` or a repository that ships
``tokenizer_config.json`` / ``chat_template.jinja``. Several local runtimes --
Docker Model Runner, llamafile, text-generation-webui, vLLM, and TGI -- accept a
standalone Jinja template file instead, so this target reads that file directly
and runs the same TPL family.

No new detection rule lives here. The file is read, decoded, hashed, analyzed
without rendering, and reported with its own coverage rows.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from .coverage import Coverage, build_template_coverage
from .policy import apply_report_policy, load_baseline, load_policy
from .report import Finding
from .rules.template import analyze_template
from .template_ast import template_sha256

MAX_TEMPLATE_BYTES = 1 << 20


class TemplateFileError(ValueError):
    """A standalone template target that cannot be scanned."""


@dataclass(frozen=True)
class TemplateFile:
    display: str
    path: str
    sha256: str
    source: str
    invalid_utf8: bool

    @property
    def template_sha256(self) -> str:
        return template_sha256(self.source)


def load_template_file(target: str) -> TemplateFile:
    """Read a local standalone Jinja template. Never renders it."""
    path = os.fspath(target)
    if "\x00" in path:
        raise TemplateFileError("template path contains a NUL byte")
    if os.path.isdir(path):
        raise TemplateFileError(
            f"a template target must be a file, not a directory: {path}")
    try:
        with open(path, "rb") as fh:
            data = fh.read(MAX_TEMPLATE_BYTES + 1)
    except (OSError, ValueError) as exc:
        raise TemplateFileError(f"cannot read template file {path}: {exc}") from exc
    if data[:4] == b"GGUF":
        raise TemplateFileError(
            f"{path} is a GGUF file, not a standalone Jinja template")
    if len(data) > MAX_TEMPLATE_BYTES:
        raise TemplateFileError(
            f"template file exceeds the {MAX_TEMPLATE_BYTES} byte reader cap: {path}")
    try:
        source = data.decode("utf-8")
        invalid_utf8 = False
    except UnicodeDecodeError:
        source = data.decode("utf-8", errors="replace")
        invalid_utf8 = True
    if source.startswith("\ufeff"):
        source = source[1:]
    return TemplateFile(
        display=path,
        path=path,
        sha256=hashlib.sha256(data).hexdigest(),
        source=source,
        invalid_utf8=invalid_utf8,
    )


def scan_template(
    template_file: TemplateFile,
    *,
    policy=None,
    baseline=None,
    policy_requested: bool = False,
    baseline_requested: bool = False,
) -> tuple[list[Finding], Coverage]:
    """Run the shared template rule pass used by the CLI and MCP ``scan``."""
    if policy is None:
        policy = load_policy(None)
    if baseline is None:
        baseline = load_baseline(None)

    template_findings = analyze_template(template_file.source)
    registered = [finding.severity for finding in template_findings]
    findings = apply_report_policy(template_findings, policy, baseline)
    suppressed_count = sum(finding.suppressed for finding in findings)
    retiered_count = sum(
        before != after.severity for before, after in zip(registered, findings)
    )
    coverage = build_template_coverage(
        template_file,
        template_findings=template_findings,
        baseline_requested=baseline_requested,
        suppressed_count=suppressed_count,
        policy_requested=policy_requested,
        retiered_count=retiered_count,
    )
    return findings, coverage
