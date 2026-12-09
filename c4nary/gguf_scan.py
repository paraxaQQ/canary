"""The GGUF ingest shared by the CLI and the MCP ``scan`` tool.

Local files and remote headers run the same rule pass and coverage builder here.
The CLI supplies policy and baseline files; MCP uses the defaults. Keeping one
implementation prevents the two surfaces from drifting on findings, coverage, or
bundle handling.
"""

from __future__ import annotations

import json
import os
import stat
from dataclasses import dataclass

from .bundle import ReadResult, _safe_bundle_name, bundle_findings
from .coverage import Coverage, build_scan_coverage
from .integrity import (
    ManifestError, compare_manifest, model_template_sha256, sha256_file,
)
from .parser import parse_gguf
from .policy import apply_report_policy, load_baseline, load_policy
from .report import Finding
from .rules.metadata import analyze_metadata
from .rules.structure import analyze_structure
from .rules.template import analyze_templates
from .rules.tokenizer import analyze_tokenizer

DEEP_TOK_KEYS = frozenset({"tokenizer.ggml.tokens", "tokenizer.ggml.token_type"})


@dataclass(frozen=True)
class GGUFScanResult:
    findings: list[Finding]
    coverage: Coverage
    display: str
    file_sha: str | None
    template_sha: str | None


def _within(root: str, path: str) -> bool:
    root_key = os.path.normcase(os.path.normpath(root))
    path_key = os.path.normcase(os.path.normpath(path))
    try:
        return os.path.commonpath([root_key, path_key]) == root_key
    except ValueError:
        return False


def _bundle_reader(target: str, *, remote: bool):
    def read(
        name: str,
        max_bytes: int = 1 << 20,
        *,
        python_only: bool = False,
    ) -> ReadResult | None:
        if python_only:
            name = _safe_bundle_name(name)
        if remote:
            from .remote import fetch_repo_text
            return fetch_repo_text(
                target,
                name,
                max_bytes=max_bytes,
                python_only=python_only,
            )

        root = os.path.realpath(os.path.dirname(os.path.abspath(target)))
        candidate = os.path.abspath(os.path.join(root, name))
        try:
            real = os.path.realpath(candidate)
        except OSError as exc:
            return ReadResult("", skipped=f"path resolution failed: {exc}")
        if not _within(root, real):
            return ReadResult(
                "",
                skipped=(
                    f"the symlink target {real!r} is outside the GGUF directory"
                ),
            )
        try:
            info = os.stat(candidate)
        except OSError as exc:
            if not os.path.lexists(candidate):
                return None  # genuinely absent
            return ReadResult(
                "", skipped=f"file could not be read: {exc.strerror or exc}")
        if not stat.S_ISREG(info.st_mode):
            return ReadResult("", skipped="resolved target is not a regular file")
        try:
            with open(real, "rb") as fh:
                data = fh.read(max_bytes + 1)
        except OSError as exc:
            return ReadResult("", skipped=f"read failed: {exc.strerror or exc}")
        resolved_through_link = (
            os.path.normcase(os.path.normpath(real))
            != os.path.normcase(os.path.normpath(candidate))
        )
        return ReadResult(
            data[:max_bytes].decode("utf-8", errors="replace"),
            truncated=len(data) > max_bytes,
            link=real if resolved_through_link else None,
        )

    return read


def scan_gguf(
    target: str,
    *,
    remote: bool = False,
    hf_filename: str | None = None,
    manifest_path: str | None = None,
    deep_tokenizer: bool = False,
    bundle: bool = False,
    policy=None,
    baseline=None,
    policy_requested: bool = False,
    baseline_requested: bool = False,
) -> GGUFScanResult:
    """Parse (or range-fetch) one GGUF and run every GGUF rule family."""
    if policy is None:
        policy = load_policy(None)
    if baseline is None:
        baseline = load_baseline(None)

    materialize = DEEP_TOK_KEYS if (deep_tokenizer or bundle) else None
    if remote:
        from .remote import fetch_remote_model

        model, display = fetch_remote_model(
            target, hf_filename, materialize=materialize)
        file_sha = None
        template_findings = analyze_templates(model)
        findings = (
            template_findings
            + analyze_metadata(model)
            + analyze_tokenizer(model, deep=deep_tokenizer)
        )
    else:
        model = parse_gguf(target, materialize=materialize)
        display = model.path
        file_sha = sha256_file(target)
        template_findings = analyze_templates(model)
        findings = (
            template_findings
            + analyze_metadata(model)
            + analyze_tokenizer(model, deep=deep_tokenizer)
            + analyze_structure(model)
        )
        if manifest_path:
            try:
                with open(manifest_path, encoding="utf-8") as fh:
                    manifest = json.load(fh)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ManifestError(
                    f"manifest is not valid UTF-8 JSON: {exc}") from None
            findings += compare_manifest(model, file_sha, manifest)

    bundle_surfaces = []
    if bundle:
        bundle_results, bundle_surfaces = bundle_findings(
            model, _bundle_reader(target, remote=remote))
        findings += bundle_results

    registered = [finding.severity for finding in findings]
    findings = apply_report_policy(findings, policy, baseline)
    suppressed_count = sum(finding.suppressed for finding in findings)
    retiered_count = sum(
        before != after.severity for before, after in zip(registered, findings)
    )
    coverage = build_scan_coverage(
        model,
        remote=remote,
        deep_tokenizer=deep_tokenizer,
        bundle=bundle,
        manifest_requested=bool(manifest_path),
        baseline_requested=baseline_requested,
        suppressed_count=suppressed_count,
        policy_requested=policy_requested,
        retiered_count=retiered_count,
        template_findings=template_findings,
        bundle_surfaces=bundle_surfaces,
    )
    return GGUFScanResult(
        findings=findings,
        coverage=coverage,
        display=display,
        file_sha=file_sha,
        template_sha=model_template_sha256(model),
    )
