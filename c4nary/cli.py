"""Command-line interface: ``scan``, ``diff``, ``hash``, ``rules``.

Exit codes (spec §6):
  0  no unsuppressed findings at/above the threshold, or --fail-on none
  1  WARN-level findings present (only when --fail-on warn)
  2  FAIL-level findings present; argparse also uses 2 for invalid syntax
  >2 tool error (bad file, parse failure)

For ``diff``: 0 = structurally identical, 1 = differences found, >2 = error.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import shutil
import sys
import tempfile
import threading
from dataclasses import dataclass

from . import __version__
from .coverage import Coverage
from .gguf_scan import scan_gguf
from .ingest import TARGETS, classify_target
from .ollama import OllamaError, load_modelfile, scan_ollama
from .integrity import (
    ManifestError,
    write_manifest,
    diff_is_empty,
    diff_models,
    model_template_sha256,
    sha256_file,
)
from .parser import GGUFParseError, parse_gguf
from .policy import PolicyError, load_baseline, load_policy
# RemoteError only; remote.py imports requests lazily, so the offline core stays
# free of a network dependency (pinned by tests/test_remote.py).
from .remote import RemoteError
from .repo import RepoError
from .provenance import rules_bundle_sha256
from .template_file import TemplateFileError, load_template_file, scan_template
from .report import (
    FAIL,
    MAX_REPORT_BYTES,
    MAX_REPORT_FINDINGS,
    WARN,
    Finding,
    ReportBudgetError,
    check_report_budget,
    summarize,
    write_human,
    write_json,
    write_json_payload,
    write_text_lines,
)
from .rules.registry import all_rules
from .sarif import write_sarif

EXIT_OK = 0
EXIT_WARN = 1
EXIT_FAIL = 2
EXIT_ERROR = 3


def main(argv: list[str] | None = None) -> int:
    # Defensive: a GGUF metadata value may contain arbitrary Unicode. Never let
    # a non-UTF-8 console turn a print into a crash. (JSON output is already
    # ASCII via ensure_ascii=True; this only affects terminal display bytes.)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="backslashreplace")
        except (AttributeError, ValueError):
            pass

    parser = _build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        # No subcommand: drop into the guided menu on a real terminal, else
        # print help (so pipes/CI never hang waiting on input()).
        if _is_interactive():
            return interactive()
        parser.print_help()
        return EXIT_OK
    try:
        return args.func(args)
    except (
        GGUFParseError, OSError, json.JSONDecodeError, PolicyError, RemoteError,
        RepoError, OllamaError, TemplateFileError, ManifestError,
        ReportBudgetError,
        # Backstop for any recursive walker over attacker-shaped input without its own
        # depth budget. Escaping instead gives CPython's exit 1, which this tool's table
        # defines as "WARN findings present" -- a crash would read as a passing scan.
        RecursionError,
    ) as exc:
        print(f"c4nary: error: {exc}", file=sys.stderr)
        return EXIT_ERROR


def _is_interactive() -> bool:
    try:
        return sys.stdin.isatty() and sys.stdout.isatty()
    except (AttributeError, ValueError):
        return False


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="canary",
        description="Deterministic, offline, read-only GGUF and repository security "
                    "auditor. Detects risk indicators; does not prove a model safe "
                    "or malicious.",
    )
    p.add_argument("--version", action="version", version=f"c4nary {__version__}")
    sub = p.add_subparsers(dest="command")

    sp = sub.add_parser("scan",
                        help="audit a GGUF model, repository, Ollama Modelfile, or "
                             "Jinja template")
    sp.add_argument("file", help="path to a .gguf file, a repository directory "
                                 "(--as repo), a local Modelfile (--as ollama), a "
                                 ".jinja/.jinja2/.j2 template, or (with --remote) "
                                 "a Hugging Face repo id; a GGUF URL is accepted "
                                 "only for a GGUF target")
    output = sp.add_mutually_exclusive_group()
    output.add_argument("--json", action="store_true", help="emit deterministic JSON")
    output.add_argument("--sarif", action="store_true", help="emit deterministic SARIF 2.1.0")
    sp.add_argument("--manifest", metavar="M.JSON",
                    help="compare a local GGUF against a known-good manifest "
                         "(local GGUF only)")
    sp.add_argument("--remote", action="store_true",
                    help="the target is on Hugging Face: a GGUF header for a GGUF "
                         "target, or the repository's fixed files and safetensors "
                         "headers with --as repo; no weights")
    sp.add_argument("--gguf-file", dest="gguf_filename", metavar="NAME.gguf",
                    help="with --remote and a GGUF target, the specific .gguf "
                         "filename to fetch")
    # Compatibility alias; omitted from --help.
    sp.add_argument("--file", dest="file_alias", help=argparse.SUPPRESS)
    sp.add_argument("--fail-on", choices=("warn", "fail", "none"), default=None,
                    help="exit non-zero threshold (default: policy, then fail)")
    sp.add_argument("--policy", metavar="POLICY.JSON",
                    help="apply per-rule severity overrides and a fail threshold")
    sp.add_argument("--baseline", metavar="BASELINE.JSON",
                    help="suppress matching finding fingerprints with required justifications")
    sp.add_argument("--deep-tokenizer", action="store_true",
                    help="GGUF: materialize the full tokenizer vocab and run the "
                         "seam checks (TOK012/TOK015). Repository: tokenizer.deep is "
                         "partial or skipped because tokenizer.json has no token "
                         "types; no seam findings")
    sp.add_argument("--bundle", action="store_true",
                    help="GGUF target only: also audit repository surfaces -- "
                         "decode-time levers (CFG*), tokenizer.json (NRM*), model "
                         "card (DOC*), a divergent repo template (TPL030), and any "
                         "auto_map custom Python (RMT*; ast only, never executed). "
                         "Repository targets read these by default")
    sp.add_argument("--as", dest="as_type", choices=TARGETS, default=None,
                    help="target type; a local directory defaults to repo, a "
                         ".jinja/.jinja2/.j2 file to template")
    sp.add_argument("--ollama", action="store_true",
                    help="alias for --as ollama: the target is a local Ollama "
                         "Modelfile; model-store references are not implemented yet")
    sp.set_defaults(func=_cmd_scan)

    dp = sub.add_parser("diff", help="structural diff of two GGUF files")
    dp.add_argument("a")
    dp.add_argument("b")
    dp.add_argument("--json", action="store_true")
    dp.set_defaults(func=_cmd_diff)

    hp = sub.add_parser("hash", help="print file + template SHA-256")
    hp.add_argument("file")
    hp.add_argument("--json", action="store_true")
    hp.add_argument("--manifest", metavar="M.JSON",
                    help="write a known-good manifest to this path")
    hp.set_defaults(func=_cmd_hash)

    rp = sub.add_parser("rules", help="list all rule ids and descriptions")
    rp.add_argument("--json", action="store_true")
    rp.set_defaults(func=_cmd_rules)

    return p


@dataclass(frozen=True)
class _ScanResult:
    findings: list[Finding]
    coverage: Coverage
    display: str
    file_sha: str | None
    template_sha: str | None
    target: str = "gguf"


def _scan_gguf(args, policy, baseline) -> _ScanResult:
    """The GGUF ingest: parse (or range-fetch) a .gguf and run every GGUF rule family."""
    result = scan_gguf(
        args.file,
        remote=args.remote,
        hf_filename=args.hf_filename,
        manifest_path=args.manifest,
        deep_tokenizer=getattr(args, "deep_tokenizer", False),
        bundle=getattr(args, "bundle", False),
        policy=policy,
        baseline=baseline,
        policy_requested=getattr(args, "policy", None) is not None,
        baseline_requested=getattr(args, "baseline", None) is not None,
    )
    return _ScanResult(
        result.findings,
        result.coverage,
        result.display,
        result.file_sha,
        result.template_sha,
    )


def _scan_repo(args, policy, baseline) -> _ScanResult:
    """The repository ingest: load a local directory or remote repository and run
    the shared rule pass (``repo.scan_repo``), which the MCP tool also calls."""
    from .repo import load_local_repo, load_remote_repo, scan_repo

    repo = load_remote_repo(args.file) if args.remote else load_local_repo(args.file)
    findings, coverage = scan_repo(
        repo,
        deep=getattr(args, "deep_tokenizer", False),
        policy=policy,
        baseline=baseline,
        policy_requested=getattr(args, "policy", None) is not None,
        baseline_requested=getattr(args, "baseline", None) is not None,
    )
    return _ScanResult(findings, coverage, repo.display, None, None, "repo")


def _scan_ollama(args, policy, baseline) -> _ScanResult:
    """The Modelfile ingest: parse a local Modelfile and run the shared pass."""
    modelfile = load_modelfile(args.file)
    findings, coverage = scan_ollama(
        modelfile,
        policy=policy,
        baseline=baseline,
        policy_requested=getattr(args, "policy", None) is not None,
        baseline_requested=getattr(args, "baseline", None) is not None,
    )
    return _ScanResult(
        findings, coverage, modelfile.display, modelfile.sha256,
        modelfile.template_sha256, "ollama",
    )


def _scan_template(args, policy, baseline) -> _ScanResult:
    """The standalone Jinja template ingest: read one local file."""
    template_file = load_template_file(args.file)
    findings, coverage = scan_template(
        template_file,
        policy=policy,
        baseline=baseline,
        policy_requested=getattr(args, "policy", None) is not None,
        baseline_requested=getattr(args, "baseline", None) is not None,
    )
    return _ScanResult(
        findings, coverage, template_file.display, template_file.sha256,
        template_file.template_sha256, "template",
    )


_SCAN_LABELS = {
    "gguf": "GGUF model",
    "repo": "repository",
    "ollama": "Modelfile",
    "template": "template",
}


@contextlib.contextmanager
def _spinner(label: str):
    """Show a small progress spinner on a terminal, then clear it."""

    stream = sys.stderr
    try:
        enabled = stream is not None and stream.isatty()
    except (AttributeError, ValueError):
        enabled = False
    if not enabled:
        yield
        return

    done = threading.Event()

    def animate() -> None:
        for char in itertools.cycle("|/-\\"):
            if done.is_set():
                break
            try:
                stream.write(f"\r{label} {char}")
                stream.flush()
            except (OSError, ValueError):
                break
            done.wait(0.1)

    worker = threading.Thread(target=animate, daemon=True)
    worker.start()
    try:
        yield
    finally:
        done.set()
        worker.join(timeout=1.0)
        try:
            stream.write("\r" + " " * (len(label) + 2) + "\r")
            stream.flush()
        except (OSError, ValueError):
            pass


def _emit_report(writer, /, *, notes: list[str], **kwargs) -> None:
    """Write a machine report transactionally: spool first, copy only on success.

    A byte-budget failure raises out of ``writer``; the spool is discarded and
    stdout sees nothing, so a truncated JSON or SARIF document is never emitted.
    Coverage notes are deferred until the report is known to fit, so a failed
    render prints only the error.
    """

    with tempfile.SpooledTemporaryFile(
        mode="w+", max_size=1 << 20, encoding="utf-8", newline=""
    ) as spool:
        writer(spool, **kwargs)
        for note in notes:
            print(f"note: {note}", file=sys.stderr)
        spool.seek(0)
        try:
            shutil.copyfileobj(spool, sys.stdout)
            sys.stdout.write("\n")
        except ValueError as exc:
            raise OSError("stdout is closed") from exc


def _cmd_scan(args) -> int:
    policy = load_policy(getattr(args, "policy", None))
    baseline = load_baseline(getattr(args, "baseline", None))

    gguf_file = getattr(args, "gguf_filename", None)
    file_alias = getattr(args, "file_alias", None)
    if gguf_file and file_alias and gguf_file != file_alias:
        print("c4nary: error: --gguf-file and --file name different files; pass "
              "one filename.", file=sys.stderr)
        return EXIT_ERROR
    if gguf_file or file_alias:
        args.hf_filename = gguf_file or file_alias
    elif not hasattr(args, "hf_filename"):
        args.hf_filename = None

    if getattr(args, "ollama", False) and getattr(args, "as_type", None) not in (
            None, "ollama"):
        print(f"c4nary: error: --ollama conflicts with --as "
              f"{args.as_type}; pass one target type.", file=sys.stderr)
        return EXIT_ERROR

    target = classify_target(
        args.file,
        remote=args.remote,
        ollama=getattr(args, "ollama", False),
        override=getattr(args, "as_type", None),
    )
    if target == "ollama":
        if args.remote:
            print("c4nary: error: --remote means Hugging Face and is not supported "
                  "for an Ollama Modelfile; scan the Modelfile path directly.",
                  file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "hf_filename", None):
            print("c4nary: error: --gguf-file (--file) names a single GGUF and has "
                  "no meaning for an Ollama Modelfile.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "manifest", None):
            print("c4nary: error: --manifest compares a single GGUF and is not "
                  "supported for an Ollama Modelfile.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "bundle", False):
            print("c4nary: error: --bundle is a GGUF/repository surface and has no "
                  "meaning for an Ollama Modelfile.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "deep_tokenizer", False):
            print("note: --deep-tokenizer applies to GGUF targets; a Modelfile has "
                  "no tokenizer surface.", file=sys.stderr)
        scan = lambda: _scan_ollama(args, policy, baseline)
    elif target == "template":
        if args.remote:
            print("c4nary: error: --remote means Hugging Face and is not supported "
                  "for a standalone Jinja template; scan the local file directly.",
                  file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "hf_filename", None):
            print("c4nary: error: --gguf-file (--file) names a single GGUF and has "
                  "no meaning for a Jinja template.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "manifest", None):
            print("c4nary: error: --manifest compares a single GGUF and is not "
                  "supported for a Jinja template.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "bundle", False):
            print("c4nary: error: --bundle is a GGUF/repository surface and has no "
                  "meaning for a standalone Jinja template.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "deep_tokenizer", False):
            print("note: --deep-tokenizer applies to GGUF targets; a standalone "
                  "template has no tokenizer surface.", file=sys.stderr)
        scan = lambda: _scan_template(args, policy, baseline)
    elif target == "repo":
        if getattr(args, "hf_filename", None):
            print("c4nary: error: --gguf-file (--file) names a single GGUF and has "
                  "no meaning for a repository target.", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "manifest", None):
            print("c4nary: error: --manifest compares a single GGUF and is not "
                  "supported for a repository target.", file=sys.stderr)
            return EXIT_ERROR
        if args.remote:
            # A repo id such as 'gpt2' or 'org/model' may also name a local
            # directory. The explicit --remote flag wins; only an absolute,
            # drive-qualified, or backslash path is treated as a local-target
            # mistake. A forward slash is the repo-id separator, not a path tell.
            path_like = (
                os.path.isabs(args.file)
                or "\\" in args.file
                or (os.name == "nt" and len(args.file) > 1 and args.file[1] == ":")
            )
            if path_like and os.path.isdir(args.file):
                print(f"c4nary: error: --remote expects a Hugging Face repo id, but "
                      f"{args.file} is a local directory; drop --remote to scan it.",
                      file=sys.stderr)
                return EXIT_ERROR
        elif not os.path.isdir(args.file):
            print(f"c4nary: error: repository target must be a local directory: "
                  f"{args.file}", file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "bundle", False):
            print("note: repo bundle surfaces are already read; --bundle is implied.",
                  file=sys.stderr)
        scan = lambda: _scan_repo(args, policy, baseline)
    else:
        if getattr(args, "hf_filename", None) and not args.remote:
            print("c4nary: error: --gguf-file (--file) selects a file inside a "
                  "remote repository and only applies with --remote.",
                  file=sys.stderr)
            return EXIT_ERROR
        if getattr(args, "manifest", None) and args.remote:
            print("c4nary: error: --manifest compares a local GGUF and is not "
                  "supported with --remote.", file=sys.stderr)
            return EXIT_ERROR
        scan = lambda: _scan_gguf(args, policy, baseline)

    label = _SCAN_LABELS[target]
    if args.remote:
        label = f"remote {label}"
    with _spinner(f"scanning {label}"):
        result = scan()

    findings, coverage = result.findings, result.coverage
    check_report_budget(findings, max_findings=MAX_REPORT_FINDINGS)

    if getattr(args, "sarif", False):
        _emit_report(
            write_sarif,
            notes=coverage.notes(),
            file=result.display,
            sha256=result.file_sha,
            findings=findings,
            max_bytes=MAX_REPORT_BYTES,
        )
    elif args.json:
        _emit_report(
            write_json,
            notes=coverage.notes(),
            file=result.display,
            sha256=result.file_sha,
            template_sha256=result.template_sha,
            findings=findings,
            coverage=coverage,
            max_bytes=MAX_REPORT_BYTES,
        )
    else:
        _emit_report(
            write_human,
            notes=coverage.notes(),
            file=result.display,
            sha256=result.file_sha,
            template_sha256=result.template_sha,
            findings=findings,
            target=result.target,
            max_bytes=MAX_REPORT_BYTES,
        )

    counts = summarize(findings)
    fail_on = getattr(args, "fail_on", None) or policy.fail_on
    if fail_on == "none":
        return EXIT_OK
    if counts[FAIL]:
        return EXIT_FAIL
    if fail_on == "warn" and counts[WARN]:
        return EXIT_WARN
    return EXIT_OK


def _cmd_diff(args) -> int:
    a = parse_gguf(args.a)
    b = parse_gguf(args.b)
    diff = diff_models(a, b)

    if args.json:
        _emit_report(
            write_json_payload,
            notes=[],
            payload=diff,
            max_bytes=MAX_REPORT_BYTES,
        )
    else:
        _emit_report(
            write_diff_human,
            notes=[],
            path_a=args.a,
            path_b=args.b,
            diff=diff,
            max_bytes=MAX_REPORT_BYTES,
        )

    return EXIT_OK if diff_is_empty(diff) else EXIT_WARN


def _cmd_hash(args) -> int:
    model = parse_gguf(args.file)
    file_sha = sha256_file(args.file)
    template_sha = model_template_sha256(model)

    if args.manifest:
        write_manifest(model, file_sha, args.manifest, args.file)
        print(f"wrote manifest: {args.manifest}", file=sys.stderr)

    if args.json:
        print(json.dumps(
            {"file": model.path, "sha256": file_sha,
             "template_sha256": template_sha},
            indent=2, ensure_ascii=True))
    else:
        print(f"sha256          {file_sha}")
        print(f"template_sha256 {template_sha or '(none)'}")
    return EXIT_OK


def _cmd_rules(args) -> int:
    rules = all_rules()
    if args.json:
        print(json.dumps({
            "tool_version": __version__,
            "rules_bundle_sha256": rules_bundle_sha256(),
            "rules": [
                {
                    "rule_id": rule.rule_id,
                    "severity": rule.severity,
                    "title": rule.title,
                    "description": rule.description,
                }
                for rule in rules
            ],
        }, indent=2, ensure_ascii=True))
    else:
        for r in rules:
            print(f"{r.rule_id}  {r.severity:4}  {r.title}")
            print(f"          {r.description}")
    return EXIT_OK


def _diff_human_lines(path_a: str, path_b: str, diff: dict):
    yield "c4nary diff"
    yield f"  a: {path_a}"
    yield f"  b: {path_b}"
    yield ""
    if diff_is_empty(diff):
        yield "No structural differences."
        return

    md = diff["metadata"]
    if md["added"] or md["removed"] or md["changed"]:
        yield "[metadata]"
        for k, v in md["added"].items():
            yield f"  + {k} = {v!r}"
        for k, v in md["removed"].items():
            yield f"  - {k} = {v!r}"
        for k, v in md["changed"].items():
            yield f"  ~ {k}: {v['a']!r} -> {v['b']!r}"
        yield ""

    if diff["template_changed"]:
        yield "[chat_template]"
        for line in diff["template_diff"]:
            yield "  " + line
        yield ""

    td = diff["tensors"]
    if td["added"] or td["removed"] or td["changed"]:
        yield "[tensors]"
        for name in td["added"]:
            yield f"  + {name}"
        for name in td["removed"]:
            yield f"  - {name}"
        for ch in td["changed"]:
            yield f"  ~ {ch['name']}: {ch['a']} -> {ch['b']}"


def write_diff_human(
    fp,
    *,
    path_a: str,
    path_b: str,
    diff: dict,
    max_bytes: int = MAX_REPORT_BYTES,
) -> None:
    write_text_lines(
        fp, _diff_human_lines(path_a, path_b, diff), max_bytes=max_bytes)


# --------------------------------------------------------------------------- #
# Interactive (menu) mode -- run `canary` with no arguments on a terminal.
# Every action still has a flag-based subcommand; this is just a friendlier door.
# --------------------------------------------------------------------------- #

_BANNER = (
    "c4nary - GGUF, repository, Modelfile, and Jinja template security auditor\n"
    "Flags risk indicators; never renders the template or runs the model.\n"
)


def interactive() -> int:
    print(_BANNER)
    menu = [
        ("1", "Scan a local .gguf file", _i_scan_local),
        ("2", "Scan a Hugging Face GGUF (header only)", _i_scan_remote),
        ("3", "Scan a local repository", _i_scan_repo_local),
        ("4", "Scan a Hugging Face repository", _i_scan_repo_remote),
        ("5", "Diff two .gguf files", _i_diff),
        ("6", "Hash a .gguf / write a manifest", _i_hash),
        ("7", "List the detection rules", _i_rules),
        ("8", "Scan a local Ollama Modelfile", _i_scan_ollama),
        ("9", "Scan a local Jinja template", _i_scan_template),
    ]
    while True:
        print("What would you like to do?")
        for key, label, _ in menu:
            print(f"  {key}) {label}")
        print("  q) Quit")
        choice = _ask(">")
        if choice in ("q", "quit", "exit", None):
            return EXIT_OK
        action = next((fn for key, _, fn in menu if key == choice), None)
        if action is None:
            print("  (choose 1-9 or q)\n")
            continue
        try:
            action()
        except (
            GGUFParseError, OSError, json.JSONDecodeError,
            PolicyError, RemoteError, RepoError, OllamaError, TemplateFileError,
            ManifestError, ReportBudgetError,
        ) as exc:
            print(f"  error: {exc}")
        print()


def _ask(label: str) -> str | None:
    try:
        return input(f"{label} ").strip().strip("'\"").strip()
    except (EOFError, KeyboardInterrupt):
        print()
        return None


def _scan_args(target: str, *, remote: bool, filename: str | None = None,
               as_type: str | None = None):
    return argparse.Namespace(
        file=target,
        json=False,
        sarif=False,
        manifest=None,
        remote=remote,
        hf_filename=filename,
        fail_on=None,
        policy=None,
        baseline=None,
        deep_tokenizer=False,
        bundle=False,
        as_type=as_type,
    )


def _i_scan_local() -> None:
    path = _ask("Path to .gguf file:")
    if path:
        _cmd_scan(_scan_args(path, remote=False))


def _i_scan_remote() -> None:
    repo = _ask("Hugging Face repo id or GGUF URL:")
    if not repo:
        return
    fn = _ask("Specific .gguf filename (blank = auto):") or None
    _cmd_scan(_scan_args(repo, remote=True, filename=fn))


def _i_scan_repo_local() -> None:
    path = _ask("Path to repository directory:")
    if path:
        _cmd_scan(_scan_args(path, remote=False, as_type="repo"))


def _i_scan_repo_remote() -> None:
    repo = _ask("Hugging Face repo id:")
    if repo:
        _cmd_scan(_scan_args(repo, remote=True, as_type="repo"))


def _i_scan_ollama() -> None:
    path = _ask("Path to Modelfile:")
    if path:
        _cmd_scan(_scan_args(path, remote=False, as_type="ollama"))


def _i_scan_template() -> None:
    path = _ask("Path to Jinja template:")
    if path:
        _cmd_scan(_scan_args(path, remote=False, as_type="template"))


def _i_diff() -> None:
    a = _ask("First .gguf:")
    b = _ask("Second .gguf:") if a else None
    if a and b:
        _cmd_diff(argparse.Namespace(a=a, b=b, json=False))


def _i_hash() -> None:
    path = _ask("Path to .gguf file:")
    if not path:
        return
    manifest = _ask("Manifest output path (blank = skip):") or None
    _cmd_hash(argparse.Namespace(file=path, json=False, manifest=manifest))


def _i_rules() -> None:
    _cmd_rules(argparse.Namespace(json=False))


if __name__ == "__main__":
    sys.exit(main())
