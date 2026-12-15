#!/usr/bin/env python3
"""Full Hugging Face model crawl for Modelfiles, Jinja templates, and GGUF headers.

The release gate crawls only ``filter=gguf`` repositories. This tool walks the
whole model catalog, records only repositories that carry a target surface
(Modelfile, standalone Jinja, template JSON, or a GGUF), then fetches and scans
those files. It never downloads weights: GGUF reads use bounded header ranges,
and text files are capped before decoding.

State is append-only JSONL so a multi-hour pod run can resume after a restart.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import tempfile
import time
import urllib.parse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Callable, Iterator

import requests

SOURCE = Path(os.environ.get("C4NARY_SOURCE", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(SOURCE))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from c4nary.ollama import OllamaError, load_modelfile, scan_ollama
from c4nary.remote import fetch_remote_model, pick_gguf
from c4nary.rules.metadata import analyze_metadata
from c4nary.rules.template import analyze_template, analyze_templates
from c4nary.template_file import MAX_TEMPLATE_BYTES
from release_gate_scan import (
    RequestRateLimiter,
    atomic_json,
    auth_headers,
    logger,
    rate_limit_delay,
    utc_now,
)

HF_API = "https://huggingface.co/api/models"
HF_RESOLVE = "https://huggingface.co/{repo}/resolve/main/{path}"
JINJA_SUFFIXES = (".jinja", ".jinja2", ".j2")
TEMPLATE_JSON_FILES = frozenset({
    "tokenizer_config.json",
    "processor_config.json",
    "chat_template.json",
})
MAX_TEXT_BYTES = max(MAX_TEMPLATE_BYTES, 4 * 1024 * 1024)
MAX_JSON_BYTES = 8 * 1024 * 1024


def classify_files(files: list[str]) -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {
        "modelfiles": [],
        "jinja": [],
        "template_json": [],
        "gguf": [],
    }
    for name in files:
        base = name.rsplit("/", 1)[-1].lower()
        if base == "modelfile" or base.endswith(".modelfile"):
            groups["modelfiles"].append(name)
        elif base.endswith(JINJA_SUFFIXES):
            groups["jinja"].append(name)
        elif base in TEMPLATE_JSON_FILES:
            groups["template_json"].append(name)
        elif base.endswith(".gguf") and "mmproj" not in base:
            groups["gguf"].append(name)
    return groups


def _all_strings(value: Any, path: str) -> Iterator[tuple[str, str]]:
    if isinstance(value, str):
        yield path, value
    elif isinstance(value, dict):
        for key, item in value.items():
            if str(key).lower() == "name":
                continue
            child = f"{path}.{key}" if path else str(key)
            yield from _all_strings(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from _all_strings(item, f"{path}[{index}]")


def template_strings(value: Any, path: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(value, dict):
        for key, item in value.items():
            child = f"{path}.{key}" if path else str(key)
            if "chat_template" in str(key).lower():
                yield from _all_strings(item, child)
            else:
                yield from template_strings(item, child)
    elif isinstance(value, list):
        for index, item in enumerate(value):
            yield from template_strings(item, f"{path}[{index}]")


def fetch_models_page(
    token: str,
    url: str | None = None,
    *,
    limit: int = 1000,
) -> tuple[list[dict], str | None]:
    params = None
    if url is None:
        params = [("expand[]", "siblings"), ("limit", str(limit))]
    for attempt in range(5):
        try:
            response = requests.get(
                url or HF_API,
                params=params,
                headers=auth_headers(token),
                timeout=60,
            )
            if response.status_code == 429:
                time.sleep(rate_limit_delay(dict(response.headers)))
                response.close()
                continue
            if response.status_code in (401, 403):
                detail = response.text[:200]
                response.close()
                raise RuntimeError(
                    f"Hugging Face API refused the inventory request "
                    f"(HTTP {response.status_code}): {detail}"
                )
            response.raise_for_status()
            data = response.json()
            page = data if isinstance(data, list) else []
            next_url = response.links.get("next", {}).get("url")
            response.close()
            return page, next_url if isinstance(next_url, str) else None
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(5)
    return [], None


def fetch_bytes(
    url: str,
    *,
    max_bytes: int,
    token: str,
    limiter: RequestRateLimiter,
) -> tuple[bytes | None, str | None]:
    headers = auth_headers(token)
    headers["Range"] = f"bytes=0-{max_bytes}"
    for attempt in range(5):
        limiter.wait()
        try:
            with requests.get(
                url, headers=headers, timeout=60, stream=True
            ) as response:
                if response.status_code == 429:
                    time.sleep(rate_limit_delay(dict(response.headers)))
                    continue
                if response.status_code in (401, 403):
                    return None, f"HTTP {response.status_code}"
                if response.status_code == 404:
                    return None, "HTTP 404"
                if response.status_code >= 400:
                    return None, f"HTTP {response.status_code}"
                chunks: list[bytes] = []
                total = 0
                for chunk in response.iter_content(64 * 1024):
                    if not chunk:
                        continue
                    chunks.append(chunk)
                    total += len(chunk)
                    if total > max_bytes:
                        return None, f"over {max_bytes} byte cap"
                return b"".join(chunks)[:max_bytes], None
        except requests.RequestException as exc:
            if attempt == 4:
                return None, f"{type(exc).__name__}: {exc}"
            time.sleep(5)
    return None, "rate limited"


def decode_text(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    return text[1:] if text.startswith("\ufeff") else text


def scan_modelfile_bytes(
    data: bytes, filename: str
) -> tuple[list, list[str]]:
    errors: list[str] = []
    with tempfile.TemporaryDirectory(prefix="c4nary-modelfile-") as tmp:
        path = os.path.join(tmp, "Modelfile")
        with open(path, "wb") as fh:
            fh.write(data)
        try:
            modelfile = load_modelfile(path)
            findings, _ = scan_ollama(modelfile)
            return findings, errors
        except OllamaError as exc:
            errors.append(f"{filename}: {exc}")
            return [], errors


def scan_template_json(data: bytes, filename: str) -> tuple[list, list[str]]:
    try:
        value = json.loads(decode_text(data))
    except ValueError as exc:
        return [], [f"{filename}: invalid JSON: {exc}"]
    findings = []
    for path, source in template_strings(value):
        if "{{" not in source and "{%" not in source:
            continue
        for finding in analyze_template(source):
            location = f"{path}:{finding.location}" if finding.location else path
            findings.append(dataclasses.replace(finding, location=location))
    return findings, []


def scan_candidate(
    item: dict,
    *,
    token: str,
    limiter: RequestRateLimiter,
    max_text_bytes: int = MAX_TEXT_BYTES,
) -> dict:
    repo = item["repo"]
    files = item["files"]
    findings: list[dict] = []
    errors: list[dict] = []

    def row(kind: str, filename: str, finding) -> dict:
        return {
            "repo": repo,
            "kind": kind,
            "file": filename,
            "rule": finding.rule_id,
            "severity": finding.severity,
            "title": finding.title,
            "detail": finding.detail,
            "location": finding.location,
            "artifact": finding.artifact,
        }

    for kind, names, max_bytes in (
        ("modelfile", files.get("modelfiles", []), max_text_bytes),
        ("jinja", files.get("jinja", []), MAX_TEMPLATE_BYTES),
        ("template_json", files.get("template_json", []), MAX_JSON_BYTES),
    ):
        for filename in names:
            url = HF_RESOLVE.format(
                repo=urllib.parse.quote(repo, safe="/"),
                path=urllib.parse.quote(filename, safe="/"),
            )
            data, error = fetch_bytes(
                url, max_bytes=max_bytes, token=token, limiter=limiter)
            if error is not None:
                errors.append({"repo": repo, "file": filename, "error": error})
                continue
            if data is None:
                continue
            try:
                if kind == "modelfile":
                    found, local_errors = scan_modelfile_bytes(data, filename)
                    errors.extend(
                        {"repo": repo, "file": filename, "error": message}
                        for message in local_errors
                    )
                    rows = [row(kind, filename, finding) for finding in found]
                elif kind == "jinja":
                    source = decode_text(data)
                    rows = [
                        row(kind, filename, finding)
                        for finding in analyze_template(source)
                    ]
                else:
                    found, local_errors = scan_template_json(data, filename)
                    errors.extend(
                        {"repo": repo, "file": filename, "error": message}
                        for message in local_errors
                    )
                    rows = [row(kind, filename, finding) for finding in found]
                findings.extend(rows)
            except Exception as exc:  # noqa: BLE001 - record and keep the crawl moving
                errors.append({
                    "repo": repo,
                    "file": filename,
                    "error": f"{type(exc).__name__}: {exc}",
                })

    ggufs = files.get("gguf", [])
    chosen = pick_gguf(ggufs)
    if chosen:
        limiter.wait()
        try:
            model, _display = fetch_remote_model(repo, chosen)
            found = [
                finding
                for finding in analyze_templates(model)
                + analyze_metadata(model)
                if finding.rule_id.startswith("TPL")
                and finding.rule_id != "TPL101"
            ]
            findings.extend(row("gguf", chosen, finding) for finding in found)
        except Exception as exc:  # noqa: BLE001 - record and keep the crawl moving
            errors.append({
                "repo": repo,
                "file": chosen,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return {"repo": repo, "findings": findings, "errors": errors}


def repair_jsonl(path: Path) -> None:
    if not path.is_file():
        return
    raw = path.read_bytes()
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n")
        tail = raw[cut + 1:]
        try:
            json.loads(tail.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            path.write_bytes(raw[:cut + 1] if cut >= 0 else b"")
        else:
            path.write_bytes(raw + b"\n")


def read_candidates(path: Path) -> list[dict]:
    repair_jsonl(path)
    by_repo: dict[str, dict[str, set[str]]] = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            repo = item.get("repo") if isinstance(item, dict) else None
            if not isinstance(repo, str):
                continue
            groups = by_repo.setdefault(repo, {
                "modelfiles": set(),
                "jinja": set(),
                "template_json": set(),
                "gguf": set(),
            })
            for key, values in (item.get("files") or {}).items():
                if key in groups and isinstance(values, list):
                    groups[key].update(str(value) for value in values)
    return [
        {
            "repo": repo,
            "files": {
                key: sorted(values) for key, values in groups.items()
            },
        }
        for repo, groups in sorted(by_repo.items())
    ]


def summarize_results(path: Path) -> tuple[set[str], int, int, dict[str, int]]:
    repair_jsonl(path)
    processed: set[str] = set()
    findings = 0
    errors = 0
    by_rule: dict[str, int] = {}
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except ValueError:
                    continue
                repo = value.get("repo") if isinstance(value, dict) else None
                if not isinstance(repo, str):
                    continue
                processed.add(repo)
                findings += len(value.get("findings") or [])
                errors += len(value.get("errors") or [])
                for finding in value.get("findings") or []:
                    rule = finding.get("rule") if isinstance(finding, dict) else None
                    if isinstance(rule, str):
                        by_rule[rule] = by_rule.get(rule, 0) + 1
    return processed, findings, errors, by_rule


def append_jsonl(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(value, ensure_ascii=False) + "\n")


def load_state(path: Path, initial: dict) -> dict:
    if path.is_file():
        value = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(value, dict):
            return value
    return dict(initial)


def crawl_inventory(
    output_dir: Path,
    *,
    token: str,
    log: Callable[[str], None],
    limit: int = 0,
) -> int:
    candidates_path = output_dir / "candidates.jsonl"
    state_path = output_dir / "inventory_state.json"
    state = load_state(state_path, {
        "pages": 0,
        "repos_seen": 0,
        "candidate_repos": 0,
        "next_url": None,
        "complete": False,
    })
    if state.get("complete"):
        log("inventory already complete")
        return int(state.get("candidate_repos", 0))

    next_url = state.get("next_url")
    visited = set()
    while True:
        page, following = fetch_models_page(token, next_url)
        if not page:
            state["complete"] = True
            state["next_url"] = None
            atomic_json(state_path, state)
            break
        for model in page:
            repo = model.get("id")
            if not isinstance(repo, str):
                continue
            siblings = model.get("siblings")
            files = []
            if isinstance(siblings, list):
                files = [
                    item["rfilename"]
                    for item in siblings
                    if isinstance(item, dict)
                    and isinstance(item.get("rfilename"), str)
                ]
            groups = classify_files(files)
            if any(groups.values()):
                append_jsonl(candidates_path, {"repo": repo, "files": groups})
                state["candidate_repos"] = int(state.get("candidate_repos", 0)) + 1
        state["pages"] = int(state.get("pages", 0)) + 1
        state["repos_seen"] = int(state.get("repos_seen", 0)) + len(page)
        state["next_url"] = following
        log(
            f"inventory pages={state['pages']} repos={state['repos_seen']} "
            f"candidates={state['candidate_repos']}"
        )
        if following is None:
            state["complete"] = True
            atomic_json(state_path, state)
            break
        if following in visited:
            raise RuntimeError("inventory cursor loop detected")
        visited.add(following)
        atomic_json(state_path, state)
        if limit and state["repos_seen"] >= limit:
            log(f"inventory stopped at --limit {limit}")
            break
        next_url = following
    return int(state.get("candidate_repos", 0))


def iter_candidates(
    path: Path,
    *,
    processed: set[str],
    seen: set[str],
    limit: int = 0,
):
    yielded = 0
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except ValueError:
                continue
            if not isinstance(item, dict):
                continue
            repo = item.get("repo")
            if not isinstance(repo, str) or repo in processed or repo in seen:
                continue
            seen.add(repo)
            yield item
            yielded += 1
            if limit and yielded >= limit:
                return


def scan_candidates(
    output_dir: Path,
    *,
    candidates_path: Path,
    candidate_count: int,
    token: str,
    workers: int,
    requests_per_second: float,
    log: Callable[[str], None],
    limit: int = 0,
    max_text_bytes: int = MAX_TEXT_BYTES,
) -> dict:
    results_path = output_dir / "results.jsonl"
    state_path = output_dir / "scan_state.json"
    processed, total_findings, total_errors, by_rule = summarize_results(
        results_path)
    limiter = RequestRateLimiter(requests_per_second)
    state = {
        "processed_repos": len(processed),
        "candidate_repos": candidate_count,
        "findings": total_findings,
        "errors": total_errors,
        "by_rule": by_rule,
        "complete": False,
    }
    stream = iter_candidates(
        candidates_path,
        processed=processed,
        seen=set(),
        limit=limit,
    )
    log(
        f"scan start candidates={candidate_count} processed={len(processed)}"
    )

    exhausted = False
    since_checkpoint = 0

    def submit_next(pool: ThreadPoolExecutor, pending: dict) -> bool:
        nonlocal exhausted
        try:
            item = next(stream)
        except StopIteration:
            exhausted = True
            return False
        future = pool.submit(
            scan_candidate,
            item,
            token=token,
            limiter=limiter,
            max_text_bytes=max_text_bytes,
        )
        pending[future] = item["repo"]
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending: dict = {}
        for _ in range(max(1, workers * 2)):
            if not submit_next(pool, pending):
                break
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                pending.pop(future, None)
                result = future.result()
                append_jsonl(results_path, result)
                processed.add(result["repo"])
                state["processed_repos"] = len(processed)
                state["findings"] = (
                    int(state.get("findings", 0)) + len(result["findings"])
                )
                state["errors"] = (
                    int(state.get("errors", 0)) + len(result["errors"])
                )
                by_rule = state.setdefault("by_rule", {})
                for finding in result["findings"]:
                    rule = finding["rule"]
                    by_rule[rule] = int(by_rule.get(rule, 0)) + 1
                since_checkpoint += 1
                if since_checkpoint >= 100:
                    since_checkpoint = 0
                    atomic_json(state_path, state)
                    log(
                        f"checkpoint processed={len(processed)}/{candidate_count} "
                        f"findings={state['findings']} errors={state['errors']}"
                    )
                submit_next(pool, pending)
    state["complete"] = bool(exhausted and not limit)
    state["completed_at"] = utc_now() if state["complete"] else None
    atomic_json(state_path, state)
    log(
        f"FINAL complete={state['complete']} processed={state['processed_repos']}/"
        f"{candidate_count} findings={state['findings']} errors={state['errors']}"
    )
    return state


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--requests-per-second", type=float, default=10.0)
    parser.add_argument("--limit", type=int, default=0,
                        help="stop inventory after this many repositories, or scan this many candidates")
    parser.add_argument("--token-file", type=Path, default=Path("/root/.hf_token"))
    parser.add_argument("--max-text-bytes", type=int, default=MAX_TEXT_BYTES)
    parser.add_argument("--crawl-only", action="store_true")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    log = logger(args.output_dir / "scan.log")
    token = os.environ.get("HF_TOKEN", "")
    if not token and args.token_file.is_file():
        token = args.token_file.read_text(encoding="utf-8").strip()
    if not token:
        log("HF_TOKEN not set; crawling with the anonymous rate limit")
    else:
        log("HF_TOKEN loaded")

    candidate_count = crawl_inventory(
        args.output_dir,
        token=token,
        log=log,
        limit=args.limit if args.limit else 0,
    )
    log(f"candidates={candidate_count}")
    if args.crawl_only:
        return 0
    state = scan_candidates(
        args.output_dir,
        candidates_path=args.output_dir / "candidates.jsonl",
        candidate_count=candidate_count,
        token=token,
        workers=args.workers,
        requests_per_second=args.requests_per_second,
        log=log,
        limit=args.limit,
        max_text_bytes=args.max_text_bytes,
    )
    return 0 if state.get("complete") else 1


if __name__ == "__main__":
    raise SystemExit(main())
