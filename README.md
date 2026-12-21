<p align="center">
  <img src="https://raw.githubusercontent.com/paraxaQQ/canary/main/assets/canary-logo.png" alt="c4nary" width="180">
</p>

# c4nary

> **Release status:** `0.4.0` is in nightly development on the `building` branch
> and is not yet released. It is pending the full Hugging Face repository crawl
> and red-team validation. Stable `v0.3.1` remains the current release, and
> `pip install c4nary` installs that version. Nightly builds are GitHub
> prereleases and are not uploaded to PyPI.

`canary` is a deterministic, offline, read-only static auditor for:

- **GGUF** model files, local or remote header
- **model repositories**, local or on Hugging Face
- local **Ollama `Modelfile`** definitions
- standalone **Jinja chat templates**

It reads templates, tokenizer metadata, model cards, repository configuration,
`auto_map` Python, Ollama instructions, and GGUF structure. It never renders a
template, imports or executes repository Python, or reads tensor values.

`canary` reports risk indicators. It does not prove a model is safe or malicious.

## Install

```sh
pip install c4nary
# optional remote scanning:
pip install "c4nary[remote]"
# optional MCP server:
pip install "c4nary[mcp]"
```

From a source checkout: `pip install -e .`. Runtime dependency: `jinja2`, used
only to obtain the template AST. Python 3.10+.

## Quick start

```sh
canary                                      # interactive menu
canary scan model.gguf                      # human-readable report
canary scan model.gguf --json               # deterministic JSON
canary scan model.gguf --sarif              # deterministic SARIF 2.1.0
canary scan model.gguf --bundle             # also audit sibling repo files
canary scan model.gguf --deep-tokenizer     # materialize vocab; TOK012/TOK015
canary scan path/to/repo --as repo          # repository with no GGUF
canary scan org/model --remote --as repo    # remote repository, no weights
canary scan ./Modelfile --as ollama         # local Ollama definition
canary scan chat_template.jinja             # standalone Jinja template
canary diff a.gguf b.gguf                   # structural diff
canary hash model.gguf --manifest m.json    # file + template hashes
canary rules                                # every rule id and description
```

`c4nary` is an alias for `canary`; `python -m c4nary` also works.

## Targets

| target | invocation | reads |
|---|---|---|
| **GGUF** | `scan model.gguf`; `--remote` for a header | metadata, template, tokenizer, tensor map, structure |
| **repository** | `scan dir --as repo`; `--remote` for Hugging Face | ten fixed files, `auto_map` Python, safetensors headers |
| **Ollama** | `scan Modelfile --as ollama` | instructions, `FROM` resolution, Go template |
| **Jinja template** | `scan chat_template.jinja` | one local `.jinja` / `.jinja2` / `.j2` file |

A local directory defaults to `repo`. A `.jinja`/`.jinja2`/`.j2` suffix defaults
to `template` and wins over the Modelfile content sniff; use `--as ollama` for a
Modelfile named with a template suffix. A file named `Modelfile` (or one whose
first directive is `FROM`) defaults to `ollama`. GGUF magic wins over both.
Details: [docs/REFERENCE.md](docs/REFERENCE.md).

## What it checks

- **Jinja templates:** SSTI and sandbox-escape primitives, content-gated
  instruction injection, hidden instruction text, date logic bombs, invisible and
  bidirectional codepoints, external imports and decode transports, and divergent
  repository templates.
- **Go templates:** Ollama `text/template` parsed structurally for content-gated
  injection, date-gated behavior, the `call` builtin, named composition, and
  reconstructed instruction text.
- **GGUF:** metadata, tokenizer, and tensor-map consistency without reading
  weights; structural bounds, overlap, alignment, and manifest drift.
- **Repositories and Modelfiles:** decode-time stop/refusal suppression, tokenizer
  normalizers, concealed tokens, model-card injection, `auto_map` sinks, escaping
  links, Ollama parameters, and `FROM` resolution.

**FAIL** is reserved for calibrated structural impossibilities, SSTI primitives,
invisible/bidi payloads, and content-gated injection. **WARN** is a review prompt.
**INFO** records inventory data and known-good matches. Run `canary rules` for
the full list.

## Output and exit codes

`--json` returns `file`, `sha256`, `template_sha256`, `findings`, `summary`,
`verdict`, `coverage`, `artifacts`, `tool_version`, and `rules_bundle_sha256`.
`coverage` gives one row per surface with state `examined`, `partial`, `skipped`,
`absent`, or `unparseable`. Surfaces that were not examined are also echoed as
`note:` lines on stderr.

| code | meaning |
|---|---|
| `0` | no unsuppressed findings at or above the fail threshold |
| `1` | WARN findings with `--fail-on warn`; for `diff`, differences found |
| `2` | unsuppressed FAIL findings |
| `3` | tool error: unreadable input, invalid target, fatal parse error |

Default `--fail-on` is `fail`; `--fail-on none` reports without failing. Policy
overrides, baseline fingerprints, and SARIF details are in
[docs/REFERENCE.md](docs/REFERENCE.md).

## Remote scans

`--remote` means the target is on Hugging Face. It is the only network path.

- A GGUF target reads only the header; a repository target fetches only the
  fixed files and safetensors headers.
- `--deep-tokenizer` materializes the vocabulary; `--bundle` fetches repository
  files beside a remote GGUF.
- `--gguf-file` selects a specific quant. `HF_TOKEN` raises rate limits.

```sh
canary scan --remote org/repo --gguf-file model-Q4_K_M.gguf
canary scan --remote https://huggingface.co/org/repo/resolve/main/model.gguf --json
```

Structural and whole-file integrity checks need the complete file and are skipped
for remote scans. `requests` is an optional dependency used only here.

## MCP server

The optional MCP server exposes `scan`, `diff`, `hash`, and `rules` over stdio
for any MCP-capable LLM client:

```sh
pip install "c4nary[mcp]"
c4nary-mcp
# or: python -m c4nary.mcp_server
```

Register it with your MCP client:

```json
{ "mcpServers": { "c4nary": { "command": "c4nary-mcp" } } }
```

`scan` accepts `target_type` `"gguf"`, `"repo"`, `"ollama"`, or `"template"`,
and auto-classifies like the CLI when it is omitted. It also accepts the CLI's
`remote`, `bundle`, `gguf_filename`, and `manifest_path` options where they
apply. Policy and baseline files are CLI-only.
Details: [docs/REFERENCE.md](docs/REFERENCE.md).

## Validation

The v0.2.2 template-FAIL gate processed 192,032 frozen Hugging Face repository
records and analyzed 137,698 templates. It produced 28 FAIL repositories, reviewed
as true positives with **zero false-positive FAILs**. Twenty-four were SSTI
repositories; four were content-triggered behavioral artifacts that execute no
code. The historical heuristic WARN rate was tuned from 35% to 0.29%.

Recent target checks:

- 160 real Modelfiles: 159 valid, one rejected exactly as Ollama's parser; 101
  of 102 Go templates parsed with Go `text/template`; zero GOT false positives.
- 17 real standalone Jinja templates: all examined, no findings.
- The 19-case GGUF baseline keeps identical findings, coverage, human output, and
  SARIF results.

Full method and numbers: [docs/VALIDATION.md](docs/VALIDATION.md). Case studies:
[docs/FINDINGS.md](docs/FINDINGS.md). Reproduction: [docs/PROOF.md](docs/PROOF.md).
Threat model: [docs/THREAT-MODEL.md](docs/THREAT-MODEL.md).

## Limits

- **Weights:** data poisoning, fine-tuned triggers, and sleeper agents live in
  tensor values c4nary never reads. Only provenance against a trusted reference
  is in scope.
- **Loader behavior:** whether a loader renders a template, and with what
  sandbox, is out of scope.
- **Unparseable templates:** flagged `TPL000` (Jinja) or `GOT000` (Go) for manual
  review. The `{% generation %}` block is supported.
- **Sharded models:** a clean verdict is per file; `split.count > 1` covers only
  the scanned shard (`INT006`).
- **`auto_map` Python:** one relative-import hop, up to 32 files at 1 MiB each
  and 100 findings per file, at import-time scope only. All `RMT` rules are
  WARN/INFO.
- **Evasion:** paraphrased behavioral injection and homoglyph SSTI identifiers
  such as `оs.system` are not caught; closing the paraphrase class would require
  rendering.

Details: [docs/REFERENCE.md](docs/REFERENCE.md) and
[docs/VALIDATION.md](docs/VALIDATION.md).

## Invariants

1. **Never render or execute** a template or model. Static parse only.
2. **The core is offline.** Only the optional remote fetcher uses the network.
3. **Read-only.** The only write is `hash --manifest`, which refuses to overwrite
   the artifact under audit.
4. **Deterministic.** For a fixed `(Python, Jinja2)` pair, identical input gives
   byte-identical output.
5. **Explainable.** Every finding maps to a registered rule with a stable id.

## Names and release channels

- **c4nary** is the project and package; **canary** is the command.
- **GGUF**, **repository**, **Ollama**, and **Jinja template** are the targets;
  `--as {gguf,repo,ollama,template}` selects one.
- `--remote` means Hugging Face. `--bundle` is GGUF-only. `--gguf-file` is the
  canonical flag; `--file` is a hidden alias.
- **nightly** builds come from `building` (`vX.Y.Z-building.N`,
  `X.Y.Z+building.N`) as GitHub prereleases. `main` carries stable releases, and
  nightlies are not uploaded to PyPI.

Full glossary: [docs/NAMING.md](docs/NAMING.md).

## Security

Report vulnerabilities and impersonation through [SECURITY.md](SECURITY.md).
The historical impersonation notice is recorded there.

## License

The repository is licensed under the MIT + NO CLAUDE License 1.0
(`LicenseRef-MITNC-1.0`). It is source-available, not OSI-approved open source.
Published releases `v0.3.1` and earlier remain under the MIT License. See
[LICENSE](LICENSE).
