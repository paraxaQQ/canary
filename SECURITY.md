# Security policy

## Supported versions

Security fixes are applied to the latest stable release line.

## Reporting a vulnerability

Use GitHub's private vulnerability reporting for this repository. Include reproduction steps,
affected inputs or URLs, impact, and any proposed mitigation. Do not open a public issue until a
fix is available.

Reports about detector bypasses are also welcome. State whether the bypass causes a false negative,
a crash, credential exposure, unintended network access, or unbounded resource use.

## Impersonation notice

A repository previously published at `github.com/ushi7445/canary` used this
project's name. It was reported to distribute a malicious `canary.exe` and a
`tests/fixtures/Software-2.0.zip` containing a Lua-based loader
(`Application.cmd` -> `luau.exe` running an obfuscated script disguised as
`msgpack.txt`). SHA-256 of that zip:
`ad9457bde9da015e1fe64f7710e961f0ff2ee28db31f0bf5cc817a257ec91056`.

Re-checked on 2026-12-07: that URL redirects to an unrelated Windows backup
project, and the named files are not present in the current repository. This
notice is retained for anyone who encountered the earlier copy. If you ran it,
disconnect from the network, run a full antivirus scan, and change passwords
from a separate, clean device.
