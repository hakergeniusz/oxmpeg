# Security Policy

## Supported Versions

oxmpeg is pre-1.0 and development happens on `main`. Security fixes land on
`main` and are shipped in the next release; only the latest release is
supported.

| Version | Supported |
| ------- | --------- |
| 0.4.x (latest release) | :white_check_mark: |
| < 0.4 | :x: |

## Reporting a Vulnerability

Please report suspected vulnerabilities privately through GitHub's
[private security advisory](https://github.com/hakergeniusz/oxmpeg/security/advisories/new)
form. Do not open a public issue for a security vulnerability.

A useful report includes:

- the affected version or commit, and the file or crate involved,
- a minimal reproducer (a malformed media file, a command line, or a test),
- what you expected and what actually happened (crash, wrong output, leak),
- your assessment of impact, if you have one.

## Scope

oxmpeg is a media decoder and encoder written in Rust. Security-relevant
issues include:

- buffer overflows or out-of-bounds reads from malformed input,
- panics or crashes from fuzzed or malicious media files,
- memory safety issues in any `unsafe` block (see `UNSAFE.md`),
- integer overflows or unbounded allocations driven by untrusted headers
  (dimensions, sample counts, bit depths),
- issues in the network I/O paths (HTTP, TCP, pipe protocols) or in the
  optional hardware-acceleration adapters.

## Security Model

Almost all of the workspace is safe Rust, and most crates carry
`#![forbid(unsafe_code)]`. Unsafe code is confined to explicitly listed
modules documented in `UNSAFE.md`, each with SAFETY comments. FFI exists only
in the optional, feature-gated hardware-acceleration adapters
(`adapters/oxmpeg-vkvideo`, `adapters/oxmpeg-nvcodec`), which are disabled by
default. Libraries do not shell out; subprocess use is limited to the CLI and
tests.

## What to Expect

Response is best effort:

- acknowledgement of a report, typically within 72 hours,
- an initial assessment (severity, affected versions) after triage,
- confirmed vulnerabilities are typically fixed within two weeks of
  confirmation,
- coordinated disclosure: an advisory is published together with the fix,
  and reporters are credited unless they prefer to stay anonymous.

Please give us a reasonable window to fix the issue before disclosing it
publicly.
