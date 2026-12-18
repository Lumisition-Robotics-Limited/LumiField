# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `0.2.x` | Yes |
| `< 0.2.0` | No |

## Security Boundaries & Design Notes

LumiField is designed around explicit local-execution safety guarantees:

- **No untrusted pickle deserialization**: All `.npz` archives (bundled DEMs and exported `FieldIR` scenes) are strictly loaded with `allow_pickle=False`.
- **Constrained agent edits**: `lumifield.agent.patcher` restricts automated repairs to whitelisted JSON Pointer paths and rejects arbitrary code execution.
- **Localhost-only IPC**: The optional persistent Isaac Sim daemon (`lumifield.sim.isaac_daemon`) binds exclusively to `127.0.0.1` on an ephemeral port.
- **Zero credential storage**: Optional OpenAI-compatible LLM credentials are read exclusively from neutral environment variables (`LUMIFIELD_LLM_*`) and never written to scene artifacts or `trace.jsonl`.

## Reporting a Vulnerability

If you discover a security vulnerability in LumiField (such as path traversal, unsafe deserialization, command injection in exporter/daemon bridges, or credential leakage), please **do not** open a public issue.

Instead, report it privately via **GitHub Security Advisories** ("Report a vulnerability") on:
[https://github.com/Lumisition-Robotics-Limited/LumiField/security/advisories](https://github.com/Lumisition-Robotics-Limited/LumiField/security/advisories)

Please include:
- Affected component/file and version (`lumifield doctor` output)
- Minimal reproduction steps or proof-of-concept
- Potential impact and any suggested remediation

We will acknowledge receipt and work with you on a coordinated fix and disclosure.
