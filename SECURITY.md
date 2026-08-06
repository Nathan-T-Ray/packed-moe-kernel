# Security policy

## Supported version

Security fixes are applied to the latest tagged release and the current `main` branch.

## Reporting a vulnerability

Use GitHub’s private vulnerability-reporting form for this repository. Include the affected revision, runtime, a minimal reproducer, and the impact. Do not place exploit details, credentials, private checkpoints, or access tokens in a public issue.

If private reporting is unavailable, contact the maintainer through the `Nathan-T-Ray` GitHub account and request a private channel before sending details.

## Scope

Reports are especially useful for:

- unsafe checkpoint or manifest parsing;
- path traversal or unintended file overwrite in converters;
- command injection in validation-worker configuration;
- hash-validation bypasses;
- out-of-bounds kernel access or incorrect shape guards;
- accidental inclusion of secrets or restricted benchmark material.

Numerical mismatch, unsupported hardware, performance variance, and out-of-memory behavior are correctness or compatibility issues unless they create a security boundary violation.

PackedMoE processes third-party checkpoints and can launch isolated benchmark workers. Review source and model provenance, use least-privilege containers, and do not run untrusted worker commands on a host containing sensitive credentials.
