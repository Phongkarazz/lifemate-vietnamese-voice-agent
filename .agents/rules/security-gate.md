# Security & Git Hook Gate

1. `[lint]` **Secrets Hygiene**: Never hardcode API keys, JWTs, private keys, credentialed DB URLs, LAN IPs, or static room codes; keep `.env*` out of Git.
2. `[lint]` **Injection Defense**: Parameterized SQL/ORM queries only; avoid `shell=True` with untrusted input; sanitize untrusted HTML.
3. `[prose]` **Transport & Logging**: Keep TLS verification enabled in production; redact tokens, passwords, and PII from logs.
4. `[check]` **Hook Integrity**: `.githooks/pre-commit`, `commit-msg`, and `pre-push` enforce secret scanning, boundaries, and file-size caps. Never pass `--no-verify`.
