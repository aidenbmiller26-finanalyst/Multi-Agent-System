# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in this project, please report it
privately so it can be addressed before public disclosure.

- **Preferred:** open a [GitHub Security Advisory](https://docs.github.com/en/code-security/security-advisories/guidance-on-reporting-and-writing-information-about-vulnerabilities/privately-reporting-a-security-vulnerability)
  for this repository (Security → Advisories → *Report a vulnerability*).
- **Alternatively:** email the maintainer with a description, reproduction
  steps, and impact assessment.

Please do **not** open a public issue for security problems.

We aim to acknowledge reports within a few business days and will keep you
updated on remediation progress.

## Handling Secrets

This project talks to the Anthropic API and **requires an API key**. To keep it
safe:

- The key is read from the `ANTHROPIC_API_KEY` environment variable (or a local
  `.env` file). Both `.env` and `.env.*` are git-ignored — never commit a real
  key. Only `.env.example` (a placeholder) is tracked.
- For the Claude Desktop MCP server, the key lives in the `env` block of your
  local `claude_desktop_config.json`, which is **not** part of this repository.
  The tracked `claude_desktop_config.example.json` contains only a placeholder.
- If a key is ever exposed, rotate it immediately in the
  [Anthropic Console](https://console.anthropic.com/).

## Scope

The researcher agent performs live web searches and fetches via Anthropic's
server-side tools, and the generated briefings rest on third-party sources.
Treat fetched content and model output as untrusted, and review briefings
before relying on them for decisions.
