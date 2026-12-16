# ADR-006: Optional Thin Stdlib MCP Server Adapter Over Shared RCX Core

- **Status:** Accepted
- **Date:** 2026-12-16
- **Modules:** `src/rcx/mcp_server.py`, `src/rcx/cli.py`

## Context

The repository is named `rcx-compute-mcp`, yet previously shipped only the `rcx` CLI and `SKILL.md` agent skills. Autonomous AI coding agents (Claude Code, Codex, Antigravity) already operate `rcx` smoothly through their shell tool + `--json`, but MCP-native clients and multi-agent orchestrators benefit from typed tool discovery and read-only resource subscriptions (`rcx://inventory`, `rcx://accounts`, `rcx://queue`, `rcx://jobs`).

At the same time:
- Making an MCP server a mandatory runtime dependency or adding heavy third-party MCP SDK packages would bloat `requirements.lock` and break simple shell-first setups.
- Duplicating scheduling, budget, approval, or job orchestration logic inside an MCP server would create dangerous policy drift.

## Decision

1. **Optional, zero-dependency JSON-RPC 2.0 stdio adapter (`rcx mcp serve`):**
   - Implemented in ~220 lines of pure Python stdlib (`src/rcx/mcp_server.py`) with zero new entries in `requirements.lock`.
   - CLI + `SKILL.md` remains the primary, first-class interface; `rcx mcp serve` is strictly opt-in.
2. **Thin delegation — zero duplicated orchestration logic:**
   - Every MCP tool (`rcx_accounts_list`, `rcx_accounts_status`, `rcx_capacity`, `rcx_plan`, `rcx_run`, `rcx_status`, `rcx_jobs`, `rcx_queue`, `rcx_usage`, `rcx_stop`, `rcx_resume`, `rcx_doctor`) delegates directly to the exact same `rcx` core Python functions (`inventory`, `scheduler`, `jobs`, `queue_mgr`, `registry`, `doctor`) used by `cli.py`.
   - All approval policies, budget gates, atomic reservations, snapshot secret scans, and Colab anti-circumvention checks execute identically whether invoked via CLI or MCP.
3. **Strict least-privilege MCP tool surface & redaction:**
   - Interactive authentication (`auth login`, `drive setup/login`), billing (`colab pay`), and destructive account removal are **never** exposed over MCP.
   - Every MCP response passes through `util.redact_obj()` before serialization.

## Consequences

- **Positive:** Agents can use either shell CLI (`rcx ... --json`) or native MCP (`rcx mcp serve`) with identical behavior, zero extra dependencies, and zero duplicated logic.
- **Trade-offs:** The stdio JSON-RPC adapter covers the core MCP methods (`initialize`, `ping`, `tools/list`, `tools/call`, `resources/list`, `resources/read`) rather than HTTP/SSE transports or MCP sampling.
