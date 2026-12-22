"""Failure classification, exponential backoff with jitter, persistent circuit breakers,
per-(account, accelerator) cooldowns, and TTL availability caching.

Crucial Colab invariant: never assume every HTTP 503 (or HTTP 412) represents unrestricted
transient capacity scarcity. Whether a classified failure may fail over to another enabled
account is decided by the caller (`provider_allows_failover`, from `config.allow_account_failover()`);
permanent local configuration errors never fail over.
"""

from __future__ import annotations

import random
import re
import time
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from rcx import config, ledger, util
from rcx.platform import host


class FailureKind(str, Enum):
    TRANSIENT_CAPACITY = "transient_capacity"
    AUTH_FAILURE = "auth_failure"
    INSUFFICIENT_CU = "insufficient_cu"
    ACCELERATOR_INELIGIBLE = "accelerator_ineligible"
    ACCOUNT_RESTRICTED = "account_restricted"
    RATE_LIMITED = "rate_limited"
    CONCURRENCY_LIMIT = "concurrency_limit"
    NETWORK_FAILURE = "network_failure"
    AMBIGUOUS_PROVIDER = "ambiguous_provider"
    PERMANENT_CONFIG = "permanent_config"


@dataclass(frozen=True)
class ClassifiedFailure:
    kind: FailureKind
    retryable: bool
    allow_same_account_fallback: bool
    allow_provider_failover: bool          # cross-account failover allowed (caller policy; never for config errors)
    reconcile_required: bool               # True when timeout may have left a live server runtime
    http_status: int | None
    cooldown_seconds: float
    summary: str
    action_hint: str
    raw_detail: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        return d


_HTTP_STATUS_RE = re.compile(r"\bHTTP\s+(\d{3})\b|\bstatus(?:\s+code)?[:=\s]+(\d{3})\b|\b(400|401|403|412|429|500|502|503|504)\s*:", re.I)

_RESTRICTED_RE = re.compile(
    r"account has been blocked|suspected abusive|abusive activity|account.{0,30}(?:restricted|suspended|banned|disabled)|"
    r"violat(?:ed|ing).{0,25}(?:terms|policy)|\bDENYLISTED\b", re.I)
_AUTH_RE = re.compile(
    r"to authorize colab-cli|not signed in|invalid_grant|token.{0,20}(?:expired|revoked|invalid)|"
    r"identity mismatch|signed in as .+, expected|unauthenticated|authentication failed|"
    r"public api access denied|tunnel api access denied|oauth|credentials.{0,20}(?:missing|expired|invalid)", re.I)
_KEYCHAIN_TRANSIENT_RE = re.compile(
    r"(?:keychain|credential manager).{0,30}(?:locked|failed|temporarily unavailable|unavailable|interaction is not allowed)|"
    r"secitem|errsecinteractionnotallowed|user interaction is not allowed|keyring.{0,30}failed", re.I)
_CU_RE = re.compile(
    r"no compute units|insufficient compute units|balance.{0,30}below.{0,20}reserve|"
    r"balance\s*(?:is|=|:)?\s*0(?:\.0+)?\s*(?:cu|compute units)|"
    r"out of compute units|zero balance|compute unit balance.{0,20}exhausted|revert to free-tier", re.I)
_INELIGIBLE_RE = re.compile(
    r"rejected accelerator|not eligible|no quota or entitlement for this accelerator|"
    r"ineligible accelerator|unsupported accelerator|entitlement.{0,25}accelerator", re.I)
_RATE_LIMIT_RE = re.compile(
    r"\bHTTP\s*429\b|rate[- ]?limit|too many requests|quota exceeded|resource_exhausted|"
    r"usage limit|exceeded usage|gpu usage limit|cannot connect to gpu backend|\bQUOTA_EXCEEDED_USAGE_TIME\b", re.I)
_CONCURRENCY_RE = re.compile(
    r"too many active sessions|already active|concurrency limit|too many assignments|active runtime\(s\)|"
    r"\bTOO_MANY_ACTIVE_RUNTIMES\b", re.I)
_NETWORK_RE = re.compile(
    r"timed out|readtimeout|connecttimeout|connection reset|connection refused|connection aborted|"
    r"temporary failure in name resolution|name or service not known|dns|network is unreachable|"
    r"broken pipe|sslerror|remotedisconnected|proxyerror|urlerror|\bDEADLINE_EXCEEDED\b|\bNETWORK_ERROR\b", re.I)
_CAPACITY_EXPLICIT_RE = re.compile(
    r"capacity.{0,40}(?:unavailable|exhausted|shortage)|temporarily unavailable|"
    r"no (?:free|available) (?:gpu|tpu|backend|capacity)|requested accelerator is not available|"
    r"out of capacity|cannot assign.+capacity|\bNO_RUNTIMES\b|assignWithRetry.{0,40}context deadline exceeded", re.I)
_TOS_AMBIGUOUS_RE = re.compile(
    r"accept the colab terms of service|first-time colab account|newly entitled", re.I)
_PERMANENT_CFG_RE = re.compile(
    r"unknown account|account .+ is disabled|unknown accelerator|invalid config|"
    r"not authorised|snapshot blocked|is not registered|bad parameter|unsupported value", re.I)


def extract_http_status(detail: str) -> int | None:
    m = _HTTP_STATUS_RE.search(detail or "")
    if not m:
        return None
    for g in m.groups():
        if g and g.isdigit():
            return int(g)
    return None


def classify(
    detail: str,
    *,
    provider: str = "colab",
    account: str | None = None,
    accelerator: str | None = None,
    has_prior_success: bool | None = None,
    active_assignments: int | None = None,
    max_concurrent: int | None = None,
    provider_allows_failover: bool = False,
) -> ClassifiedFailure:
    """Classify a provisioning or provider error into one of the 10 canonical failure classes.

    When `provider_allows_failover` is True, account-scoped and capacity/usage errors permit
    seamless failover to another configured enabled account; permanent local config errors never do.
    """
    raw = util.redact_secrets((detail or "").strip())
    status = extract_http_status(raw)
    rcfg = config.resilience()
    cb_cool = float(rcfg.get("circuit_breaker_cooldown_seconds", 1800))
    transient_cb_cool = float(rcfg.get("transient_circuit_breaker_cooldown_seconds", min(cb_cool, 300.0)))
    rl_cool = float(rcfg.get("rate_limit_cooldown_seconds", 600))
    can_failover = bool(provider_allows_failover)
    acct_label = account or "account"
    acc_label = (accelerator or "accelerator").upper()

    # 1. Permanent configuration / local policy errors
    if _PERMANENT_CFG_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.PERMANENT_CONFIG,
            retryable=False,
            allow_same_account_fallback=False,
            allow_provider_failover=False,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=0.0,
            summary=f"configuration/policy error: {raw[:180]}",
            action_hint="Fix the configuration or CLI arguments (`rcx config validate` / `rcx doctor`).",
            raw_detail=raw,
        )

    # 2. Account restrictions / anti-abuse blocks
    if _RESTRICTED_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.ACCOUNT_RESTRICTED,
            retryable=False,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=max(cb_cool * 4, 7200.0),
            summary=f"account {acct_label!r} appears restricted by provider: {raw[:160]}",
            action_hint=(f"Check {acct_label}'s status in Google Colab directly; disable the account if "
                         f"restricted (`rcx accounts disable {acct_label}`)."),
            raw_detail=raw,
        )

    # 2b. Transient local Keychain lock (e.g. macOS screen lock/wake during unattended waits)
    if _KEYCHAIN_TRANSIENT_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.NETWORK_FAILURE,
            retryable=True,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=0.0,
            summary=f"{host.credential_store} temporarily unavailable for {acct_label!r}",
            action_hint=f"Unlock the {host.credential_store} if needed; RCX will retry automatically.",
            raw_detail=raw,
        )

    # 3. Authentication failures (HTTP 401/403 or token errors)
    if status in (401, 403) or _AUTH_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.AUTH_FAILURE,
            retryable=False,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=cb_cool,
            summary=f"authentication failure for {acct_label!r}" + (f" (HTTP {status})" if status else ""),
            action_hint=f"Re-authenticate in an interactive terminal: `rcx auth login {acct_label}`.",
            raw_detail=raw,
        )

    # 4. Insufficient compute units
    if _CU_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.INSUFFICIENT_CU,
            retryable=False,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=0.0,
            summary=f"insufficient compute units on {acct_label!r}",
            action_hint="Try another configured account, lower --max-hours, choose a cheaper accelerator, or run locally.",
            raw_detail=raw,
        )

    # 5. Accelerator ineligibility (HTTP 400 or explicit provider rejection)
    if status == 400 or _INELIGIBLE_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.ACCELERATOR_INELIGIBLE,
            retryable=False,
            allow_same_account_fallback=True,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=cb_cool,
            summary=f"{acc_label} is not eligible on {acct_label!r}",
            action_hint="Use `--gpu auto`, `--fallback-gpu`, or another eligible account (`rcx gpus`).",
            raw_detail=raw,
        )

    # 5b. Explicit Colab Public API NO_RUNTIMES capacity exhaustion (check before generic resource_exhausted!)
    if re.search(r"\bNO_RUNTIMES\b", raw):
        return ClassifiedFailure(
            kind=FailureKind.TRANSIENT_CAPACITY,
            retryable=True,
            allow_same_account_fallback=True,
            allow_provider_failover=can_failover,
            reconcile_required=True,
            http_status=status,
            cooldown_seconds=transient_cb_cool,
            summary=f"Colab Public API returned NO_RUNTIMES (capacity unavailable for {acc_label} on {acct_label!r})",
            action_hint=(
                "Retrying across enabled accounts and shapes with bounded backoff; or connect a runtime in "
                "https://colab.research.google.com/ and run `rcx adopt JOB`."
            ),
            raw_detail=raw,
        )

    # 6. Provider rate limiting / usage limits (HTTP 429 or usage limit message)
    if status == 429 or _RATE_LIMIT_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.RATE_LIMITED,
            retryable=True,
            allow_same_account_fallback=False,  # rate/usage limit is account-wide; try another account or wait
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status or 429,
            cooldown_seconds=rl_cool,
            summary=f"provider rate/usage limit on {acct_label!r} (HTTP {status or 429})",
            action_hint="Failing over to another enabled account if available, or backing off after cooldown.",
            raw_detail=raw,
        )

    # 7. HTTP 412 precondition failed. Checked BEFORE the generic concurrency text: the Colab CLI's 412
    #    message ("Allocation refused (precondition failed). This can mean too many active sessions, or a
    #    temporary usage or capacity limit ...") always mentions active sessions, so only the account's
    #    observed active assignments can tell a real concurrency limit from capacity/usage pressure.
    if status == 412 or "precondition failed" in raw.lower():
        at_limit = (active_assignments is not None and max_concurrent is not None
                    and active_assignments >= max_concurrent)
        below_limit = active_assignments is not None and (
            active_assignments <= 0 or (max_concurrent is not None and active_assignments < max_concurrent))
        if at_limit or (not below_limit and _CONCURRENCY_RE.search(raw)):
            counts = (f"{active_assignments}/{max_concurrent} active on {acct_label!r}" if at_limit
                      else f"active runtimes on {acct_label!r} unknown")
            return ClassifiedFailure(
                kind=FailureKind.CONCURRENCY_LIMIT,
                retryable=True,
                allow_same_account_fallback=False,
                allow_provider_failover=can_failover,
                reconcile_required=False,
                http_status=412,
                cooldown_seconds=0.0,
                summary=f"HTTP 412 concurrency limit ({counts})",
                action_hint="Failing over to another enabled account if available, or waiting for a session to end.",
                raw_detail=raw,
            )
        if _CAPACITY_EXPLICIT_RE.search(raw):
            return ClassifiedFailure(
                kind=FailureKind.TRANSIENT_CAPACITY,
                retryable=True,
                allow_same_account_fallback=True,
                allow_provider_failover=can_failover,
                reconcile_required=False,
                http_status=412,
                cooldown_seconds=cb_cool,
                summary=f"{acc_label} unavailable on {acct_label!r} (HTTP 412)",
                action_hint="Failing over to another enabled account or same-account fallback (`--gpu auto`).",
                raw_detail=raw,
            )
        if has_prior_success is True:
            # An account that has allocated before is past Terms-of-Service / entitlement setup, so a 412
            # below its concurrency limit is temporary capacity/usage pressure, not an ambiguous refusal
            # (and must not use up the bounded ambiguous-retry budget).
            active_note = f", {active_assignments} active" if active_assignments is not None else ""
            return ClassifiedFailure(
                kind=FailureKind.TRANSIENT_CAPACITY,
                retryable=True,
                allow_same_account_fallback=True,
                allow_provider_failover=can_failover,
                reconcile_required=False,
                http_status=412,
                cooldown_seconds=transient_cb_cool,
                summary=(f"{acc_label} temporarily refused on {acct_label!r} (HTTP 412 precondition failed "
                         f"below the concurrency limit{active_note})"),
                action_hint=("Waiting with bounded backoff, trying same-account fallback accelerators "
                             "(`--gpu auto` / `--fallback-gpu`) or another enabled account."),
                raw_detail=raw,
            )
        return ClassifiedFailure(
            kind=FailureKind.AMBIGUOUS_PROVIDER,
            retryable=True,
            allow_same_account_fallback=True,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=412,
            cooldown_seconds=cb_cool / 2,
            summary=(f"ambiguous HTTP 412 precondition failed for {acc_label} on {acct_label!r}"
                     + (" (no prior confirmed allocation)" if has_prior_success is False else "")),
            action_hint=("Check active sessions (`rcx status`, `colab sessions`) and account usage limits; an "
                         "account that never allocated may first need https://colab.research.google.com/ opened once."),
            raw_detail=raw,
        )

    # 7b. Explicit concurrency limit text (no HTTP 412)
    if _CONCURRENCY_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.CONCURRENCY_LIMIT,
            retryable=True,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=0.0,
            summary=f"concurrency limit reached on {acct_label!r}",
            action_hint="Failing over to another enabled account if available, waiting for a slot, or queueing.",
            raw_detail=raw,
        )

    # 8. Network / timeout failures (reconcile_required=True to avoid duplicate allocations!)
    if _NETWORK_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.NETWORK_FAILURE,
            retryable=True,
            allow_same_account_fallback=False,
            allow_provider_failover=can_failover,
            reconcile_required=True,
            http_status=status,
            cooldown_seconds=0.0,
            summary=f"network/timeout error contacting provider for {acct_label!r}",
            action_hint="Check internet connectivity; RCX reconciles existing server sessions before retrying.",
            raw_detail=raw,
        )

    # 9. HTTP 503 / 502 / 504 (all can be ~30s frontend timeouts where the backend still lands an assignment)
    if status in (502, 503, 504):
        explicit_cap = bool(_CAPACITY_EXPLICIT_RE.search(raw))
        tos_caveat = bool(_TOS_AMBIGUOUS_RE.search(raw))
        if has_prior_success is False and (tos_caveat or not explicit_cap):
            return ClassifiedFailure(
                kind=FailureKind.AMBIGUOUS_PROVIDER,
                retryable=True,
                allow_same_account_fallback=True,
                allow_provider_failover=can_failover,
                reconcile_required=True,
                http_status=status,
                cooldown_seconds=transient_cb_cool,
                summary=f"ambiguous HTTP {status} allocating {acc_label} on {acct_label!r} (no prior confirmed allocation)",
                action_hint=(
                    f"HTTP {status} on an account without prior confirmed allocations may mean Colab Terms of "
                    f"Service are unaccepted or /tun/m/assign hit its ~30s timeout under capacity scarcity. Open "
                    f"https://colab.research.google.com/ as {acct_label} once (or connect there and run "
                    f"`rcx adopt JOB`); RCX will try other enabled accounts if configured."
                ),
                raw_detail=raw,
            )
        if status == 503 and (explicit_cap or has_prior_success is True):
            return ClassifiedFailure(
                kind=FailureKind.TRANSIENT_CAPACITY,
                retryable=True,
                allow_same_account_fallback=True,
                allow_provider_failover=can_failover,
                reconcile_required=True,
                http_status=503,
                cooldown_seconds=transient_cb_cool,
                summary=f"Colab returned HTTP 503 (transient capacity scarcity / ~30s assign timeout for {acc_label} on {acct_label!r})",
                action_hint=(
                    "Waiting with bounded backoff (Colab's CLI /tun/m/assign has a ~30s timeout vs ~180s in the "
                    "Web UI). You can connect a runtime in https://colab.research.google.com/ and attach it via "
                    "`rcx adopt JOB` (or `--adopt`), or use `--gpu auto` / `--fallback-gpu`."
                ),
                raw_detail=raw,
            )
        return ClassifiedFailure(
            kind=FailureKind.AMBIGUOUS_PROVIDER,
            retryable=True,
            allow_same_account_fallback=True,
            allow_provider_failover=can_failover,
            reconcile_required=True,
            http_status=status,
            cooldown_seconds=transient_cb_cool,
            summary=f"provider returned HTTP {status} allocating {acc_label} on {acct_label!r}",
            action_hint="Failing over to another enabled account if available; bounded retry with backoff.",
            raw_detail=raw,
        )

    # 10. Explicit transient capacity text without HTTP code
    if _CAPACITY_EXPLICIT_RE.search(raw):
        return ClassifiedFailure(
            kind=FailureKind.TRANSIENT_CAPACITY,
            retryable=True,
            allow_same_account_fallback=True,
            allow_provider_failover=can_failover,
            reconcile_required=False,
            http_status=status,
            cooldown_seconds=transient_cb_cool,
            summary=f"{acc_label} capacity temporarily unavailable on {acct_label!r}",
            action_hint="Waiting with exponential backoff or trying same-account fallback accelerators.",
            raw_detail=raw,
        )

    # Default: ambiguous provider response (bounded retry=False unless HTTP 500; failover allowed if configured)
    return ClassifiedFailure(
        kind=FailureKind.AMBIGUOUS_PROVIDER,
        retryable=(status == 500),
        allow_same_account_fallback=True,
        allow_provider_failover=can_failover,
        reconcile_required=(status == 500),
        http_status=status,
        cooldown_seconds=cb_cool / 2 if status == 500 else 0.0,
        summary=f"ambiguous provider response for {acc_label} on {acct_label!r}: {raw[:160]}",
        action_hint="Inspect `rcx logs JOB` and `rcx doctor --live`.",
        raw_detail=raw,
    )


# ------------------------------------------------ exponential backoff + jitter ----

def compute_backoff(
    attempt: int,
    *,
    base_s: float | None = None,
    max_s: float | None = None,
    jitter: float | None = None,
    retry_minutes: float | None = None,
    rng: random.Random | None = None,
) -> float:
    """Compute exponential backoff delay with symmetric random jitter.

    When `[capacity] retry_minutes` is smaller than `base_backoff_seconds` (e.g. fast
    test configurations or impatient overrides), scale down proportionally so retries
    respect the configured retry cadence.
    """
    rcfg = config.resilience()
    cap = config.load().get("capacity") or {}
    retry_cap_s = max(float(cap.get("retry_minutes", 10) if retry_minutes is None else retry_minutes) * 60.0, 0.01)
    base = float(rcfg.get("base_backoff_seconds", 30.0) if base_s is None else base_s)
    cap_max = float(rcfg.get("max_backoff_seconds", 180.0) if max_s is None else max_s)
    jit = float(rcfg.get("jitter_fraction", 0.25) if jitter is None else jitter)

    eff_base = min(base, retry_cap_s)
    eff_max = min(cap_max, max(retry_cap_s, eff_base * 8.0))
    raw = min(eff_max, eff_base * (2 ** max(0, int(attempt) - 1)))
    if jit > 0:
        gen = rng or random
        delta = raw * jit
        raw = max(0.01, raw + gen.uniform(-delta, delta))
    return round(raw, 4)


# -------------------------------------------- persistent circuit breakers ----

def _scope(account: str, accelerator: str | None) -> str:
    return f"{account}:{(accelerator or '*').upper()}"


def breaker_status(account: str, accelerator: str | None = None, *, now_ts: float | None = None) -> dict[str, Any]:
    """Return persistent circuit-breaker state for `(account, accelerator)` or account-wide (`None`)."""
    ts = time.time() if now_ts is None else now_ts
    key = _scope(account, accelerator)
    with ledger.connect() as con:
        row = con.execute("SELECT * FROM circuit_breakers WHERE scope_key=?", (key,)).fetchone()
    if not row:
        return {
            "scope_key": key, "account": account, "accelerator": (accelerator or "*").upper(),
            "state": "closed", "failure_count": 0, "last_failure_kind": None,
            "last_failure_detail": None, "cooldown_remaining_s": 0.0, "open_until": None,
        }
    state = row["state"]
    open_until = row["open_until"] or 0.0
    remaining = max(0.0, open_until - ts)
    if state == "open" and remaining <= 0:
        state = "half_open"
    return {
        "scope_key": key,
        "account": row["account"],
        "accelerator": row["accelerator"],
        "state": state,
        "failure_count": int(row["failure_count"] or 0),
        "last_failure_kind": row["last_failure_kind"],
        "last_failure_detail": row["last_failure_detail"],
        "opened_at": row["opened_at"],
        "open_until": open_until if remaining > 0 else None,
        "cooldown_remaining_s": round(remaining, 1),
        "updated": row["updated"],
    }


def list_breakers(*, account: str | None = None, now_ts: float | None = None) -> list[dict[str, Any]]:
    ts = time.time() if now_ts is None else now_ts
    with ledger.connect() as con:
        if account:
            rows = con.execute("SELECT * FROM circuit_breakers WHERE account=? ORDER BY scope_key", (account,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM circuit_breakers ORDER BY scope_key").fetchall()
    out = []
    for row in rows:
        state = row["state"]
        open_until = row["open_until"] or 0.0
        rem = max(0.0, open_until - ts)
        if state == "open" and rem <= 0:
            state = "half_open"
        out.append({
            "scope_key": row["scope_key"], "account": row["account"], "accelerator": row["accelerator"],
            "state": state, "failure_count": int(row["failure_count"] or 0),
            "last_failure_kind": row["last_failure_kind"], "last_failure_detail": row["last_failure_detail"],
            "cooldown_remaining_s": round(rem, 1), "open_until": open_until if rem > 0 else None,
        })
    return out


def is_in_cooldown(account: str, accelerator: str | None = None, *, now_ts: float | None = None) -> tuple[bool, dict[str, Any]]:
    """True when either the account-wide breaker OR the (account, accelerator) breaker is currently open."""
    acct_b = breaker_status(account, None, now_ts=now_ts)
    if acct_b["state"] == "open":
        return True, acct_b
    if accelerator:
        acc_b = breaker_status(account, accelerator, now_ts=now_ts)
        if acc_b["state"] == "open":
            return True, acc_b
        return False, acc_b
    return False, acct_b


def record_breaker_success(account: str, accelerator: str | None = None) -> None:
    ts = time.time()
    keys = [_scope(account, None)]
    if accelerator:
        keys.append(_scope(account, accelerator))
    with ledger.transaction() as con:
        for key in keys:
            acc = key.split(":", 1)[1]
            con.execute(
                "INSERT OR REPLACE INTO circuit_breakers VALUES(?,?,?,?,?,?,?,?,?,?)",
                (key, account, acc, "closed", 0, None, None, None, None, ts),
            )


def record_breaker_failure(
    account: str,
    accelerator: str | None,
    failure: ClassifiedFailure,
    *,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Update persistent circuit breaker state based on failure classification."""
    ts = time.time() if now_ts is None else now_ts
    rcfg = config.resilience()
    threshold = max(1, int(rcfg.get("circuit_breaker_threshold", 3)))

    account_wide = failure.kind in (
        FailureKind.ACCOUNT_RESTRICTED,
        FailureKind.AUTH_FAILURE,
        FailureKind.RATE_LIMITED,
    )
    target_accel = None if account_wide else (accelerator or "*")
    key = _scope(account, target_accel)

    # Immediate trip for account restrictions, rate limits, auth failures, or explicit ineligibility.
    immediate = failure.kind in (
        FailureKind.ACCOUNT_RESTRICTED,
        FailureKind.AUTH_FAILURE,
        FailureKind.RATE_LIMITED,
        FailureKind.ACCELERATOR_INELIGIBLE,
    )
    # Concurrency limit and pure network blips do not permanently trip the capacity breaker unless repeated.
    counts_for_breaker = failure.kind not in (FailureKind.CONCURRENCY_LIMIT, FailureKind.PERMANENT_CONFIG, FailureKind.INSUFFICIENT_CU)

    with ledger.transaction() as con:
        row = con.execute("SELECT * FROM circuit_breakers WHERE scope_key=?", (key,)).fetchone()
        prev_count = int(row["failure_count"]) if row else 0
        new_count = (prev_count + 1) if counts_for_breaker else prev_count
        state = row["state"] if row else "closed"
        opened_at = row["opened_at"] if row else None
        open_until = row["open_until"] if row else None

        if counts_for_breaker and (immediate or new_count >= threshold):
            state = "open"
            opened_at = ts
            cool = failure.cooldown_seconds or float(rcfg.get("circuit_breaker_cooldown_seconds", 1800))
            open_until = ts + cool
        con.execute(
            "INSERT OR REPLACE INTO circuit_breakers VALUES(?,?,?,?,?,?,?,?,?,?)",
            (
                key, account, (target_accel or "*").upper(), state, new_count,
                failure.kind.value, util.redact_secrets(failure.summary)[:300],
                opened_at, open_until, ts,
            ),
        )
    return breaker_status(account, target_accel, now_ts=ts)


def reset_breaker(account: str, accelerator: str | None = None) -> None:
    key = _scope(account, accelerator)
    with ledger.transaction() as con:
        con.execute("DELETE FROM circuit_breakers WHERE scope_key=?", (key,))


# -------------------------------------------------- TTL availability cache ----

def cache_availability(
    account: str,
    accelerator: str,
    *,
    status: str,
    failure_kind: str | None = None,
    detail: str = "",
    ttl_s: float | None = None,
    now_ts: float | None = None,
) -> None:
    """Record a TTL-bounded availability observation for `(account, accelerator)`."""
    ts = time.time() if now_ts is None else now_ts
    ttl = float(config.resilience().get("availability_cache_ttl_seconds", 300) if ttl_s is None else ttl_s)
    with ledger.transaction() as con:
        con.execute(
            "INSERT OR REPLACE INTO availability_cache VALUES(?,?,?,?,?,?,?)",
            (account, accelerator.upper(), status, failure_kind, util.redact_secrets(detail)[:300], ts, ts + ttl),
        )


def cached_availability(account: str, accelerator: str, *, now_ts: float | None = None) -> dict[str, Any] | None:
    """Return unexpired cached availability record, or None if missing/expired."""
    ts = time.time() if now_ts is None else now_ts
    with ledger.connect() as con:
        row = con.execute(
            "SELECT * FROM availability_cache WHERE account=? AND accelerator=?",
            (account, accelerator.upper()),
        ).fetchone()
    if not row or float(row["expires_at"]) <= ts:
        return None
    d = dict(row)
    d["ttl_remaining_s"] = round(float(row["expires_at"]) - ts, 1)
    return d


def has_prior_success(account: str) -> bool:
    """True if this account has ever had a verified successful allocation in the ledger."""
    with ledger.connect() as con:
        r = con.execute("SELECT 1 FROM availability WHERE account=? AND ok=1 LIMIT 1", (account,)).fetchone()
    return r is not None
