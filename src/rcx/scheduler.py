"""Extensible, explainable, policy-compliant compute scheduler.

Separates account/accelerator placement from execution mechanics while enforcing
provider policies: cross-account failover is sequential and only when
`config.allow_account_failover()` allows it; speculative multi-account provisioning and
parallel allocation races are never used.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

from rcx import budget, colabcli, config, failures, ledger, provider, queue_mgr, router, util


class SchedulingMode(str, Enum):
    EXPLICIT = "explicit"
    PRIMARY_PREFERENCE = "primary_preference"
    LOWEST_COST = "lowest_cost"
    EARLIEST_AVAILABLE = "earliest_available"
    LOAD_AWARE = "load_aware"
    AUTHORIZED_MULTI_ACCOUNT = "authorized_multi_account"


@dataclass
class ScheduleRequest:
    workload: router.Workload
    explicit_account: str | None = None
    authorized_accounts: list[str] | None = None
    mode: str | None = None
    max_hours: float | None = None
    budget_cu: float | None = None
    fallback_accelerators: list[str] = field(default_factory=list)
    priority: int = 50
    datasets: list[str] = field(default_factory=list)
    resume_of: str | None = None
    require_primary_storage: bool = False
    use_drive: bool = True
    live_probe: bool = False
    allow_queue: bool = False
    job_id: str | None = None
    jobs_in_batch: int = 1
    adopting_existing: bool = False


@dataclass
class CandidateEvaluation:
    account: str
    provider: str
    role: str
    eligible: bool
    accelerator: str | None = None
    accelerator_order: list[str] = field(default_factory=list)
    est_cu: float | None = None
    rate_cu_hr: float | None = None
    rate_source: str = ""
    score: float = 0.0
    score_breakdown: dict[str, float] = field(default_factory=dict)
    balance_cu: float | None = None
    active_slots: int = 0
    max_concurrent: int = 0
    reliability_score: float = 0.5
    data_locality: str = "remote"
    rejection_reasons: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    can_queue: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScheduleDecision:
    decision_id: str
    ts: float
    mode: str
    target: str                              # cpu | mps | mlx | cuda | colab | <provider>
    selected_account: str | None
    selected_accelerator: str
    accelerator_order: list[str]
    high_mem: bool
    hours: float
    est_cu: float
    rate_cu_hr: float
    rate_source: str
    vram_est_gb: float | None
    priority: int
    ok: bool
    should_queue: bool = False
    queue_reason: str = ""
    fallback_accounts: list[str] = field(default_factory=list)
    candidates: list[CandidateEvaluation] = field(default_factory=list)
    policy_checks: list[dict[str, Any]] = field(default_factory=list)
    rationale: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    route: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["candidates"] = [c.to_dict() for c in self.candidates]
        return d


def try_order(acct: str, first: str, fallbacks: list[str], auto_fallbacks: list[str], *, auto: bool) -> list[str]:
    """Same-account accelerator allocation order.

    Explicitly requested accelerators stay first; for `--gpu auto`, accelerators with
    open circuit breakers or repeated recent failures are moved to the back.
    """
    order = list(dict.fromkeys([first.upper(), *[a.upper() for a in fallbacks],
                                *([a.upper() for a in auto_fallbacks] if auto else [])]))
    if auto:
        limit = int((config.load().get("capacity") or {}).get("deprioritise_after_failures", 2))
        rank = {a: i for i, a in enumerate(order)}

        def penalty(a: str) -> tuple[int, int, int]:
            brk = failures.breaker_status(acct, a)
            if brk["state"] == "open":
                return (2, 1, rank[a])
            st = ledger.availability_streak(acct, a, hours=6)
            is_cold = 1 if (st["ok"] is False and st["count"] >= limit) else 0
            return (0, is_cold, rank[a])

        order.sort(key=penalty)
    return order


def _recent_job_count(account: str, window_s: float = 3600.0) -> int:
    with ledger.connect() as con:
        r = con.execute(
            "SELECT COUNT(*) c FROM jobs WHERE account=? AND created>=?",
            (account, time.time() - window_s),
        ).fetchone()
    return int(r["c"]) if r else 0


def _resolve_pool(req: ScheduleRequest) -> tuple[SchedulingMode, list[str], list[dict[str, Any]], list[str]]:
    """Determine scheduling mode, candidate accounts, policy checks, and errors."""
    sched_cfg = config.scheduling()
    raw_mode = (req.mode or ("explicit" if req.explicit_account else sched_cfg.get("mode", "primary_preference"))).lower()
    if raw_mode not in config.VALID_SCHEDULING_MODES:
        raise config.ConfigError(f"unknown scheduling mode {raw_mode!r}; expected one of {sorted(config.VALID_SCHEDULING_MODES)}")
    mode = SchedulingMode(raw_mode)
    policy_checks: list[dict[str, Any]] = []
    errors: list[str] = []

    primary = config.primary_account()
    env_acct = os.environ.get("RCX_ACCOUNT")

    # 1. Explicit single-account request (strictly pinned; no cross-account failover)
    if req.explicit_account:
        acct = config.account(req.explicit_account, require_enabled=True)
        policy_checks.append({"check": "explicit_account_pinned", "ok": True, "account": acct.name})
        return SchedulingMode.EXPLICIT, [acct.name], policy_checks, errors

    # 2. Reject ambient RCX_ACCOUNT pointing to a non-primary account unless explicitly requested
    if env_acct and env_acct != primary and not req.authorized_accounts:
        policy_checks.append({
            "check": "ambient_non_primary_blocked", "ok": False,
            "detail": f"RCX_ACCOUNT={env_acct!r} alone cannot select a non-primary account; pass --account {env_acct}",
        })
        raise SystemExit(
            f"rcx: non-primary account {env_acct!r} is only used when chosen explicitly (--account {env_acct})"
        )

    # 3. Explicit mode with no --account -> default single account only
    if mode == SchedulingMode.EXPLICIT and not req.authorized_accounts:
        target_acct = config.default_account()
        acct = config.account(target_acct, require_enabled=True)
        policy_checks.append({"check": "single_account_scope", "ok": True, "account": acct.name})
        return mode, [acct.name], policy_checks, errors

    # 4. Multi-account pool (enabled by default for seamless failover across configured accounts)
    allow_multi = bool(sched_cfg.get("allow_multi_account", True))
    allow_failover = config.allow_account_failover()
    if req.authorized_accounts:
        pool = []
        for a in req.authorized_accounts:
            ac = config.account(a, require_enabled=True)
            pool.append(ac.name)
        pool = list(dict.fromkeys(pool))
        policy_checks.append({"check": "explicit_multi_account_pool", "ok": True, "accounts": pool})
    elif allow_multi:
        enabled = config.enabled_accounts()
        cfg_auth = sched_cfg.get("authorized_accounts") or []
        pool = [a for a in cfg_auth if a in enabled] if cfg_auth else list(enabled.keys())
        # Ensure primary appears first on ties in primary_preference mode.
        if mode == SchedulingMode.PRIMARY_PREFERENCE and primary in pool:
            pool = [primary] + [a for a in pool if a != primary]
        policy_checks.append({
            "check": "multi_account_pool_enabled",
            "ok": True,
            "accounts": pool,
            "allow_account_failover": allow_failover,
        })
    else:
        # Operator explicitly disabled multi-account placement: stay strictly on primary.
        policy_checks.append({
            "check": "multi_account_authorization", "ok": False,
            "detail": (f"mode '{mode.value}' spans multiple accounts but [scheduling] allow_multi_account is false "
                       "and --accounts was not given; staying on primary account only"),
        })
        return SchedulingMode.PRIMARY_PREFERENCE, [primary], policy_checks, errors

    return mode, pool, policy_checks, errors


_HARD_ACCEL_BREAKER_KINDS = frozenset({
    failures.FailureKind.ACCELERATOR_INELIGIBLE.value,
    failures.FailureKind.ACCOUNT_RESTRICTED.value,
    failures.FailureKind.AUTH_FAILURE.value,
    failures.FailureKind.PERMANENT_CONFIG.value,
})


def _evaluate_candidate(
    acct_name: str,
    req: ScheduleRequest,
    base_decision: router.Decision,
    mode: SchedulingMode,
    *,
    primary: str,
) -> CandidateEvaluation:
    acct = config.account(acct_name)
    prov = provider.get_provider(acct.provider)
    eff = config.effective_budget(acct_name)
    max_conc = int(eff["max_concurrent_per_account"])
    ev = CandidateEvaluation(
        account=acct_name,
        provider=acct.provider,
        role=acct.role,
        eligible=False,
        max_concurrent=max_conc,
        data_locality="primary_direct" if acct_name == primary else "secondary_transfer",
    )

    if not acct.enabled:
        ev.rejection_reasons.append("account is disabled")
        return ev

    # Check account-wide circuit breaker (restricted / auth / rate-limited)
    acct_brk = failures.breaker_status(acct_name, None)
    if acct_brk["state"] == "open":
        kind = acct_brk.get("last_failure_kind") or "breaker_open"
        ev.rejection_reasons.append(
            f"account circuit breaker open ({kind}, {acct_brk['cooldown_remaining_s']:.0f}s remaining)"
        )
        return ev

    # Check non-allocating account probe (cached or live)
    probe = prov.probe_account(acct_name, live=req.live_probe)
    if not probe.signed_in or not probe.verified:
        ev.rejection_reasons.append(f"not authenticated/verified: {probe.detail}")
        return ev
    if probe.health == "restricted":
        ev.rejection_reasons.append(f"account restricted: {probe.detail}")
        return ev

    # Re-route per account's provider-reported ineligible accelerators + account allow/deny rules
    inelig = set(probe.ineligible_accelerators) | set(acct.denied_accelerators)
    if acct.allowed_accelerators:
        cat_all = set(config.accelerator_catalog().keys())
        inelig |= (cat_all - set(acct.allowed_accelerators))

    w_acct = router.Workload(
        command=req.workload.command,
        repo=req.workload.repo,
        kind=req.workload.kind,
        target=req.workload.target,
        accelerator=req.workload.accelerator,
        hours=req.workload.hours,
        vram_gb=req.workload.vram_gb,
        ram_gb=req.workload.ram_gb,
        params_b=req.workload.params_b,
        method=req.workload.method,
        precision=req.workload.precision,
        needs_cuda=req.workload.needs_cuda,
        data_gb=req.workload.data_gb,
        ineligible=tuple(sorted(inelig)),
        high_mem=req.workload.high_mem,
    )
    try:
        d_acct = router.route(w_acct)
    except SystemExit as e:
        ev.rejection_reasons.append(str(e))
        return ev

    acc = d_acct.accelerator
    auto_mode = str(req.workload.accelerator or "auto").lower() == "auto"
    order = try_order(acct_name, acc, req.fallback_accelerators, d_acct.alternatives, auto=auto_mode)
    # Filter order by account allow/deny and provider ineligibility
    order = [a for a in order if a not in inelig]
    if not order:
        ev.rejection_reasons.append(f"no eligible accelerator fits on {acct_name}")
        return ev
    selected_acc = order[0]
    hours = req.max_hours or d_acct.hours

    usage_obj = None
    if probe.balance is not None:
        usage_obj = colabcli.Usage(
            float(probe.balance),
            float(probe.rate_hourly or 0.0),
            int(probe.assignments or 0),
        )
    chk, est, rate = budget.check_job(
        acct_name, selected_acc, hours,
        budget_cu=req.budget_cu, jobs=req.jobs_in_batch, usage=usage_obj,
        exclude_job_id=req.job_id,
        adopting_existing=req.adopting_existing,
    )

    res = queue_mgr.reserved_summary(acct_name, exclude_job_id=req.job_id)
    active_slots = max(int(probe.assignments or 0), res["slots"] - res["pending_slots"]) + res["pending_slots"]
    rel = ledger.availability_reliability(acct_name, selected_acc)
    acc_brk = failures.breaker_status(acct_name, selected_acc)

    ev.accelerator = selected_acc
    ev.accelerator_order = order
    ev.est_cu = round(est, 3)
    ev.rate_cu_hr = rate.cu_per_hour
    ev.rate_source = rate.source
    ev.balance_cu = probe.balance
    ev.active_slots = active_slots
    ev.reliability_score = rel["score"]
    ev.warnings.extend(chk.warnings)

    if acc_brk["state"] == "open":
        ev.warnings.append(
            f"{selected_acc} circuit breaker open on {acct_name} ({acc_brk['cooldown_remaining_s']:.0f}s remaining)"
        )
        # Only hard-reject single-accelerator requests when the breaker tripped on a non-retryable
        # failure (e.g. accelerator ineligibility). Transient capacity scarcity (HTTP 503) stays
        # penalized (-40 score) so healthy accounts are chosen first while still allowing explicit
        # GPU requests to enter Engine.provision()'s capacity-wait loop instead of deadlocking.
        if (
            not auto_mode
            and len(order) == 1
            and acc_brk.get("last_failure_kind") in _HARD_ACCEL_BREAKER_KINDS
        ):
            ev.rejection_reasons.append(
                f"{selected_acc} circuit breaker open on {acct_name} ({acc_brk['cooldown_remaining_s']:.0f}s remaining)"
            )

    if not chk.ok:
        # Check if ONLY concurrency prevented immediate placement (can still be queued!)
        non_conc = [v for v in chk.violations if "already active" not in v and "global concurrency" not in v]
        if not non_conc and req.allow_queue:
            ev.can_queue = True
            ev.warnings.extend(chk.violations)
        else:
            ev.rejection_reasons.extend(chk.violations)

    if req.require_primary_storage and acct_name != primary:
        ev.rejection_reasons.append("workload requires direct primary storage access")

    if ev.rejection_reasons:
        return ev

    # Compute transparent multi-factor score (higher = better).
    ev.eligible = True
    cost_score = max(0.0, 100.0 - est * 2.0)
    load_ratio = active_slots / max(1, max_conc)
    load_score = (1.0 - min(1.0, load_ratio)) * 100.0
    reliability_pts = rel["score"] * 100.0
    breaker_pen = -40.0 if acc_brk["state"] == "open" else (-10.0 if acc_brk["state"] == "half_open" else 0.0)
    locality_bonus = 15.0 if (acct_name == primary and (req.datasets or req.resume_of or req.use_drive)) else 0.0
    priority_bonus = max(0.0, 20.0 - acct.priority * 0.1)
    fairness_pen = -min(30.0, _recent_job_count(acct_name) * 5.0)
    queue_pen = -50.0 if ev.can_queue else 0.0

    weights = {
        SchedulingMode.PRIMARY_PREFERENCE: (0.2, 0.2, 0.2, 0.4),
        SchedulingMode.EXPLICIT: (0.25, 0.25, 0.25, 0.25),
        SchedulingMode.LOWEST_COST: (0.65, 0.15, 0.10, 0.10),
        SchedulingMode.EARLIEST_AVAILABLE: (0.10, 0.50, 0.30, 0.10),
        SchedulingMode.LOAD_AWARE: (0.10, 0.15, 0.55, 0.20),
        SchedulingMode.AUTHORIZED_MULTI_ACCOUNT: (0.25, 0.25, 0.30, 0.20),
    }[mode]
    w_cost, w_rel, w_load, w_misc = weights

    total = (
        w_cost * cost_score
        + w_rel * reliability_pts
        + w_load * load_score
        + w_misc * (locality_bonus + priority_bonus)
        + breaker_pen
        + fairness_pen * (1.0 if mode in (SchedulingMode.LOAD_AWARE, SchedulingMode.AUTHORIZED_MULTI_ACCOUNT) else 0.2)
        + queue_pen
    )
    if mode == SchedulingMode.PRIMARY_PREFERENCE and acct_name == primary:
        total += 100.0

    ev.score = round(total, 3)
    ev.score_breakdown = {
        "cost_score": round(w_cost * cost_score, 2),
        "reliability_score": round(w_rel * reliability_pts, 2),
        "load_score": round(w_load * load_score, 2),
        "locality_bonus": round(w_misc * locality_bonus, 2),
        "priority_bonus": round(w_misc * priority_bonus, 2),
        "breaker_penalty": round(breaker_pen, 2),
        "fairness_penalty": round(fairness_pen, 2),
        "queue_penalty": round(queue_pen, 2),
    }
    return ev


def schedule(req: ScheduleRequest, *, persist: bool = True) -> ScheduleDecision:
    """Compute an explainable, auditable, policy-compliant scheduling decision."""
    ts = time.time()
    dec_id = util.new_id("sd-")
    d_base = router.route(req.workload)

    # 1. Local execution (CPU / MPS / MLX / CUDA): never touches an account
    if d_base.target != "colab":
        dec = ScheduleDecision(
            decision_id=dec_id,
            ts=ts,
            mode="local",
            target=d_base.target,
            selected_account=None,
            selected_accelerator=d_base.accelerator,
            accelerator_order=[d_base.accelerator],
            high_mem=False,
            hours=req.max_hours or d_base.hours,
            est_cu=0.0,
            rate_cu_hr=0.0,
            rate_source="local (0 CU)",
            vram_est_gb=d_base.vram_est_gb,
            priority=req.priority,
            ok=True,
            policy_checks=[{"check": "local_execution", "ok": True, "detail": f"stays on this machine ({d_base.target.upper()}); zero CU"}],
            rationale=list(d_base.reasons),
            route=asdict(d_base),
        )
        if persist:
            ledger.record_scheduling_decision(
                dec_id, job_id=req.job_id, mode="local", target=d_base.target,
                selected_account=None, selected_accelerator=d_base.accelerator, payload=dec.to_dict(),
            )
        return dec

    # 2. Cloud placement
    primary = config.primary_account()
    mode, pool, policy_checks, errors = _resolve_pool(req)
    evals = [_evaluate_candidate(a, req, d_base, mode, primary=primary) for a in pool]
    eligible = [e for e in evals if e.eligible]

    if not eligible:
        all_reasons = [f"{e.account}: {'; '.join(e.rejection_reasons)}" for e in evals]
        dec = ScheduleDecision(
            decision_id=dec_id,
            ts=ts,
            mode=mode.value,
            target="colab",
            selected_account=pool[0] if len(pool) == 1 else None,
            selected_accelerator=d_base.accelerator,
            accelerator_order=[d_base.accelerator, *req.fallback_accelerators],
            high_mem=d_base.high_mem,
            hours=req.max_hours or d_base.hours,
            est_cu=0.0,
            rate_cu_hr=0.0,
            rate_source="",
            vram_est_gb=d_base.vram_est_gb,
            priority=req.priority,
            ok=False,
            candidates=evals,
            policy_checks=policy_checks,
            rationale=list(d_base.reasons),
            errors=errors + all_reasons,
            route=asdict(d_base),
        )
        if persist:
            ledger.record_scheduling_decision(
                dec_id, job_id=req.job_id, mode=mode.value, target="colab",
                selected_account=dec.selected_account, selected_accelerator=dec.selected_accelerator,
                payload=dec.to_dict(),
            )
        return dec

    # Deterministic tie-breaking: highest score, then lowest account priority, then alias alphabetically.
    eligible.sort(key=lambda e: (-e.score, config.account(e.account).priority, e.account))
    winner = eligible[0]
    allow_failover = config.allow_account_failover() and not req.explicit_account
    fallback_accounts = (
        [e.account for e in eligible[1:]]
        + [a for a in pool if a != winner.account and a not in {e.account for e in eligible}]
        if allow_failover and len(pool) > 1 else []
    )
    hours = req.max_hours or d_base.hours
    rationale = list(d_base.reasons)
    rationale.append(
        f"scheduler mode={mode.value}: selected {winner.account}/{winner.accelerator} "
        f"(score {winner.score:.1f}; evaluated {len(evals)} account(s), {len(eligible)} eligible"
        + (f"; failover pool: {', '.join(fallback_accounts)}" if fallback_accounts else "")
        + ")"
    )
    if winner.can_queue:
        rationale.append(f"{winner.account} concurrency slots currently full; job will queue (priority={req.priority})")

    dec = ScheduleDecision(
        decision_id=dec_id,
        ts=ts,
        mode=mode.value,
        target="colab",
        selected_account=winner.account,
        selected_accelerator=winner.accelerator or d_base.accelerator,
        accelerator_order=winner.accelerator_order,
        high_mem=d_base.high_mem,
        hours=hours,
        est_cu=winner.est_cu or 0.0,
        rate_cu_hr=winner.rate_cu_hr or 0.0,
        rate_source=winner.rate_source,
        vram_est_gb=d_base.vram_est_gb,
        priority=req.priority,
        ok=True,
        should_queue=winner.can_queue,
        queue_reason="concurrency limit currently saturated" if winner.can_queue else "",
        fallback_accounts=fallback_accounts,
        candidates=evals,
        policy_checks=policy_checks,
        rationale=rationale,
        warnings=list(winner.warnings),
        route=asdict(d_base),
    )
    if persist:
        ledger.record_scheduling_decision(
            dec_id, job_id=req.job_id, mode=mode.value, target="colab",
            selected_account=dec.selected_account, selected_accelerator=dec.selected_accelerator,
            payload=dec.to_dict(),
        )
    return dec


def select_first_available_authorized(
    accounts_pool: list[str],
    accelerator: str,
    *,
    session_prefix: str = "rcx",
    high_mem: bool = False,
) -> tuple[bool, provider.AllocationResult | None, list[dict[str, Any]]]:
    """Select the first available account from `accounts_pool` that successfully allocates `accelerator`.

    Tries accounts sequentially to prevent duplicate VM allocations and double billing. Respects
    each provider's `ProviderCapabilities` (`supports_first_available_authorized` and
    `supports_cross_account_failover`), failing cleanly if multi-account failover is explicitly disabled.
    """
    if not accounts_pool:
        raise config.ConfigError("accounts_pool must not be empty")
    trace: list[dict[str, Any]] = []
    # Check provider policy up front across ALL accounts in the pool (fail closed!).
    if len(accounts_pool) > 1:
        for acct in accounts_pool:
            prov = provider.provider_for_account(acct)
            caps = prov.capabilities()
            if not caps.supports_first_available_authorized or not caps.supports_cross_account_failover:
                raise config.ConfigError(
                    f"provider {caps.name!r} for account {acct!r} prohibits cross-account first-available "
                    "failover or multi-account allocation attempts (fail closed)"
                )

    # Try accounts with closed/half-open breakers first, then accounts in transient-capacity
    # cooldown; skip accounts whose breaker opened on a hard/non-retryable error.
    primary_try: list[str] = []
    cooldown_try: list[str] = []
    for acct in accounts_pool:
        acct_brk = failures.breaker_status(acct, None)
        if acct_brk["state"] == "open":
            trace.append({"account": acct, "skipped": True, "reason": "account_circuit_breaker_open"})
            continue
        brk = failures.breaker_status(acct, accelerator)
        if brk["state"] == "open":
            if brk.get("last_failure_kind") in _HARD_ACCEL_BREAKER_KINDS:
                trace.append({"account": acct, "skipped": True, "reason": "circuit_breaker_open"})
                continue
            cooldown_try.append(acct)
        else:
            primary_try.append(acct)

    for acct in primary_try + cooldown_try:
        ac = config.account(acct, require_enabled=True)
        prov = provider.get_provider(ac.provider)
        sess = f"{session_prefix}-{util.new_id('')}"
        res = prov.allocate(acct, sess, accelerator, high_mem=high_mem)
        trace.append({"account": acct, "ok": res.ok, "failure": res.failure.to_dict() if res.failure else None})
        if res.ok:
            failures.record_breaker_success(acct, accelerator)
            return True, res, trace
        if res.failure:
            failures.record_breaker_failure(acct, accelerator, res.failure)
            if not res.failure.allow_provider_failover:
                return False, res, trace
    return False, None, trace
