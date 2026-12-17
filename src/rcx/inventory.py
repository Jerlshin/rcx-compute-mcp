"""Unified compute resource inventory across all configured accounts and local Apple Silicon.

Performs bounded concurrent, non-allocating account health and eligibility probes.
Compute-unit balances remain strictly independently accounted per account; aggregated totals
are explicitly labelled for observability and planning only (never transferable).
"""

from __future__ import annotations

import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import asdict, dataclass
from typing import Any

from rcx import budget, config, failures, ledger, provider, queue_mgr


@dataclass
class AccountInventory:
    account: str
    email: str
    role: str
    enabled: bool
    provider: str
    priority: int
    tags: list[str]
    plan: str
    auth_signed_in: bool
    auth_verified: bool
    auth_detail: str
    balance_cu: float | None
    burn_rate_cu_hr: float | None
    active_assignments: int | None
    reserved_slots: int
    reserved_cu: float
    available_slots: int
    available_cu_after_reserve: float | None
    eligible_accelerators: list[str]
    ineligible_accelerators: list[str]
    effective_accelerators: list[str]
    accelerator_status: dict[str, dict[str, Any]]
    constraints: dict[str, Any]
    recent_failures: list[dict[str, Any]]
    account_breaker: dict[str, Any]
    health: str
    last_sync_ts: float | None
    last_sync_error: str | None
    failure_kind: str | None
    probe_source: str
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _effective_accelerators(
    acct: config.Account,
    eligible: list[str],
    ineligible: list[str],
    catalog: dict[str, dict[str, Any]],
) -> list[str]:
    base = eligible if eligible else [a for a in catalog if a not in set(ineligible)]
    out = [a for a in base if a not in set(ineligible)]
    if acct.allowed_accelerators:
        allowed = set(acct.allowed_accelerators)
        out = [a for a in out if a in allowed]
    if acct.denied_accelerators:
        denied = set(acct.denied_accelerators)
        out = [a for a in out if a not in denied]
    return sorted(dict.fromkeys(out))


def inspect_account(name: str, *, live: bool = False, timeout: float | None = None) -> AccountInventory:
    """Build a complete inventory snapshot for a single configured account (non-allocating)."""
    acct = config.account(name)
    rcfg = config.resilience()
    probe_timeout = float(rcfg.get("probe_timeout_seconds", 30.0) if timeout is None else timeout)
    prov = provider.get_provider(acct.provider)
    probe = prov.probe_account(name, live=live, timeout=probe_timeout)
    eff = config.effective_budget(name)
    res = queue_mgr.reserved_summary(name)
    month_cu = ledger.estimated_month_cu(name)
    catalog = config.accelerator_catalog()

    max_conc = int(eff["max_concurrent_per_account"])
    active = int(probe.assignments or 0)
    eff_used = max(active, res["slots"] - res["pending_slots"]) + res["pending_slots"]
    avail_slots = max(0, max_conc - eff_used) if acct.enabled else 0
    reserve = float(eff["reserve_cu"])
    avail_cu = (
        round(max(0.0, float(probe.balance) - reserve - res["cu"]), 2)
        if probe.balance is not None else None
    )

    eff_accels = _effective_accelerators(acct, probe.eligible_accelerators, probe.ineligible_accelerators, catalog)
    acc_status: dict[str, dict[str, Any]] = {}
    for acc, meta in catalog.items():
        rel = ledger.availability_reliability(name, acc)
        streak = ledger.availability_streak(name, acc, hours=24)
        brk = failures.breaker_status(name, acc)
        cached = failures.cached_availability(name, acc)
        r = budget.rate_for(acc)
        is_elig = acc in eff_accels if probe.eligible_accelerators else (acc not in probe.ineligible_accelerators and acc in eff_accels)
        acc_status[acc] = {
            "kind": meta["kind"],
            "mem_gb": meta["mem_gb"],
            "eligible": bool(is_elig),
            "cu_per_hour": r.cu_per_hour,
            "rate_source": r.source,
            "reliability_score": rel["score"],
            "samples_72h": rel["samples"],
            "streak": streak,
            "breaker": brk,
            "cached_availability": cached,
        }

    recent_ev = [
        {"ts": e["ts"], "message": e["message"], "level": e["level"], "job_id": e["job_id"]}
        for e in ledger.recent_events(account=name, limit=25)
        if e["level"] in ("warn", "error")
    ][:5]

    month_cap = float(eff.get("account_monthly_cap") or 0.0)
    constraints = {
        "reserve_cu": reserve,
        "max_job_cu": float(eff["max_job_cu"]),
        "max_job_hours": float(eff["max_job_hours"]),
        "hard_max_job_hours": float(eff["hard_max_job_hours"]),
        "max_concurrent": max_conc,
        "monthly_cu_cap": month_cap or None,
        "month_est_cu": round(month_cu, 3),
        "month_remaining_cu": round(max(0.0, month_cap - month_cu), 2) if month_cap else None,
        "monthly_allocation_cu_declared": acct.monthly_allocation_cu or None,
        "renewal_day_declared": acct.renewal_day or None,
        "allowed_accelerators": list(acct.allowed_accelerators),
        "denied_accelerators": list(acct.denied_accelerators),
    }

    stored_health = ledger.get_account_health(name)
    last_sync = probe.probed_at if live else (stored_health["last_sync"] if stored_health else probe.probed_at)

    return AccountInventory(
        account=name,
        email=acct.email,
        role=acct.role,
        enabled=acct.enabled,
        provider=acct.provider,
        priority=acct.priority,
        tags=list(acct.tags),
        plan=acct.plan,
        auth_signed_in=probe.signed_in,
        auth_verified=probe.verified,
        auth_detail=probe.detail,
        balance_cu=probe.balance,
        burn_rate_cu_hr=probe.rate_hourly,
        active_assignments=probe.assignments,
        reserved_slots=res["slots"],
        reserved_cu=res["cu"],
        available_slots=avail_slots,
        available_cu_after_reserve=avail_cu,
        eligible_accelerators=probe.eligible_accelerators,
        ineligible_accelerators=probe.ineligible_accelerators,
        effective_accelerators=eff_accels,
        accelerator_status=acc_status,
        constraints=constraints,
        recent_failures=recent_ev,
        account_breaker=failures.breaker_status(name, None),
        health=probe.health,
        last_sync_ts=last_sync,
        last_sync_error=probe.failure.summary if probe.failure else None,
        failure_kind=probe.failure.kind.value if probe.failure else None,
        probe_source=probe.source,
        latency_ms=probe.latency_ms,
    )


def probe_all(
    *,
    live: bool = False,
    account_names: list[str] | None = None,
    include_disabled: bool = True,
    max_workers: int | None = None,
    timeout: float | None = None,
) -> list[AccountInventory]:
    """Bounded concurrent non-allocating inventory probe across configured accounts."""
    accts = config.accounts(include_disabled=include_disabled)
    names = list(account_names) if account_names is not None else list(accts.keys())
    if not names:
        return []
    rcfg = config.resilience()
    workers = max(1, min(int(rcfg.get("probe_max_workers", 4) if max_workers is None else max_workers), len(names)))
    per_timeout = float(rcfg.get("probe_timeout_seconds", 30.0) if timeout is None else timeout)

    if len(names) == 1 or not live:
        return [inspect_account(n, live=live, timeout=per_timeout) for n in names]

    results: dict[str, AccountInventory] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        fut_map = {ex.submit(inspect_account, n, live=live, timeout=per_timeout): n for n in names}
        for fut, name in fut_map.items():
            try:
                results[name] = fut.result(timeout=per_timeout + 5.0)
            except FuturesTimeout:
                acct = config.account(name)
                results[name] = AccountInventory(
                    account=name, email=acct.email, role=acct.role, enabled=acct.enabled,
                    provider=acct.provider, priority=acct.priority, tags=list(acct.tags), plan=acct.plan,
                    auth_signed_in=False, auth_verified=False, auth_detail="probe timed out",
                    balance_cu=None, burn_rate_cu_hr=None, active_assignments=None,
                    reserved_slots=0, reserved_cu=0.0, available_slots=0, available_cu_after_reserve=None,
                    eligible_accelerators=[], ineligible_accelerators=[], effective_accelerators=[],
                    accelerator_status={}, constraints={}, recent_failures=[],
                    account_breaker=failures.breaker_status(name, None), health="unhealthy",
                    last_sync_ts=time.time(), last_sync_error=f"probe timed out after {per_timeout:g}s",
                    failure_kind=failures.FailureKind.NETWORK_FAILURE.value, probe_source="live",
                )
            except Exception as e:
                acct = config.account(name)
                results[name] = AccountInventory(
                    account=name, email=acct.email, role=acct.role, enabled=acct.enabled,
                    provider=acct.provider, priority=acct.priority, tags=list(acct.tags), plan=acct.plan,
                    auth_signed_in=False, auth_verified=False, auth_detail=str(e)[:180],
                    balance_cu=None, burn_rate_cu_hr=None, active_assignments=None,
                    reserved_slots=0, reserved_cu=0.0, available_slots=0, available_cu_after_reserve=None,
                    eligible_accelerators=[], ineligible_accelerators=[], effective_accelerators=[],
                    accelerator_status={}, constraints={}, recent_failures=[],
                    account_breaker=failures.breaker_status(name, None), health="unhealthy",
                    last_sync_ts=time.time(), last_sync_error=str(e)[:200],
                    failure_kind=failures.FailureKind.AMBIGUOUS_PROVIDER.value, probe_source="live",
                )
    return [results[n] for n in names]


def local_inventory() -> dict[str, Any]:
    """Summarize local Apple Silicon / host execution capacity."""
    rcfg = config.load().get("routing") or {}
    active_local = [
        j for j in ledger.list_jobs(states=("running",), limit=50)
        if j.get("target") in ("cpu", "mps", "mlx")
    ]
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "usable_gpu_gb": float(rcfg.get("local_usable_gpu_gb", 9)),
        "local_max_hours": float(rcfg.get("local_max_hours", 0.5)),
        "devices": ["cpu", "mps", "mlx"] if platform.system() == "Darwin" and platform.machine() == "arm64" else ["cpu"],
        "active_local_jobs": len(active_local),
    }


def fleet_summary(*, live: bool = False, account_names: list[str] | None = None,
                  include_disabled: bool = True) -> dict[str, Any]:
    """Unified per-account and aggregated resource inventory for users and agents."""
    items = probe_all(live=live, account_names=account_names, include_disabled=include_disabled)
    enabled = [x for x in items if x.enabled]
    healthy = [x for x in enabled if x.health == "healthy"]
    authed = [x for x in enabled if x.auth_verified]
    balances = [x.balance_cu for x in enabled if x.balance_cu is not None]
    rates = [x.burn_rate_cu_hr for x in enabled if x.burn_rate_cu_hr is not None]
    active_rts = sum(int(x.active_assignments or 0) for x in items)
    reserved_slots = sum(x.reserved_slots for x in items)
    avail_slots = sum(x.available_slots for x in enabled)
    glob_cap = int(config.scheduling().get("global_max_concurrent", 0) or 0)
    per_accel: dict[str, list[str]] = {}
    cooldown_accel: dict[str, list[str]] = {}
    for acc in config.accelerator_catalog():
        per_accel[acc] = []
        cooldown_accel[acc] = []
        for x in enabled:
            if not (x.auth_verified and x.health in ("healthy", "degraded") and acc in x.effective_accelerators):
                continue
            brk = x.accelerator_status.get(acc, {}).get("breaker", {})
            if brk.get("state") == "open":
                if brk.get("last_failure_kind") == failures.FailureKind.TRANSIENT_CAPACITY.value:
                    per_accel[acc].append(x.account)
                    cooldown_accel[acc].append(x.account)
            else:
                per_accel[acc].append(x.account)
    q_items = queue_mgr.list_queue()
    return {
        "generated_at": time.time(),
        "probe_mode": "live" if live else "cached",
        "accounts": [x.to_dict() for x in items],
        "aggregate": {
            "total_accounts": len(items),
            "enabled_accounts": len(enabled),
            "healthy_accounts": len(healthy),
            "authenticated_accounts": len(authed),
            "total_balance_cu": round(sum(balances), 2) if balances else None,
            "observability_only_non_transferable": True,
            "balance_note": (
                "Aggregated balance is for observability and planning only; each account's "
                "compute units are accounted independently and never pooled or transferred."
            ),
            "total_burn_rate_cu_hr": round(sum(rates), 2) if rates else 0.0,
            "total_active_runtimes": active_rts,
            "total_reserved_slots": reserved_slots,
            "total_available_slots": avail_slots,
            "global_max_concurrent": glob_cap or sum(int(x.constraints.get("max_concurrent") or 0) for x in enabled),
            "healthy_accounts_by_accelerator": per_accel,
            "cooldown_accounts_by_accelerator": cooldown_accel,
        },
        "local": local_inventory(),
        "queue": {
            "queued": sum(1 for q in q_items if q["state"] == "queued"),
            "claimed": sum(1 for q in q_items if q["state"] == "claimed"),
        },
    }
