"""Compute-budget manager.

Provider-reported (from `colab usage`): current balance, current burn rate,
active assignments. Everything else here is a local estimate and is labelled
as such: per-accelerator rates (observed deltas, or unverified seeds),
per-job cost projections, active atomic reservations, and monthly totals from the ledger.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from rcx import colabcli, config, ledger, queue_mgr


@dataclass
class Rate:
    accelerator: str
    cu_per_hour: float
    source: str          # "observed <date> (provider burn-rate delta)" | "seed (unverified)"


def rate_for(accelerator: str, *, account: str | None = None) -> Rate:
    acc = (accelerator or "CPU").upper()
    obs = ledger.observed_rate(acc, account=account)
    if obs:
        when = time.strftime("%Y-%m-%d", time.localtime(obs["ts"]))
        return Rate(acc, float(obs["rate_hourly"]), f"observed {when} ({obs['method']})")
    cat = config.accelerator_catalog()
    if acc in cat:
        return Rate(acc, cat[acc]["seed_cu_hr"], "seed (unverified third-party figure)")
    return Rate(acc, 0.15, "seed (unverified; CPU runtime)")


def balance(account: str, max_age_s: float = 120) -> colabcli.Usage:
    """Provider-reported usage, refreshed if the cached sample is older than max_age_s."""
    last = ledger.last_usage(account)
    if last and time.time() - last["ts"] < max_age_s:
        return colabcli.Usage(last["balance"], last["rate_hourly"], last["assignments"])
    u = colabcli.usage(account)
    ledger.record_usage(account, u.balance, u.rate_hourly, u.assignments)
    return u


@dataclass
class Check:
    ok: bool
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)


def check_job(
    account: str,
    accelerator: str,
    max_hours: float,
    *,
    budget_cu: float | None = None,
    jobs: int = 1,
    usage: colabcli.Usage | None = None,
    exclude_job_id: str | None = None,
    adopting_existing: bool = False,
) -> tuple[Check, float, Rate]:
    """Validate a planned cloud job against per-account and global policy.

    Returns (check, estimated CU, rate). Independently accounts for the account's own
    CU balance, reserve, active reservations, monthly cap, and accelerator eligibility.
    """
    acct = config.account(account)
    b = config.effective_budget(account)
    acc = (accelerator or "CPU").upper()
    rate = rate_for(acc)
    est = rate.cu_per_hour * max_hours * jobs
    c = Check(ok=True)
    c.facts.append(f"rate {rate.cu_per_hour:.2f} CU/h for {rate.accelerator} [{rate.source}]")
    c.facts.append(f"worst-case estimate {est:.1f} CU ({jobs} job(s) x {max_hours:g} h) [local estimate]")

    if not acct.enabled:
        c.violations.append(f"account '{account}' is disabled in config.toml")

    if acct.allowed_accelerators and acc not in acct.allowed_accelerators and acc not in ("CPU", "NONE"):
        c.violations.append(
            f"{acc} is not in accounts.{account}.allowed_accelerators ({', '.join(acct.allowed_accelerators)})"
        )
    if acct.denied_accelerators and acc in acct.denied_accelerators:
        c.violations.append(f"{acc} is explicitly denied for account '{account}' (denied_accelerators)")

    if max_hours > float(b["hard_max_job_hours"]):
        c.violations.append(f"max_hours {max_hours:g} exceeds the ~12 h Colab runtime lifetime "
                            f"(hard_max_job_hours={b['hard_max_job_hours']}); checkpoint and resume instead")
    elif max_hours > float(b["max_job_hours"]):
        c.violations.append(f"max_hours {max_hours:g} > budget.max_job_hours={b['max_job_hours']}")
    per_job = est / max(jobs, 1)
    job_cap = budget_cu if budget_cu is not None else float(b["max_job_cu"])
    if per_job > job_cap + 1e-9:
        c.violations.append(f"estimated {per_job:.1f} CU per job > cap {job_cap:g} CU "
                            "(lower --max-hours, pick a cheaper accelerator, or raise --budget-cu)")
    if usage is None:
        try:
            # Always fresh: concurrency and reserve decisions must not use a stale sample.
            usage = balance(account, max_age_s=0)
        except colabcli.ColabError as e:
            c.violations.append(f"cannot read provider balance for {account}: {e}")
            c.ok = False
            return c, est, rate
    c.facts.append(f"{account}: balance {usage.balance:.2f} CU, burning {usage.rate_hourly:.2f} CU/h, "
                   f"{usage.assignments} active runtime(s) [provider-reported]")

    # Account for active in-flight reservations on this account (prevents concurrent budget/slot races).
    res = queue_mgr.reserved_summary(account, exclude_job_id=exclude_job_id)
    reserved_cu = float(res["cu"])
    pending_slots = int(res["pending_slots"])
    if reserved_cu > 0 or pending_slots > 0:
        c.facts.append(
            f"{account}: {res['slots']} reserved slot(s) ({pending_slots} pending), "
            f"{reserved_cu:.1f} CU reserved by in-flight jobs [local reservations]"
        )

    reserve = float(b["reserve_cu"])
    if usage.balance <= 0:
        c.violations.append(f"{account} has no compute units; Colab would revert to free-tier rules")
    elif usage.balance - reserved_cu - est < reserve - 1e-9:
        if reserved_cu > 0:
            c.violations.append(
                f"balance {usage.balance:.1f} - reserved {reserved_cu:.1f} - estimate {est:.1f} "
                f"would drop below the reserve of {reserve:g} CU"
            )
        else:
            c.violations.append(
                f"balance {usage.balance:.1f} - estimate {est:.1f} would drop below the reserve of {reserve:g} CU"
            )

    max_conc = int(b["max_concurrent_per_account"])
    existing_slots = max(0, usage.assignments - 1) if adopting_existing else usage.assignments
    eff_assignments = existing_slots + pending_slots
    if eff_assignments + jobs > max_conc:
        c.violations.append(
            f"{eff_assignments} runtime(s) already active on {account}; limit is {max_conc} "
            "(budget.max_concurrent_per_account)"
        )

    glob_cap = int(config.scheduling().get("global_max_concurrent", 0) or 0)
    if glob_cap > 0:
        all_res = queue_mgr.reserved_summary(None, exclude_job_id=exclude_job_id)
        if all_res["slots"] + jobs > glob_cap:
            c.violations.append(
                f"global concurrency limit reached ({all_res['slots']}/{glob_cap} active/reserved across accounts)"
            )

    month_cap = float(b.get("account_monthly_cap") or (b.get("monthly_cu") or {}).get(account, 0) or 0)
    if month_cap:
        used = ledger.estimated_month_cu(account)
        c.facts.append(f"{account}: ~{used:.1f} CU used this month [local estimate], cap {month_cap:g}")
        if used + reserved_cu + est > month_cap + 1e-9:
            c.violations.append(f"monthly cap for {account} ({month_cap:g} CU) would be exceeded "
                                f"(~{used:.1f} used + {est:.1f} planned)")
    try:
        info = colabcli.eligibility(account)
    except Exception:
        info = None
    ok = colabcli.accelerator_eligible(info, acc)
    if ok is False:
        c.violations.append(f"{acc} is not eligible for {account} (provider-reported ineligible "
                            f"accelerators: {', '.join(info.get('ineligibleGpus', []) + info.get('ineligibleTpus', []))})")
    elif ok is None:
        c.warnings.append(f"accelerator eligibility for {account} unknown (provider record unavailable)")
    else:
        c.facts.append(f"{acc} is eligible for {account} [provider-reported]")
    if "seed" in rate.source:
        c.warnings.append(f"no observed burn rate for {rate.accelerator} yet; rcx measures it right "
                          "after provisioning and aborts if the real rate breaks the budget")
    c.ok = not c.violations
    return c, est, rate


def summary(*, include_disabled: bool = True) -> list[dict]:
    rows = []
    for name, acct in config.accounts(include_disabled=include_disabled).items():
        last = ledger.last_usage(name)
        month = ledger.estimated_month_cu(name)
        eff = config.effective_budget(name)
        res = queue_mgr.reserved_summary(name)
        rows.append({
            "account": name,
            "role": acct.role,
            "enabled": acct.enabled,
            "provider": acct.provider,
            "balance": None if not last else last["balance"],
            "rate": None if not last else last["rate_hourly"],
            "sampled": None if not last else last["ts"],
            "month_est": month,
            "monthly_cap": eff.get("account_monthly_cap") or None,
            "reserve_cu": eff["reserve_cu"],
            "max_concurrent": eff["max_concurrent_per_account"],
            "reserved_cu": res["cu"],
            "reserved_slots": res["slots"],
            "allocation": acct.monthly_allocation_cu or None,
            "renewal_day": acct.renewal_day or None,
            "inferred_deposits": inferred_deposits(name),
        })
    return rows


def inferred_deposits(account: str, min_jump: float = 20.0) -> list[tuple[float, float]]:
    """Balance jumps upward in the provider samples -> likely monthly deposits (inferred)."""
    hist = ledger.usage_history(account, since=time.time() - 120 * 86400)
    out = []
    for prev, cur in zip(hist, hist[1:]):
        if cur["balance"] - prev["balance"] >= min_jump:
            out.append((cur["ts"], cur["balance"] - prev["balance"]))
    return out
