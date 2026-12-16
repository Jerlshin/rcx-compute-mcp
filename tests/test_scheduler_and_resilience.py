"""Tests for 10-class failure classification, backoff+jitter, circuit breakers,
TTL availability cache, timeout reconciliation, provider-agnostic scheduling,
and strict Google Colab anti-circumvention invariants."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import pytest


@pytest.fixture
def isolated_4acct(monkeypatch, tmp_path):
    """4-account isolated config: lab_main (primary) + compute_02, compute_03, compute_04."""
    from rcx import config, failures, paths

    cfg_file = tmp_path / "config.toml"
    orig_cfg = paths.CONFIG
    mount = tmp_path / "drive"
    mount.mkdir()
    cfg_file.write_text(f"""
schema = 2
[defaults]
account = "lab_main"
[scheduling]
mode = "primary_preference"
allow_multi_account = false
[accounts.lab_main]
email = "main@example.com"
role = "primary"
enabled = true
priority = 10
drive_root = "ResearchCompute"
local_drive_mount = "{mount}"
[accounts.compute_02]
email = "c2@example.com"
role = "secondary"
enabled = true
priority = 20
[accounts.compute_03]
email = "c3@example.com"
role = "secondary"
enabled = true
priority = 30
[accounts.compute_04]
email = "c4@example.com"
role = "secondary"
enabled = true
priority = 40
[budget]
reserve_cu = 10
max_job_cu = 40
max_job_hours = 6
max_concurrent_per_account = 2
checkpoint_sync_minutes = 0.02
[approval]
mode = "ask"
[capacity]
wait_minutes = 0.04
retry_minutes = 0.005
[resilience]
circuit_breaker_threshold = 2
circuit_breaker_cooldown_seconds = 60
ambiguous_503_max_retries = 2
""")
    for a, em, bal in (
        ("LAB_MAIN", "main@example.com", "300"),
        ("COMPUTE_02", "c2@example.com", "200"),
        ("COMPUTE_03", "c3@example.com", "150"),
        ("COMPUTE_04", "c4@example.com", "100"),
    ):
        monkeypatch.setenv(f"FAKE_EMAIL_{a}", em)
        monkeypatch.setenv(f"FAKE_BALANCE_{a}", bal)
    monkeypatch.setattr(paths, "CONFIG", cfg_file)
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "ledger.sqlite")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(tmp_path / "fake"))
    config.reload()
    for a in ("lab_main", "compute_02", "compute_03", "compute_04"):
        failures.reset_breaker(a, None)
        for acc in ("T4", "L4", "A100", "G4", "H100"):
            failures.reset_breaker(a, acc)
    yield cfg_file
    monkeypatch.setattr(paths, "CONFIG", orig_cfg)
    config.reload()


# ----------------------------------------- 1. All 10 failure classes ----

@pytest.mark.parametrize("detail,kw,expected_kind,retryable,fallback", [
    ("Backend returned HTTP 503 while allocating G4. Capacity for this runtime may be temporarily unavailable.",
     {"has_prior_success": True}, "transient_capacity", True, True),
    ("Backend returned HTTP 503 while allocating G4. If this is a newly entitled or first-time Colab account, open https://colab.research.google.com/ to accept the Colab Terms of Service.",
     {"has_prior_success": False}, "ambiguous_provider", True, True),
    ("HTTP 401: To authorize colab-cli, please visit...", {}, "auth_failure", False, False),
    ("primary has no compute units; Colab would revert to free-tier rules", {}, "insufficient_cu", False, False),
    ("HTTP 400: Backend rejected accelerator 'H100'. You may not have quota or entitlement for this accelerator.",
     {}, "accelerator_ineligible", False, True),
    ("HTTP 403: This account has been blocked from accessing Colab runtimes due to suspected abusive activity.",
     {}, "account_restricted", False, False),
    ("HTTP 429: Too many requests / rate limit exceeded", {}, "rate_limited", True, False),
    ("HTTP 412: Allocation refused (precondition failed)", {"active_assignments": 2, "max_concurrent": 2},
     "concurrency_limit", True, False),
    ("Allocation request for L4 timed out (ReadTimeout).", {}, "network_failure", True, False),
    ("unknown account 'ghost' in config", {}, "permanent_config", False, False),
])
def test_all_ten_failure_classifications_and_colab_never_fails_over(detail, kw, expected_kind, retryable, fallback):
    from rcx import failures

    cf = failures.classify(detail, provider="colab", account="primary", accelerator="G4",
                           provider_allows_failover=True, **kw)
    assert cf.kind.value == expected_kind
    assert cf.retryable is retryable
    assert cf.allow_same_account_fallback is fallback
    # Colab MUST NEVER permit cross-account failover even if caller passed provider_allows_failover=True!
    assert cf.allow_provider_failover is False


def test_backoff_jitter_and_circuit_breaker_and_ttl_cache():
    from rcx import failures

    rng = random.Random(42)
    d1 = failures.compute_backoff(1, base_s=10.0, max_s=100.0, jitter=0.25, retry_minutes=10.0, rng=rng)
    d2 = failures.compute_backoff(2, base_s=10.0, max_s=100.0, jitter=0.25, retry_minutes=10.0, rng=rng)
    d3 = failures.compute_backoff(3, base_s=10.0, max_s=100.0, jitter=0.25, retry_minutes=10.0, rng=rng)
    assert 7.5 <= d1 <= 12.5 and 15.0 <= d2 <= 25.0 and 30.0 <= d3 <= 50.0

    # Circuit breaker transitions: closed -> open -> half_open -> closed
    t0 = 1_700_000_000.0
    failures.reset_breaker("primary", "G4")
    cf = failures.classify("HTTP 503 capacity unavailable", account="primary", accelerator="G4", has_prior_success=True)
    st1 = failures.record_breaker_failure("primary", "G4", cf, now_ts=t0)
    assert st1["failure_count"] == 1
    failures.record_breaker_failure("primary", "G4", cf, now_ts=t0 + 1)
    st3 = failures.record_breaker_failure("primary", "G4", cf, now_ts=t0 + 2)
    assert st3["state"] == "open"
    in_cool, _ = failures.is_in_cooldown("primary", "G4", now_ts=t0 + 10)
    assert in_cool is True
    # After cooldown elapses -> half_open
    st_half = failures.breaker_status("primary", "G4", now_ts=t0 + 10_000)
    assert st_half["state"] == "half_open"
    # Success resets to closed
    failures.record_breaker_success("primary", "G4")
    assert failures.breaker_status("primary", "G4")["state"] == "closed"

    # TTL availability cache
    failures.cache_availability("primary", "L4", status="unavailable", failure_kind="transient_capacity",
                                detail="503", ttl_s=60.0, now_ts=t0)
    assert failures.cached_availability("primary", "L4", now_ts=t0 + 30)["status"] == "unavailable"
    assert failures.cached_availability("primary", "L4", now_ts=t0 + 61) is None


# ----------------------------- 2. Engine fault classification & recovery ----

def test_restricted_and_auth_failures_fail_fast_without_retrying_or_switching(repo, isolated_4acct, monkeypatch):
    from rcx import accounts, approval, failures, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")

    # 1. Account restricted -> immediate refusal, account breaker tripped, zero retries
    monkeypatch.setenv("FAKE_RESTRICTED", "compute_02")
    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                        accelerator="T4", max_hours=1, account="compute_02")
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "refused"
    assert j["result"]["failure_classification"]["kind"] == "account_restricted"
    assert failures.breaker_status("compute_02", None)["state"] == "open"
    monkeypatch.delenv("FAKE_RESTRICTED")
    failures.reset_breaker("compute_02", None)

    # 2. Auth failure -> immediate refusal, actionable login hint
    monkeypatch.setenv("FAKE_AUTH_FAIL", "compute_03")
    spec2 = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                         accelerator="T4", max_hours=1, account="compute_03")
    jid2 = jobs.submit([spec2])[0]
    j2 = ledger.get_job(jid2)
    assert j2["state"] == "refused"
    assert j2["result"]["failure_classification"]["kind"] == "auth_failure"
    assert "rcx auth login compute_03" in j2["result"]["failure_classification"]["action_hint"]
    monkeypatch.delenv("FAKE_AUTH_FAIL")
    failures.reset_breaker("compute_03", None)


def test_ambiguous_503_bounds_retries_and_emits_tos_hint(repo, isolated_4acct, monkeypatch):
    from rcx import accounts, approval, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_AMBIGUOUS_503", "compute_04")
    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                        accelerator="G4", max_hours=1, account="compute_04", capacity_wait_minutes=5.0)
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "unavailable"
    assert j["result"]["failure_classification"]["kind"] == "ambiguous_provider"
    # Bounded by ambiguous_503_max_retries=2 instead of waiting 5 minutes!
    assert j["result"]["ambiguous_attempts"] == 2
    assert "Terms of Service" in j["result"]["error"]


def test_timeout_during_assign_reconciles_existing_runtime_without_duplicate(repo, isolated_4acct, monkeypatch):
    from rcx import accounts, approval, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_TIMEOUT_AFTER_CREATE", "lab_main")
    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                        accelerator="T4", max_hours=1, account="lab_main")
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    # Reconciled the runtime that actually succeeded on the server before timeout!
    assert j["state"] == "succeeded", j["result"]
    assert not ledger.open_runtimes("lab_main")
    calls = [json.loads(ln) for ln in (Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log").read_text().splitlines()]
    new_calls = [c for c in calls if c["argv"][:1] == ["new"] and j["session"] in c["argv"]]
    assert len(new_calls) == 1  # NO duplicate allocation!


# ----------------------------- 3. Scheduler modes & provider abstraction ----

def test_scheduler_modes_and_colab_anti_circumvention_fail_closed(repo, isolated_4acct, monkeypatch):
    from rcx import accounts, config, failures, ledger, router, scheduler

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    w = router.Workload("python train.py", repo=str(repo), accelerator="T4", hours=1.0)

    # 1. Default primary_preference selects lab_main (by role, not literal name 'primary')
    dec = scheduler.schedule(scheduler.ScheduleRequest(workload=w, live_probe=True))
    assert dec.ok and dec.selected_account == "lab_main" and dec.mode == "primary_preference"
    assert dec.rationale and dec.decision_id.startswith("sd-")
    assert ledger.list_scheduling_decisions(limit=5)[0]["id"] == dec.decision_id

    # 2. Multi-account mode without allow_multi_account FAILS CLOSED to primary only!
    dec_closed = scheduler.schedule(scheduler.ScheduleRequest(workload=w, mode="load_aware", live_probe=True))
    assert dec_closed.selected_account == "lab_main"
    assert any(c["check"] == "multi_account_authorization" and c["ok"] is False for c in dec_closed.policy_checks)

    # 3. Explicitly authorized multi-account load_aware spreads load when accounts are healthy
    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    # Simulate lab_main has 1 active slot + recent jobs; compute_02 is idle
    from rcx import queue_mgr
    queue_mgr.acquire_reservation("j-busy-1", "lab_main", "T4", 5.0, provider_balance=300, provider_assignments=1)
    dec_load = scheduler.schedule(
        scheduler.ScheduleRequest(workload=w, mode="load_aware",
                                  authorized_accounts=["lab_main", "compute_02", "compute_03"], live_probe=True)
    )
    assert dec_load.ok and dec_load.selected_account == "compute_02"
    assert len(dec_load.candidates) == 3
    queue_mgr.release_reservation("j-busy-1")

    # 4. Colab anti-circumvention: when primary Colab account is restricted/breaker-open and no explicit --accounts
    #    override was given, scheduler FAILS CLOSED instead of silently routing around the limit!
    cf_rest = failures.classify("account has been blocked due to suspected abusive activity",
                                provider="colab", account="lab_main")
    failures.record_breaker_failure("lab_main", None, cf_rest)
    dec_guard = scheduler.schedule(scheduler.ScheduleRequest(workload=w, mode="earliest_available", live_probe=True))
    assert not dec_guard.ok
    assert any(c["check"] == "colab_anti_circumvention_guard" and c["ok"] is False for c in dec_guard.policy_checks)
    failures.reset_breaker("lab_main", None)

    # 5. Local Apple Silicon workload stays local with 0 CU
    w_local = router.Workload("pytest -q", repo=str(repo), kind="test")
    dec_loc = scheduler.schedule(scheduler.ScheduleRequest(workload=w_local))
    assert dec_loc.ok and dec_loc.target in ("cpu", "mps") and dec_loc.est_cu == 0.0 and dec_loc.selected_account is None


def test_provider_agnostic_first_available_prohibits_colab_but_supports_permissive_provider(isolated_4acct, monkeypatch):
    from rcx import colabcli, config, failures, provider, scheduler

    # Google Colab MUST fail closed on multi-account first-available selection!
    with pytest.raises(config.ConfigError, match="prohibits cross-account first-available"):
        scheduler.select_first_available_authorized(["lab_main", "compute_02"], "T4")

    # Register a simulated cloud provider whose policy explicitly permits first-available authorized placement
    class PermissiveClusterProvider(provider.ComputeProvider):
        def __init__(self):
            self.calls = []

        def capabilities(self):
            return provider.ProviderCapabilities(
                name="simcluster",
                supports_non_allocating_availability=True,
                supports_cross_account_failover=True,
                supports_first_available_authorized=True,
            )

        def probe_account(self, account, *, live=True, timeout=30.0):
            return provider.AccountProbe(account=account, provider="simcluster", enabled=True, signed_in=True,
                                         verified=True, balance=100.0, rate_hourly=0.0, assignments=0,
                                         eligible_accelerators=["T4"], health="healthy")

        def usage(self, account):
            return colabcli.Usage(100.0, 0.0, 0)

        def list_sessions(self, account):
            return []

        def allocate(self, account, session, accelerator, *, high_mem=False, timeout=900.0, **kw):
            self.calls.append((account, accelerator))
            if account == "compute_02":
                cf = failures.classify("capacity unavailable", provider="simcluster", account=account,
                                       accelerator=accelerator, provider_allows_failover=True)
                return provider.AllocationResult(ok=False, account=account, accelerator=accelerator,
                                                 session=session, failure=cf)
            return provider.AllocationResult(ok=True, account=account, accelerator=accelerator,
                                             session=session, endpoint=f"ep-{account}")

        def release_verified(self, account, session, endpoint):
            return {"verified": True}

    sim = PermissiveClusterProvider()
    provider.register_provider("simcluster", sim)
    try:
        from rcx import registry
        registry.update_account("compute_02", provider="simcluster")
        registry.update_account("compute_03", provider="simcluster")
        ok, res, trace = scheduler.select_first_available_authorized(["compute_02", "compute_03"], "T4")
        assert ok is True and res is not None and res.account == "compute_03"
        assert sim.calls == [("compute_02", "T4"), ("compute_03", "T4")]
        assert len(trace) == 2
    finally:
        provider.unregister_provider("simcluster")
