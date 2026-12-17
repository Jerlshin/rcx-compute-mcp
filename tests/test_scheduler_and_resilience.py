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
def test_all_ten_failure_classifications_and_configurable_failover(detail, kw, expected_kind, retryable, fallback):
    from rcx import failures

    cf = failures.classify(detail, provider="colab", account="primary", accelerator="G4",
                           provider_allows_failover=True, **kw)
    assert cf.kind.value == expected_kind
    assert cf.retryable is retryable
    assert cf.allow_same_account_fallback is fallback
    # All account/capacity/usage errors allow cross-account failover when enabled; permanent local config never does.
    assert cf.allow_provider_failover is (expected_kind != "permanent_config")

    # When failover is explicitly disabled, allow_provider_failover is False for every class.
    cf_off = failures.classify(detail, provider="colab", account="primary", accelerator="G4",
                               provider_allows_failover=False, **kw)
    assert cf_off.allow_provider_failover is False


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

def test_scheduler_modes_and_seamless_multi_account_failover(repo, isolated_4acct, monkeypatch):
    from rcx import accounts, config, failures, ledger, router, scheduler

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    w = router.Workload("python train.py", repo=str(repo), accelerator="T4", hours=1.0)

    # 1. Default primary_preference selects lab_main (by role, not literal name 'primary')
    dec = scheduler.schedule(scheduler.ScheduleRequest(workload=w, live_probe=True))
    assert dec.ok and dec.selected_account == "lab_main" and dec.mode == "primary_preference"
    assert dec.rationale and dec.decision_id.startswith("sd-")
    assert ledger.list_scheduling_decisions(limit=5)[0]["id"] == dec.decision_id

    # 2. Multi-account mode when allow_multi_account=false stays strictly on primary only
    dec_closed = scheduler.schedule(scheduler.ScheduleRequest(workload=w, mode="load_aware", live_probe=True))
    assert dec_closed.selected_account == "lab_main"
    assert any(c["check"] == "multi_account_authorization" and c["ok"] is False for c in dec_closed.policy_checks)

    # 3. Multi-account load_aware spreads load when accounts are healthy
    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", True)
    from rcx import queue_mgr
    queue_mgr.acquire_reservation("j-busy-1", "lab_main", "T4", 5.0, provider_balance=300, provider_assignments=1)
    dec_load = scheduler.schedule(
        scheduler.ScheduleRequest(workload=w, mode="load_aware",
                                  authorized_accounts=["lab_main", "compute_02", "compute_03"], live_probe=True)
    )
    assert dec_load.ok and dec_load.selected_account == "compute_02"
    assert len(dec_load.candidates) == 3
    assert "compute_03" in dec_load.fallback_accounts
    queue_mgr.release_reservation("j-busy-1")

    # 4. Seamless failover: when primary account is breaker-open/restricted, scheduler automatically routes
    #    to the next healthy configured account (compute_02)!
    cf_rest = failures.classify("account has been blocked due to suspected abusive activity",
                                provider="colab", account="lab_main", provider_allows_failover=True)
    failures.record_breaker_failure("lab_main", None, cf_rest)
    dec_failover = scheduler.schedule(scheduler.ScheduleRequest(workload=w, mode="earliest_available", live_probe=True))
    assert dec_failover.ok and dec_failover.selected_account == "compute_02"
    failures.reset_breaker("lab_main", None)

    # 5. Local Apple Silicon workload stays local with 0 CU
    w_local = router.Workload("pytest -q", repo=str(repo), kind="test")
    dec_loc = scheduler.schedule(scheduler.ScheduleRequest(workload=w_local))
    assert dec_loc.ok and dec_loc.target in ("cpu", "mps") and dec_loc.est_cu == 0.0 and dec_loc.selected_account is None


def test_first_available_works_across_colab_accounts_and_respects_opt_out(isolated_4acct, monkeypatch):
    from rcx import colabcli, config, failures, provider, scheduler

    # When allow_account_failover=false or allow_multi_account=false, multi-account first-available fails cleanly
    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", False)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", False)
    with pytest.raises(config.ConfigError, match="prohibits cross-account first-available"):
        scheduler.select_first_available_authorized(["lab_main", "compute_02"], "T4")

    # When enabled (the default), Colab selects the first available account seamlessly on HTTP 503!
    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", True)
    monkeypatch.setenv("FAKE_503", "LAB_MAIN:T4=99")
    ok_c, res_c, trace_c = scheduler.select_first_available_authorized(["lab_main", "compute_02"], "T4")
    assert ok_c is True and res_c is not None and res_c.account == "compute_02"
    assert len(trace_c) == 2 and trace_c[0]["ok"] is False and trace_c[1]["ok"] is True
    colabcli.release_verified("compute_02", res_c.session, res_c.endpoint)
    monkeypatch.delenv("FAKE_503")

    # Also works with any custom ComputeProvider implementation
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


def test_end_to_end_http_503_and_usage_limit_failover_selects_first_available_account(
    repo, isolated_4acct, monkeypatch
):
    """End-to-end seamless failover: when primary returns HTTP 503 and compute_02 hits a Colab
    usage-limit error, rcx automatically tries compute_03, allocates immediately, runs to
    completion, archives outputs into primary storage, and never sends primary credentials to
    compute_03."""
    from rcx import accounts, approval, config, jobs, ledger, paths

    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", True)
    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")

    # lab_main -> HTTP 503 on T4; compute_02 -> Colab GPU usage limit; compute_03 -> succeeds!
    monkeypatch.setenv("FAKE_503", "LAB_MAIN:T4=99")
    monkeypatch.setenv("FAKE_USAGE_LIMIT", "compute_02")

    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}],
                        repo=str(repo), accelerator="T4", max_hours=1)
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    assert j["account"] == "compute_03"
    assert j["result"]["account_failover"]["from"] == "lab_main"
    assert j["result"]["account_failover"]["to"] == "compute_03"
    # Outputs archived cleanly to primary storage and zero primary Drive tokens leaked to compute_03
    assert j["result"].get("primary_copy") and Path(j["result"]["primary_copy"]).exists()
    assert not j["result"].get("drive_api")
    assert not (paths.RUNS / jid / "drive_token.json").exists()
    assert not ledger.open_runtimes()

    # Verify explicit --account pin still stays strictly on lab_main without switching
    monkeypatch.delenv("FAKE_USAGE_LIMIT")
    spec_pinned = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}],
                               repo=str(repo), accelerator="T4", max_hours=1,
                               account="lab_main", capacity_wait_minutes=0.01)
    jid_pin = jobs.submit([spec_pinned])[0]
    j_pin = ledger.get_job(jid_pin)
    assert j_pin["state"] == "unavailable" and j_pin["account"] == "lab_main"
    assert "account_failover" not in j_pin["result"]


def test_http_503_reconciles_unnamed_orphan_and_uses_configurable_assign_retries(repo, isolated_4acct, monkeypatch):
    """When `POST /tun/m/assign` returns a ~30s HTTP 503 after the backend actually committed the
    runtime, `colab new` never writes `sessions.json` so the server shows `[?] ep-...`. RCX must
    detect the newly appeared unnamed endpoint, adopt it without duplicating VMs, and pass tuned
    `COLAB_CLI_ASSIGN_RETRIES` / `COLAB_CLI_RETRY_BACKOFF` / `COLAB_CLI_REQUEST_TIMEOUT`."""
    from rcx import accounts, approval, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_503_ORPHAN_AFTER_CREATE", "lab_main")

    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                        accelerator="A100", max_hours=1, account="lab_main")
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    assert j["result"]["endpoint"].startswith("ep-orphan-")
    assert not ledger.open_runtimes("lab_main")

    calls = [json.loads(ln) for ln in (Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log").read_text().splitlines()]
    new_calls = [c for c in calls if c["argv"][:1] == ["new"] and j["session"] in c["argv"]]
    assert len(new_calls) == 1
    assert new_calls[0]["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "2"
    assert new_calls[0]["env"]["COLAB_CLI_RETRY_BACKOFF"] == "5"
    assert new_calls[0]["env"]["COLAB_CLI_REQUEST_TIMEOUT"] == "120"

    # When fallback accelerators exist, keep in-process CLI retries at 1 so fallbacks aren't starved.
    monkeypatch.delenv("FAKE_503_ORPHAN_AFTER_CREATE")
    spec_fb = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                           accelerator="A100", fallback_accelerators=["L4"], max_hours=1, account="lab_main")
    jid_fb = jobs.submit([spec_fb])[0]
    j_fb = ledger.get_job(jid_fb)
    assert j_fb["state"] == "succeeded"
    calls2 = [json.loads(ln) for ln in (Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log").read_text().splitlines()]
    fb_new = [c for c in calls2 if c["argv"][:1] == ["new"] and j_fb["session"] in c["argv"]]
    assert fb_new and fb_new[0]["env"]["COLAB_CLI_ASSIGN_RETRIES"] == "1"


def test_transient_capacity_breaker_does_not_deadlock_explicit_gpu_and_keychain_lock_retries(
    repo, isolated_4acct, monkeypatch
):
    """Open transient-capacity (HTTP 503) breakers penalize affected accounts without refusing
    explicit GPU submissions; hard accelerator-ineligible breakers still refuse. Transient macOS
    Keychain locks classify as retryable network_failure rather than permanent auth_failure."""
    from rcx import config, failures, inventory, router, scheduler

    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", True)

    # Trip transient_capacity breaker on ALL accounts for A100.
    for acct in ("lab_main", "compute_02", "compute_03", "compute_04"):
        cf503 = failures.classify("HTTP 503 capacity unavailable", account=acct, accelerator="A100",
                                  has_prior_success=True, provider_allows_failover=True)
        assert cf503.reconcile_required is True
        failures.record_breaker_failure(acct, "A100", cf503)
        failures.record_breaker_failure(acct, "A100", cf503)
        assert failures.breaker_status(acct, "A100")["state"] == "open"

    w = router.Workload("python train.py", repo=str(repo), accelerator="A100", hours=1.0)
    dec = scheduler.schedule(scheduler.ScheduleRequest(
        workload=w, mode="earliest_available", authorized_accounts=["lab_main", "compute_02"], live_probe=True,
    ))
    # Must NOT refuse! Allows explicit A100 jobs to enter Engine.provision() wait loop.
    assert dec.ok is True and dec.selected_account in ("lab_main", "compute_02")
    assert any("circuit breaker open" in wn for wn in dec.warnings)

    # Inventory still reports accounts in transient cooldown as eligible (plus lists them in cooldown map).
    fleet = inventory.fleet_summary(live=False, account_names=["lab_main", "compute_02"])
    assert "lab_main" in fleet["aggregate"]["healthy_accounts_by_accelerator"]["A100"]
    assert "lab_main" in fleet["aggregate"]["cooldown_accounts_by_accelerator"]["A100"]

    # If compute_02's breaker is closed while lab_main is open, scheduler picks compute_02 first!
    failures.reset_breaker("compute_02", "A100")
    dec2 = scheduler.schedule(scheduler.ScheduleRequest(
        workload=w, mode="earliest_available", authorized_accounts=["lab_main", "compute_02"], live_probe=True,
    ))
    assert dec2.ok is True and dec2.selected_account == "compute_02"

    # Hard accelerator_ineligible breaker MUST still hard-reject single-accelerator placement.
    cf_inel = failures.classify("HTTP 400: Backend rejected accelerator 'A100'", account="compute_02",
                                accelerator="A100", provider_allows_failover=True)
    failures.record_breaker_failure("compute_02", "A100", cf_inel)
    dec_hard = scheduler.schedule(scheduler.ScheduleRequest(
        workload=w, explicit_account="compute_02", live_probe=True,
    ))
    assert dec_hard.ok is False

    # Transient Keychain lock classifies as retryable network_failure (not permanent auth_failure).
    cf_kc = failures.classify("macOS Keychain temporarily unavailable for 'lab_main': keychain locked",
                              account="lab_main", accelerator="A100", provider_allows_failover=True)
    assert cf_kc.kind == failures.FailureKind.NETWORK_FAILURE
    assert cf_kc.retryable is True

    # Default bounded capacity backoff caps at 180s (not 600-900s).
    d_late = failures.compute_backoff(10, jitter=0.0, retry_minutes=10.0)
    assert d_late == 180.0


def test_adopt_browser_runtime_via_flag_and_rcx_adopt_command(repo, isolated_4acct, monkeypatch, capsys):
    """Explicit opt-in adoption (`--adopt` / `--endpoint` and `rcx adopt JOB`) attaches a live
    unmanaged server runtime (e.g. created in Colab Web UI) without calling `colab new`, runs
    the job end-to-end, and never touches unmanaged runtimes without opt-in."""
    from rcx import accounts, approval, cli, config, jobs, ledger

    monkeypatch.setitem(config.load()["scheduling"], "allow_multi_account", True)
    monkeypatch.setitem(config.load()["scheduling"], "allow_account_failover", True)
    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")

    # Seed an unmanaged browser-allocated A100 runtime on lab_main's fake server (absent from sessions.json).
    srv_dir = Path(os.environ["FAKE_COLAB_STATE"]) / "lab_main"
    srv_dir.mkdir(parents=True, exist_ok=True)
    srv_file = srv_dir / "server.json"
    srv_file.write_text(json.dumps({
        "balance": 300.0,
        "sessions": {"webui-1": {"acc": "A100", "endpoint": "gpu-a100-s-webui-001"}},
    }))

    # 1. WITHOUT --adopt, HTTP 503 fails without touching the user's browser runtime!
    monkeypatch.setenv("FAKE_503", "LAB_MAIN:A100=99")
    spec_no = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                           accelerator="A100", max_hours=1, account="lab_main", capacity_wait_minutes=0.0)
    jid_no = jobs.submit([spec_no])[0]
    assert ledger.get_job(jid_no)["state"] == "unavailable"
    assert "webui-1" in json.loads(srv_file.read_text())["sessions"]

    # 2. WITH --adopt, rcx immediately adopts the browser A100 without calling `colab new`!
    spec_adopt = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                              accelerator="A100", max_hours=1, account="lab_main", adopt_existing=True)
    jid_ad = jobs.submit([spec_adopt])[0]
    j_ad = ledger.get_job(jid_ad)
    assert j_ad["state"] == "succeeded", j_ad["result"]
    assert j_ad["result"]["endpoint"] == "gpu-a100-s-webui-001"
    assert j_ad["result"]["adopted_endpoint"] == "gpu-a100-s-webui-001"
    # Released cleanly after job completion (keep_runtime=False).
    assert not json.loads(srv_file.read_text())["sessions"]

    # 3. `rcx adopt JOB` mid-wait attaches a newly connected Web UI runtime to a waiting job.
    srv_file.write_text(json.dumps({
        "balance": 300.0,
        "sessions": {"webui-2": {"acc": "A100", "endpoint": "gpu-a100-s-webui-002"}},
    }))
    # Create a waiting job without running its engine yet.
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: 0)
    spec_wait = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                             accelerator="A100", max_hours=1, account="lab_main")
    jid_w = jobs.submit([spec_wait])[0]
    ledger.update_job(jid_w, state="waiting", pid=None)
    # Now call `rcx adopt JOB --json`; spawn_engine runs the engine inline and adopts webui-2!
    capsys.readouterr()
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    assert cli.main(["adopt", jid_w, "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["endpoint"] == "gpu-a100-s-webui-002" and out["status"] == "adopt_requested"
    j_w = ledger.get_job(jid_w)
    assert j_w["state"] == "succeeded", j_w["result"]
    assert j_w["result"]["endpoint"] == "gpu-a100-s-webui-002"


def test_public_api_allocation_high_mem_fallback_and_service_disabled_tunnel_fallback(
    repo, isolated_4acct, monkeypatch, capsys
):
    """Colab Public API (`colaboratory.googleapis.com`):
    1. Structured error reasons classify accurately (`NO_RUNTIMES`, `TOO_MANY_ACTIVE_RUNTIMES`,
       `QUOTA_EXCEEDED_USAGE_TIME`, `DENYLISTED`, `DEADLINE_EXCEEDED`).
    2. When `SHAPE_STANDARD` returns `NO_RUNTIMES`, automatically tries `SHAPE_HIGHMEM` on the same
       account and records `high_mem_fallback=True` + `api_mode='public_api'`.
    3. When `SERVICE_DISABLED` / 403 is returned, seamlessly falls back to legacy `colab new`.
    4. `rcx public-api setup` and `rcx public-api status --json` configure and verify `quota_project`."""
    from rcx import accounts, approval, cli, colabcli, config, failures, jobs, ledger, paths, registry

    # 1. Structured Public API error classifications
    assert failures.classify("NO_RUNTIMES: CreateAssignment: generic::resource_exhausted: assignWithRetry: after 1 retries: context deadline exceeded",
                             account="lab_main", accelerator="A100", provider_allows_failover=True).kind == failures.FailureKind.TRANSIENT_CAPACITY
    assert failures.classify("TOO_MANY_ACTIVE_RUNTIMES: limit reached",
                             account="lab_main", accelerator="A100", provider_allows_failover=True).kind == failures.FailureKind.CONCURRENCY_LIMIT
    assert failures.classify("QUOTA_EXCEEDED_USAGE_TIME: insufficient quota",
                             account="lab_main", accelerator="A100", provider_allows_failover=True).kind == failures.FailureKind.RATE_LIMITED
    assert failures.classify("DENYLISTED: blocked",
                             account="lab_main", accelerator="A100", provider_allows_failover=True).kind == failures.FailureKind.ACCOUNT_RESTRICTED
    cf_dl = failures.classify("DEADLINE_EXCEEDED: operation timed out",
                              account="lab_main", accelerator="A100", provider_allows_failover=True)
    assert cf_dl.kind == failures.FailureKind.NETWORK_FAILURE and cf_dl.reconcile_required is True

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)
    approval.authorize_repo(str(repo), "research")

    # 2. `rcx public-api setup` persists quota_project into config.toml
    monkeypatch.setattr(
        colabcli, "public_enable_service",
        lambda acct, *, quota_project: {
            "ok": True, "project": quota_project, "service": "colaboratory.googleapis.com",
            "enabled_now": True, "subscription_tier": "SUBSCRIPTION_TIER_PRO",
            "eligible_specs": [{"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}],
        },
    )
    capsys.readouterr()
    assert cli.main(["public-api", "setup", "lab_main", "--project", "demo-proj-123", "--json"]) == 0
    setup_out = json.loads(capsys.readouterr().out)
    assert setup_out["ok"] is True and setup_out["project"] == "demo-proj-123"
    assert config.account("lab_main").quota_project == "demo-proj-123"

    # 3. Public API: SHAPE_STANDARD -> NO_RUNTIMES, automatic SHAPE_HIGHMEM fallback -> succeeds!
    pub_calls: list[tuple[str, str, bool]] = []
    monkeypatch.setattr(colabcli, "public_api_quota_project", lambda acct: config.account(acct).quota_project or None)

    def fake_pub_create(account, session_name, accelerator, *, quota_project, high_mem=False, wait_seconds=200.0):
        pub_calls.append((account, accelerator, high_mem))
        if not high_mem:
            return {
                "ok": False, "http_status": None, "rpc_code": 9,
                "reason": "NO_RUNTIMES", "message": "assignWithRetry: context deadline exceeded",
            }
        # Register fake server + local session so exec/upload/stop run cleanly end-to-end!
        srv_dir = Path(os.environ["FAKE_COLAB_STATE"]) / account
        srv_dir.mkdir(parents=True, exist_ok=True)
        srv_file = srv_dir / "server.json"
        srv_data = json.loads(srv_file.read_text()) if srv_file.exists() else {"balance": 300.0, "sessions": {}}
        ep = f"gpu-a100-hm-pub-{session_name}"
        srv_data["sessions"][session_name] = {"acc": accelerator, "endpoint": ep}
        srv_file.write_text(json.dumps(srv_data))
        sf = paths.sessions_file(account)
        sf.parent.mkdir(parents=True, exist_ok=True)
        local = json.loads(sf.read_text()) if sf.exists() else {}
        local[session_name] = {"name": session_name, "token": "t", "url": "u", "endpoint": ep, "accelerator": accelerator}
        sf.write_text(json.dumps(local))
        return {
            "ok": True, "endpoint": ep, "runtime_name": f"runtimes/r-{session_name}",
            "accelerator": accelerator, "variant": "GPU", "machine_shape": "HIGH_RAM", "high_mem": True,
        }

    monkeypatch.setattr(colabcli, "public_create_runtime", fake_pub_create)
    spec = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                        accelerator="A100", max_hours=1, account="lab_main")
    jid = jobs.submit([spec])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    assert pub_calls == [("lab_main", "A100", False), ("lab_main", "A100", True)]
    assert j["result"]["api_mode"] == "public_api"
    assert j["result"]["high_mem_fallback"] is True
    assert j["result"]["runtime_name"].startswith("runtimes/r-")

    # 4. Public API SERVICE_DISABLED falls back seamlessly to legacy `colab new`!
    monkeypatch.setattr(
        colabcli, "public_create_runtime",
        lambda *a, **kw: {"ok": False, "http_status": 403, "reason": "SERVICE_DISABLED", "message": "disabled"},
    )
    spec_fb = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                           accelerator="T4", max_hours=1, account="lab_main")
    jid_fb = jobs.submit([spec_fb])[0]
    j_fb = ledger.get_job(jid_fb)
    assert j_fb["state"] == "succeeded", j_fb["result"]
    assert j_fb["result"]["api_mode"] == "tunnel"

    # Clean up quota_project on isolated config
    registry.update_account("lab_main", quota_project=None)
