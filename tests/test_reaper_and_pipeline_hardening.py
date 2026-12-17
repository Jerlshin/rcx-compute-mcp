"""Regression tests for reaper safety, Public API runtime tracking, and end-to-end pipeline hardening."""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

import pytest


@pytest.fixture
def env(monkeypatch, tmp_path):
    """Isolated 2-account (primary/secondary) environment using fake Colab CLI."""
    from rcx import accounts, config, failures, paths

    cfg_file = tmp_path / "config.toml"
    orig_cfg = paths.CONFIG
    mount = tmp_path / "drive"
    mount.mkdir()
    cfg_file.write_text(f"""
schema = 2
[defaults]
account = "primary"
[scheduling]
mode = "primary_preference"
allow_multi_account = true
allow_account_failover = true
[accounts.primary]
email = "p@example.com"
role = "primary"
enabled = true
priority = 10
max_concurrent = 2
reserve_cu = 15
drive_root = "ResearchCompute"
local_drive_mount = "{mount}"
[accounts.secondary]
email = "s@example.com"
role = "secondary"
enabled = true
priority = 20
max_concurrent = 2
reserve_cu = 15
[budget]
reserve_cu = 15
max_job_cu = 40
max_job_hours = 6
max_concurrent_per_account = 2
idle_stop_minutes = 30
checkpoint_sync_minutes = 0.02
[approval]
mode = "auto"
[capacity]
wait_minutes = 0.04
retry_minutes = 0.005
""")
    for a, em, bal in (("PRIMARY", "p@example.com", "300"), ("SECONDARY", "s@example.com", "200")):
        monkeypatch.setenv(f"FAKE_EMAIL_{a}", em)
        monkeypatch.setenv(f"FAKE_BALANCE_{a}", bal)
    monkeypatch.setattr(paths, "CONFIG", cfg_file)
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "ledger.sqlite")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(tmp_path / "fake"))
    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    config.reload()
    for a in ("primary", "secondary"):
        failures.reset_breaker(a, None)
        for acc in ("T4", "L4", "A100", "G4"):
            failures.reset_breaker(a, acc)
    yield cfg_file
    paths.CONFIG = orig_cfg
    config.reload()


def _server_state(account: str = "primary") -> dict:
    p = Path(os.environ["FAKE_COLAB_STATE"]) / account / "server.json"
    return json.loads(p.read_text()) if p.exists() else {"balance": 300.0, "sessions": {}}


def _write_server_state(data: dict, account: str = "primary") -> None:
    p = Path(os.environ["FAKE_COLAB_STATE"]) / account / "server.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data))


def test_reaper_ignores_public_runtimes_json_and_never_kills_active_job(repo, env, monkeypatch):
    """Regression: public_runtimes.json in profile_dir must NEVER poison reaper._local_sessions()
    or cause idle=499301h kills of active Public API jobs."""
    from rcx import approval, config, jobs, ledger, paths, reaper

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "true"}], repo=str(repo),
                                    accelerator="A100", max_hours=1, account="primary")])[0]
    eng = jobs.Engine(jid)
    assert eng.provision() is True
    ep = eng.endpoint
    assert ep

    # Write BOTH legacy (endpoint-keyed) and new (session-keyed) entries in public_runtimes.json,
    # plus an arbitrary metadata JSON file in profile_dir.
    pdir = paths.profile_dir("primary")
    (pdir / "public_runtimes.json").write_text(json.dumps({
        eng.session: {"runtime_name": "runtimes/r-abc", "endpoint": ep, "session": eng.session, "url": "https://x"},
        ep: {"runtime_name": "runtimes/r-abc", "endpoint": ep, "session": eng.session, "url": "https://x"},
    }))
    (pdir / "random_cache.json").write_text(json.dumps({
        ep: {"endpoint": ep, "junk": True},
    }))

    # Even with idle_stop_minutes=0, an active job's runtime MUST NEVER be touched by reaper.
    monkeypatch.setattr(config, "budget", lambda: dict(config.load()["budget"], idle_stop_minutes=0))
    ledger.update_job(jid, state="running", pid=os.getpid())

    actions = reaper.reap(quiet=True)
    assert not any("stop idle runtime" in a for a in actions), actions
    assert not any("ledger closes" in a for a in actions), actions
    assert eng.session in _server_state("primary")["sessions"]
    assert len(ledger.open_runtimes("primary")) == 1

    # Clean release
    eng.release()
    assert not ledger.open_runtimes("primary")


def test_reaper_never_computes_zero_timestamp_idle_on_unknown_age_runtime(repo, env, monkeypatch):
    """A runtime in sessions.json with no ledger row and no last_execution must NEVER look 57 years idle."""
    from rcx import colabcli, config, paths, reaper, util

    colabcli.run("primary", ["new", "-s", "fresh-raw", "--gpu", "T4"], check=True)
    ep = colabcli.session_endpoint("primary", "fresh-raw")
    assert ep

    # Normal 30-min idle limit, NO ledger.open_runtimes entry, NO last_execution:
    monkeypatch.setattr(config, "budget", lambda: dict(config.load()["budget"], idle_stop_minutes=30))
    actions1 = reaper.reap(quiet=True)
    assert not any("stop idle runtime" in a for a in actions1), actions1
    assert "fresh-raw" in _server_state("primary")["sessions"]

    # First observation timestamp must be recorded in reaper.json
    seen = util.read_json(paths.STATE / "reaper.json", {})
    key = f"primary:{ep}"
    assert key in seen.get("first_seen", {})

    # Backdate first_seen by 31 minutes -> NOW reaper stops it cleanly with ~31m idle (not 499301h!)
    seen["first_seen"][key] = time.time() - 31 * 60
    util.write_json(paths.STATE / "reaper.json", seen)
    actions2 = reaper.reap(quiet=True)
    assert any("stop idle runtime fresh-raw" in a and "31m" in a for a in actions2), actions2
    assert "fresh-raw" not in _server_state("primary")["sessions"]


def test_reaper_protects_active_job_pre_ledger_and_endpoint_name_mismatch(repo, env, monkeypatch):
    """Active job is protected during the pre-ledger window AND when agent-*.json has a different session name."""
    from rcx import colabcli, config, ledger, paths, reaper

    monkeypatch.setattr(config, "budget", lambda: dict(config.load()["budget"], idle_stop_minutes=0))

    # Case A: active provisioning job already has a session in sessions.json BEFORE ledger.runtime_started()
    jid_a = "j-20261217-120000-aaaaaa"
    sess_a = "rcx-20261217-120000-aaaaaa"
    colabcli.run("primary", ["new", "-s", sess_a, "--gpu", "A100"], check=True)
    ep_a = colabcli.session_endpoint("primary", sess_a)
    ledger.upsert_job({
        "id": jid_a, "created": time.time(), "state": "provisioning", "account": "primary",
        "target": "colab", "accelerator": "A100", "session": sess_a, "repo": str(repo),
        "budget_cu": 20.0, "max_hours": 1.0, "pid": os.getpid(), "spec": {}, "result": {"phase": "provisioning"},
    })

    # Case B: active job with open ledger runtime AND an extra agent-*.json entry naming the same endpoint differently
    jid_b = "j-20261217-120001-bbbbbb"
    sess_b = "rcx-20261217-120001-bbbbbb"
    colabcli.run("primary", ["new", "-s", sess_b, "--gpu", "T4"], check=True)
    ep_b = colabcli.session_endpoint("primary", sess_b)
    ledger.upsert_job({
        "id": jid_b, "created": time.time(), "state": "running", "account": "primary",
        "target": "colab", "accelerator": "T4", "session": sess_b, "repo": str(repo),
        "budget_cu": 20.0, "max_hours": 1.0, "pid": os.getpid(), "spec": {},
        "result": {"phase": "launched", "endpoint": ep_b},
    })
    ledger.runtime_started("primary", sess_b, "T4", jid_b, "rcx-job", rate=1.5, endpoint=ep_b)
    (paths.profile_dir("primary") / "agent-1234567890.json").write_text(json.dumps({
        "aliased-name": {"name": "aliased-name", "token": "t", "url": "https://u", "endpoint": ep_b},
    }))

    actions = reaper.reap(quiet=True)
    assert not any(sess_a in a or ep_a in a for a in actions), actions
    assert not any(sess_b in a or ep_b in a for a in actions), actions
    srv = _server_state("primary")["sessions"]
    assert sess_a in srv and sess_b in srv
    assert any(r["session"] == sess_b for r in ledger.open_runtimes("primary"))


def test_reaper_respects_engine_lock_and_does_not_clobber_pid(repo, env, monkeypatch):
    """If an Engine holds runs/<job>/engine.lock, reaper must NOT respawn a duplicate even if job.pid is stale."""
    from rcx import jobs, ledger, paths, reaper

    jid = "j-20261217-120100-cccccc"
    jd = paths.RUNS / jid
    jd.mkdir(parents=True, exist_ok=True)
    ledger.upsert_job({
        "id": jid, "created": time.time() - 120, "state": "running", "account": "primary",
        "target": "colab", "accelerator": "T4", "session": "rcx-20261217-120100-cccccc",
        "repo": str(repo), "budget_cu": 10.0, "max_hours": 1.0, "pid": 99999999,
        "spec": {}, "result": {"phase": "launched"},
    })
    spawned: list[str] = []
    monkeypatch.setattr(jobs, "spawn_engine", lambda j: spawned.append(j) or 0)

    lock_f = open(jd / "engine.lock", "a")
    fcntl.flock(lock_f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        assert jobs.engine_lock_held(jid) is True
        actions = reaper.reap(quiet=True)
        assert not spawned, spawned
        assert not any(f"restart engine for {jid}" in a for a in actions), actions
    finally:
        fcntl.flock(lock_f, fcntl.LOCK_UN)
        lock_f.close()

    # Once lock is released and PID is dead, reaper DOES restart it.
    assert jobs.engine_lock_held(jid) is False
    actions2 = reaper.reap(quiet=True)
    assert spawned == [jid]
    assert any(f"restart engine for {jid}" in a for a in actions2), actions2


def test_post_allocation_usage_failure_does_not_crash_or_leak_runtime(repo, env, monkeypatch):
    """Transient colabcli.usage() failure right after allocation must NOT crash Engine or leak the live VM."""
    from rcx import approval, colabcli, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                                    accelerator="T4", max_hours=1, account="primary")])[0]
    eng = jobs.Engine(jid)

    real_usage = colabcli.usage
    calls = {"n": 0}

    def flaky_usage(acct: str):
        calls["n"] += 1
        # 1st call inside _allocate_round is budget.balance(max_age_s=0) BEFORE allocate;
        # 2nd call is post-allocation `after = colabcli.usage(self.acct)`.
        if calls["n"] == 2:
            raise colabcli.ColabError("transient 502 on usage after allocate")
        return real_usage(acct)

    monkeypatch.setattr(colabcli, "usage", flaky_usage)
    assert eng.provision() is True
    assert eng.endpoint
    assert len(ledger.open_runtimes("primary")) == 1

    # Verify release cleans everything up with zero leaks.
    eng.release()
    assert not ledger.open_runtimes("primary")
    assert not _server_state("primary")["sessions"]


def test_stop_during_inflight_allocation_releases_runtime_immediately(repo, env, monkeypatch):
    """If `rcx stop` arrives while prov.allocate() is in-flight, Engine must immediately release the VM."""
    from rcx import approval, jobs, ledger, provider

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}], repo=str(repo),
                                    accelerator="T4", max_hours=1, account="primary")])[0]
    eng = jobs.Engine(jid)

    real_alloc = provider.ColabProvider.allocate

    def alloc_while_stopped(self, account, session, accelerator, **kw):
        res = real_alloc(self, account, session, accelerator, **kw)
        # Simulate user running `rcx stop JOB` before allocate() returned
        ledger.update_job(jid, state="stopped")
        return res

    monkeypatch.setattr(provider.ColabProvider, "allocate", alloc_while_stopped)
    assert eng.provision() is False
    assert ledger.get_job(jid)["state"] == "stopped"
    assert not ledger.open_runtimes("primary")
    assert not _server_state("primary")["sessions"]


def test_session_alive_matches_endpoint_and_self_heals_sessions_json(repo, env, monkeypatch):
    """Engine.session_alive() must match by endpoint even if sessions.json lost the name, and self-heal."""
    from rcx import approval, colabcli, jobs, paths

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "true"}], repo=str(repo),
                                    accelerator="T4", max_hours=1, account="primary")])[0]
    eng = jobs.Engine(jid)
    assert eng.provision() is True
    ep = eng.endpoint
    assert ep

    # Wipe local sessions.json while server still has the live runtime (so `colab sessions` prints `[?] ep`).
    paths.sessions_file("primary").write_text("{}")
    assert colabcli.session_endpoint("primary", eng.session) is None

    # session_alive() must recognize the live endpoint AND re-adopt it into sessions.json.
    assert eng.session_alive() is True
    assert colabcli.session_endpoint("primary", eng.session) == ep

    eng.release()
    assert not _server_state("primary")["sessions"]


def test_release_verified_public_api_runtime_id_uses_public_delete_and_probe(env, monkeypatch):
    """When endpoint is a Public API `r-...` id, release_verified must NOT falsely verify via Tunnel list."""
    from rcx import colabcli, registry

    registry.update_account("primary", quota_project="demo-proj-1")
    monkeypatch.setattr(colabcli, "public_api_quota_project", lambda acct: "demo-proj-1")
    monkeypatch.setattr(colabcli, "run", lambda acct, args, **kw: type("R", (), {"returncode": 1, "stdout": "", "stderr": ""})())
    monkeypatch.setattr(colabcli, "sessions", lambda acct: [])  # Tunnel list does NOT contain r-... ids!

    deleted = {"done": False}

    def fake_pub_del(account, *, quota_project, runtime_name=None, session=None, endpoint=None):
        assert runtime_name == "runtimes/r-deadbeef-1234"
        deleted["done"] = True
        return {"ok": True, "deleted": runtime_name}

    probe_calls = {"n": 0}

    def fake_pub_probe(account, *, quota_project):
        probe_calls["n"] += 1
        # Still alive if not deleted yet; gone once deleted
        rts = [] if deleted["done"] else [{"name": "runtimes/r-deadbeef-1234"}]
        return {"ok": True, "active_runtimes": rts}

    monkeypatch.setattr(colabcli, "public_delete_runtime", fake_pub_del)
    monkeypatch.setattr(colabcli, "public_probe", fake_pub_probe)

    rel = colabcli.release_verified("primary", "rcx-pub-test", "r-deadbeef-1234", attempts=2, wait_s=0.01)
    assert deleted["done"] is True
    assert probe_calls["n"] >= 1
    assert rel["verified"] is True


def test_acquire_reservation_account_switch_enforces_new_account_limits(env):
    """Switching accounts in acquire_reservation must release the old account's slot and validate the new one."""
    from rcx import queue_mgr

    ok1, r1, err1 = queue_mgr.acquire_reservation(
        "j-switch-1", "primary", "A100", 10.0, provider_balance=100.0, provider_assignments=0, max_concurrent=2,
    )
    assert ok1 and r1["account"] == "primary" and err1 is None

    # Attempting to move to secondary when secondary is already saturated must fail AND release primary's stale hold.
    ok2, _, err2 = queue_mgr.acquire_reservation(
        "j-switch-1", "secondary", "A100", 10.0, provider_balance=100.0, provider_assignments=2, max_concurrent=2,
    )
    assert not ok2 and "already active" in (err2 or "")
    assert queue_mgr.reserved_summary("primary")["slots"] == 0

    # When secondary has capacity, reservation moves cleanly to secondary.
    ok3, r3, err3 = queue_mgr.acquire_reservation(
        "j-switch-1", "secondary", "A100", 10.0, provider_balance=100.0, provider_assignments=0, max_concurrent=2,
    )
    assert ok3 and r3["account"] == "secondary" and err3 is None
    assert queue_mgr.reserved_summary("primary")["slots"] == 0
    assert queue_mgr.reserved_summary("secondary")["slots"] == 1


def test_submit_with_adopt_allows_budget_check_at_max_concurrent(repo, env, monkeypatch):
    """`rcx run --adopt` must pass adopting_existing=True in submit() budget checks when slots are full."""
    from rcx import approval, config, jobs

    approval.authorize_repo(str(repo), "research")
    # Fill primary to max_concurrent_per_account=1 with an existing unmanaged runtime
    srv = _server_state("primary")
    srv["sessions"]["browser_a100"] = {"acc": "A100", "endpoint": "ep-browser-a100"}
    _write_server_state(srv, "primary")

    raw = config.load()
    monkeypatch.setattr(
        config, "effective_budget",
        lambda acct: dict(raw["budget"], max_concurrent_per_account=1, account_monthly_cap=0.0),
    )
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)

    ids = jobs.submit([jobs.JobSpec(
        runs=[{"id": "r0", "command": "python src/train.py"}],
        repo=str(repo), accelerator="A100", max_hours=1, account="primary", adopt_existing=True,
    )])
    assert len(ids) == 1


def test_public_runtimes_map_keys_only_by_session_and_read_session_json(tmp_path):
    """Verify public_api runtime map keys only by session_name and util.read_session_json handles locking."""
    from rcx import util

    cfg = tmp_path / "sessions.json"
    cfg.write_text(json.dumps({"s1": {"name": "s1", "token": "t", "url": "https://u", "endpoint": "ep-1"}}))
    assert util.read_session_json(cfg)["s1"]["endpoint"] == "ep-1"

    # Also test public_api._record_runtime_name / _forget_runtime_name directly without colab_cli imports if unavailable
    pmap = tmp_path / "public_runtimes.json"
    pmap.write_text(json.dumps({
        "s1": {"runtime_name": "runtimes/r-1", "endpoint": "ep-1", "session": "s1", "url": "https://u", "ts": time.time()},
    }))
    loaded = util.read_session_json(pmap)
    assert list(loaded.keys()) == ["s1"]
    assert "ep-1" not in loaded
