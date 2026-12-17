"""Concurrency, atomic reservations, persistent queue, fault-injection, storage locking,
security boundary, and randomized multi-account stress tests."""
from __future__ import annotations

import json
import os
import random
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


@pytest.fixture
def multi_env(monkeypatch, tmp_path):
    """Isolated 4-account config with fast polling and auto approvals for concurrency/fault tests."""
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
global_max_concurrent = 4
fairness = "round_robin"
[accounts.primary]
email = "p@example.com"
role = "primary"
enabled = true
priority = 10
max_concurrent = 2
reserve_cu = 15
drive_root = "ResearchCompute"
local_drive_mount = "{mount}"
[accounts.compute_02]
email = "c2@example.com"
role = "secondary"
enabled = true
priority = 20
max_concurrent = 2
reserve_cu = 15
[accounts.compute_03]
email = "c3@example.com"
role = "secondary"
enabled = true
priority = 30
max_concurrent = 2
reserve_cu = 15
[accounts.compute_04]
email = "c4@example.com"
role = "secondary"
enabled = true
priority = 40
max_concurrent = 2
reserve_cu = 15
[budget]
reserve_cu = 15
max_job_cu = 40
max_job_hours = 6
max_concurrent_per_account = 2
checkpoint_sync_minutes = 0.02
[approval]
mode = "auto"
[capacity]
wait_minutes = 0.04
retry_minutes = 0.005
[resilience]
circuit_breaker_threshold = 3
circuit_breaker_cooldown_seconds = 30
""")
    for a, em, bal in (
        ("PRIMARY", "p@example.com", "100"),
        ("COMPUTE_02", "c2@example.com", "100"),
        ("COMPUTE_03", "c3@example.com", "100"),
        ("COMPUTE_04", "c4@example.com", "100"),
    ):
        monkeypatch.setenv(f"FAKE_EMAIL_{a}", em)
        monkeypatch.setenv(f"FAKE_BALANCE_{a}", bal)
    monkeypatch.setattr(paths, "CONFIG", cfg_file)
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "ledger.sqlite")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(tmp_path / "fake"))
    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    config.reload()
    for a in ("primary", "compute_02", "compute_03", "compute_04"):
        failures.reset_breaker(a, None)
        for acc in ("T4", "L4", "A100", "G4"):
            failures.reset_breaker(a, acc)
    yield cfg_file
    monkeypatch.setattr(paths, "CONFIG", orig_cfg)
    config.reload()


# ----------------------------- 1. Atomic CU & slot reservations ----

def test_atomic_reservations_prevent_concurrent_budget_and_global_slot_overruns(multi_env):
    from rcx import queue_mgr

    # 1. CU reserve protection: balance=50, reserve=15 -> spendable=35 CU.
    #    10 concurrent threads each request 20 CU on primary -> AT MOST ONE may succeed!
    results = []
    lock = threading.Lock()

    def try_cu(i):
        ok, res, err = queue_mgr.acquire_reservation(
            f"j-cu-{i}", "primary", "A100", 20.0,
            provider_balance=50.0, provider_assignments=0, max_concurrent=5, reserve_cu=15.0,
        )
        with lock:
            results.append((ok, err))

    threads = [threading.Thread(target=try_cu, args=(i,)) for i in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sum(1 for ok, _ in results if ok) == 1
    assert sum(1 for ok, err in results if not ok and "reserve" in (err or "")) == 9
    for i in range(10):
        queue_mgr.release_reservation(f"j-cu-{i}")

    # 2. Global concurrency cap = 4 across 4 accounts (each with per-account max=2):
    #    12 concurrent threads across 4 accounts -> AT MOST 4 succeed globally!
    accts = ["primary", "compute_02", "compute_03", "compute_04"]
    g_res = []

    def try_glob(i):
        ok, _, err = queue_mgr.acquire_reservation(
            f"j-gl-{i}", accts[i % 4], "T4", 2.0,
            provider_balance=100.0, provider_assignments=0, global_max_concurrent=4,
        )
        with lock:
            g_res.append((ok, accts[i % 4], err))

    threads = [threading.Thread(target=try_glob, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert sum(1 for ok, _, _ in g_res if ok) == 4
    for i in range(12):
        queue_mgr.release_reservation(f"j-gl-{i}")

    # 3. Stale reservation expiry recovers crashed reservations
    t0 = 1_700_000_000.0
    ok, _, _ = queue_mgr.acquire_reservation("j-stale", "primary", "T4", 30.0, provider_balance=50.0,
                                             ttl_s=10.0, now_ts=t0)
    assert ok is True
    assert queue_mgr.reclaim_stale_reservations(now_ts=t0 + 15.0) >= 1
    assert not queue_mgr.active_reservations("primary", now_ts=t0 + 15.0)


# ----------------------------- 2. Persistent priority queue & fairness ----

def test_priority_queue_fairness_cancellation_and_dead_claimer_recovery(multi_env):
    from rcx import ledger, queue_mgr

    # Create 4 jobs in ledger with different priorities & accounts
    for jid, acct, prio in (
        ("j-q-low", "primary", 10),
        ("j-q-high", "primary", 90),
        ("j-q-c2", "compute_02", 50),
        ("j-q-cancel", "compute_02", 95),
    ):
        ledger.upsert_job({"id": jid, "created": time.time(), "state": "queued", "account": acct,
                           "target": "colab", "accelerator": "T4"})
        queue_mgr.enqueue(jid, account=acct, accelerator="T4", priority=prio)

    # Cancel highest priority job before dispatch -> never claimed
    assert queue_mgr.cancel_queued("j-q-cancel") is True
    ledger.update_job("j-q-cancel", state="stopped")

    c1 = queue_mgr.claim_next(max_claims=1, fairness="priority")
    assert len(c1) == 1 and c1[0]["job_id"] == "j-q-high"

    # Simulate claimer process dying -> reclaim_dead_claims requeues it
    reclaimed = queue_mgr.reclaim_dead_claims(lambda pid: False)
    assert "j-q-high" in reclaimed
    assert queue_mgr.get_queue_item("j-q-high")["state"] == "queued"

    # Claim up to 3 respecting priority & round-robin
    claimed = queue_mgr.claim_next(max_claims=3, fairness="round_robin")
    assert [c["job_id"] for c in claimed] == ["j-q-high", "j-q-c2", "j-q-low"]
    for c in claimed:
        queue_mgr.complete_queue_item(c["job_id"], state="cancelled")
        ledger.update_job(c["job_id"], state="stopped")


# ---------------- 3. Concurrent independent multi-account + local execution ----

def test_concurrent_independent_experiments_across_accounts_and_local_plus_queue(repo, multi_env, monkeypatch):
    from rcx import approval, jobs, ledger, router

    approval.authorize_repo(str(repo), "research")
    # Run engines on background threads for true concurrent execution
    threads: list[threading.Thread] = []

    def thread_spawn(jid):
        t = threading.Thread(target=lambda: jobs.Engine(jid).run(), daemon=True)
        threads.append(t)
        t.start()
        return os.getpid()

    monkeypatch.setattr(jobs, "spawn_engine", thread_spawn)

    spec_a = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py --exp A"}],
                          repo=str(repo), accelerator="T4", max_hours=1, account="primary", experiment="expA")
    spec_b = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py --exp B"}],
                          repo=str(repo), accelerator="T4", max_hours=1, account="compute_02", experiment="expB")
    spec_d = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py --exp D"}],
                          repo=str(repo), accelerator="T4", max_hours=1, account="compute_03", experiment="expD",
                          priority=80)
    spec_local = jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py --exp C"}],
                              repo=str(repo), kind="test", target="cpu")

    id_a = jobs.submit([spec_a])[0]
    id_b = jobs.submit([spec_b])[0]
    id_d = jobs.submit([spec_d], enqueue_only=True)[0]
    rc_local = jobs.run_local(spec_local, router.route(jobs._workload(spec_local)), detach=True)
    assert rc_local == 0

    for t in threads:
        t.join(60)
    # Ensure queued job D was also dispatched and completed
    for _ in range(30):
        if ledger.get_job(id_d)["state"] in jobs.TERMINAL:
            break
        jobs.dispatch_queue()
        time.sleep(0.2)
    for t in list(threads):
        t.join(60)

    ja, jb, jd = ledger.get_job(id_a), ledger.get_job(id_b), ledger.get_job(id_d)
    assert ja["state"] == "succeeded" and ja["account"] == "primary"
    assert jb["state"] == "succeeded" and jb["account"] == "compute_02"
    assert jd["state"] == "succeeded" and jd["account"] == "compute_03"
    assert not ledger.open_runtimes()


# ---------------------- 4. Storage concurrency, idempotent archival & token scrub ----

def test_concurrent_dataset_registry_mutations_and_drive_ids_locking(multi_env, tmp_path):
    from rcx import gdrive, storage

    storage.init("primary")
    sources = []
    for i in range(6):
        d = tmp_path / f"ds_{i}"
        d.mkdir()
        (d / "data.bin").write_bytes(f"dataset-content-{i}".encode() * 100)
        sources.append((str(d), f"ds-{i}"))

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(storage.dataset_add, src, name) for src, name in sources]
        regs = [f.result() for f in futs]
    listed = {d["name"] for d in storage.dataset_list()}
    assert listed >= {f"ds-{i}" for i in range(6)}

    # Concurrent record_share across multiple accounts
    ver = regs[0]["version"]
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [
            ex.submit(storage.record_share, "ds-0", ver, f"compute_0{i}", {"email": f"c{i}@example.com", "ok": True})
            for i in range(2, 5)
        ]
        for f in futs:
            f.result()
    shared_with = storage.dataset_resolve("ds-0")["info"]["shared_with"]
    assert set(shared_with.keys()) == {"compute_02", "compute_03", "compute_04"}

    # Concurrent drive_ids updates
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(gdrive._save_ids, f"acct_{i}", {"root": f"fid_{i}"}) for i in range(4)]
        for f in futs:
            f.result()
    ids = gdrive._ids()
    for i in range(4):
        assert ids[f"acct_{i}"]["root"] == f"fid_{i}"


def test_shared_primary_storage_token_policy_and_runner_scrubs_token(repo, multi_env, monkeypatch, tmp_path):
    import importlib.util
    from fake_drive_http import FakeDrive
    from rcx import approval, colabcli, config, gdrive, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid_sec = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "true"}], repo=str(repo),
                                        accelerator="T4", max_hours=1, account="compute_02")])[0]
    eng_sec = jobs.Engine(jid_sec)
    # 1a. Shared primary storage (default): a compute_02 runtime gets the PRIMARY's short-lived token (storage
    #     is the primary Drive whichever account computes); never a token minted for compute_02 itself.
    minted, pushed = [], []
    monkeypatch.setattr(gdrive, "access_token",
                        lambda acct, min_valid_s=0: minted.append(acct) or {"access_token": "ya29.x" * 4,
                                                                            "expiry": time.time() + 3600})
    monkeypatch.setattr(colabcli, "upload_file", lambda acct, sess, src, dst, **kw: pushed.append((acct, dst)))
    eng_sec._push_token()
    assert minted == ["primary"]
    assert pushed and pushed[0][0] == "compute_02" and pushed[0][1].endswith("/drive_token.json")
    assert not (eng_sec.dir / ".drive_token.json").exists()   # the laptop copy never lingers
    # 1b. Legacy isolation ([autonomy] drive_api_all_accounts = false): refused before any token is minted.
    multi_env.write_text(multi_env.read_text() + "\n[autonomy]\ndrive_api_all_accounts = false\n")
    config.reload()
    minted.clear()
    with pytest.raises(PermissionError, match="drive_api_all_accounts"):
        eng_sec._push_token()
    assert minted == []
    ledger.update_job(jid_sec, state="stopped")

    # 2. Runner scrubs drive_token.json value on exit while preserving schema & 0600 permissions
    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    fake_tok = "ya29" + ".super-secret-runtime-token-1234567890"
    drive = FakeDrive({fake_tok})
    try:
        base = tmp_path / "vm-scrub"
        (base / "src").mkdir(parents=True)
        folder_id = drive.new({"name": "job", "mimeType": "application/vnd.google-apps.folder", "parents": ["root"]})
        (base / "drive_api.json").write_text(json.dumps({"folder_id": folder_id, "base": drive.url}))
        tok_file = base / "drive_token.json"
        tok_file.write_text(json.dumps({"access_token": fake_tok,
                                        "expiry": time.time() + 3600}))
        # Minimal empty snapshot
        import gzip, hashlib, tarfile
        snap = base / "snap.000"
        with open(snap, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as gz, tarfile.open(fileobj=gz, mode="w"):
            pass
        job = {
            "job_id": "j-scrub", "remote_dir": str(base), "snapshot_parts": ["snap.000"],
            "snapshot_sha256": hashlib.sha256(snap.read_bytes()).hexdigest(),
            "runs": [{"id": "r0", "command": "echo hi > $RCX_OUTPUT_DIR/out.txt"}],
            "max_hours": 0.1, "heartbeat_s": 5, "sync_minutes": 10,
        }
        (base / "job.json").write_text(json.dumps(job))
        rc = runner.Runner(str(base / "job.json")).main()
        assert rc == 0
        # Live token MUST be wiped from VM disk: deleted at exit (or, if still present, scrubbed and 0600)
        assert not tok_file.exists() or (json.loads(tok_file.read_text()) == {"access_token": "", "expiry": 0}
                                         and (tok_file.stat().st_mode & 0o777) == 0o600)
        # Log redaction: no raw token in runner.log
        assert fake_tok not in (base / "runner.log").read_text()
    finally:
        drive.close()
    assert gdrive is not None


def test_secret_redaction_in_util_ledger_and_json_cli(capsys):
    from rcx import ledger, util

    tok_a = "ya29" + ".a0ARrdaM1234567890abcdef"
    tok_r = "1//0" + "gABCDEF12345678901234567"
    sec_g = "GOCSPX" + "-abc1234567890"
    tok_hf = "hf_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456"
    raw = f"Authorization: Bearer {tok_a} token={tok_r} secret={sec_g} {tok_hf}"
    red = util.redact_secrets(raw)
    assert tok_a not in red and tok_r not in red and sec_g not in red and tok_hf not in red
    obj = util.redact_obj({"access_token": "secret-val", "nested": {"msg": raw, "client_secret": sec_g}})
    assert obj["access_token"] == "[REDACTED]"
    assert obj["nested"]["client_secret"] == "[REDACTED]"
    assert tok_a not in obj["nested"]["msg"]

    ledger.event("audit-test", raw, data={"refresh_token": tok_r})
    ev = ledger.recent_events(kind="audit-test", limit=1)[0]
    assert tok_a not in ev["message"]
    assert ev["data"]["refresh_token"] == "[REDACTED]"


def test_cross_account_resume_restores_checkpoints_from_primary_storage(
    repo, multi_env, no_keychain_no_dialog, monkeypatch
):
    from rcx import approval, jobs, ledger, paths

    # Restore real approval.human so [approval] mode = "auto" triggers unattended relay mode.
    monkeypatch.setattr(approval, "human", no_keychain_no_dialog["real_human"])
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: jobs.Engine(jid).run() or 0)
    (repo / "src" / "xres.py").write_text(
        "import os, json\n"
        "ck = os.environ['RCX_CKPT_DIR']\n"
        "if os.environ.get('RCX_RESUME') == '1':\n"
        "    data = open(os.path.join(ck, 'c.bin'), 'rb').read()\n"
        "    assert data == b'CKPT-DATA', data\n"
        "    open(os.path.join(os.environ['RCX_OUTPUT_DIR'], 'ok.txt'), 'w').write('resumed-ok')\n"
        "else:\n"
        "    open(os.path.join(ck, 'c.bin'), 'wb').write(b'CKPT-DATA')\n"
    )
    import subprocess
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", "xres"],
                   check=True)
    approval.authorize_repo(str(repo), "research")
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(repo / "no-consent-file"))

    # Run job 1 on compute_02 (relays checkpoint into centralized primary storage)
    j1 = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "python src/xres.py"}],
                                   repo=str(repo), accelerator="T4", max_hours=1, account="compute_02")])[0]
    assert ledger.get_job(j1)["state"] == "succeeded", ledger.get_job(j1)["result"]

    # Explicitly resume on compute_03 -> restores checkpoint from centralized primary storage!
    j2 = jobs.resume(j1, account="compute_03")[0]
    job2 = ledger.get_job(j2)
    assert job2["state"] == "succeeded" and job2["account"] == "compute_03", job2["result"]
    assert (paths.RUNS / j2 / "outputs" / "r0" / "outputs" / "ok.txt").read_text() == "resumed-ok"


# ----------------------------- 5. Randomized stress test (10 accounts) ----

def test_randomized_ten_account_concurrency_stress(multi_env, monkeypatch, tmp_path):
    """Randomized stress test across 10 simulated accounts: 30 concurrent reservation, queue,
    breaker, and inventory operations verifying zero invariants violated."""
    from rcx import config, failures, inventory, ledger, queue_mgr, registry

    for i in range(5, 11):
        alias = f"compute_{i:02d}"
        registry.add_account(alias, email=f"c{i:02d}@example.com", max_concurrent=2, reserve_cu=15.0)
        monkeypatch.setenv(f"FAKE_EMAIL_{alias.upper()}", f"c{i:02d}@example.com")
        monkeypatch.setenv(f"FAKE_BALANCE_{alias.upper()}", "100")
    config.reload()
    accts = list(config.enabled_accounts().keys())
    assert len(accts) == 10

    rng = random.Random(2026)
    errors: list[str] = []
    peak_global = {"n": 0}
    mu = threading.Lock()
    glob_cap = 6

    def worker(idx: int):
        try:
            acct = accts[idx % len(accts)]
            jid = f"j-stress-{idx:03d}"
            ledger.upsert_job({"id": jid, "created": time.time(), "state": "queued", "account": acct,
                               "target": "colab", "accelerator": "T4"})
            queue_mgr.enqueue(jid, account=acct, accelerator="T4", priority=rng.randint(10, 90))
            if idx % 5 == 0:
                # Concurrent non-allocating fleet summary query
                s = inventory.fleet_summary(live=False)
                assert s["aggregate"]["total_accounts"] == 10
            if idx % 7 == 0:
                # Fault injection: transient 503 on L4
                cf = failures.classify("HTTP 503 capacity unavailable", account=acct, accelerator="L4",
                                       has_prior_success=True)
                failures.record_breaker_failure(acct, "L4", cf)
            ok, res, _ = queue_mgr.acquire_reservation(
                jid, acct, "T4", 5.0, provider_balance=100.0, provider_assignments=0,
                global_max_concurrent=glob_cap,
            )
            if ok:
                cur_slots = queue_mgr.reserved_summary()["slots"]
                with mu:
                    peak_global["n"] = max(peak_global["n"], cur_slots)
                time.sleep(0.005)
                queue_mgr.release_reservation(jid, state="released")
            queue_mgr.cancel_queued(jid)
            ledger.update_job(jid, state="stopped")
        except Exception as e:
            with mu:
                errors.append(f"worker {idx}: {type(e).__name__}: {e}")

    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(worker, i) for i in range(40)]
        for f in futs:
            f.result()

    assert not errors, errors
    assert peak_global["n"] <= glob_cap
    assert queue_mgr.reserved_summary()["slots"] == 0
    assert not queue_mgr.list_queue()


# ---------------- 6. Additional fault injection & multi-HOME isolation ----

def test_failed_runtime_termination_keeps_ledger_open_until_verified(repo, multi_env, monkeypatch):
    from rcx import approval, colabcli, jobs, ledger, queue_mgr

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    jid = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "true"}], repo=str(repo),
                                    accelerator="T4", max_hours=1, account="primary")])[0]
    eng = jobs.Engine(jid)
    assert eng.provision() is True
    assert len(ledger.open_runtimes("primary")) == 1
    assert queue_mgr.reserved_summary("primary")["slots"] == 1

    # Simulate provider failing to terminate runtime (verified=False) without undoing fixture monkeypatches
    with monkeypatch.context() as mp:
        mp.setattr(
            colabcli, "release_verified",
            lambda acct, sess, ep: {"verified": False, "attempts": ["stop-by-name", "stop-by-endpoint"], "still_present": [ep]},
        )
        eng.release()
    # CRITICAL INVARIANT: ledger row and reservation MUST remain open when termination is unverified!
    assert len(ledger.open_runtimes("primary")) == 1
    assert eng.result["release"]["verified"] is False
    assert queue_mgr.reserved_summary("primary")["slots"] == 1

    # Now provider actually terminates it -> release succeeds cleanly and clears ledger + reservation
    eng.release()
    assert not ledger.open_runtimes("primary")
    assert eng.result["release"]["verified"] is True
    assert queue_mgr.reserved_summary("primary")["slots"] == 0


def test_corrupted_checkpoint_detected_on_resume_and_idempotent_archival(repo, multi_env, no_keychain_no_dialog, monkeypatch, tmp_path):
    import hashlib
    import importlib.util
    from rcx import approval, jobs, ledger, paths, storage

    monkeypatch.setattr(approval, "human", no_keychain_no_dialog["real_human"])
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: jobs.Engine(jid).run() or 0)
    approval.authorize_repo(str(repo), "research")
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(repo / "no-consent-file"))

    j1 = jobs.submit([jobs.JobSpec(runs=[{"id": "r0", "command": "python src/train.py"}],
                                   repo=str(repo), accelerator="T4", max_hours=1, account="compute_02")])[0]
    assert ledger.get_job(j1)["state"] == "succeeded"

    # Idempotent archival: calling to_primary_storage a second time skips already-verified files cleanly
    eng1 = jobs.Engine(j1)
    dst1 = eng1.to_primary_storage()
    dst2 = eng1.to_primary_storage()
    assert dst1 and dst1 == dst2
    assert eng1.result["primary_copy_check"]["mismatched"] == []

    # Corrupt a checkpoint file on primary Drive and verify Runner detects the sha256 mismatch loudly
    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    base = tmp_path / "vm-corrupt"
    (base / "src").mkdir(parents=True)
    rsrc = base / "resume-upload"
    ckpt_src = rsrc / "r0" / "checkpoints"
    ckpt_src.mkdir(parents=True)
    (ckpt_src / "ckpt-1.bin").write_bytes(b"CORRUPTED-BYTES")
    expected_sha = hashlib.sha256(b"GOOD-CHECKPOINT-BYTES").hexdigest()
    (rsrc / "_rcx").mkdir(parents=True)
    (rsrc / "_rcx" / "files.json").write_text(json.dumps({
        "r0/checkpoints/ckpt-1.bin": {"sha256": expected_sha, "size": 21},
    }))
    (base / "job.json").write_text(json.dumps({
        "job_id": "j-corrupt", "remote_dir": str(base),
        "runs": [{"id": "r0", "command": "true"}],
        "snapshot_parts": [], "snapshot_sha256": "", "resume_from": str(rsrc),
    }))
    r = runner.Runner(str(base / "job.json"))
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        r.stage()
    assert storage is not None and paths is not None


def test_interrupted_api_upload_bounds_chunk_retries_without_hanging(tmp_path, monkeypatch):
    import http.server
    import importlib.util
    import urllib.error

    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)

    attempts = {"put": 0}

    class FailingUploadHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b'{"files": []}')

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", 0))
            if ln:
                self.rfile.read(ln)
            self.send_response(200)
            self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/upload/session-1")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_PUT(self):
            ln = int(self.headers.get("Content-Length", 0))
            if ln:
                self.rfile.read(ln)
            attempts["put"] += 1
            body = b"backend temporarily unavailable"
            self.send_response(503)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FailingUploadHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        base = tmp_path / "vm-api-retry"
        base.mkdir()
        (base / "drive_api.json").write_text(json.dumps({"folder_id": "root", "base": f"http://127.0.0.1:{srv.server_port}"}))
        (base / "drive_token.json").write_text(json.dumps({"access_token": "tok-test", "expiry": time.time() + 3600}))
        (base / "job.json").write_text(json.dumps({"job_id": "j-up", "remote_dir": str(base), "runs": []}))
        src_file = base / "big.bin"
        src_file.write_bytes(b"Z" * 1024)
        r = runner.Runner(str(base / "job.json"))
        # Speed up retry sleep inside runner for deterministic unit test (restored automatically)
        monkeypatch.setattr(runner.time, "sleep", lambda s: None)
        with pytest.raises((RuntimeError, urllib.error.HTTPError)):
            r._api_upload(src_file, "big.bin")
        # Bounded retries: stopped cleanly instead of looping forever
        assert 1 <= attempts["put"] <= 10
    finally:
        srv.shutdown()
        srv.server_close()


def test_simultaneous_status_and_capacity_queries_across_different_home_envs(multi_env, tmp_path):
    """Simulate concurrent agents operating from different HOME environments & working directories."""
    import subprocess
    import sys

    src_dir = str(Path(__file__).resolve().parent.parent / "src")
    cfg_dir = multi_env.parent
    # Spawn 6 simultaneous subprocesses with distinct fake HOME dirs & distinct cwds
    procs = []
    for i in range(6):
        fake_home = tmp_path / f"agent_home_{i}"
        fake_cwd = tmp_path / f"agent_cwd_{i}"
        fake_home.mkdir()
        fake_cwd.mkdir()
        env = dict(os.environ)
        env["HOME"] = str(fake_home)
        env["PYTHONPATH"] = src_dir
        # Point RCX_HOME at the isolated test home where ledger + config live
        cmd = [
            sys.executable, "-c",
            "import json, sys; from pathlib import Path; "
            f"from rcx import config, paths; paths.CONFIG = Path({str(multi_env)!r}); "
            f"paths.LEDGER = Path({str(multi_env.parent / 'ledger.sqlite')!r}); config.reload(); "
            "from rcx import cli; rc = cli.main(sys.argv[1:]); sys.exit(rc)",
            "capacity" if i % 2 == 0 else "jobs", "--json",
        ]
        procs.append(subprocess.Popen(cmd, cwd=str(fake_cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))

    for i, p in enumerate(procs):
        out, err = p.communicate(timeout=30)
        assert p.returncode == 0, f"proc {i} failed: {err}"
        payload = json.loads(out)
        if i % 2 == 0:
            assert payload["aggregate"]["total_accounts"] == 4
        else:
            assert isinstance(payload, list)
    assert cfg_dir.exists()
