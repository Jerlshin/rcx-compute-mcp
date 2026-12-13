"""Regression tests for bugs, artificial caps, and performance fixes in rcx."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pytest
from rcx.colabcli import signed_in as _REAL_SIGNED_IN


def _load_runner():
    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _commit(repo: Path, msg: str = "update") -> None:
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", "commit", "-qm", msg],
                   check=True)


def _spec(repo: Path, command: str, **kw):
    from rcx import jobs

    return jobs.JobSpec(runs=[{"id": "r0", "command": command}], repo=str(repo), accelerator=kw.pop("acc", "T4"),
                        max_hours=kw.pop("max_hours", 1), **kw)


@pytest.fixture
def inline(monkeypatch):
    from rcx import accounts, jobs

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)


# ------------------------------------------------ 1. No 200 MB cap & streaming ----

def test_no_200mb_cap_default_and_configurable_max_fetch_mb(tmp_path):
    from rcx import config

    assert config.load()["storage"]["max_fetch_mb"] == 0
    runner = _load_runner()
    base = tmp_path / "job1"
    (base / "run" / "r0" / "outputs").mkdir(parents=True)
    # 120 KB binary weight file + 10 KB json
    (base / "run" / "r0" / "outputs" / "adapter.pt").write_bytes(b"W" * 120_000)
    (base / "run" / "r0" / "outputs" / "metrics.json").write_text('{"loss": 0.1}\n')
    job = {"job_id": "j-test", "remote_dir": str(base), "runs": [{"id": "r0", "command": "true"}],
           "max_fetch_mb": 0, "part_mb": 0.05}
    (base / "job.json").write_text(json.dumps(job))
    r = runner.Runner(str(base / "job.json"))
    r.package()
    idx = json.loads((base / "artifacts" / "index.json").read_text())
    assert idx["skipped"] == []
    assert len(idx["parts"]) >= 2
    # Binary-majority archive skips slow gzip compression and uses plain .tar
    assert idx["parts"][0].startswith("artifacts.tar.")

    # Explicit positive cap still works when configured
    job["max_fetch_mb"] = 0.05
    (base / "job.json").write_text(json.dumps(job))
    shutil.rmtree(base / "artifacts")
    r2 = runner.Runner(str(base / "job.json"))
    r2.package()
    idx2 = json.loads((base / "artifacts" / "index.json").read_text())
    assert any(s[0].endswith("adapter.pt") and "max_fetch_mb" in s[2] for s in idx2["skipped"])


def test_fetch_artifacts_removes_tarball_after_extraction(repo, inline):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "python src/train.py")])[0]
    assert ledger.get_job(jid)["state"] == "succeeded"
    art = paths.RUNS / jid / "artifacts"
    assert not (art / "artifacts.tar.gz").exists()
    assert not (art / "artifacts.tar").exists()
    assert (paths.RUNS / jid / "outputs" / "r0" / "outputs" / "result.json").exists()


# ---------------------------------------- 2. Snapshot tokenizers & secret scan ----

def test_tokenizer_files_allowed_while_real_token_secrets_blocked(repo):
    from rcx import snapshot

    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "vocab_tokens.txt"):
        (repo / name).write_text('{"vocab": ["a", "b"]}\n')
    for secret_name in ("token.json", "oauth_token.json", "api_token.txt", "refresh_token.json"):
        (repo / secret_name).write_text('{"access": "secret"}\n')
    _commit(repo, "tokenizers")
    s = snapshot.build(repo, write=False)
    included = {f["path"] for f in s.files}
    excluded = {e["path"]: e["reason"] for e in s.excluded}
    for name in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
                 "added_tokens.json", "vocab_tokens.txt"):
        assert name in included, f"{name} should not be excluded as a secret"
    for secret_name in ("token.json", "oauth_token.json", "api_token.txt", "refresh_token.json"):
        assert excluded.get(secret_name) == "secret-file"


def test_secret_scan_catches_credential_in_large_text_file():
    from rcx import snapshot

    tok = "hf_" + "Z" * 34
    big = (b"hello world\n" * 250_000) + f"\nTOKEN = '{tok}'\n".encode()
    assert len(big) > 2_500_000
    secret, suspicious = snapshot.scan_content(big)
    assert secret == "Hugging Face token" and suspicious is True


def test_committed_snapshot_requirements_fallback_when_uv_missing(repo, monkeypatch):
    from rcx import snapshot

    (repo / "uv.lock").write_text("version = 1\n")
    _commit(repo, "uvlock")
    orig_run = subprocess.run

    def no_uv(cmd, *a, **kw):
        if cmd and cmd[0] == "uv":
            raise FileNotFoundError("uv not found")
        return orig_run(cmd, *a, **kw)

    monkeypatch.setattr(subprocess, "run", no_uv)
    s = snapshot.build(repo, write=False)
    assert s.requirements == "rcx-requirements.txt"


# ------------------------------------ 3. Router CUDA false positives & --no-cuda ----

def test_router_cuda_only_ignores_comments_docstrings_and_var_names(tmp_path):
    from rcx import router

    (tmp_path / "app.py").write_text(
        "# Note: unlike triton or flash-attn or vllm\n"
        '"""We do not use unsloth or bitsandbytes here."""\n'
        "apex_score = 0.95\n"
        "awq_enabled = False\n"
        "import math\n"
    )
    nb = {"cells": [{"cell_type": "markdown", "source": ["Using unsloth and triton and vllm"]},
                    {"cell_type": "code", "source": ["x = 1\n"]}]}
    (tmp_path / "notes.ipynb").write_text(json.dumps(nb))
    (tmp_path / "requirements.txt").write_text("# triton is optional\nnumpy>=1.26\n")
    scan = router.scan_repo(str(tmp_path), "pytest -q")
    assert scan["cuda_only"] == []
    d = router.route(router.Workload("pytest -q", repo=str(tmp_path), kind="test"))
    assert d.target == "cpu"


def test_no_cuda_flag_and_cpu_accelerator_override_repo_cuda_scan(repo, inline, monkeypatch):
    from rcx import approval, jobs, ledger, paths

    (repo / "src" / "cu.py").write_text("import bitsandbytes\n")
    _commit(repo, "cuda import")
    approval.authorize_repo(str(repo), "research")
    # Explicit --no-cuda must not set needs_cuda=True in job.json even though repo imports bitsandbytes
    jid = jobs.submit([_spec(repo, "python src/train.py", acc="T4", needs_cuda=False)])[0]
    rj = json.loads((paths.RUNS / jid / "remote_job.json").read_text())
    assert rj["needs_cuda"] is False
    assert ledger.get_job(jid)["state"] == "succeeded"

    # Explicit CPU runtime without --needs-cuda must not demand an NVIDIA GPU
    jid2 = jobs.submit([_spec(repo, "python src/train.py", acc="CPU")])[0]
    rj2 = json.loads((paths.RUNS / jid2 / "remote_job.json").read_text())
    assert rj2["needs_cuda"] is False


# ------------------------------------ 4. Drive API upload safety & retries ----

def test_api_upload_handles_live_metadata_and_zero_byte_and_setup_log(tmp_path):
    from fake_drive_http import FakeDrive

    runner = _load_runner()
    drive = FakeDrive({"tok1"})
    try:
        base = tmp_path / "vm"
        (base / "run" / "r0" / "outputs").mkdir(parents=True)
        (base / "run" / "r0" / "outputs" / "empty.txt").write_bytes(b"")
        (base / "run" / "r0" / "outputs" / "data.bin").write_bytes(b"abc" * 1000)
        (base / "setup.log").write_text("installed ok\n")
        (base / "runner.log").write_text("line 1\n")
        folder_id = drive.new({"name": "job", "mimeType": "application/vnd.google-apps.folder", "parents": ["root"]})
        (base / "drive_api.json").write_text(json.dumps({"folder_id": folder_id, "base": drive.url}))
        (base / "drive_token.json").write_text(json.dumps({"access_token": "tok1", "expiry": time.time() + 3600}))
        (base / "job.json").write_text(json.dumps({"job_id": "j-api", "remote_dir": str(base), "runs": []}))
        r = runner.Runner(str(base / "job.json"))
        r.api_sync(final=True)
        assert r.api_sync_ok is True
        files = drive.files()
        assert files["job/r0/outputs/empty.txt"] == b""
        assert files["job/r0/outputs/data.bin"] == b"abc" * 1000
        assert files["job/_rcx/setup.log"] == b"installed ok\n"
    finally:
        drive.close()


def test_verify_persistence_never_false_positive_on_drive_api_error(repo, monkeypatch, tmp_path):
    from rcx import approval, gdrive, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: 0)
    monkeypatch.setattr(jobs.accounts, "require_verified", lambda a, live=True: None)
    jid = jobs.submit([_spec(repo, "python src/train.py")])[0]
    eng = jobs.Engine(jid)
    eng.result["drive_api"] = True
    eng.result["drive_mounted"] = False
    (paths.RUNS / jid / "files.json").write_text(json.dumps({"r0/outputs/a.txt": {"bytes": 2, "sha256": "0" * 64}}))
    monkeypatch.setattr(jobs.colabcli, "download_file", lambda *a, **kw: True)
    monkeypatch.setattr(gdrive, "ready", lambda a: True)
    monkeypatch.setattr(gdrive, "session", lambda a: (_ for _ in ()).throw(gdrive.DriveError("network down")))
    eng.verify_persistence()
    assert eng.result["persistence"]["verified"] is False
    assert "network down" in eng.result["persistence"]["google_drive"]["error"]
    ledger.update_job(jid, state="error")


# ---------------- 5. Drive-API-first: direct dataset pull + release-before-fetch + rcx pull ----

def test_drive_api_direct_dataset_pull_release_before_fetch_and_rcx_pull(
    repo, inline, monkeypatch, tmp_path, no_keychain_no_dialog
):
    import requests
    from fake_drive_http import FakeDrive
    from rcx import approval, config, gdrive, jobs, ledger, paths, storage

    drive = FakeDrive({"runtime-tok", "laptop-tok"})
    try:
        monkeypatch.setitem(config.load()["approval"], "mode", "auto")
        monkeypatch.setattr(approval, "human", no_keychain_no_dialog["real_human"])
        shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
        sess = requests.Session()
        sess.headers["Authorization"] = "Bearer laptop-tok"
        monkeypatch.setattr(gdrive, "API", f"{drive.url}/drive/v3")
        monkeypatch.setattr(gdrive, "ready", lambda a: True)
        monkeypatch.setattr(gdrive, "session", lambda a: sess)
        monkeypatch.setattr(gdrive, "access_token",
                            lambda a, min_valid_s=0: {"access_token": "runtime-tok", "expiry": time.time() + 3600})

        # Register a dataset AND place it on FakeDrive so the VM pulls it directly via Drive API.
        ds_src = tmp_path / "ds-api"
        ds_src.mkdir()
        (ds_src / "samples.bin").write_bytes(b"D" * 8192)
        storage.init("primary")
        reg = storage.dataset_add(str(ds_src), "apids")
        rc_id = drive.new({"name": "ResearchCompute", "mimeType": "application/vnd.google-apps.folder", "parents": ["root"]})
        ds_root = drive.new({"name": "datasets", "mimeType": "application/vnd.google-apps.folder", "parents": [rc_id]})
        ds_name = drive.new({"name": "apids", "mimeType": "application/vnd.google-apps.folder", "parents": [ds_root]})
        ds_ver = drive.new({"name": reg["version"], "mimeType": "application/vnd.google-apps.folder", "parents": [ds_name]})
        fid = drive.new({"name": "samples.bin", "mimeType": "application/octet-stream", "parents": [ds_ver]})
        drive.blobs[fid] = b"D" * 8192
        drive.items[fid]["size"] = "8192"
        drive.items[fid]["sha256Checksum"] = hashlib.sha256(b"D" * 8192).hexdigest()

        # Verify order: GPU release happens BEFORE Drive output fetch!
        order: list[str] = []
        orig_release = jobs.Engine.release
        orig_fetch = jobs.Engine.fetch_from_drive

        def spy_release(self):
            order.append("release")
            return orig_release(self)

        def spy_fetch(self):
            order.append("fetch_from_drive")
            return orig_fetch(self)

        monkeypatch.setattr(jobs.Engine, "release", spy_release)
        monkeypatch.setattr(jobs.Engine, "fetch_from_drive", spy_fetch)

        cmd = ("python -c \"import os; d=open(os.environ['RCX_DATA_DIR']+'/apids/samples.bin','rb').read();"
               "open(os.environ['RCX_OUTPUT_DIR']+'/out.bin','wb').write(d);"
               "open(os.environ['RCX_CKPT_DIR']+'/c1.bin','wb').write(b'C'*500)\"")
        jid = jobs.submit([_spec(repo, cmd, datasets=["apids"])])[0]
        j = ledger.get_job(jid)
        assert j["state"] == "succeeded", j["result"]
        # Dataset was NOT pushed from laptop via data-upload; VM pulled directly from Drive API!
        assert not (Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / jid / "data-upload").exists()
        # GPU released BEFORE outputs were fetched from Drive!
        assert order == ["release", "fetch_from_drive"]
        assert j["result"]["artifacts"]["source"] == "drive-api"
        assert (paths.RUNS / jid / "outputs" / "r0" / "outputs" / "out.bin").read_bytes() == b"D" * 8192
        # Checkpoints skipped by default, then pulled on demand via rcx pull --checkpoints
        ckpt_local = paths.RUNS / jid / "outputs" / "r0" / "checkpoints" / "c1.bin"
        assert not ckpt_local.exists()
        pulled = jobs.pull_artifacts(jid, checkpoints=True)
        assert pulled["fetched"] and ckpt_local.read_bytes() == b"C" * 500
    finally:
        drive.close()


# --------------------------- 6. >20k-file dataset manifest & partial sweep resume ----

def test_dataset_without_inline_files_manifest_is_pushed_and_verified(repo, inline, monkeypatch, tmp_path):
    from rcx import approval, jobs, ledger, storage

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(approval, "consume_grant", lambda req: {"method": "grant", "grant": "g-t", "ts": 0})
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(tmp_path / "no-consent"))
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
    src = tmp_path / "bigds"
    src.mkdir()
    (src / "f.bin").write_bytes(b"Q" * 128)
    storage.init("primary")
    storage.dataset_add(str(src), "manyfiles")
    orig_dfj = storage.dataset_for_job

    def omit_inline_files(ref, acct):
        out = orig_dfj(ref, acct)
        out.pop("files", None)   # simulates >20,000 files where job.json omits inline manifest
        return out

    monkeypatch.setattr(storage, "dataset_for_job", omit_inline_files)
    jid = jobs.submit([_spec(repo, "python src/train.py", datasets=["manyfiles"])])[0]
    assert ledger.get_job(jid)["state"] == "succeeded", ledger.get_job(jid)["result"]


def test_partial_sweep_resume_restores_existing_runs_without_crashing(tmp_path):
    runner = _load_runner()
    base = tmp_path / "sweep-resume"
    rsrc = tmp_path / "old-run"
    (rsrc / "r000" / "checkpoints").mkdir(parents=True)
    (rsrc / "r000" / "checkpoints" / "step1.bin").write_bytes(b"ckpt0")
    job = {
        "job_id": "j-sw", "remote_dir": str(base),
        "runs": [{"id": "r000", "command": "true"}, {"id": "r001", "command": "true"}],
        "resume_from": str(rsrc),
    }
    base.mkdir()
    (base / "job.json").write_text(json.dumps(job))
    r = runner.Runner(str(base / "job.json"))
    r.stage()
    assert (base / "run" / "r000" / "checkpoints" / "step1.bin").read_bytes() == b"ckpt0"
    assert r.child_env({"id": "r000"}).get("RCX_RESUME") == "1"
    assert "RCX_RESUME" not in r.child_env({"id": "r001"})


# ---------------- 7. Direct Contents API, signed_in retry, gpu_snapshot [N/A] ----

def test_colabcli_direct_contents_api_and_signed_in_retry(monkeypatch, tmp_path):
    from rcx import colabcli, paths

    store: dict[str, dict] = {}
    calls: list[tuple[str, str]] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_PUT(self):
            u = urlparse(self.path)
            qs = parse_qs(u.query)
            if qs.get("colab-runtime-proxy-token") != ["good-tok"]:
                self.send_response(401)
                self.end_headers()
                return
            p = u.path.removeprefix("/api/contents/")
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            calls.append(("PUT", p))
            store[p] = body
            out = json.dumps({"path": p, "type": body.get("type")}).encode()
            self.send_response(201)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

        def do_GET(self):
            u = urlparse(self.path)
            p = u.path.removeprefix("/api/contents/")
            calls.append(("GET", p))
            if p not in store:
                self.send_response(404)
                self.end_headers()
                return
            out = json.dumps(store[p]).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        sf = paths.sessions_file("primary")
        sf.write_text(json.dumps({"s-http": {"name": "s-http", "url": f"http://127.0.0.1:{port}",
                                             "token": "good-tok", "endpoint": "ep-1"}}))
        colabcli.mkdir_remote("primary", "s-http", "/content/rcx/j-http")
        assert ("PUT", "content/rcx") in calls and ("PUT", "content/rcx/j-http") in calls
        src = tmp_path / "hello.bin"
        src.write_bytes(b"\x00\x01hello")
        colabcli.upload_file("primary", "s-http", src, "/content/rcx/j-http/hello.bin")
        dst = tmp_path / "out.bin"
        assert colabcli.download_file("primary", "s-http", "/content/rcx/j-http/hello.bin", dst) is True
        assert dst.read_bytes() == b"\x00\x01hello"
        assert colabcli.download_file("primary", "s-http", "/content/rcx/j-http/missing", dst,
                                      quiet_missing=True) is False
    finally:
        srv.shutdown()

    # Test real signed_in() Keychain retry logic without reloading colabcli
    import rcx_keyring

    colabcli.clear_signed_in_cache()
    attempts = {"n": 0}

    def flaky(acct):
        attempts["n"] += 1
        if attempts["n"] < 2:
            raise RuntimeError("keychain locked")
        return True

    monkeypatch.setattr(rcx_keyring, "token_present", flaky)
    monkeypatch.setattr(time, "sleep", lambda s: None)
    assert _REAL_SIGNED_IN("primary") is True and attempts["n"] == 2
    colabcli.clear_signed_in_cache()


def test_gpu_snapshot_handles_na_values(tmp_path, monkeypatch):
    runner = _load_runner()
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    smi = fake_bin / "nvidia-smi"
    smi.write_text("#!/bin/sh\necho 'NVIDIA A100, 40960, [N/A], [Not Supported], 550.0'\n")
    smi.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}:{os.environ['PATH']}")
    base = tmp_path / "j"
    base.mkdir()
    (base / "job.json").write_text(json.dumps({"job_id": "j", "remote_dir": str(base), "runs": []}))
    r = runner.Runner(str(base / "job.json"))
    gpus = r.gpu_snapshot()
    assert gpus == [{"name": "NVIDIA A100", "memory_total_mb": 40960, "memory_used_mb": 0,
                     "util_pct": 0, "driver": "550.0"}]


# ---------------------- 8. CLI --json gaps, runs prune & guard raw_colab_max_hours ----

def test_cli_json_commands_and_runs_prune(repo, capsys, monkeypatch):
    from rcx import cli, ledger, paths

    # drive --json works
    assert cli.main(["drive", "status", "--offline", "--json"]) == 0
    assert isinstance(json.loads(capsys.readouterr().out), list)

    # data add --json with missing args emits clean JSON error instead of crashing with TypeError
    with pytest.raises(SystemExit):
        cli.main(["data", "add", "--json"])
    err = json.loads(capsys.readouterr().out)
    assert "data add PATH --name NAME" in (err.get("error") or "")

    # local sweep --dry-run --json works cleanly
    monkeypatch.chdir(repo)
    assert cli.main(["sweep", "--target", "cpu", "--kind", "test", "--grid", "a=1,2", "--dry-run", "--json",
                     "--", "echo", "{a}"]) == 0
    sw = json.loads(capsys.readouterr().out)
    assert sw["dry_run"] is True and sw["runs"] == 2

    # runs prune deletes old terminal runs only, never active runs
    old_dir = paths.RUNS / "j-20200101-000000-old001"
    old_dir.mkdir(parents=True, exist_ok=True)
    (old_dir / "x.bin").write_bytes(b"1234")
    ledger.upsert_job({"id": old_dir.name, "created": 1000.0, "state": "succeeded", "target": "colab",
                       "account": "primary", "accelerator": "T4"})
    act_dir = paths.RUNS / "j-20200101-000000-act001"
    act_dir.mkdir(parents=True, exist_ok=True)
    ledger.upsert_job({"id": act_dir.name, "created": 1000.0, "state": "running", "target": "colab",
                       "account": "primary", "accelerator": "T4"})
    assert cli.main(["runs", "prune", "--older-than", "1", "--json"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["applied"] is False and any(r["job"] == old_dir.name for r in dry["runs"])
    assert all(r["job"] != act_dir.name for r in dry["runs"]) and old_dir.exists()
    assert cli.main(["runs", "prune", "--older-than", "1", "--apply", "--json"]) == 0
    assert not old_dir.exists() and act_dir.exists()
    ledger.update_job(act_dir.name, state="stopped")
    shutil.rmtree(act_dir, ignore_errors=True)


def test_guard_raw_colab_uses_raw_colab_max_hours(monkeypatch, no_keychain_no_dialog):
    from rcx import accounts, colabcli, config, guard, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setenv("RCX_ACCOUNT", "primary")
    # Even with max_job_hours=11.5 (A100 @ 9 CU/h * 11.5 = 103.5 > 40 cap), raw_colab_max_hours=2 allows 18 CU <= 40.
    monkeypatch.setitem(config.load()["budget"], "max_job_hours", 11.5)
    monkeypatch.setitem(config.load()["budget"], "max_job_cu", 40)
    monkeypatch.setitem(config.load()["budget"], "raw_colab_max_hours", 2)
    rc = guard.main(["new", "-s", "g-a100", "--gpu", "A100"])
    assert rc == 0
    colabcli.run("primary", ["stop", "-s", "g-a100"])
    ledger.runtime_stopped("primary", "g-a100")


def test_no_drive_disables_relay_and_stop_before_provision_is_clean(repo, inline, monkeypatch):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "python src/train.py", use_drive=False, require_drive=False)])[0]
    rj = json.loads((paths.RUNS / jid / "remote_job.json").read_text())
    assert rj["relay"] is False
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded" and "relay" not in j["result"]

    # Stopping a job in provisioning (before any runtime exists) sets stopped cleanly without colab upload
    jid2 = "j-20260101-000000-prov01"
    ledger.upsert_job({"id": jid2, "created": time.time(), "state": "provisioning", "target": "colab",
                       "account": "primary", "accelerator": "T4", "session": "rcx-prov01",
                       "spec": {}, "result": {"phase": "provisioning"}})
    jobs.stop(jid2)
    assert ledger.get_job(jid2)["state"] == "stopped"

