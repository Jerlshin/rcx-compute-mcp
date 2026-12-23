"""Safety-critical behaviour (Phase III audit): each test names the failure it prevents."""
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import conftest
import pytest

FAKE = Path(os.environ["FAKE_COLAB_STATE"])


def _server(account="primary"):
    f = FAKE / account / "server.json"
    return json.loads(f.read_text()) if f.exists() else {"balance": 100.0, "sessions": {}}


def _calls():
    f = FAKE / "calls.log"
    return [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []


@pytest.fixture
def inline(monkeypatch):
    from rcx import accounts, jobs

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)


def _spec(repo, command, **kw):
    from rcx import jobs

    return jobs.JobSpec(runs=[{"id": "r0", "command": command}], repo=str(repo), accelerator=kw.pop("acc", "T4"),
                        max_hours=kw.pop("max_hours", 1), **kw)


def _commit(repo, msg="x"):
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg],
                   check=True)


# ---------------------------------------------------------- path traversal ----

def test_symlinked_parent_directory_is_never_read(repo, tmp_path):
    """A tracked file under a directory later replaced by a link must not leak outside files."""
    from rcx import snapshot

    (repo / "sub").mkdir()
    (repo / "sub" / "x.py").write_text("print('in repo')\n")
    _commit(repo)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "x.py").write_text("OUTSIDE_SECRET_CONTENT\n")
    shutil.rmtree(repo / "sub")
    conftest.link_dir(repo / "sub", outside)
    include = "sub/x.py"
    if conftest.can_symlink():
        (repo / "link.txt").symlink_to(outside / "x.py")
        include = "link.txt"
    with pytest.raises(SystemExit, match="outside the repository"):
        snapshot.build(repo, mode="worktree", includes=[include], write=False)
    s = snapshot.build(repo, mode="worktree", write=False)
    paths_ = {f["path"] for f in s.files}
    assert "sub/x.py" not in paths_ and "link.txt" not in paths_
    assert {"path": "sub/x.py", "reason": "symlink/outside-repo"} in s.excluded
    # committed mode reads git objects, never the filesystem
    c = snapshot.build(repo, mode="committed", write=False)
    assert any(f["path"] == "sub/x.py" for f in c.files)


def test_runner_refuses_unsafe_archive_members(tmp_path):
    import hashlib

    runner = conftest.load_runner()
    for i, evil in enumerate(("../escape.txt", "/abs.txt", "link")):
        base = tmp_path / f"case{i}"
        base.mkdir()
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            if evil == "link":
                ti = tarfile.TarInfo("link")
                ti.type, ti.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tf.addfile(ti)
            else:
                ti = tarfile.TarInfo(evil)
                ti.size = 1
                tf.addfile(ti, io.BytesIO(b"x"))
        data = buf.getvalue()
        (base / "snap.000").write_bytes(data)
        job = {"remote_dir": str(base), "job_id": "j", "runs": [], "snapshot_parts": ["snap.000"],
               "snapshot_sha256": hashlib.sha256(data).hexdigest()}
        (base / "job.json").write_text(json.dumps(job))
        r = runner.Runner(str(base / "job.json"))
        with pytest.raises(RuntimeError, match="unsafe path"):
            r.setup()
        assert not (tmp_path / "escape.txt").exists() and not (base / "src" / "link").exists()


# ---------------------------------------------------- budget race / locks ----

def test_concurrent_provisioning_cannot_exceed_the_concurrency_limit(repo, monkeypatch):
    """Three jobs approved together, provisioned at the same moment, limit 2 -> exactly 2 runtimes. The third
    waits for a free slot (here: until its short capacity deadline) instead of exceeding the limit."""
    from rcx import accounts, approval, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: 0)
    approval.authorize_repo(str(repo), "research")
    ids = jobs.submit([_spec(repo, "python src/slow.py", account="primary") for _ in range(2)]) + \
        jobs.submit([_spec(repo, "python src/slow.py", account="primary")])
    assert len(ids) == 3
    engines = [jobs.Engine(i) for i in ids]
    results = {}
    threads = [threading.Thread(target=lambda e=e: results.__setitem__(e.id, e.provision())) for e in engines]
    for t in threads:
        t.start()
    for t in threads:
        t.join(60)
    assert sorted(results.values()) == [False, True, True]
    assert len(_server()["sessions"]) == 2
    queued = [i for i in ids if ledger.get_job(i)["state"] == "unavailable"]
    assert len(queued) == 1 and "already active" in ledger.get_job(queued[0])["result"]["error"]
    for e in engines:
        if results[e.id]:
            e.release()
    assert _server()["sessions"] == {}


# ---------------------------------------------------- provider-side release ----

def test_release_is_verified_on_the_provider_even_when_stop_silently_fails(repo, inline, monkeypatch, tmp_path):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_STOP_LEAK_ONCE", str(tmp_path / "leaked"))
    jid = jobs.submit([_spec(repo, "python src/train.py")])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded"
    rel = j["result"]["release"]
    assert rel["verified"] is True and len(rel["log"]) >= 2  # name stop leaked, endpoint stop worked
    assert (tmp_path / "leaked").exists()
    assert _server()["sessions"] == {} and not ledger.open_runtimes("primary")
    assert rel["assignments_after"] == 0 and rel["rate_after"] == 0


def test_reaper_stops_a_leaked_rcx_runtime_by_endpoint_instead_of_calling_it_an_orphan(repo, inline, monkeypatch):
    from rcx import colabcli, ledger, reaper

    colabcli.run("primary", ["new", "-s", "leaky", "--gpu", "T4"], check=True)
    ep = colabcli.session_endpoint("primary", "leaky")
    ledger.upsert_job({"id": "j-leak", "state": "succeeded", "account": "primary", "accelerator": "T4",
                       "target": "colab", "created": time.time()}) if hasattr(ledger, "upsert_job") else None
    ledger.runtime_started("primary", "leaky", "T4", "j-leak", "rcx-job", rate=1.5, endpoint=ep)
    # the CLI dropped its local record, the server still has the runtime
    sf = colabcli.paths.sessions_file("primary")
    d = json.loads(sf.read_text())
    d.pop("leaky")
    sf.write_text(json.dumps(d))
    actions = reaper.reap(quiet=True)
    assert not any("ORPHAN" in a and ep in a for a in actions), actions
    assert "leaky" not in _server()["sessions"]
    assert not [r for r in ledger.open_runtimes("primary") if r["session"] == "leaky"]


# ---------------------------------------------------------- approvals ----

def test_rolled_back_grant_file_cannot_replay_a_used_grant(no_keychain_no_dialog):
    from rcx import approval, paths

    approval.create_grant(accounts=["primary"], accelerators=["T4"], max_jobs=1, max_cu=5, max_hours_per_job=1,
                          hours_valid=1, repos=None)
    snapshot_before = paths.GRANTS.read_text()
    req = approval.Request("run-job", "primary", "", accelerator="T4", est_cu=1, max_hours=1)
    assert approval.consume_grant(req)
    paths.GRANTS.write_text(snapshot_before)  # attacker/agent restores the old, validly signed file
    assert approval.consume_grant(req) is None


def test_guard_refuses_stop_all(monkeypatch):
    from rcx import guard

    from rcx.platform import host

    monkeypatch.setattr(host, "exec_replace", lambda *a: (_ for _ in ()).throw(AssertionError("must not exec")))
    with pytest.raises(SystemExit) as e:
        guard.main(["stop", "--all"])
    assert e.value.code == 2


def test_legacy_shared_token_file_blocks_every_colab_call(monkeypatch, tmp_path):
    from rcx import colabcli

    f = tmp_path / "token.json"
    f.write_text("{}")
    monkeypatch.setattr(colabcli, "LEGACY_TOKEN", f)
    with pytest.raises(colabcli.ColabError, match="share it between accounts"):
        colabcli.colab_env("primary")


# ---------------------------------------------------------- eligibility ----

def test_provider_ineligible_accelerators_are_never_planned_or_allocated(repo, monkeypatch):
    from rcx import budget, colabcli, router
    from rcx import jobs

    monkeypatch.setenv("FAKE_INELIGIBLE", "T4,H100")
    info = colabcli.eligibility("primary", max_age_s=0)
    assert info["ineligibleGpus"] == ["T4", "H100"]
    chk, *_ = budget.check_job("primary", "T4", 1, usage=colabcli.Usage(100, 0, 0))
    assert any("not eligible" in v for v in chk.violations)
    d = router.route(jobs._workload(_spec(repo, "python train.py", acc="auto", params_b=7, method="qlora")))
    assert d.accelerator != "T4" and d.accelerator == "L4"


# ---------------------------------------------------------- storage ----

def test_primary_drive_jobs_refused_while_drive_is_not_syncing(repo, inline, monkeypatch):
    from rcx import approval, jobs, storage

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(storage, "primary_storage_synced", lambda: (False, "Drive for desktop is not running"))
    with pytest.raises(SystemExit, match="not running"):
        jobs.submit([_spec(repo, "python src/train.py")])
    ids = jobs.submit([_spec(repo, "python src/train.py", use_drive=False)])
    assert ids



def test_secondary_dataset_job_refused_before_approval_when_datasets_are_not_shared(repo, inline, monkeypatch,
                                                                                   no_keychain_no_dialog):
    """Live finding 2026-12-05: without the Viewer share a secondary run would provision, then fail staging."""
    from rcx import approval, jobs, storage

    storage.init("primary")
    src = repo.parent / "ds-unshared"
    src.mkdir(exist_ok=True)
    (src / "x.bin").write_bytes(b"x")
    storage.dataset_add(str(src), "tiny")
    approval.authorize_repo(str(repo), "research")
    from rcx import config
    monkeypatch.setitem(config.load()["autonomy"], "drive_api_all_accounts", False)   # legacy isolation only
    monkeypatch.setattr(storage, "datasets_shared", lambda: (False, "ResearchCompute/datasets is not shared"))
    before = len(no_keychain_no_dialog["human_calls"])
    with pytest.raises(SystemExit, match="not shared.*Nothing was provisioned"):
        jobs.submit([_spec(repo, "true", account="secondary", datasets=["tiny"])])
    assert len(no_keychain_no_dialog["human_calls"]) == before  # no approval was even requested

def test_integrity_manifest_and_drive_readback(repo, inline):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "python src/train.py", experiment="integ")])[0]
    j = ledger.get_job(jid)
    st = json.loads((paths.RUNS / jid / "status.json").read_text())
    integ = st["integrity"]
    assert integ["files"] >= 3 and integ["drive_checked"] == integ["files"]
    assert not integ["drive_mismatch"] and not integ["drive_missing"]
    assert j["result"]["artifacts"]["verified_files"] >= 2 and not j["result"]["artifacts"]["mismatched_files"]
    drive = Path(os.environ["RCX_VM_CONTENT"]) / "drive/MyDrive/ResearchCompute/runs/myrepo/integ" / jid / "_rcx"
    files = json.loads((drive / "files.json").read_text())
    assert "r0/checkpoints/ckpt-1.bin" in files
    man = json.loads((drive / "manifest.json").read_text())
    assert man["provenance"]["commit"] and any(f["path"] == "src/train.py" for f in man["files"])


def test_drive_consent_is_requested_once_then_mount_retries_silently(repo, inline, monkeypatch, tmp_path):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    consent = tmp_path / "consent"
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(consent))
    monkeypatch.setenv("RCX_DRIVE_WAIT_S", "6")
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)

    def human_clicks_approve():
        asked = consent.with_suffix(".asked")
        for _ in range(1200):           # up to 60 s: provisioning alone can take over 10 s on a busy Windows PC
            if asked.exists():
                time.sleep(0.5)
                consent.write_text("granted")
                return
            time.sleep(0.05)

    threading.Thread(target=human_clicks_approve, daemon=True).start()
    jid = jobs.submit([_spec(repo, "python src/train.py")])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded" and j["result"]["drive_mounted"] is True
    browsers = consent.with_suffix(".asked").read_text().split()
    assert browsers[0] == "default-browser" and all(b == "true" for b in browsers[1:])
    assert (paths.RUNS / jid / "drive_consent_url.txt").read_text().startswith("https://accounts.example.test")


# ---------------------------------------------------------- resume ----

def test_resume_without_checkpoints_fails_loudly_instead_of_restarting(repo, inline):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    first = jobs.submit([_spec(repo, "python src/fail.py")])[0]
    assert ledger.get_job(first)["state"] == "failed"
    before = {j["id"] for j in ledger.list_jobs(limit=500)}
    # refused on the laptop BEFORE any job or GPU exists (it used to allocate, then fail on the runtime)
    with pytest.raises(SystemExit, match="no checkpoint"):
        jobs.resume(first)
    assert {j["id"] for j in ledger.list_jobs(limit=500)} == before


def test_resume_restores_checkpoints_and_signals_resume(repo, inline):
    from rcx import approval, jobs, ledger, paths

    (repo / "src" / "resumable.py").write_text(
        "import os, json\n"
        "ck = os.environ['RCX_CKPT_DIR']\n"
        "if os.environ.get('RCX_RESUME') == '1':\n"
        "    assert os.path.exists(os.path.join(ck, 'ckpt-1.bin')), 'checkpoint missing'\n"
        "    open(os.path.join(os.environ['RCX_OUTPUT_DIR'], 'resumed.json'), 'w').write("
        "json.dumps({'from': os.environ['RCX_RESUME_FROM']}))\n"
        "else:\n"
        "    open(os.path.join(ck, 'ckpt-1.bin'), 'wb').write(b'state')\n")
    _commit(repo, "resumable")
    approval.authorize_repo(str(repo), "research")
    first = jobs.submit([_spec(repo, "python src/resumable.py", experiment="res")])[0]
    assert ledger.get_job(first)["state"] == "succeeded"
    second = jobs.resume(first)
    sid = second[0] if isinstance(second, list) else second
    j = ledger.get_job(sid)
    assert j["state"] == "succeeded", j
    out = json.loads((paths.RUNS / sid / "outputs/r0/outputs/resumed.json").read_text())
    assert out["from"].endswith(first)


# ---------------------------------------------------------- CLI output ----

def test_json_output_is_clean_on_stdout(capsys):
    from rcx import cli

    assert cli.main(["usage", "--json"]) == 0
    out = capsys.readouterr().out
    data = json.loads(out)
    assert {d["account"] for d in data} == {"primary", "secondary"}
    assert cli.main(["gpus", "--json"]) == 0
    g = json.loads(capsys.readouterr().out)
    h100 = next(x for x in g if x["accelerator"] == "H100")
    assert h100["eligible"] == {"primary": False, "secondary": False}


@pytest.mark.skipif(sys.platform != "darwin", reason="checks the macOS `security` call")
def test_token_presence_check_uses_real_home_and_never_reads_the_secret(monkeypatch):
    """An agent wrapper may run with another HOME; the login keychain must still be found, without reading the token."""
    import pwd
    import subprocess as sp

    import rcx_keyring

    seen = {}

    def fake_run(cmd, **kw):
        seen.update(cmd=cmd, env=kw["env"])
        return sp.CompletedProcess(cmd, 0 if "primary" in cmd[3] else 44)

    monkeypatch.setenv("HOME", "/tmp/somewhere-else")
    monkeypatch.setattr(sp, "run", fake_run)
    assert rcx_keyring.token_present("primary") is True
    assert seen["env"]["HOME"] == pwd.getpwuid(os.getuid()).pw_dir
    assert "-w" not in seen["cmd"] and "-g" not in seen["cmd"]
    assert seen["cmd"][3] == "research-compute/colab/primary/google-colab-cli"
    assert rcx_keyring.token_present("secondary") is False


def test_registered_dataset_is_staged_to_the_ssd_and_hash_verified(repo, inline, tmp_path):
    from rcx import approval, jobs, ledger, paths, storage

    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "data.bin").write_bytes(b"A" * 4096)
    storage.init("primary")
    reg = storage.dataset_add(str(tmp_path / "ds"), "tiny")
    vm_drive = Path(os.environ["RCX_VM_CONTENT"]) / "drive/MyDrive/ResearchCompute"

    def sync_to_cloud():  # what Drive for desktop does
        shutil.copytree(storage.local_root("primary") / "datasets", vm_drive / "datasets", dirs_exist_ok=True)

    sync_to_cloud()
    approval.authorize_repo(str(repo), "research")
    cmd = "python -c \"import os;d=open(os.environ['RCX_DATA_DIR']+'/tiny/data.bin','rb').read();" \
          "open(os.environ['RCX_OUTPUT_DIR']+'/n.txt','w').write(str(len(d)))\""
    ok = jobs.submit([_spec(repo, cmd, datasets=["tiny"])])[0]
    assert ledger.get_job(ok)["state"] == "succeeded", ledger.get_job(ok)
    assert (paths.RUNS / ok / "outputs/r0/outputs/n.txt").read_text() == "4096"
    assert "verified (sha256)" in (paths.RUNS / ok / "status.json").read_text()
    # same size, different bytes on the cloud copy: staging must refuse it
    (vm_drive / reg["path"] / "data.bin").write_bytes(b"B" * 4096)
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "rcx-data", ignore_errors=True)
    bad = jobs.submit([_spec(repo, cmd, datasets=["tiny"])])[0]
    j = ledger.get_job(bad)
    assert j["state"] in ("failed", "error"), j
    assert "sha256 mismatch" in json.dumps(j["result"]) + (paths.RUNS / bad / "status.json").read_text()
    # an extra file planted next to the dataset on Drive is never staged silently
    sync_to_cloud()
    (vm_drive / reg["path"] / "planted.py").write_text("print('not part of the dataset')")
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "rcx-data", ignore_errors=True)
    extra = jobs.submit([_spec(repo, cmd, datasets=["tiny"])])[0]
    assert ledger.get_job(extra)["state"] in ("failed", "error")
    assert "unexpected file" in (paths.RUNS / extra / "status.json").read_text()


def test_rcx_runs_with_the_real_home_but_local_jobs_get_the_agents_home(repo, monkeypatch):
    """An agent HOME has no login keychain; rcx pins HOME for itself, not for the user's job."""
    from rcx import cli, paths

    monkeypatch.setenv("HOME", "/tmp/agent-home-x")
    monkeypatch.delenv("RCX_CALLER_HOME", raising=False)
    monkeypatch.chdir(repo)
    before = set(paths.RUNS.glob("j-*")) if paths.RUNS.exists() else set()
    rc = cli.main(["run", "--target", "cpu", "--kind", "debug", "--detach", "--",
                   "sh", "-c", 'echo "$HOME" > "$RCX_OUTPUT_DIR/home.txt"'])
    assert rc == 0
    assert os.environ["HOME"] == str(paths.REAL_HOME) and os.environ["RCX_CALLER_HOME"] == "/tmp/agent-home-x"
    (new,) = set(paths.RUNS.glob("j-*")) - before
    assert (new / "run/r0/outputs/home.txt").read_text().strip() == "/tmp/agent-home-x"


@pytest.mark.parametrize("mount_timeout", [False, True])
def test_unattended_grant_job_runs_without_drive_consent_and_relays_checkpoints(repo, inline, monkeypatch,
                                                                               tmp_path, mount_timeout):
    """Fully autonomous: a grant approves the job, nobody grants Drive consent, the job still runs; new run files
    reach the primary storage through the laptop relay (sha256-verified) and the runtime is released."""
    from rcx import approval, jobs, ledger, storage

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(approval, "consume_grant", lambda req: {"method": "grant", "grant": "g-test", "ts": 0})
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(tmp_path / "never-granted"))
    if mount_timeout:
        def time_out(self, *, open_browser):
            raise subprocess.TimeoutExpired("colab drivemount", 240)

        monkeypatch.setattr(jobs.Engine, "_drivemount", time_out)
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
    src = tmp_path / "relay-ds"
    src.mkdir()
    (src / "x.bin").write_bytes(b"x" * 1000)
    storage.init("primary")
    storage.dataset_add(str(src), "relayds")
    cmd = ("python -c \"import os;d=open(os.environ['RCX_DATA_DIR']+'/relayds/x.bin','rb').read();"
           "p=os.environ['RCX_CKPT_DIR'];os.makedirs(p,exist_ok=True);open(p+'/ckpt.bin','wb').write(d*3);"
           "open(os.environ['RCX_OUTPUT_DIR']+'/n.txt','w').write(str(len(d)))\"")
    jid = jobs.submit([_spec(repo, cmd, datasets=["relayds"])])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    assert j["spec"]["unattended"] and j["result"]["drive_mounted"] is False
    archive = storage.local_root("primary") / "runs" / "myrepo" / "default" / jid
    assert (archive / "r0" / "checkpoints" / "ckpt.bin").read_bytes() == b"x" * 3000
    assert (archive / "r0" / "outputs" / "n.txt").read_text() == "1000"
    pers = j["result"]["persistence"]
    assert pers["verified"] is True and pers["method"].startswith("laptop relay"), pers
    assert j["result"]["release"]["verified"]


def test_agents_never_wait_on_a_dialog_but_setup_steps_still_need_the_human(monkeypatch, no_keychain_no_dialog):
    from rcx import approval

    monkeypatch.setenv("CLAUDECODE", "1")
    shown = []
    monkeypatch.setattr(approval, "_dialog", lambda req, t: shown.append(req.action) or (True, "dialog"))
    monkeypatch.setattr(approval.util, "gui_available", lambda: True)
    monkeypatch.setattr(approval.util, "notify", lambda *a, **k: None)
    human = no_keychain_no_dialog["real_human"]
    with pytest.raises(approval.NotApproved, match="no grant covers"):
        human(approval.Request("run-job", "primary", "run something"))
    assert shown == []
    human(approval.Request("grant", "primary", "create a grant"))
    assert shown == ["grant"]


def test_folder_tree_authorisation_covers_new_repos_but_not_employer_paths(tmp_path, monkeypatch):
    from rcx import approval, config

    tree = tmp_path / "research"
    (tree / "proj-a").mkdir(parents=True)
    (tree / "IndustryWork" / "proj-b").mkdir(parents=True)
    approval.authorize_repo(str(tree), "research", tree=True)
    assert approval.repo_status(str(tree / "proj-a"))["classification"] == "research"
    monkeypatch.setitem(config.load()["policy"], "employer_path_markers", ["/IndustryWork/"])
    assert approval.repo_status(str(tree / "IndustryWork" / "proj-b")) is None
    assert approval.repo_status(str(tmp_path / "elsewhere")) is None
    approval.revoke_repo(str(tree))
    assert approval.repo_status(str(tree / "proj-a")) is None


def test_auto_mode_runs_everything_without_any_human_step(repo, inline, monkeypatch, tmp_path, no_keychain_no_dialog):
    """Default approval mode "auto": nobody is asked anything. An unauthorised repo is authorised on first use, a
    secondary-account job with a dataset runs without the Drive API or a share, Google's Drive consent is never
    requested in a browser, and checkpoints still reach the primary storage (laptop relay: no Drive API access is
    configured in this test), sha256-verified."""
    from rcx import approval, config, jobs, ledger, storage

    monkeypatch.setitem(config.load()["approval"], "mode", "auto")
    monkeypatch.setattr(approval, "human", no_keychain_no_dialog["real_human"])   # the real one, in auto mode
    monkeypatch.setattr(storage, "datasets_shared", lambda: (False, "no manual share exists"))
    consent = tmp_path / "never-granted"
    monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(consent))
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
    src = tmp_path / "auto-ds"
    src.mkdir()
    (src / "y.bin").write_bytes(b"y" * 500)
    storage.init("primary")
    storage.dataset_add(str(src), "autods")
    assert approval.repo_status(str(repo)) is None
    cmd = ("python -c \"import os;d=open(os.environ['RCX_DATA_DIR']+'/autods/y.bin','rb').read();"
           "p=os.environ['RCX_CKPT_DIR'];os.makedirs(p,exist_ok=True);open(p+'/c.bin','wb').write(d*2)\"")
    jid = jobs.submit([_spec(repo, cmd, datasets=["autods"], account="secondary")])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    assert j["approval"]["method"] == "auto" and j["spec"]["dataset_share"] == {"autods": "primary-drive"}
    assert approval.repo_status(str(repo))["classification"] == "research"
    assert no_keychain_no_dialog["human_calls"] == []
    asked = consent.with_suffix(".asked")
    # a secondary runtime never mounts (its own Drive is not the storage), so no consent is ever involved
    assert not asked.exists() or "default-browser" not in asked.read_text().split()
    assert not any(c["argv"][:1] == ["drivemount"] and j["session"] in c["argv"] for c in _calls())
    archive = storage.local_root("primary") / "runs" / "myrepo" / "default" / jid
    assert (archive / "r0" / "checkpoints" / "c.bin").read_bytes() == b"y" * 1000
    assert j["result"]["persistence"]["verified"] is True
    assert j["result"]["release"]["verified"]


REAL_RATES = "T4=1.32,L4=2.73,G4=9,A100=15"


def _gpu_calls(acc):
    log = Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log"
    lines = log.read_text().splitlines() if log.exists() else []
    return sum(1 for line in lines if '"new"' in line and f'"{acc}"' in line)


def test_no_capacity_waits_and_retries_instead_of_failing(repo, inline, monkeypatch):
    """Colab's HTTP 503 (no free G4) no longer ends the job: it waits, retries the requested GPU and starts
    when capacity appears. Nothing is allocated while it waits."""
    from rcx import approval, config, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_RATES", REAL_RATES)
    monkeypatch.setitem(config.load()["capacity"], "retry_minutes", 0.005)
    monkeypatch.setenv("FAKE_503", "G4=2")
    (Path(os.environ["FAKE_COLAB_STATE"]) / "503-G4").unlink(missing_ok=True)
    jid = jobs.submit([_spec(repo, "python src/train.py", acc="G4", budget_cu=20, account="primary",
                             capacity_wait_minutes=1)])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded" and j["accelerator"] == "G4", j["result"]
    assert j["result"]["capacity_attempts"] == 2 and "waiting" in j["result"]["timeline"]
    assert ledger.availability_streak("primary", "G4")["ok"] is True


def test_no_capacity_gives_up_at_the_deadline(repo, inline, monkeypatch):
    from rcx import approval, config, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_RATES", REAL_RATES)
    monkeypatch.setitem(config.load()["capacity"], "retry_minutes", 0.005)
    monkeypatch.setenv("FAKE_503", "G4")
    jid = jobs.submit([_spec(repo, "python src/train.py", acc="G4", budget_cu=20, capacity_wait_minutes=0.25)])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "unavailable" and "could not allocate G4" in j["result"]["error"]
    assert "Colab returned HTTP 503" in j["result"]["error"]
    assert j["result"]["capacity_attempts"] >= 2
    assert ledger.availability_streak("primary", "G4")["count"] >= 2


def test_auto_gpu_falls_back_to_other_fitting_gpus_and_skips_ones_that_keep_failing(repo, inline, monkeypatch):
    """--gpu auto: when the cheapest fitting GPU (G4 for ~30 GB) has no capacity, the next fitting one (A100) on
    the SAME account is used. After repeated failures G4 is tried last, so the next job starts straight away."""
    from rcx import approval, config, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_RATES", REAL_RATES)
    monkeypatch.setitem(config.load()["capacity"], "retry_minutes", 0.005)
    monkeypatch.setenv("FAKE_503", "G4")
    from rcx import budget, router

    rates = {"T4": 1.3, "L4": 2.7, "G4": 9.0, "A100": 15.0}
    fake = lambda a: budget.Rate(a.upper(), rates.get(a.upper(), 18.0), "test")   # noqa: E731
    monkeypatch.setattr(budget, "rate_for", fake)
    monkeypatch.setattr(router.budget, "rate_for", fake)
    for _ in range(2):
        jid = jobs.submit([_spec(repo, "python src/train.py", acc="auto", vram_gb=30, budget_cu=40)])[0]
        j = ledger.get_job(jid)
        assert j["state"] == "succeeded" and j["accelerator"] == "A100" and j["account"] == "primary", j["result"]
        assert j["spec"]["auto_fallbacks"][:1] == ["A100"]
    before = _gpu_calls("G4")
    jid = jobs.submit([_spec(repo, "python src/train.py", acc="auto", vram_gb=30, budget_cu=40)])[0]
    assert ledger.get_job(jid)["accelerator"] == "A100" and _gpu_calls("G4") == before   # G4 not even tried


def test_stopping_a_job_that_waits_for_capacity(repo, inline, monkeypatch):
    from rcx import approval, config, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_RATES", REAL_RATES)
    monkeypatch.setitem(config.load()["capacity"], "retry_minutes", 0.02)
    monkeypatch.setitem(config.load()["capacity"], "wait_minutes", 2)    # one slow round must not use up the wait
    monkeypatch.setenv("FAKE_503", "G4")

    def stop_when_waiting():
        for _ in range(1200):
            w = [j for j in ledger.list_jobs(states=("waiting",))]
            if w:
                jobs.stop(w[0]["id"])
                return
            time.sleep(0.05)

    threading.Thread(target=stop_when_waiting, daemon=True).start()
    jid = jobs.submit([_spec(repo, "python src/train.py", acc="G4", budget_cu=20, account="primary")])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "stopped", j["result"]
    assert all(r["job_id"] != jid for r in ledger.open_runtimes("primary"))      # nothing was ever allocated


def test_primary_runtime_uploads_straight_to_drive_without_the_laptop(repo, inline, monkeypatch, tmp_path,
                                                                     no_keychain_no_dialog):
    """No Drive mount (consent never given): a PRIMARY runtime uploads checkpoints and outputs straight to the
    primary's Google Drive through the Drive API with a short-lived access token from the laptop. Nothing goes
    through the laptop relay, Google's sha256 matches, and the runtime never sees a refresh token. A SECONDARY
    runtime does exactly the same into the SAME primary Drive (one storage, many compute accounts); only with
    [autonomy] drive_api_all_accounts = false does it fall back to the relay."""
    import requests

    from rcx import approval, config, gdrive, jobs, ledger
    from fake_drive_http import FakeDrive

    drive = FakeDrive({"runtime-tok", "laptop-tok"})
    try:
        monkeypatch.setitem(config.load()["approval"], "mode", "auto")
        monkeypatch.setattr(approval, "human", no_keychain_no_dialog["real_human"])
        monkeypatch.setenv("FAKE_DRIVE_CONSENT_FILE", str(tmp_path / "never-granted"))
        shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "drive", ignore_errors=True)
        sess = requests.Session()
        sess.headers["Authorization"] = "Bearer laptop-tok"
        monkeypatch.setattr(gdrive, "API", f"{drive.url}/drive/v3")
        monkeypatch.setattr(gdrive, "ready", lambda a: True)
        monkeypatch.setattr(gdrive, "session", lambda a: sess)
        minted = []
        monkeypatch.setattr(gdrive, "access_token", lambda a, min_valid_s=0: minted.append(a) or {
            "access_token": "runtime-tok", "expiry": time.time() + 3600})
        cmd = ("python -c \"import os;p=os.environ['RCX_CKPT_DIR'];os.makedirs(p,exist_ok=True);"
               "open(p+'/c.bin','wb').write(os.urandom(150000));"
               "open(os.environ['RCX_OUTPUT_DIR']+'/m.txt','w').write('ok')\"")
        jid = jobs.submit([_spec(repo, cmd)])[0]
        j = ledger.get_job(jid)
        r = j["result"]
        assert j["state"] == "succeeded", r
        assert r["drive_mounted"] is False and r["drive_api"] is True and "relay" not in r
        assert not any(c["argv"][:1] == ["drivemount"] and j["session"] in c["argv"] for c in _calls())
        on_drive = drive.files()
        base = f"ResearchCompute/runs/myrepo/default/{jid}"
        vm = Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / jid
        assert on_drive[f"{base}/r0/checkpoints/c.bin"] == (vm / "runs" / "r0" / "checkpoints" / "c.bin").read_bytes() \
            if (vm / "runs").exists() else len(on_drive[f"{base}/r0/checkpoints/c.bin"]) == 150000
        assert on_drive[f"{base}/r0/outputs/m.txt"] == b"ok"
        assert r["persistence"]["verified"] is True
        assert r["persistence"]["google_drive"]["verified"] == r["persistence"]["google_drive"]["files"] >= 2
        assert r.get("primary_copy") is None                 # nothing copied through the laptop
        tok_p = vm / "drive_token.json"                     # deleted at exit unless the laptop pushed one after
        assert not tok_p.exists() or set(json.loads(tok_p.read_text())) == {"access_token", "expiry"}  # no refresh token

        # a SECONDARY runtime writes straight into the SAME primary Drive with the primary's short-lived token
        # (its dataset comes from the laptop when the primary's cloud copy is not verifiable, sha256-checked)
        from rcx import storage
        storage.init("primary")
        dsrc = tmp_path / "sec-ds"
        dsrc.mkdir()
        (dsrc / "d.bin").write_bytes(b"d" * 777)
        storage.dataset_add(str(dsrc), "secds")
        minted.clear()
        cmd2 = cmd[:-1] + ";open(os.environ['RCX_OUTPUT_DIR']+'/n.txt','w').write(str(len(open(os.environ['RCX_DATA_DIR']+'/secds/d.bin','rb').read())))\""
        jid2 = jobs.submit([_spec(repo, cmd2, account="secondary", datasets=["secds"])])[0]
        j2 = ledger.get_job(jid2)
        r2 = j2["result"]
        assert j2["state"] == "succeeded" and r2.get("drive_api") is True, r2
        assert r2["drive_api_account"] == "primary" and set(minted) == {"primary"}
        assert "relay" not in r2 and r2.get("primary_copy") is None
        assert not any(c["argv"][:1] == ["drivemount"] and j2["session"] in c["argv"] for c in _calls())
        base2 = f"ResearchCompute/runs/myrepo/default/{jid2}"
        assert drive.files()[f"{base2}/r0/outputs/m.txt"] == b"ok"
        assert drive.files()[f"{base2}/r0/outputs/n.txt"] == b"777"
        assert j2["spec"]["dataset_share"] == {"secds": "primary-drive"}
        assert not storage.dataset_resolve("secds")["info"].get("shared_with")   # nothing shared with secondary
        assert len(drive.files()[f"{base2}/r0/checkpoints/c.bin"]) == 150000
        assert r2["persistence"]["verified"] is True
        assert not any(k.startswith("ResearchCompute-secondary") for k in drive.files())

        # legacy isolation: the secondary never receives primary credentials and uses the relay
        monkeypatch.setitem(config.load()["autonomy"], "drive_api_all_accounts", False)
        jid3 = jobs.submit([_spec(repo, cmd, account="secondary")])[0]
        j3 = ledger.get_job(jid3)
        assert j3["state"] == "succeeded" and not j3["result"].get("drive_api"), j3["result"]
        assert not (Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / jid3 / "drive_token.json").exists()
        assert j3["result"]["persistence"]["verified"] is True        # through the relay
        assert (Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / jid3 / "relay" / "ack").read_text().strip() != ""
    finally:
        drive.close()
