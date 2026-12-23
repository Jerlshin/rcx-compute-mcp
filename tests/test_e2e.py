"""End-to-end: real engine + real remote runner against the fake Colab CLI and a fake VM disk."""
import json
import os
import time
from pathlib import Path

import conftest
import pytest


@pytest.fixture
def inline_engine(monkeypatch):
    """Run the job engine in-process instead of a detached caffeinated subprocess."""
    from rcx import accounts, jobs

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)


def _spec(repo, command, **kw):
    from rcx import jobs

    return jobs.JobSpec(runs=[{"id": "r0", "command": command}], repo=str(repo), accelerator=kw.pop("acc", "T4"),
                        max_hours=kw.pop("max_hours", 1), **kw)


def test_cloud_job_full_lifecycle(repo, inline_engine, no_keychain_no_dialog):
    from rcx import approval, jobs, ledger, paths

    with pytest.raises(SystemExit, match="not authorised"):
        jobs.submit([_spec(repo, "python src/train.py")])
    approval.authorize_repo(str(repo), "research")
    ids = jobs.submit([_spec(repo, "python src/train.py --epochs 1", experiment="exp1")])
    job = ledger.get_job(ids[0])
    assert job["state"] == "succeeded", job
    out = paths.RUNS / job["id"] / "outputs" / "r0"
    res = json.loads((out / "outputs" / "result.json").read_text())
    assert res["ok"] and res["argv"] == ["--epochs", "1"]
    assert "training done" in (out / "logs" / "stdout.log").read_text()
    assert not (out / "checkpoints" / "ckpt-1.bin").exists()  # checkpoints stay on Drive by default
    # Drive (fake VM mount) received outputs + checkpoints + provenance
    vm_drive = Path(os.environ["RCX_VM_CONTENT"]) / "drive" / "MyDrive" / "ResearchCompute" / "runs" / "myrepo" / "exp1" / job["id"]
    assert (vm_drive / "r0" / "checkpoints" / "ckpt-1.bin").exists()
    assert (vm_drive / "_rcx" / "status.json").exists()
    # runtime released, ledger closed, rate observed from the provider delta
    assert not ledger.open_runtimes("primary")
    assert job["result"]["rate"] == pytest.approx(1.5)
    assert job["result"]["artifacts"]["fetched"]
    # framework pins were filtered on the "VM"
    req = (Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / job["id"] / "requirements.rcx.txt").read_text()
    assert "torch" not in req
    # numpy is installed unless the (fake) VM's interpreter already has a compatible numpy, which is kept
    events = (paths.RUNS / job["id"] / "status.json").read_text()
    assert "numpy" in req or "and 1 compatible preinstalled package(s)" in events
    # one human approval, recorded
    assert any(r.action == "run-job" for r in no_keychain_no_dialog["human_calls"])
    calls = [json.loads(l) for l in (Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log").read_text().splitlines()]
    assert not any(c["argv"][:1] == ["pay"] for c in calls)
    assert all(c["profile"] in ("primary",) for c in calls if job["session"] in " ".join(c["argv"]))


def test_failure_timeout_and_stop(repo, inline_engine, monkeypatch):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    ids = jobs.submit([_spec(repo, "python src/fail.py")])
    j = ledger.get_job(ids[0])
    assert j["state"] == "failed"
    st = json.loads((Path(j["result"]["artifacts"]["dir"]) / "_rcx" / "status.json").read_text())
    assert st["runs"]["r0"]["exit_code"] == 3
    # max_hours watchdog on the VM: 0.0006 h ~ 2 s, heartbeat must notice; shorten heartbeat via job.json
    orig = jobs._write_remote_job

    def fast(j, requirements):
        orig(j, requirements)
        p = j["dir"] / "upload" / "job.json"
        d = json.loads(p.read_text())
        d.update(heartbeat_s=0.5, grace_s=1)
        p.write_text(json.dumps(d))

    monkeypatch.setattr(jobs, "_write_remote_job", fast)
    ids = jobs.submit([_spec(repo, "python src/slow.py", max_hours=0.0006)])
    j = ledger.get_job(ids[0])
    assert j["state"] == "timeout", j
    assert not ledger.open_runtimes("primary")


def test_unavailable_accelerator_falls_back_on_same_account_only(repo, inline_engine, monkeypatch, capsys):
    from argparse import Namespace
    from contextlib import redirect_stdout

    from rcx import approval, cli, jobs, ledger, paths

    def run_and_log(job_id):
        with (paths.RUNS / job_id / "engine.log").open("w") as log, redirect_stdout(log):
            return jobs.Engine(job_id).run()

    monkeypatch.setattr(jobs, "spawn_engine", run_and_log)
    approval.authorize_repo(str(repo), "research")
    log = Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log"
    seen = len(log.read_text().splitlines()) if log.exists() else 0   # earlier tests may use the secondary
    monkeypatch.setenv("FAKE_UNAVAILABLE", "A100")
    command = "python -c 'import os; print(os.environ[\"RCX_ACCELERATOR\"])'"
    # Explicitly pinned to primary: falls back to L4 on primary without touching secondary
    ids = jobs.submit([_spec(repo, command, acc="A100", fallback_accelerators=["L4"], budget_cu=40,
                             high_mem=True, account="primary")])
    j = ledger.get_job(ids[0])
    assert j["state"] == "succeeded" and j["accelerator"] == "L4" and j["account"] == "primary"
    assert (paths.RUNS / ids[0] / "outputs/r0/logs/stdout.log").read_text().strip() == "L4"
    assert ledger.last_availability("primary", "A100")["ok"] == 0
    monkeypatch.setenv("FAKE_UNAVAILABLE", "A100,L4")
    ids = jobs.submit([_spec(repo, "python src/train.py", acc="A100", fallback_accelerators=["L4"],
                             budget_cu=40, account="primary")])
    assert ledger.get_job(ids[0])["state"] == "unavailable"
    capsys.readouterr()
    cli.cmd_logs(Namespace(job=ids[0], run=None, n=5, follow=False))
    assert "L4 allocation failed" in capsys.readouterr().out
    # Explicitly pinned job never touched the secondary account
    calls = [json.loads(l) for l in log.read_text().splitlines()[seen:]]
    assert not any(c["profile"] == "secondary" for c in calls)
    allocations = [c["argv"] for c in calls if c["argv"][:1] == ["new"] and j["session"] in c["argv"]]
    assert len(allocations) == 2 and all("--high-mem" in argv for argv in allocations)


def test_measured_rate_over_budget_aborts_and_releases(repo, inline_engine, monkeypatch):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_RATES", "T4=30")
    ids = jobs.submit([_spec(repo, "python src/train.py", max_hours=1, budget_cu=5)])
    j = ledger.get_job(ids[0])
    assert j["state"] == "aborted" and "exceeds budget" in j["result"]["error"]
    assert not ledger.open_runtimes("primary")


def test_secondary_requires_explicit_choice_and_sweeps(repo, inline_engine, monkeypatch):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("RCX_ACCOUNT", "secondary")
    with pytest.raises(SystemExit, match="explicitly"):
        jobs.submit([_spec(repo, "python src/train.py")])
    monkeypatch.delenv("RCX_ACCOUNT")
    runs = jobs.sweep_runs("python src/train.py --lr {lr} --seed {seed}", ["lr=0.1,0.2"], [1, 2])
    assert len(runs) == 4 and runs[3]["command"].endswith("--lr 0.2 --seed 2")
    from rcx.jobs import JobSpec

    spec = JobSpec(runs=runs, repo=str(repo), accelerator="T4", max_hours=1, account="secondary")
    ids = jobs.submit([spec])
    j = ledger.get_job(ids[0])
    assert j["state"] == "succeeded" and j["account"] == "secondary"
    outs = sorted((paths.RUNS / j["id"] / "outputs").glob("r*/outputs/result.json"))
    assert len(outs) == 4
    assert json.loads(json.loads(outs[3].read_text())["params"]) == {"lr": "0.2", "seed": "2"}
    # secondary outputs were copied into the PRIMARY storage (Drive for desktop path)
    assert j["result"]["primary_copy"] and Path(j["result"]["primary_copy"]).exists()


def test_reaper_stops_idle_reports_orphans(repo, inline_engine, monkeypatch):
    from rcx import colabcli, config, ledger, reaper

    monkeypatch.setattr(config, "budget", lambda: dict(config.load()["budget"], idle_stop_minutes=0))
    colabcli.run("primary", ["new", "-s", "kept1", "--gpu", "T4"], check=True)
    ledger.runtime_started("primary", "kept1", "T4", None, "wrapper", rate=1.5, rate_source="t")
    # an orphan: exists on the server, unknown locally (e.g. a browser notebook)
    state = Path(os.environ["FAKE_COLAB_STATE"]) / "primary" / "server.json"
    s = json.loads(state.read_text())
    s["sessions"]["web"] = {"acc": "L4", "endpoint": "ep-web-notebook"}
    state.write_text(json.dumps(s))
    actions = reaper.reap(quiet=True)
    assert any("stop idle runtime kept1" in a for a in actions)
    assert any("ORPHAN" in a and "ep-web-notebook" in a for a in actions)
    s = json.loads(state.read_text())
    assert "kept1" not in s["sessions"] and "web" in s["sessions"]  # orphan untouched
    s["sessions"].pop("web")
    state.write_text(json.dumps(s))


def test_storage_datasets_dedup(tmp_path):
    from rcx import storage

    d = tmp_path / "ds"
    (d / "sub").mkdir(parents=True)
    (d / "a.txt").write_text("hello")
    (d / "sub" / "b.bin").write_bytes(b"\1\2")
    r1 = storage.dataset_add(str(d), "toy")
    r2 = storage.dataset_add(str(d), "toy-copy")
    assert not r1["dedup"] and r2["dedup"] and r1["version"] == r2["version"]
    root = storage.local_root("primary")
    assert (root / "datasets" / "toy" / r1["version"] / "sub" / "b.bin").exists()
    assert not (root / "datasets" / "toy-copy").exists()
    names = {x["name"] for x in storage.dataset_list()}
    assert {"toy", "toy-copy"} <= names
    p = storage.dataset_for_job("toy", "primary")
    assert p["drive_path"].endswith(f"/MyDrive/ResearchCompute/datasets/toy/{r1['version']}")
    s = storage.dataset_for_job("toy", "secondary")
    assert "ResearchCompute-shared" in s["drive_path"]


def _bg_engine(job_id):
    import threading
    from rcx import jobs

    t = threading.Thread(target=lambda: jobs.Engine(job_id).run(), daemon=True)
    t.start()
    return t


def _wait_remote_running(job_id, timeout=90):
    from rcx import paths, util

    t0 = time.time()
    while time.time() - t0 < timeout:
        st = util.read_json(paths.RUNS / job_id / "status.json", {})     # the engine may be replacing it right now
        if st.get("state") == "running" and st.get("runs", {}).get("r0", {}).get("state") == "running":
            return True
        time.sleep(0.2)
    return False


def test_graceful_stop_and_lost_runtime(repo, monkeypatch):
    from rcx import accounts, approval, jobs, ledger

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: 0)
    orig = jobs._write_remote_job

    def fast(j, requirements):
        orig(j, requirements)
        p = j["dir"] / "upload" / "job.json"
        d = json.loads(p.read_text())
        d.update(heartbeat_s=0.3, grace_s=1)
        p.write_text(json.dumps(d))

    monkeypatch.setattr(jobs, "_write_remote_job", fast)
    # 1) graceful stop
    jid = jobs.submit([_spec(repo, "python src/slow.py")])[0]
    t = _bg_engine(jid)
    assert _wait_remote_running(jid)
    jobs.stop(jid)
    t.join(60)
    j = ledger.get_job(jid)
    assert j["state"] == "stopped" and j["result"]["artifacts"]["fetched"]
    assert not ledger.open_runtimes("primary")
    # 2) runtime reclaimed by Colab mid-job
    jid = jobs.submit([_spec(repo, "python src/slow.py")])[0]
    t = _bg_engine(jid)
    assert _wait_remote_running(jid)
    state = Path(os.environ["FAKE_COLAB_STATE"]) / "primary" / "server.json"
    s = json.loads(state.read_text())
    s["sessions"].pop(j_session := ledger.get_job(jid)["session"])
    state.write_text(json.dumps(s))
    # stop the orphaned local runner so the test doesn't leave a sleeping process
    (Path(os.environ["RCX_VM_CONTENT"]) / "rcx" / jid / "STOP").write_text("test cleanup")
    t.join(90)
    assert ledger.get_job(jid)["state"] == "lost"
    assert not [r for r in ledger.open_runtimes("primary") if r["session"] == j_session]


def test_engine_recovers_after_process_death_without_duplicating_work(repo, monkeypatch):
    import subprocess
    import sys
    from rcx import accounts, approval, jobs, ledger, paths

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: 0)
    (repo / "src" / "mid.py").write_text("import time, os\ntime.sleep(4)\n"
                                         "open(os.path.join(os.environ['RCX_OUTPUT_DIR'], 'done'), 'w').write('1')\n")
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "mid"],
                   check=True)
    jid = jobs.submit([_spec(repo, "python src/mid.py")])[0]
    src = str(Path(__file__).resolve().parent.parent / "src")
    code = (f"import sys; sys.path.insert(0, {src!r})\n"
            "from rcx import colabcli, accounts, approval\n"
            "colabcli.signed_in = lambda a: True; accounts.has_token = lambda a: True\n"
            "approval._hmac_key = lambda: b'k'*32\n"
            f"from rcx import jobs; jobs.Engine({jid!r}).run()\n")
    p = subprocess.Popen([sys.executable, "-c", code], env=dict(os.environ))
    assert _wait_remote_running(jid)
    p.kill()   # engine dies hard: no finally, no release
    p.wait()
    for _ in range(300):    # a Windows venv's python.exe is a launcher: the real interpreter ends a moment later
        if not jobs.engine_lock_held(jid):
            break
        time.sleep(0.1)
    assert ledger.get_job(jid)["state"] == "running"
    jobs.Engine(jid).run()          # what `rcx reap` / `rcx monitor` would do
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j
    assert (paths.RUNS / jid / "outputs" / "r0" / "outputs" / "done").exists()
    calls = [json.loads(l)["argv"] for l in (Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log").read_text().splitlines()]
    sess = j["session"]
    assert sum(1 for c in calls if c[:1] == ["new"] and sess in c) == 1
    assert sum(1 for c in calls if c[:1] == ["exec"] and sess in c and "-f" in c) == 1
    assert not ledger.open_runtimes("primary")


def test_gpu_shape_is_verified_and_recorded(repo, inline_engine, monkeypatch, tmp_path):
    from rcx import approval, jobs, ledger

    fake_bin = tmp_path / "bin"
    conftest.shell_tool(fake_bin, "nvidia-smi", "#!/bin/sh\n"
                   "case \"$1\" in --query-gpu*) echo 'NVIDIA A100-SXM4-80GB, 81920, 10, 0, 550.54';;\n"
                   "*) echo '| NVIDIA-SMI 550.54   Driver Version: 550.54   CUDA Version: 12.4 |';; esac\n")
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ['PATH']}")
    approval.authorize_repo(str(repo), "research")
    ids = jobs.submit([_spec(repo, "python src/train.py", acc="A100", budget_cu=40)])
    j = ledger.get_job(ids[0])
    assert j["state"] == "succeeded"
    assert j["result"]["gpu"]["memory_total_mb"] == 81920 and j["result"]["gpu"]["cuda"] == "12.4"
    obs = ledger.observed_gpu("A100")
    assert obs["gpu_name"] == "NVIDIA A100-SXM4-80GB" and obs["mem_mb"] == 81920


def test_drive_required_by_default_and_runtime_released(repo, inline_engine, monkeypatch):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setenv("FAKE_NO_DRIVE", "1")
    monkeypatch.setenv("RCX_DRIVE_WAIT_S", "1")
    vm_drive = Path(os.environ["RCX_VM_CONTENT"]) / "drive"
    import shutil
    shutil.rmtree(vm_drive, ignore_errors=True)
    ids = jobs.submit([_spec(repo, "python src/train.py")])
    j = ledger.get_job(ids[0])
    assert j["state"] == "error" and "not mounted" in j["result"]["error"]
    assert not ledger.open_runtimes("primary")
    ids = jobs.submit([_spec(repo, "python src/train.py", require_drive=False)])
    j = ledger.get_job(ids[0])
    assert j["state"] == "succeeded" and j["result"]["drive_mounted"] is False
    assert not ledger.open_runtimes("primary")
