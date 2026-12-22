"""Engine, ledger and agent-surface hardening: stops and adopt requests are never overwritten by an engine,
failed submissions leave no runnable job, resume never inherits one-shot choices, local jobs always end,
and the MCP server / --json CLI always answer with one well-formed JSON object."""
import io
import json

import pytest


def _spec(repo, command, **kw):
    from rcx import jobs

    return jobs.JobSpec(runs=[{"id": "r0", "command": command}], repo=str(repo), accelerator=kw.pop("acc", "T4"),
                        max_hours=kw.pop("max_hours", 1), **kw)


def _row(state="waiting", result=None):
    from rcx import ledger, util

    jid = util.new_id("j-")
    ledger.upsert_job({"id": jid, "created": 1.0, "state": state, "account": "primary", "target": "colab",
                       "result": result or {"phase": state}})
    return jid


def test_external_stop_survives_engine_state_writes():
    from rcx import ledger

    jid = _row("waiting")
    ledger.update_job(jid, state="stopped")                         # `rcx stop` during an allocation round
    for live in ("waiting", "provisioning", "uploading", "running"):
        ledger.update_job(jid, state=live, result={"phase": live})  # the engine's stale in-memory writes
        assert ledger.get_job(jid)["state"] == "stopped"
    ledger.update_job(jid, state="unavailable")                     # a terminal outcome may still be recorded
    assert ledger.get_job(jid)["state"] == "unavailable"


def test_adopt_request_survives_whole_result_writes_until_consumed():
    from rcx import ledger

    jid = _row("waiting", {"phase": "waiting", "x": 1})
    req = {"account": "primary", "endpoint": "ep-1", "accelerator": "T4", "requested_at": 5.0}
    ledger.update_job(jid, result={"phase": "waiting", "x": 1, "adopt_request": req})   # `rcx adopt`
    ledger.update_job(jid, result={"phase": "waiting", "x": 2})                         # engine phase()
    assert ledger.get_job(jid)["result"] == {"phase": "waiting", "x": 2, "adopt_request": req}
    ledger.clear_result_key(jid, "adopt_request")                                       # engine consumed it
    ledger.update_job(jid, result={"phase": "provisioning", "x": 3})
    assert ledger.get_job(jid)["result"] == {"phase": "provisioning", "x": 3}
    ledger.update_job(jid, state="cancelled")      # leave no live row behind for other tests' reaper/queue scans


def test_missing_secret_leaves_no_job_behind(repo, monkeypatch):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    monkeypatch.delenv("RCX_TEST_NOT_SET", raising=False)
    before = {j["id"] for j in ledger.list_jobs(limit=500)}
    with pytest.raises(SystemExit, match="RCX_TEST_NOT_SET"):
        jobs.submit([_spec(repo, "true", account="primary", secret_env=["RCX_TEST_NOT_SET"])])
    assert {j["id"] for j in ledger.list_jobs(limit=500)} == before   # nothing for the reaper to start


def test_spawn_failure_marks_the_job_refused(repo, monkeypatch):
    from rcx import approval, jobs, ledger

    approval.authorize_repo(str(repo), "research")

    def boom(jid):
        raise OSError("cannot fork")

    monkeypatch.setattr(jobs, "spawn_engine", boom)
    with pytest.raises(OSError):
        jobs.submit([_spec(repo, "true", account="primary")])
    j = ledger.list_jobs(limit=1)[0]
    assert j["state"] == "refused" and "cannot fork" in j["result"]["error"]


def test_resume_drops_one_shot_choices(repo, monkeypatch):
    from rcx import approval, jobs, ledger, paths

    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    old = jobs.submit([_spec(repo, "true", account="primary", adopt_existing=True, adopt_endpoint="ep-old")])[0]
    ledger.update_job(old, state="succeeded", result={"phase": "done", "drive_api_folder": "fid"})
    (paths.RUNS / old / "files.json").write_text(json.dumps({"r0/checkpoints/c.bin": {"sha256": "x", "bytes": 1}}))
    new = jobs.resume(old)[0]
    spec = ledger.get_job(new)["spec"]
    assert spec["adopt_existing"] is False and spec["adopt_endpoint"] is None
    assert spec["resume_of"] == old and spec["resume_from"].endswith(f"/runs/myrepo/default/{old}")
    ledger.update_job(new, state="stopped")


def test_local_job_never_stays_running(repo, monkeypatch):
    from rcx import jobs, ledger, router

    spec = _spec(repo, "true")
    spec.repo = str(repo / "does-not-exist")
    d = router.route(jobs._workload(_spec(repo, "true", acc="auto")))
    info = {}
    with pytest.raises(Exception):
        jobs.run_local(spec, d, detach=True, info=info)
    assert ledger.get_job(info["job_id"])["state"] == "error"


def test_mcp_tool_output_never_pollutes_the_jsonrpc_channel(monkeypatch):
    from rcx import mcp_server

    def noisy(args):
        print("plain text that would corrupt JSON-RPC")
        return {"ok": True}

    monkeypatch.setitem(mcp_server.TOOLS, "rcx_noisy", ("noisy", {"type": "object"}, noisy))
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "rcx_noisy", "arguments": {}}},
        [{"jsonrpc": "2.0", "id": 2, "method": "ping"}],       # a batch: rejected, the server keeps serving
        "just a string",
        {"jsonrpc": "2.0", "id": 3, "method": "ping"},
    ]
    out = io.StringIO()
    mcp_server.serve(io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n"), out)
    lines = [json.loads(line) for line in out.getvalue().splitlines()]   # every stdout line is JSON
    assert len(lines) == 4
    assert json.loads(lines[0]["result"]["content"][0]["text"]) == {"ok": True}
    assert lines[1]["error"]["code"] == -32600 and lines[2]["error"]["code"] == -32600
    assert lines[3] == {"jsonrpc": "2.0", "id": 3, "result": {}}


def test_mcp_status_says_where_storage_is(repo, monkeypatch):
    from rcx import mcp_server

    jid = _row("running", {"phase": "launched", "drive_api": True, "drive_api_account": "primary",
                           "drive_api_folder": "fid"})
    from rcx import ledger
    ledger.update_job(jid, account="secondary", repo=str(repo))
    st = mcp_server._tool_status({"job_id": jid})
    assert "compute on secondary" in st["storage"]["mode"] and "primary" in st["storage"]["mode"]
    assert st["storage"]["run_folder"] == f"ResearchCompute/runs/myrepo/default/{jid}"
    assert st["artifact_locations"]["drive_api_folder"] == "fid"
    assert {"rcx_logs", "rcx_pull"} <= set(mcp_server.TOOLS)
    ledger.update_job(jid, state="succeeded")


def test_cli_json_always_emits_one_object_on_unexpected_errors(monkeypatch, capsys):
    from rcx import cli, jobs

    def boom(*a, **k):
        raise RuntimeError("provider went away")

    monkeypatch.setattr(jobs, "stop", boom)
    rc = cli.main(["stop", "j-nope", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["exit_code"] == 1 and "provider went away" in out["error"]


def test_restart_during_a_slow_launch_never_starts_a_second_runner(repo, monkeypatch):
    """The engine dies right after starting the detached launcher, before the runner wrote status.json (cold
    kernel). The restarted engine must wait for that runner instead of launching a second one."""
    import shutil
    import subprocess
    import time

    from rcx import accounts, approval, colabcli, jobs

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda jid: 0)
    monkeypatch.setenv("RCX_LAUNCH_GRACE_S", "20")
    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "python src/train.py", account="primary", require_drive=False,
                             use_drive=False)])[0]
    eng = jobs.Engine(jid)
    assert eng.provision() is True
    eng.upload()

    def slow_popen(account, args, *, log_path):        # cold kernel: the runner starts ~3 s after `colab exec`
        with open(log_path, "ab") as log:
            return subprocess.Popen([shutil.which("bash"), "-c", "sleep 3; exec \"$@\"", "x", *colabcli.base_cmd(account),
                                     *args], env=colabcli.colab_env(account), stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)

    monkeypatch.setattr(colabcli, "popen", slow_popen)
    eng.launch()                                         # phase "launched" would be written next; simulate a crash
    eng.phase("launching", "launching")
    t0 = time.time()
    rc = jobs.Engine(jid).run()                          # the reaper's restart
    pids = [ln for ln in (eng.dir / "exec.log").read_text().splitlines() if ln.startswith("RCX_RUNNER_PID")]
    assert len(pids) == 1, pids
    assert rc == 0 and time.time() - t0 < 60
