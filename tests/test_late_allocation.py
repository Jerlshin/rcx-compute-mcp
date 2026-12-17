"""Late allocations: a Public API CreateRuntime operation that finishes after the engine stopped waiting must
not leave a billed runtime nobody tracks. The operation is recorded before the call; the reaper resolves it
and deletes the runtime unless a job owns it."""
import io
import json
import time

import pytest
import requests


class _Resp:
    def __init__(self, body, status=200):
        self._body, self.status_code = body, status
        self.ok = status < 400
        self.text = json.dumps(body)

    def json(self):
        return self._body


class _Sess:
    def __init__(self, post_body, get_exc=None):
        self.post_body, self.get_exc = post_body, get_exc

    def post(self, *a, **k):
        return _Resp(self.post_body)

    def get(self, *a, **k):
        if self.get_exc:
            raise self.get_exc
        return _Resp({"done": False})


def _create(monkeypatch, tmp_path, sess):
    from rcx import public_api

    monkeypatch.setattr(public_api, "_authorized_session", lambda proj: (sess, {}))
    pending = tmp_path / "op.json"
    pending.write_text(json.dumps({"account": "primary", "project": "p1", "session": "rcx-x"}))
    out = io.StringIO()
    monkeypatch.setattr("sys.stdout", out)
    public_api.main(["create", "--project", "p1", "--config", str(tmp_path / "sessions.json"),
                     "--session", "rcx-x", "--accelerator", "A100", "--wait-seconds", "30",
                     "--request-id", "req-1", "--pending-file", str(pending)])
    return json.loads(out.getvalue()), pending


def test_helper_keeps_the_operation_when_it_stops_waiting(monkeypatch, tmp_path):
    res, pending = _create(monkeypatch, tmp_path, _Sess({"name": "operations/op-1", "done": False},
                                                        get_exc=requests.ConnectionError("reset")))
    assert res["reason"] == "NETWORK_ERROR"
    rec = json.loads(pending.read_text())
    assert rec["operation"] == "operations/op-1" and rec["request_id"] == "req-1"
    assert rec["account"] == "primary"                     # the laptop's fields survive the merge


def test_helper_forgets_an_operation_that_failed(monkeypatch, tmp_path):
    res, pending = _create(monkeypatch, tmp_path, _Sess({"name": "operations/op-2", "done": True,
                                                         "error": {"code": 8, "message": "NO_RUNTIMES"}}))
    assert res["ok"] is False
    assert not pending.exists()


def test_colabcli_records_pending_and_clears_it_on_success(monkeypatch):
    from rcx import colabcli

    seen = {}

    def fake_run(account, args, *, timeout):
        pf = args[args.index("--pending-file") + 1]
        seen["rec"] = json.loads(open(pf).read())
        seen["args"] = args
        return seen.pop("result")

    monkeypatch.setattr(colabcli, "_run_public_api", fake_run)
    seen["result"] = {"ok": True, "endpoint": "ep1", "runtime_name": "runtimes/r-1"}
    colabcli.public_create_runtime("primary", "rcx-a", "A100", quota_project="p1")
    assert seen["rec"]["account"] == "primary" and seen["rec"]["project"] == "p1"
    assert seen["args"][seen["args"].index("--request-id") + 1] == seen["rec"]["request_id"]
    assert not list(colabcli.pending_public_ops_dir().glob("*.json"))

    seen["result"] = {"ok": False, "reason": "DEADLINE_EXCEEDED", "operation": "operations/op-3"}
    colabcli.public_create_runtime("primary", "rcx-b", "A100", quota_project="p1")
    left = list(colabcli.pending_public_ops_dir().glob("*.json"))
    assert len(left) == 1                                  # kept for the reaper
    left[0].unlink()


@pytest.fixture
def pending(monkeypatch):
    from rcx import colabcli

    d = colabcli.pending_public_ops_dir()
    d.mkdir(parents=True, exist_ok=True)
    for f in d.glob("*.json"):
        f.unlink()
    calls = {"deleted": [], "ops": {}}

    def put(name, op, *, age=3600, session="rcx-gone", status=None):
        (d / f"{name}.json").write_text(json.dumps({
            "account": "primary", "project": "p1", "operation": op, "session": session,
            "accelerator": "A100", "created": time.time() - age}))
        if status is not None:
            calls["ops"][op] = status

    monkeypatch.setattr(colabcli, "public_operation", lambda a, *, quota_project, name: calls["ops"][name])

    def fake_delete(a, *, quota_project, runtime_name):
        calls["deleted"].append(runtime_name)
        return {"ok": True, "deleted": runtime_name}

    monkeypatch.setattr(colabcli, "public_delete_runtime", fake_delete)
    yield d, put, calls
    for f in d.glob("*.json"):
        f.unlink()


def test_reaper_deletes_only_unowned_late_runtimes(pending):
    from rcx import ledger, reaper, util

    d, put, calls = pending
    owner = util.new_id("j-")
    ledger.upsert_job({"id": owner, "created": 1.0, "state": "running", "account": "primary", "target": "colab",
                       "session": "rcx-live", "result": {"endpoint": "ep-owned"}})
    try:
        put("leak", "operations/leak", status={"ok": True, "done": True, "runtime_name": "runtimes/r-leak",
                                                "endpoint": "ep-leak"})
        put("owned", "operations/owned", status={"ok": True, "done": True, "runtime_name": "runtimes/r-own",
                                                  "endpoint": "ep-owned"})
        put("failed", "operations/failed", status={"ok": True, "done": True, "failed": True})
        put("running", "operations/running", status={"ok": True, "done": False})
        put("young", "operations/young", age=10, status={"ok": True, "done": True, "runtime_name": "runtimes/r-y"})
        put("unknown-ep", "operations/unknown", session="rcx-live",
            status={"ok": True, "done": True, "runtime_name": "runtimes/r-u", "endpoint": None})

        dry = reaper.reconcile_pending_public_ops(dry_run=True)
        assert calls["deleted"] == [] and any("r-leak" in a for a in dry)

        reaper.reconcile_pending_public_ops()
        assert calls["deleted"] == ["runtimes/r-leak"]
        left = sorted(f.stem for f in d.glob("*.json"))
        # deleted / owned / failed are resolved; a still-running op, a young record and an unprovable one wait
        assert left == ["running", "unknown-ep", "young"]
    finally:
        ledger.update_job(owner, state="done")


def test_reaper_gives_up_on_ancient_records(pending):
    from rcx import reaper

    d, put, calls = pending
    put("ancient", "operations/ancient", age=7 * 3600, status={"ok": True, "done": False})
    out = reaper.reconcile_pending_public_ops()
    assert not list(d.glob("*.json")) and calls["deleted"] == []
    assert any("no longer tracked" in a for a in out)


def test_doctor_does_not_ask_for_secondary_drive_setup_under_shared_storage(monkeypatch):
    from rcx import config, doctor, gdrive

    rows = [{"account": "primary", "enabled": True, "client": True, "token": True, "verified": False, "error": None},
            {"account": "secondary", "enabled": True, "client": True, "token": False, "verified": False, "error": None}]
    monkeypatch.setattr(gdrive, "status", lambda live=False: rows)

    def drive_items():
        return {i["check"]: i for i in doctor.check()["checks"] if i["check"].startswith("Drive API access")}

    items = drive_items()
    assert items["Drive API access secondary"]["status"] == "ok"
    assert "not needed" in items["Drive API access secondary"]["detail"]

    monkeypatch.setattr(config, "shared_primary_storage", lambda: False)   # legacy isolation still asks
    assert drive_items()["Drive API access secondary"]["status"] == "warn"
