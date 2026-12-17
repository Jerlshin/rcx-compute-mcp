"""Cross-account dataset sharing through the Drive API (fake Drive with real scope rules)."""
import json
import os
import shutil
from pathlib import Path

import pytest

from conftest import DictKC
from fake_drive import FakeDrive

P, S = "p@example.com", "s@example.com"
TOKEN_MARK = "FAKE-REFRESH-TOKEN-DO-NOT-LEAK"


def _spec(repo, command, **kw):
    from rcx import jobs

    return jobs.JobSpec(runs=[{"id": "r0", "command": command}], repo=str(repo), accelerator=kw.pop("acc", "T4"),
                        max_hours=kw.pop("max_hours", 1), **kw)


@pytest.fixture
def inline(monkeypatch):
    from rcx import accounts, jobs

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(jobs, "spawn_engine", lambda job_id: jobs.Engine(job_id).run() or 0)


@pytest.fixture
def drive(monkeypatch, tmp_path):
    """Drive API configured for both accounts, backed by FakeDrive."""
    from rcx import config, gdrive, storage

    vm = Path(os.environ["RCX_VM_CONTENT"]) / "drive" / "MyDrive"
    shutil.rmtree(vm, ignore_errors=True)
    vm.mkdir(parents=True)
    fd = FakeDrive(vm)
    kc = DictKC({gdrive._client_kc("primary"): json.dumps({"installed": {"client_id": "cp", "client_secret": "x"}}),
                 gdrive._client_kc("secondary"): json.dumps({"installed": {"client_id": "cs", "client_secret": "y"}}),
                 gdrive._token_kc("primary"): json.dumps({"refresh_token": TOKEN_MARK}),
                 gdrive._token_kc("secondary"): json.dumps({"refresh_token": TOKEN_MARK})})
    monkeypatch.setattr(gdrive, "_kc", lambda: kc)
    monkeypatch.setattr(gdrive, "session", lambda a: fd.session(config.account(a).email, gdrive.scopes_for(a)))
    monkeypatch.setattr(gdrive, "local_item_id", fd.item_id_for)
    (Path(os.environ["RCX_HOME"]) / "state" / "drive_ids.json").unlink(missing_ok=True)
    root = storage.local_root("primary")
    shutil.rmtree(root, ignore_errors=True)               # each test starts from an empty storage tree
    storage.init("primary")
    fd.mirror_local(P, storage.local_root("primary"))   # the empty tree is already on Google Drive
    fd.kc = kc
    yield fd
    shutil.rmtree(root, ignore_errors=True)               # and leaves nothing behind for other tests
    shutil.rmtree(vm, ignore_errors=True)
    shutil.rmtree(Path(os.environ["RCX_VM_CONTENT"]) / "rcx-data", ignore_errors=True)   # staged datasets
    storage.init("primary")


@pytest.fixture
def legacy_isolation(monkeypatch):
    """[autonomy] drive_api_all_accounts = false: the least-privilege model from before shared primary storage
    (secondary runtimes mount their own Drive and read per-version read-only shares; no primary token)."""
    from rcx import config

    monkeypatch.setitem(config.load()["autonomy"], "drive_api_all_accounts", False)


def _dataset(tmp_path, drive, name="tiny", content=b"A" * 4096, sync=True, classification="research"):
    """Register a dataset and let 'Drive for desktop' upload it (mirror + runtime copy)."""
    from rcx import storage

    src = tmp_path / f"src-{name}"
    src.mkdir(exist_ok=True)
    (src / "data.bin").write_bytes(content)
    reg = storage.dataset_add(str(src), name, classification=classification)
    root = storage.local_root("primary")
    if sync:
        drive.mirror_local(P, root)
        shutil.copytree(root, drive.vm / "ResearchCompute", dirs_exist_ok=True)
    return reg


def test_share_is_least_privilege_idempotent_and_verified_from_both_sides(drive, tmp_path):
    from rcx import gdrive, storage

    reg = _dataset(tmp_path, drive)
    _dataset(tmp_path, drive, name="other", content=b"B" * 10)
    d = storage.dataset_resolve("tiny")
    r1 = gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], d["classification"])
    assert r1["ok"] and r1["permission_created"] and r1["role"] == "reader"
    assert r1["created"] == ["shared-root", "datasets", "tiny", "shortcut"]
    assert r1["secondary_view"]["verified"] == 1 and r1["secondary_can_download"]
    # exactly one ACL entry was added, on exactly the dataset version folder, without a notification email
    granted = {fid: ps for fid, ps in drive.perms.items() if ps}
    assert list(granted) == [r1["folder_id"]]
    assert granted[r1["folder_id"]][0]["notify"] == "false"
    assert drive.user_access(S, drive.item_id_for(storage.local_root("primary") / "datasets" / "other")) is None
    assert drive.user_access(S, drive.item_id_for(storage.local_root("primary"))) is None
    # second run: everything reused, nothing duplicated
    r2 = gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], d["classification"])
    assert r2["ok"] and not r2["permission_created"] and r2["created"] == []
    assert len(drive.perms[r1["folder_id"]]) == 1
    shortcuts = [f for f in drive.files.values() if f["mimeType"].endswith("shortcut") and not f["trashed"]]
    assert len(shortcuts) == 1
    # the runtime mount sees the dataset through the shortcut at the path rcx stages from
    seen = drive.vm / "ResearchCompute-shared" / "datasets" / "tiny" / reg["version"] / "data.bin"
    assert seen.read_bytes() == b"A" * 4096
    # unshare removes both
    u = gdrive.unshare("tiny", reg["version"], "secondary")
    assert u == {"permissions_removed": 1, "shortcuts_removed": 1}
    assert drive.user_access(S, r1["folder_id"]) is None


def test_only_registered_versions_under_datasets_and_only_shareable_classes(drive, tmp_path):
    from rcx import gdrive, storage

    reg = _dataset(tmp_path, drive)
    d = storage.dataset_resolve("tiny")
    with pytest.raises(gdrive.DriveError, match="only shares"):
        gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], "corporate")
    with pytest.raises(SystemExit, match="never uploaded"):
        storage.dataset_add(str(tmp_path / "src-tiny"), "secret", classification="confidential")
    # a same-named folder elsewhere in My Drive is never picked: the parent chain is checked by ID
    stray = drive.root(P)
    fake_ds = drive._add(P, "datasets", "application/vnd.google-apps.folder", stray, app=None)
    drive._add(P, "evil", "application/vnd.google-apps.folder", fake_ds, app=None)
    with pytest.raises(gdrive.Missing, match="'evil'"):
        gdrive.ensure_shared("evil", "x", "secondary", [], "research")
    assert not any(drive.perms.values())


def test_foreign_folder_with_the_shared_name_is_never_reused_or_touched(drive, tmp_path):
    from rcx import gdrive, storage

    reg = _dataset(tmp_path, drive)
    mine = drive._add(S, "ResearchCompute-shared", "application/vnd.google-apps.folder", drive.root(S), app=None)
    d = storage.dataset_resolve("tiny")
    with pytest.raises(gdrive.DriveError, match="rcx did not create"):
        gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], d["classification"])
    assert not drive.files[mine]["trashed"]


def test_secondary_job_end_to_end_shares_stages_verifies_and_archives_to_primary(drive, legacy_isolation, repo, inline, tmp_path):
    from rcx import approval, jobs, ledger, paths, storage

    reg = _dataset(tmp_path, drive)
    drive.vm_uploads[S] = [drive.vm / "ResearchCompute-secondary"]
    approval.authorize_repo(str(repo), "research")
    cmd = ("python -c \"import os;d=open(os.environ['RCX_DATA_DIR']+'/tiny/data.bin','rb').read();"
           "open(os.environ['RCX_OUTPUT_DIR']+'/n.txt','w').write(str(len(d)))\"")
    jid = jobs.submit([_spec(repo, cmd, account="secondary", datasets=["tiny"])])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "succeeded", j["result"]
    share = j["result"]["datasets"]["tiny"]["share"]
    assert share["ok"] and share["role"] == "reader" and share["runtime_path"].endswith(f"tiny/{reg['version']}")
    assert (paths.RUNS / jid / "outputs/r0/outputs/n.txt").read_text() == "4096"
    assert "verified (sha256)" in (paths.RUNS / jid / "status.json").read_text()
    # every run file is on the secondary's Google Drive with the runtime's sha256 before release
    pers = j["result"]["persistence"]
    assert pers["verified"] is True and pers["method"].startswith("Drive API"), pers
    assert pers["google_drive"]["verified"] == pers["google_drive"]["files"] >= 1
    # outputs archived into PRIMARY storage and verified there before release
    assert Path(j["result"]["primary_copy"]).exists()
    assert j["result"]["primary_copy_check"]["verified"] >= 1 and not j["result"]["primary_copy_check"]["mismatched"]
    # the registry records the share; no Drive credential ever reached the runtime side
    assert storage.dataset_resolve("tiny")["info"]["shared_with"]["secondary"]["permission_id"]
    for base in (Path(os.environ["RCX_VM_CONTENT"]), paths.RUNS / jid):
        for f in base.rglob("*"):
            if f.is_file() and not f.is_symlink():
                assert TOKEN_MARK.encode() not in f.read_bytes(), f


def test_approval_dialog_lists_the_share(drive, legacy_isolation, repo, inline, tmp_path, no_keychain_no_dialog):
    from rcx import approval, jobs

    _dataset(tmp_path, drive)
    approval.authorize_repo(str(repo), "research")
    jobs.submit([_spec(repo, "true", account="secondary", datasets=["tiny"])])
    req = no_keychain_no_dialog["human_calls"][-1]
    assert "READ-ONLY with s@example.com" in req.summary and "that one dataset version folder only" in req.summary


def test_dataset_not_yet_on_google_drive_is_refused_before_any_runtime(drive, repo, inline, tmp_path):
    from rcx import approval, colabcli, jobs, ledger

    _dataset(tmp_path, drive, sync=False)   # registered locally; Drive for desktop has not uploaded it
    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "true", datasets=["tiny"])])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "refused", j
    assert "not fully on Google Drive" in j["result"]["error"], j["result"]["error"]
    assert "provisioned" not in j["result"].get("timeline", {})
    assert not colabcli.sessions("primary")


def test_corrupted_cloud_copy_is_refused_before_any_runtime(drive, legacy_isolation, repo, inline, tmp_path):
    from rcx import approval, jobs, ledger, storage

    _dataset(tmp_path, drive)
    fid = drive.item_id_for(storage.local_root("primary") / "datasets" / "tiny" /
                            storage.dataset_resolve("tiny")["version"] / "data.bin")
    drive.files[fid]["sha256Checksum"] = "0" * 64
    approval.authorize_repo(str(repo), "research")
    jid = jobs.submit([_spec(repo, "true", account="secondary", datasets=["tiny"])])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "refused" and "mismatched" in j["result"]["error"]
    assert not any(drive.perms.values())   # nothing was shared either


def test_local_data_path_is_registered_once_then_deduplicated(drive, repo, inline, tmp_path, monkeypatch):
    from rcx import approval, jobs, ledger, storage

    approval.authorize_repo(str(repo), "research")
    real_add = storage.dataset_add

    def add_and_sync(*a, **kw):   # Drive for desktop uploads right away in this test
        r = real_add(*a, **kw)
        drive.mirror_local(P, storage.local_root("primary"))
        shutil.copytree(storage.local_root("primary"), drive.vm / "ResearchCompute", dirs_exist_ok=True)
        return r

    monkeypatch.setattr(storage, "dataset_add", add_and_sync)
    data = repo / "data"
    j1 = jobs.submit([_spec(repo, "ls $RCX_DATA_DIR/data", datasets=[str(data)])])[0]
    assert ledger.get_job(j1)["state"] == "succeeded", ledger.get_job(j1)["result"]
    versions = [d for d in storage.dataset_list() if d["name"] == "data"]
    assert len(versions) == 1 and versions[0]["classification"] == "research"
    j2 = jobs.submit([_spec(repo, "true", datasets=[str(data)])])[0]
    assert ledger.get_job(j2)["state"] == "succeeded"
    assert len([d for d in storage.dataset_list() if d["name"] == "data"]) == 1   # no second upload
    with pytest.raises(SystemExit, match="outside the repository"):
        jobs.submit([_spec(repo, "true", datasets=[str(tmp_path)])])


def test_login_stores_nothing_for_the_wrong_account_or_partial_consent(monkeypatch):
    from rcx import gdrive

    kc = DictKC({gdrive._client_kc("secondary"): json.dumps({"installed": {"client_id": "cs", "client_secret": "y"}})})
    monkeypatch.setattr(gdrive, "_kc", lambda: kc)
    monkeypatch.setattr(gdrive, "_revoke", lambda creds: None)

    class Creds:
        def __init__(self, scopes):
            self.granted_scopes, self.scopes = scopes, scopes

        def to_json(self):
            return json.dumps({"refresh_token": TOKEN_MARK})

    class Flow:
        scopes = []
        fail = None

        @classmethod
        def from_client_config(cls, cfg, scopes):
            assert cfg["installed"]["client_id"] == "cs"       # the secondary's own client, never another's
            return cls()

        def run_local_server(self, **kw):
            assert kw["login_hint"] == "s@example.com" and kw["prompt"] == "consent"
            if Flow.fail:
                raise Flow.fail
            return Creds(Flow.scopes)

    import google_auth_oauthlib.flow as f

    monkeypatch.setattr(f, "InstalledAppFlow", Flow)
    who = {"email": "intruder@example.com"}
    monkeypatch.setattr(gdrive, "_authorized", lambda creds: _AboutSession(who))

    class WSGITimeoutError(Exception):
        pass

    Flow.fail = WSGITimeoutError("Timed out waiting for response from authorization server")
    with pytest.raises(gdrive.DriveError, match="timed out after 10 minutes; nothing was stored"):
        gdrive.login("secondary", open_browser=False)
    Flow.fail = RuntimeError("client_user_mismatch")              # Personal-mode client of another account
    with pytest.raises(gdrive.DriveError, match="only the account that created its project"):
        gdrive.login("secondary", open_browser=False)
    Flow.fail = None
    assert not gdrive.has_token("secondary")
    Flow.scopes = gdrive.SCOPES["secondary"]
    with pytest.raises(gdrive.DriveError, match="nothing was stored"):
        gdrive.login("secondary", open_browser=False)
    assert not gdrive.has_token("secondary")
    Flow.scopes = gdrive.SCOPES["secondary"][:1]          # user unticked a box
    who["email"] = "s@example.com"
    with pytest.raises(gdrive.DriveError, match="Nothing was stored"):
        gdrive.login("secondary", open_browser=False)
    assert not gdrive.has_token("secondary")
    Flow.scopes = gdrive.SCOPES["secondary"]
    r = gdrive.login("secondary", open_browser=False)
    assert r["email"] == "s@example.com" and gdrive.has_token("secondary")
    assert "drive.file" in " ".join(gdrive.scopes_for("secondary")) and \
        "https://www.googleapis.com/auth/drive" not in gdrive.scopes_for("secondary")


class _AboutSession:
    def __init__(self, who):
        self.who = who

    def request(self, method, url, **kw):
        from fake_drive import Resp

        return Resp(200, {"user": {"emailAddress": self.who["email"]}})


def test_without_drive_api_access_the_secondary_falls_back_to_a_manual_share_or_refuses(repo, inline, tmp_path,
                                                                                      legacy_isolation,
                                                                                      monkeypatch):
    from rcx import approval, jobs, storage

    storage.init("primary")
    src = tmp_path / "ds"
    src.mkdir()
    (src / "x.bin").write_bytes(b"x")
    storage.dataset_add(str(src), "tiny")
    approval.authorize_repo(str(repo), "research")
    monkeypatch.setattr(storage, "datasets_shared", lambda: (False, "ResearchCompute/datasets is not shared"))
    with pytest.raises(SystemExit, match="rcx drive setup"):
        jobs.submit([_spec(repo, "true", account="secondary", datasets=["tiny"])])


def test_each_account_has_its_own_client_and_rotation_keeps_consent(monkeypatch, tmp_path):
    from rcx import gdrive

    kc = DictKC({gdrive.LEGACY_CLIENT_KC: "legacy"})
    monkeypatch.setattr(gdrive, "_kc", lambda: kc)

    def client_file(name, cid, secret):
        f = tmp_path / name
        f.write_text(json.dumps({"installed": {"client_id": cid, "client_secret": secret, "project_id": name}}))
        return str(f)

    gdrive.import_client("primary", client_file("p.json", "cid-p", "s1"))
    assert gdrive.client_config("primary")["installed"]["client_id"] == "cid-p"
    assert kc.get_password(*gdrive.LEGACY_CLIENT_KC) is None          # the shared legacy client is removed
    with pytest.raises(gdrive.DriveError, match="already belongs to primary"):
        gdrive.import_client("secondary", client_file("dup.json", "cid-p", "s1"))
    gdrive.import_client("secondary", client_file("s.json", "cid-s", "t1"))
    assert gdrive.client_config("secondary")["installed"]["client_id"] == "cid-s"
    # secret rotation of the same client keeps the consent; a different client drops the old token
    kc.set_password(*gdrive._token_kc("primary"), json.dumps({"refresh_token": "r", "client_secret": "s1"}))
    r = gdrive.import_client("primary", client_file("p2.json", "cid-p", "s2"))
    assert r["secret_rotated"] and json.loads(kc.get_password(*gdrive._token_kc("primary")))["client_secret"] == "s2"
    gdrive.import_client("primary", client_file("p3.json", "cid-p-new", "s3"))
    assert kc.get_password(*gdrive._token_kc("primary")) is None
    with pytest.raises(gdrive.DriveError, match="Desktop-app"):
        gdrive.import_client("primary", client_file("web.json", "", ""))


def test_symlink_out_of_the_dataset_is_refused_and_only_hashed_files_are_copied(drive, tmp_path):
    from rcx import storage

    outside = tmp_path / "private"
    outside.mkdir()
    (outside / "secret.txt").write_text("not research data")
    src = tmp_path / "ds-link"
    src.mkdir()
    (src / "a.bin").write_bytes(b"a" * 10)
    (src / "link").symlink_to(outside, target_is_directory=True)
    with pytest.raises(SystemExit, match="outside the dataset"):
        storage.dataset_add(str(src), "linked")
    (src / "link").unlink()
    (src / "inner").mkdir()
    (src / "inner" / "b.bin").write_bytes(b"b" * 10)
    (src / "inner-alias").symlink_to(src / "inner", target_is_directory=True)   # inside: not followed
    reg = storage.dataset_add(str(src), "linked")
    copied = sorted(str(p.relative_to(storage.local_root("primary") / reg["path"]))
                    for p in (storage.local_root("primary") / reg["path"]).rglob("*") if p.is_file())
    assert copied == ["a.bin", "inner/b.bin", "manifest.json"]


def test_existing_write_access_is_never_reported_as_read_only_and_extra_files_fail_verification(drive, tmp_path):
    from rcx import gdrive, storage

    reg = _dataset(tmp_path, drive)
    d = storage.dataset_resolve("tiny")
    vf = drive.local_ids[str(storage.local_root("primary") / reg["path"])]
    drive.perms[vf] = [{"id": "w1", "type": "user", "role": "writer", "emailAddress": S}]
    with pytest.raises(gdrive.DriveError, match="'writer' access"):
        gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], "research")
    drive.perms[vf] = []
    drive._add(P, "planted.bin", "application/octet-stream", vf, app=None, size="3", sha256Checksum="0" * 64)
    rec = gdrive.ensure_shared("tiny", reg["version"], "secondary", d["files"], "research")
    assert not rec["ok"] and rec["secondary_view"]["extra"] == ["planted.bin"]
    st = storage.cloud_copy_state("tiny")
    assert not st["ok"] and st["extra"] == ["planted.bin"]


def test_share_approved_through_the_api_is_refused_if_api_access_is_gone_at_run_time(drive, legacy_isolation, repo, inline,
                                                                                      tmp_path, monkeypatch):
    from rcx import approval, gdrive, jobs, ledger

    _dataset(tmp_path, drive)
    approval.authorize_repo(str(repo), "research")
    real_ready = gdrive.ready
    calls = {"n": 0}

    def flaky_ready(account):        # available while planning, gone when the engine runs
        calls["n"] += 1
        return real_ready(account) if calls["n"] <= 2 else False

    monkeypatch.setattr(gdrive, "ready", flaky_ready)
    jid = jobs.submit([_spec(repo, "true", account="secondary", datasets=["tiny"])])[0]
    j = ledger.get_job(jid)
    assert j["state"] == "refused" and "was available at approval" in j["result"]["error"], j["result"]
    assert "provisioned_at" not in j["result"]
