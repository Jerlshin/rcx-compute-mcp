"""Remote runner hardening for long Drive-API runs: the VM package keeps whatever has no verified Drive copy,
Drive errors back off and never block later files, resumable-upload edge cases, retries that never create
same-named twins, checkpoint rotation, relay bundles that hash exactly what they ship, STOP during setup and
staging, a single sync pass at a time and an HF cache that is uploaded once."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import io
import json
import os
import tarfile
import threading
import time
from pathlib import Path

import pytest
from fake_drive_http import FakeDrive

FOLDER = "application/vnd.google-apps.folder"
RATE_LIMIT = {"error": {"code": 403, "message": "User Rate Limit Exceeded",
                        "errors": [{"domain": "usageLimits", "reason": "userRateLimitExceeded"}]}}


@pytest.fixture
def runner():
    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def drive():
    d = FakeDrive({"tok"})
    yield d
    d.close()


@pytest.fixture
def no_sleep(runner, monkeypatch):
    slept: list[float] = []
    monkeypatch.setattr(runner.time, "sleep", slept.append)
    return slept


def _vm(tmp_path: Path, drive: FakeDrive | None = None, *, snapshot: bool = False, **job) -> Path:
    base = tmp_path / "vm"
    for sub in ("outputs", "checkpoints"):
        (base / "run" / "r0" / sub).mkdir(parents=True)
    spec = {"job_id": "j-hard", "remote_dir": str(base), "runs": [{"id": "r0", "command": "true"}], **job}
    if snapshot:
        (base / "src").mkdir()
        snap = base / "snap.000"
        with open(snap, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb") as gz, tarfile.open(fileobj=gz, mode="w"):
            pass
        spec.update(snapshot_parts=["snap.000"], snapshot_sha256=hashlib.sha256(snap.read_bytes()).hexdigest())
    (base / "job.json").write_text(json.dumps(spec))
    if drive is not None:
        fid = drive.new({"name": "job", "mimeType": FOLDER, "parents": ["root"]})
        (base / "drive_api.json").write_text(json.dumps({"folder_id": fid, "base": drive.url}))
        (base / "drive_token.json").write_text(json.dumps({"access_token": "tok", "expiry": time.time() + 3600}))
    return base


def _put(p: Path, data: bytes, age: float = 600) -> Path:
    """Write a file old enough for periodic syncs (they skip files touched in the last 60 s)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    t = time.time() - age
    os.utime(p, (t, t))
    return p


def _package_members(base: Path) -> tuple[dict, dict[str, bytes]]:
    art = base / "artifacts"
    idx = json.loads((art / "index.json").read_text())
    raw = b"".join((art / n).read_bytes() for n in idx["parts"])
    assert hashlib.sha256(raw).hexdigest() == idx["sha256"]
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:*") as tf:
        return idx, {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}


# ------------------------------------------------------------------ 1. VM package fallback ----

def test_package_keeps_every_file_without_a_verified_drive_copy(runner, drive, tmp_path):
    base = _vm(tmp_path, drive, max_fetch_mb=0.00025)       # 250 bytes: room for the unsent files only
    ck = base / "run" / "r0" / "checkpoints"
    sent = _put(ck / "step1.pt", b"A" * 100)
    last = _put(ck / "last.pt", b"C" * 100)
    _put(ck / "step2.pt", b"B" * 100)                         # never uploaded
    out = _put(base / "run" / "a0" / "outputs" / "a.json", b"{}" * 60)   # sorts first, already on Drive
    r = runner.Runner(str(base / "job.json"))
    for p in (sent, last, out):
        st = p.stat()
        r.api_sent[str(p.relative_to(r.run_root))] = [st.st_size, st.st_mtime_ns]
    _put(last, b"D" * 101, age=300)                          # rewritten after its last verified upload
    r.package()
    idx, members = _package_members(base)
    assert members["r0/checkpoints/step2.pt"] == b"B" * 100
    assert members["r0/checkpoints/last.pt"] == b"D" * 101
    assert "r0/checkpoints/step1.pt" not in members
    assert ["r0/checkpoints/step1.pt", 100, "checkpoint (on Drive)"] in idx["skipped"]
    # the ceiling pushes out the output that is already on Drive, never the checkpoints that only exist here
    assert [s[0] for s in idx["skipped"] if "max_fetch_mb" in s[2]] == ["a0/outputs/a.json"]


def test_failed_final_drive_sync_ships_checkpoints_in_the_vm_package(runner, drive, tmp_path, no_sleep):
    cmd = "echo w > $RCX_CKPT_DIR/c.pt && echo o > $RCX_OUTPUT_DIR/o.txt"
    base = _vm(tmp_path, drive, snapshot=True, runs=[{"id": "r0", "command": cmd}], max_hours=0.1, heartbeat_s=5)
    # the laptop vanished: the last token it pushed has expired
    (base / "drive_token.json").write_text(json.dumps({"access_token": "tok", "expiry": time.time() - 5}))
    assert runner.Runner(str(base / "job.json")).main() == 0
    st = json.loads((base / "status.json").read_text())
    assert st["state"] == "succeeded" and not st.get("artifacts_via_drive")
    _, members = _package_members(base)
    assert members["r0/checkpoints/c.pt"] == b"w\n" and members["r0/outputs/o.txt"] == b"o\n"
    assert not (base / "drive_token.json").exists()           # scrubbed, then deleted


def test_api_lock_timeout_clears_sync_ok(runner, drive, tmp_path):
    r = runner.Runner(str(_vm(tmp_path, drive) / "job.json"))
    r.api_sync_ok = True
    with r.api_lock:                                          # a sync that never finishes
        r.api_sync(final=False)
    assert r.api_sync_ok is False


# --------------------------------------------------------------- 3. retries and per-file errors ----

def test_rate_limits_and_5xx_back_off_with_jitter_up_to_64s(runner, drive, tmp_path, no_sleep):
    base = _vm(tmp_path, drive)
    _put(base / "run" / "r0" / "outputs" / "a.txt", b"a" * 10)
    drive.fail("POST", r"^/upload/drive/v3/files", 403, RATE_LIMIT, times=2)
    drive.fail("GET", r"^/drive/v3/files\?", 503)
    drive.fail("POST", r"^/upload/drive/v3/files", 429)
    r = runner.Runner(str(base / "job.json"))
    r.api_sync(final=False)
    assert r.api_sync_ok is True
    assert drive.files()["job/r0/outputs/a.txt"] == b"a" * 10
    assert len(no_sleep) == 4 and all(0 < s <= 64 for s in no_sleep)

    # rate limited for good: ~2 min of truncated backoff, then the cycle ends instead of trying every file
    no_sleep.clear()
    _put(base / "run" / "r0" / "outputs" / "b.txt", b"b")
    _put(base / "run" / "r0" / "outputs" / "c.txt", b"c")
    drive.fail("POST", r"^/upload/drive/v3/files", 403, RATE_LIMIT, times=100)
    r.api_sync(final=False)
    assert r.api_sync_ok is False
    assert max(no_sleep) == 64 and 1 <= no_sleep[0] < 2 and len(no_sleep) == 7
    assert sum(f["times"] for f in drive.faults) == 100 - 8      # b.txt only: c.txt was not attempted


def test_401_rereads_the_token_the_laptop_just_pushed(runner, drive, tmp_path, monkeypatch):
    base = _vm(tmp_path, drive)
    _put(base / "run" / "r0" / "outputs" / "a.txt", b"a")
    tok = base / "drive_token.json"
    tok.write_text(json.dumps({"access_token": "revoked", "expiry": time.time() + 3600}))

    def laptop_refreshes(_s):
        tok.write_text(json.dumps({"access_token": "tok", "expiry": time.time() + 3600}))

    monkeypatch.setattr(runner.time, "sleep", laptop_refreshes)
    r = runner.Runner(str(base / "job.json"))
    r.api_sync(final=True)
    assert r.api_sync_ok is True and drive.files()["job/r0/outputs/a.txt"] == b"a"


def test_one_failing_file_never_blocks_the_files_after_it(runner, drive, tmp_path, no_sleep, monkeypatch):
    base = _vm(tmp_path, drive)
    rotated = _put(base / "run" / "r0" / "checkpoints" / "a.pt", b"old")
    _put(base / "run" / "r0" / "outputs" / "b.txt", b"b")
    _put(base / "run" / "r0" / "outputs" / "c.txt", b"c")
    r = runner.Runner(str(base / "job.json"))
    orig = r._api_upload

    def upload(path, rel, **kw):
        if path == rotated:
            rotated.unlink(missing_ok=True)                   # checkpoint rotation between the scan and the upload
        return orig(path, rel, **kw)

    monkeypatch.setattr(r, "_api_upload", upload)
    drive.fail("POST", r"^/upload/drive/v3/files", 400, {"error": {"message": "bad request"}})   # b.txt's session
    r.api_sync(final=False)
    assert r.api_sync_ok is False and r.status["drive"]["errors"] == 2
    files = drive.files()
    assert files["job/r0/outputs/c.txt"] == b"c" and "job/r0/outputs/b.txt" not in files
    r.api_sync(final=False)                                   # next cycle: b.txt goes up, a.pt is simply gone
    assert r.api_sync_ok is True and drive.files()["job/r0/outputs/b.txt"] == b"b"
    assert len(drive.named("b.txt")) == 1


def test_308_without_range_means_nothing_was_persisted(runner, drive, tmp_path, no_sleep):
    base = _vm(tmp_path, drive)
    big = _put(base / "run" / "r0" / "outputs" / "chunked.bin", os.urandom(3000))
    r = runner.Runner(str(base / "job.json"))
    r.SMALL_UPLOAD, r.UPLOAD_CHUNK = 1000, 1024
    drive.fail("PUT", r"^/upload/session/", 308)              # 1st chunk: 308 without Range = nothing held
    drive.fail("PUT", r"^/upload/session/", 308, skip=2)      # last chunk: "nothing held" -> restart from 0
    r.api_sync(final=False)
    assert r.api_sync_ok is True and not drive.faults
    assert drive.files()["job/r0/outputs/chunked.bin"] == big.read_bytes()
    small = _put(base / "run" / "r0" / "outputs" / "small.bin", os.urandom(700))
    drive.fail("PUT", r"^/upload/session/", 308)              # single-PUT upload answered with a bare 308
    r.api_sync(final=False)
    assert r.api_sync_ok is True and not drive.faults
    assert drive.files()["job/r0/outputs/small.bin"] == small.read_bytes()


# ------------------------------------------------------------- 4. no same-named twins on Drive ----

def test_retry_after_a_server_side_completed_upload_replaces_instead_of_duplicating(runner, drive, tmp_path,
                                                                                    no_sleep):
    base = _vm(tmp_path, drive)
    p = _put(base / "run" / "r0" / "outputs" / "model.bin", b"v1" * 100)
    r = runner.Runner(str(base / "job.json"))
    drive.fail("PUT", r"^/upload/session/", 500, apply=True)  # Google stored it; the client saw a 500
    r.api_sync(final=False)
    assert r.api_sync_ok is False and len(drive.named("model.bin")) == 1
    _put(p, b"v2" * 100, age=300)
    r.api_sync(final=False)
    assert r.api_sync_ok is True
    twins = drive.named("model.bin")
    assert len(twins) == 1 and drive.blobs[twins[0]["id"]] == b"v2" * 100


def test_sha_mismatch_retry_patches_the_existing_file(runner, drive, tmp_path, monkeypatch):
    base = _vm(tmp_path, drive)
    _put(base / "run" / "r0" / "checkpoints" / "x.pt", b"x" * 50)
    r = runner.Runner(str(base / "job.json"))
    orig, seen = r._api_upload, []

    def corrupt_once(path, rel, **kw):
        out, sha = orig(path, rel, **kw)
        if not seen:
            seen.append(rel)
            return out, "0" * 64
        return out, sha

    monkeypatch.setattr(r, "_api_upload", corrupt_once)
    r.api_sync(final=False)
    assert r.api_sync_ok is False
    r.api_sync(final=False)
    assert r.api_sync_ok is True and len(drive.named("x.pt")) == 1


# --------------------------------------------------------------------- 5. checkpoint churn ----

def test_rotated_checkpoints_are_trashed_and_large_rewrites_rate_limited(runner, drive, tmp_path, monkeypatch):
    base = _vm(tmp_path, drive)
    ck = base / "run" / "r0" / "checkpoints"
    s1 = _put(ck / "step1.pt", b"1" * 10)
    _put(ck / "step2.pt", b"2" * 10)
    out = _put(base / "run" / "r0" / "outputs" / "tmp.txt", b"t")
    last = _put(ck / "last.pt", b"L" * 2000)
    r = runner.Runner(str(base / "job.json"))
    monkeypatch.setattr(runner.Runner, "LARGE_FILE", 1000)
    r.api_sync(final=False)
    assert r.api_sync_ok is True
    foreign = drive.new({"name": "keep.pt", "parents": [r.api_ids["r0/checkpoints"]]})   # not this runner's
    s1.unlink()
    out.unlink()
    _put(last, b"M" * 2000, age=300)                          # rewritten: within large_reupload_minutes
    r.api_sync(final=False)
    assert [it["name"] for it in drive.items.values() if it.get("trashed")] == ["step1.pt"]
    assert not drive.items[foreign]["trashed"] and len(drive.named("tmp.txt")) == 1
    assert "r0/checkpoints/step1.pt" not in r.api_sent
    assert drive.files()["job/r0/checkpoints/last.pt"] == b"L" * 2000      # not re-uploaded yet
    r.api_sync(final=True)                                    # the final sync always uploads it
    assert drive.files()["job/r0/checkpoints/last.pt"] == b"M" * 2000
    assert len(drive.named("last.pt")) == 1


# ------------------------------------------------------------------------- 6. relay bundles ----

def _laptop_verify(base: Path, bundle: dict) -> dict[str, bytes]:
    rdir = base / "relay"
    raw = b"".join((rdir / n).read_bytes() for n in bundle["parts"])
    assert hashlib.sha256(raw).hexdigest() == bundle["sha256"]
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        got = {m.name: tf.extractfile(m).read() for m in tf.getmembers() if m.isfile()}
    for rel, want in bundle["files"].items():
        assert hashlib.sha256(got[rel]).hexdigest() == want, rel
    return {rel: got[rel] for rel in bundle["files"]}


def test_relay_bundle_hashes_exactly_the_bytes_it_ships(runner, tmp_path, monkeypatch):
    base = _vm(tmp_path, relay=True)
    stable = _put(base / "run" / "r0" / "outputs" / "stable.bin", os.urandom(50_000))
    moving = _put(base / "run" / "r0" / "checkpoints" / "moving.pt", os.urandom(100_000))
    orig_read, hit = runner._HashedReader.read, []

    def read(self, n=-1):
        data = orig_read(self, n)
        if str(self.f.name) == str(moving) and not hit:
            hit.append(1)
            with open(moving, "wb") as f:                     # the workload rewrites it while it is archived
                f.write(b"new")
        return data

    monkeypatch.setattr(runner._HashedReader, "read", read)
    r = runner.Runner(str(base / "job.json"))
    r.relay(final=False)
    idx = json.loads((base / "relay" / "index.json").read_text())
    (b1,) = idx["bundles"]
    assert _laptop_verify(base, b1) == {"r0/outputs/stable.bin": stable.read_bytes()}
    assert "r0/checkpoints/moving.pt" not in idx["sent"]
    _put(moving, b"new")
    r.relay(final=False)                                      # it goes out, intact, with the next bundle
    idx = json.loads((base / "relay" / "index.json").read_text())
    assert _laptop_verify(base, idx["bundles"][1]) == {"r0/checkpoints/moving.pt": b"new"}


# ---------------------------------------------------------- 7. STOP during setup and staging ----

def test_stop_during_setup_kills_the_setup_command(runner, tmp_path):
    base = _vm(tmp_path, snapshot=True, setup=["sleep 60"], heartbeat_s=0.2, grace_s=2, max_hours=0.1)
    threading.Timer(1.5, (base / "STOP").write_text, ("user stop",)).start()
    t0 = time.time()
    assert runner.Runner(str(base / "job.json")).main() == 1
    st = json.loads((base / "status.json").read_text())
    assert time.time() - t0 < 30
    assert st["state"] == "stopped" and st["runs"]["r0"]["state"] == "pending"
    assert any("STOP flag: user stop" in e[1] for e in st["events"])


def test_stop_during_staging_stops_before_the_next_dataset_and_file(runner, drive, tmp_path, monkeypatch):
    data = tmp_path / "data"
    base = _vm(tmp_path, drive, data_root=str(data), datasets=[
        {"name": "d1", "drive_path": "/nonexistent/d1"}, {"name": "d2", "drive_path": "/nonexistent/d2"}])
    for name in ("d1", "d2"):
        _put(base / "data-upload" / name / "x.bin", name.encode())
    r = runner.Runner(str(base / "job.json"))
    orig = r._run_tracked

    def copy_then_stop(argv, **kw):
        rc = orig(argv, **kw)
        r.terminate("stopped", "STOP flag: user")             # arrives while d1 is being copied
        return rc

    monkeypatch.setattr(r, "_run_tracked", copy_then_stop)
    with pytest.raises(runner.Aborted):
        r.stage()
    assert (data / "d1" / "x.bin").read_bytes() == b"d1" and not (data / "d2").exists()

    # the same between files of a dataset pulled through the Drive API
    folder = drive.new({"name": "ds", "mimeType": FOLDER, "parents": ["root"]})
    for i in range(3):
        fid = drive.new({"name": f"f{i}.bin", "parents": [folder]})
        drive.blobs[fid] = b"%d" % i
        drive.items[fid].update(size="1", sha256Checksum=hashlib.sha256(b"%d" % i).hexdigest())
    job = json.loads((base / "job.json").read_text())
    job["datasets"] = [{"name": "d3", "drive_path": "/nonexistent/d3", "drive_folder_id": folder}]
    (base / "job.json").write_text(json.dumps(job))
    r = runner.Runner(str(base / "job.json"))
    orig_dl = r._api_download_file

    def download_then_stop(*a, **kw):
        n = orig_dl(*a, **kw)
        r.terminate("timeout", "max_hours=1 reached")
        return n

    monkeypatch.setattr(r, "_api_download_file", download_then_stop)
    with pytest.raises(runner.Aborted, match="timeout"):
        r.stage()
    assert len([p for p in (data / "d3").iterdir() if p.is_file()]) == 1


# ------------------------------------------------------------ 2. one sync pass at a time ----

def test_final_sync_never_overlaps_a_periodic_pass(runner, tmp_path, monkeypatch):
    base = _vm(tmp_path, snapshot=True, runs=[{"id": "r0", "command": "sleep 1"}], sync_minutes=0.002,
               heartbeat_s=5, max_hours=0.1)
    r = runner.Runner(str(base / "job.json"))
    passes: list[tuple[bool, float, float]] = []

    def sync(final):
        t0 = time.monotonic()
        if not final:                                         # a slow pass still uploading when the run ends
            while not r.status["runs"]["r0"].get("ended") and time.monotonic() < t0 + 10:
                time.sleep(0.02)
            time.sleep(0.3)
        passes.append((final, t0, time.monotonic()))

    monkeypatch.setattr(r, "sync_to_drive", sync)
    assert r.main() == 0
    (final_start,) = [t0 for fin, t0, _ in passes if fin]
    periodic = [(t0, t1) for fin, t0, t1 in passes if not fin]
    assert periodic and all(t1 <= final_start for _, t1 in periodic)


# ------------------------------------------------------------------------ 8. HF cache ----

def test_hf_cache_persists_real_files_once_and_restores_snapshot_links(runner, drive, tmp_path, monkeypatch):
    hub = tmp_path / "hf" / "hub"
    m = hub / "models--org--tiny"
    blob = m / "blobs" / "abc123"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"W" * 3000)
    (m / "refs").mkdir()
    (m / "refs" / "main").write_text("rev1")
    (m / "snapshots" / "rev1").mkdir(parents=True)
    (m / "snapshots" / "rev1" / "model.bin").symlink_to("../../blobs/abc123")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    hf_fid = drive.new({"name": "hub", "mimeType": FOLDER, "parents": ["root"]})
    base = _vm(tmp_path, drive, persist_hf_cache="/nonexistent/hf-cache/hub", stage_hf_cache="/nonexistent/hf-cache/hub",
               hf_cache_drive_folder_id=hf_fid)
    r = runner.Runner(str(base / "job.json"))
    r.persist_hf_cache()
    files = {k: v for k, v in drive.files().items() if k.startswith("hub/")}
    assert set(files) == {"hub/models--org--tiny/blobs/abc123", "hub/models--org--tiny/refs/main",
                          "hub/models--org--tiny/.rcx-symlinks.json"}   # the weights went up once, not twice
    uploads = []
    orig = r._api_upload
    monkeypatch.setattr(r, "_api_upload", lambda *a, **kw: uploads.append(a[1]) or orig(*a, **kw))
    r.persist_hf_cache()
    assert uploads == []                                      # the next job uploads nothing again
    (m / "refs" / "main").write_text("rev2")                  # same size, new revision
    r.persist_hf_cache()
    assert uploads == ["__hf__/models--org--tiny/refs/main"]

    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf2"))       # a fresh runtime stages it back
    runner.Runner(str(base / "job.json")).stage()
    link = tmp_path / "hf2" / "hub" / "models--org--tiny" / "snapshots" / "rev1" / "model.bin"
    assert link.is_symlink() and link.read_bytes() == b"W" * 3000
