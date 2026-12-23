"""Behaviour that must hold on macOS, Windows and Linux alike, and what is specific to each host. No network, no real
credentials (the credential store test uses throwaway names), no real runtime."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path

import conftest
import pytest
from fake_drive_http import FakeDrive

from rcx.platform import host

SRC = str(Path(__file__).resolve().parent.parent / "src")
windows = pytest.mark.skipif(host.name != "windows", reason="Windows host behaviour")
posix = pytest.mark.skipif(host.name == "windows", reason="POSIX host behaviour")


def _py(code: str, *args: str, **kw) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", f"import sys; sys.path.insert(0, {SRC!r})\n{code}", *args],
                            stdout=subprocess.PIPE, text=True, **kw)


# ----------------------------------------------------------- locks, files, privacy ----

def test_exclusive_and_shared_locks_between_processes(tmp_path):
    lock = tmp_path / "l.lock"
    code = ("from rcx.platform import host\n"
            "f = open(sys.argv[1], 'a+'); host.lock(f, shared=sys.argv[2] == 's'); print('held', flush=True)\n"
            "sys.stdin.read()")
    for mode, shared_ok in (("x", False), ("s", True)):
        p = _py(code, str(lock), mode, stdin=subprocess.PIPE)
        assert p.stdout.readline().strip() == "held"
        with open(lock, "a+") as f:
            assert host.lock(f, blocking=False) is False
            assert host.lock(f, shared=True, blocking=False) is shared_ok
            if shared_ok:
                host.unlock(f)
        p.kill()                                    # the OS releases the lock of a process that dies
        p.wait()
        with open(lock, "a+") as f:
            assert host.lock(f)
            host.unlock(f)


def test_concurrent_read_modify_write_loses_no_update(tmp_path):
    from rcx import util

    target = tmp_path / "n.json"
    util.write_json(target, {"n": 0})
    code = ("from pathlib import Path\nfrom rcx import util\np = Path(sys.argv[1])\n"
            "for _ in range(25):\n"
            "    with util.file_lock(p.with_suffix('.lock')):\n"
            "        d = util.read_json(p, None); d['n'] += 1; util.write_json(p, d)\n")
    stop = threading.Event()

    def reader():                                   # readers without the lock never see a partial file
        while not stop.is_set():
            assert util.read_json(target, None)["n"] >= 0

    t = threading.Thread(target=reader)
    t.start()
    ps = [_py(code, str(target)) for _ in range(4)]
    assert [p.wait(timeout=90) for p in ps] == [0] * 4
    stop.set()
    t.join()
    assert util.read_json(target, None) == {"n": 100}


def test_private_files_and_folders_are_only_for_this_user(tmp_path):
    from rcx import util

    d = tmp_path / "state"
    d.mkdir()
    host.restrict(d)
    util.write_private(d / "secret", "x")
    assert host.is_private(d) and host.is_private(d / "secret")
    if host.name != "windows":
        assert (d / "secret").stat().st_mode & 0o777 == 0o600


def test_text_for_the_runtime_has_the_same_bytes_on_every_host(tmp_path):
    from rcx import util

    util.write_text(tmp_path / "a", "zürich\nx\n")
    assert (tmp_path / "a").read_bytes() == "zürich\nx\n".encode()


@windows
def test_names_windows_cannot_store_are_escaped_and_reversible_by_eye():
    assert host.local_name("r0/outputs/loss:val?.txt") == "r0/outputs/loss%3Aval%3F.txt"
    assert host.local_name("aux.txt") == "%61ux.txt" and host.local_name("a/CON") == "a/%43ON"
    assert host.local_name("dir. /f.") == "dir.%20/f%2E"
    assert host.local_name("normal/na me.bin") == "normal/na me.bin"


@windows
def test_long_and_unicode_paths(tmp_path):
    p = tmp_path
    for _ in range(8):
        p = p / ("ünï " + "x" * 40)
    f = host.long_path(p / "f.txt")
    f.parent.mkdir(parents=True)
    f.write_text("ok")
    assert len(str(p)) > 300 and f.read_text() == "ok"
    import shutil
    shutil.rmtree(host.long_path(tmp_path / p.relative_to(tmp_path).parts[0]))


def test_download_refuses_names_that_differ_only_in_case():
    from rcx import gdrive

    assert gdrive._case_clash(["a/x.txt", "a/X.txt"]) == ("a/x.txt", "a/X.txt")
    assert gdrive._case_clash(["a/x.txt", "b/x.txt"]) is None


# ----------------------------------------------------------------- credentials ----

@windows
def test_credential_manager_round_trip_isolated_per_account():
    from rcx_keyring.windows import CredentialManager

    cm, tag = CredentialManager(), f"rcx-test/{uuid.uuid4().hex}"
    values = {"a": "short", "b": "é" * 1280, "c": "t" * 9000}       # one blob holds 2560 bytes: longer is split
    try:
        for acct, v in values.items():
            cm.set_password(f"{tag}/{acct}", "oauth_token", v)
        assert {a: cm.get_password(f"{tag}/{a}", "oauth_token") for a in values} == values
        cm.set_password(f"{tag}/c", "oauth_token", "now short")
        assert cm.get_password(f"{tag}/c", "oauth_token") == "now short"
        assert cm.get_password(f"{tag}/other", "oauth_token") is None
    finally:
        for acct in values:
            cm.delete_password(f"{tag}/{acct}", "oauth_token")
    assert not any(cm.exists(f"{tag}/{a}", "oauth_token") for a in values)


def test_broken_credential_store_fails_closed(monkeypatch, tmp_path):
    import rcx_keyring
    from keyring.errors import KeyringError

    class Broken:
        def get_password(self, *a):
            raise KeyringError("store locked")

        set_password = delete_password = get_password

    monkeypatch.setenv("RCX_COLAB_PROFILE", "primary")
    monkeypatch.setattr(rcx_keyring, "_default_inner", lambda: Broken())
    kr = rcx_keyring.ProfileKeyring()
    with pytest.raises(KeyringError):
        kr.set_password("google-colab-cli", "oauth_token", "SECRET-VALUE")
    with pytest.raises(KeyringError):
        kr.get_password("google-colab-cli", "oauth_token")


# ------------------------------------------------------- processes and commands ----

def _echo(tmp_path: Path) -> str:
    s = tmp_path / "echo args.py"
    s.write_text("import json, sys\njson.dump(sys.argv[1:], open('args.json', 'w'))\n")
    return str(s)


def test_local_arguments_reach_the_program_unchanged(tmp_path):
    """Quotes, spaces and shell characters in `rcx run -- prog args` are never re-interpreted on Windows."""
    from rcx import hardware

    nasty = ['a b', '"q"', "x&echo hi", "%PATH%", "100%", "a|b>c", "^", "c:\\dir\\", ""]
    run = {"argv": [sys.executable, _echo(tmp_path), *nasty]}
    run["command"] = __import__("shlex").join(run["argv"])
    argv = hardware.local_argv(run, "auto", dict(os.environ))
    assert subprocess.run(argv, cwd=tmp_path).returncode == 0
    assert json.loads((tmp_path / "args.json").read_text()) == nasty


def test_missing_program_is_an_actionable_error():
    from rcx import hardware

    if host.name != "windows":
        pytest.skip("POSIX hosts leave this to bash")
    with pytest.raises(SystemExit, match="not found on PATH"):
        hardware.local_argv({"argv": ["no-such-tool-xyz"], "command": "x"}, "auto", dict(os.environ))


def test_shell_choice_that_this_host_does_not_have_is_refused():
    from rcx import hardware

    if host.name == "windows":
        assert "cmd.exe" in str(hardware.local_argv({"command": "echo 1"}, "auto", {})).lower()
        assert "powershell" in str(hardware.local_argv({"command": "echo 1"}, "powershell", {})).lower()
    else:
        with pytest.raises(SystemExit):
            hardware.local_argv({"command": "echo 1"}, "cmd", {})


def test_a_reused_pid_is_not_mistaken_for_an_engine(tmp_path, monkeypatch):
    from rcx import jobs, paths, util

    jid = f"j-20260101-000000-{uuid.uuid4().hex[:6]}"
    (paths.RUNS / jid).mkdir(parents=True)
    me = os.getpid()
    job = {"id": jid, "pid": me}
    started = host.process_started(me)
    util.write_json(paths.RUNS / jid / "engine.pid.json", {"pid": me, "started": started})
    assert jobs.engine_alive(job) is True
    util.write_json(paths.RUNS / jid / "engine.pid.json", {"pid": me, "started": started - 1000})
    assert jobs.engine_alive(job) is False


@posix
def test_guard_replaces_the_process_on_posix(monkeypatch):
    seen = {}
    monkeypatch.setattr(os, "execve", lambda p, a, e: seen.update(p=p, a=a))
    host.exec_replace(["/bin/x", "y"], {})
    assert seen == {"p": "/bin/x", "a": ["/bin/x", "y"]}


@windows
def test_guard_returns_the_exit_code_of_the_cli():
    assert host.exec_replace([sys.executable, "-c", "raise SystemExit(77)"], dict(os.environ)) == 77


@windows
def test_stopping_a_local_job_stops_its_children(tmp_path):
    """A job's process tree lives in one job object: when rcx is killed, no grandchild keeps the GPU."""
    marker = tmp_path / "beat"
    child = f"import time\nwhile True:\n    open({str(marker)!r}, 'w').write(str(time.time())); time.sleep(0.2)"
    parent = f"import subprocess, sys\nsubprocess.run([sys.executable, '-c', {child!r}])"
    code = ("import os\nfrom rcx.platform import host\n"
            f"host.run_group([sys.executable, '-c', {parent!r}], cwd='.', env=dict(os.environ), stdout=None).wait()")
    p = _py(code)
    deadline = time.time() + 40
    while not marker.exists() and time.time() < deadline:
        time.sleep(0.2)
    assert marker.exists()
    p.kill()
    p.wait()
    time.sleep(1.5)
    before = marker.read_text()
    time.sleep(1)
    assert marker.read_text() == before


# ------------------------------------------------------------------ local devices ----

@pytest.fixture
def cuda_host(monkeypatch):
    from rcx import hardware

    gpus = ({"index": "0", "name": "NVIDIA Test", "driver": "1", "memory_total_mb": 12288, "memory_free_mb": 11000},)
    monkeypatch.setattr(hardware, "nvidia_gpus", lambda: gpus)
    monkeypatch.setattr(hardware, "local_gpu", lambda: "cuda")
    monkeypatch.setattr(hardware, "local_devices", lambda: ["cpu", "cuda"])
    return hardware


def _torch_repo(repo: Path, extra: str = "") -> Path:
    (repo / "src" / "net.py").write_text("import torch\n" + extra)
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True)
    return repo


def test_routing_uses_local_cuda_and_never_mps_on_an_nvidia_host(cuda_host, repo):
    from rcx import router

    _torch_repo(repo, "torch.zeros(1).cuda()\n")
    d = router.route(router.Workload(repo=str(repo), command="python src/net.py", kind="smoke"))
    assert d.target == "cuda"
    d = router.route(router.Workload(repo=str(repo), command="python src/net.py", kind="train", target="local"))
    assert d.target == "cuda"
    for t in ("mps", "mlx"):
        with pytest.raises(SystemExit, match="Apple Silicon"):
            router.route(router.Workload(repo=str(repo), command="python x.py", kind="smoke", target=t))
    assert cuda_host.usable_gpu_gb({}) == 11.0 and cuda_host.usable_gpu_gb({"local_cuda_gb": 6}) == 6


def test_explicit_cuda_without_an_nvidia_gpu_is_refused(monkeypatch, repo):
    from rcx import hardware, router

    monkeypatch.setattr(hardware, "local_gpu", lambda: None)
    monkeypatch.setattr(hardware, "local_devices", lambda: ["cpu"])
    with pytest.raises(SystemExit, match="NVIDIA"):
        router.route(router.Workload(repo=str(repo), command="python x.py", kind="train", target="cuda"))
    d = router.route(router.Workload(repo=str(repo), command="python src/train.py", kind="smoke"))
    assert d.target == "cpu"


def test_cuda_is_checked_in_the_python_of_the_job(tmp_path):
    from rcx import hardware

    def probe(torch_source: str):
        (tmp_path / "torch.py").write_text(torch_source)
        env = dict(os.environ, PYTHONPATH=str(tmp_path))
        cmd = [sys.executable, "x.py"]
        return hardware.cuda_in_workload({"argv": cmd, "command": __import__("shlex").join(cmd)}, cmd, tmp_path, env)

    cpu_build = "__version__ = '2.0+cpu'\nclass version: cuda = None\n"
    r = probe(cpu_build)
    assert r["ok"] is False and "CPU-only build" in r["detail"]
    r = probe("__version__ = '2'\nclass version: cuda = '12.4'\nclass cuda:\n    is_available = staticmethod(lambda: False)\n")
    assert r["ok"] is False and "driver" in r["detail"]
    (tmp_path / "torch.py").unlink()
    r = hardware.cuda_in_workload({"command": "make train"}, "make train", tmp_path, dict(os.environ))
    assert r["ok"] is None


def test_failed_local_cuda_check_never_becomes_a_cloud_job(cuda_host, repo, monkeypatch):
    from rcx import cli, colabcli, hardware, jobs

    monkeypatch.setattr(hardware, "cuda_in_workload", lambda *a: {"ok": False, "detail": "CPU-only build"})
    monkeypatch.setattr(colabcli, "run", lambda *a, **k: pytest.fail("no provider call"))
    monkeypatch.setattr(jobs, "submit", lambda *a, **k: pytest.fail("no cloud job"))
    with pytest.raises(SystemExit) as e:
        raise SystemExit(cli.main(["run", "--repo", str(repo), "--target", "cuda", "--", sys.executable,
                                   "src/train.py"]))
    assert e.value.code not in (0, None)


# ------------------------------------------------------------ snapshot identity ----

def test_crlf_checkout_uploads_the_bytes_git_stores(repo):
    from rcx import snapshot

    want = {f["path"]: f["sha256"] for f in snapshot.build(repo, mode="committed", write=False).files}
    if host.name != "windows":
        pytest.skip("only Windows checkouts convert line ends")
    subprocess.run(["git", "-C", str(repo), "config", "core.autocrlf", "true"], check=True)
    f = repo / "src" / "train.py"
    f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    got = {x["path"]: x["sha256"] for x in snapshot.build(repo, mode="worktree", write=False).files}
    assert got["src/train.py"] == want["src/train.py"]
    assert all("\\" not in p for p in got)


# ----------------------------------------------------- storage without a Drive mount ----

@pytest.fixture
def api_storage(monkeypatch, tmp_path):
    import requests

    from rcx import config, gdrive, hostid, storage

    fake = FakeDrive({"tok"})

    def session(_account):
        s = requests.Session()
        s.headers["Authorization"] = "Bearer tok"
        return s

    monkeypatch.setattr(gdrive, "API", fake.url + "/drive/v3")
    monkeypatch.setattr(gdrive, "session", session)
    monkeypatch.setattr(gdrive, "ready", lambda a: a == config.primary_account())
    monkeypatch.setattr(gdrive, "RETRY_BASE_S", 0)
    monkeypatch.setattr(gdrive, "quota", lambda a: {"limit_bytes": 10**12, "used_bytes": 0, "remaining_bytes": 10**12,
                                                    "source": "test", "ts": time.time()})
    monkeypatch.setattr(storage, "local_mount", lambda a: None)
    monkeypatch.setattr(storage, "_api_cache", lambda: (tmp_path / "cache").mkdir(exist_ok=True) or tmp_path / "cache")
    monkeypatch.setattr(hostid, "host_id", lambda: "host-a")
    storage.init()
    yield fake
    fake.close()


def _data(tmp_path: Path) -> Path:
    d = tmp_path / "corpus ü"
    (d / "sub").mkdir(parents=True)
    (d / "a.bin").write_bytes(os.urandom(700_000))
    (d / "sub" / "b.txt").write_bytes(b"hello\r\n")
    (d / "empty").write_bytes(b"")
    return d


def test_dataset_archive_verify_and_restore_through_the_drive_api(api_storage, tmp_path):
    from rcx import storage

    src = _data(tmp_path)
    r = storage.dataset_add(str(src), "corpus")
    on_drive = api_storage.files()
    prefix = f"ResearchCompute/datasets/corpus/{r['version']}/"
    assert on_drive[prefix + "a.bin"] == (src / "a.bin").read_bytes() and on_drive[prefix + "empty"] == b""
    assert storage.dataset_add(str(src), "corpus")["dedup"] is True
    assert (src / "a.bin").exists()                         # the source is never removed
    out = tmp_path / "back"
    res = storage.restore("corpus", out)
    assert res["ok"] and res["verified"] == res["files"] == 3
    assert (out / "sub" / "b.txt").read_bytes() == b"hello\r\n"
    assert storage.restore("corpus", out)["reused"] == 3    # repeating it downloads nothing
    (out / "a.bin").write_bytes(b"my own work")
    with pytest.raises(SystemExit, match="Nothing was changed"):
        storage.restore("corpus", out)
    assert (out / "a.bin").read_bytes() == b"my own work"


def test_interrupted_upload_continues_where_google_stopped(api_storage, tmp_path, monkeypatch):
    from rcx import gdrive

    monkeypatch.setattr(gdrive, "UPLOAD_CHUNK", 256 * 1024)
    f = tmp_path / "big.bin"
    f.write_bytes(os.urandom(1_000_000))
    s = gdrive.session("primary")
    api_storage.fail("PUT", "/upload/session/", 503, {}, times=50, skip=2)
    with pytest.raises(gdrive.DriveError, match="continue"):
        gdrive.upload_file(s, "root", f, "big.bin", attempts=3)
    (sess,) = api_storage.sessions.values()
    assert len(sess["data"]) == 512 * 1024                  # two chunks arrived
    api_storage.faults.clear()
    sent = []
    orig = s.request
    monkeypatch.setattr(s, "request", lambda m, u, **k: sent.append(len(k.get("data") or b"")) or orig(m, u, **k))
    done = gdrive.upload_file(s, "root", f, "big.bin")
    assert done["sha256Checksum"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert sum(sent) == 1_000_000 - 512 * 1024              # only the rest was sent again
    assert len(api_storage.named("big.bin")) == 1


def test_upload_survives_many_drops_while_it_makes_progress(api_storage, tmp_path):
    from rcx import gdrive

    f = tmp_path / "big.bin"
    f.write_bytes(os.urandom(5_000_000))
    api_storage.put_cuts = [300_000] * 12                   # more drops than `attempts`, each after some progress
    done = gdrive.upload_file(gdrive.session("primary"), "root", f, "big.bin", attempts=3)
    assert done["sha256Checksum"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert api_storage.received <= 5_000_000 + 12 * 256 * 1024          # only unconfirmed blocks are sent again


def test_upload_gives_up_when_data_never_arrives_but_status_queries_answer(api_storage, tmp_path, monkeypatch):
    """The status query after a failure used to clear the failure count, so a dead link retried for ever in silence."""
    from rcx import gdrive, util

    f = tmp_path / "big.bin"
    f.write_bytes(os.urandom(1_000_000))
    api_storage.put_cuts = [1000] * 60
    logged = []
    monkeypatch.setattr(util, "log", lambda m, **k: logged.append(m))
    with pytest.raises(gdrive.DriveError, match="did not finish"):
        gdrive.upload_file(gdrive.session("primary"), "root", f, "big.bin", attempts=4)
    assert len(api_storage.put_cuts) == 60 - 4 and len(logged) == 4
    api_storage.put_cuts.clear()
    assert gdrive.upload_file(gdrive.session("primary"), "root", f, "big.bin")["reused"] is False


def test_upload_of_a_shrinking_file_fails_instead_of_hanging(api_storage, tmp_path):
    from rcx import gdrive

    f = tmp_path / "x.bin"
    f.write_bytes(b"x" * 1000)
    with open(f, "rb") as h, pytest.raises(gdrive.DriveError, match="shorter"):
        b"".join(gdrive._Body(h, 0, 2000, "x.bin"))


def test_download_continues_after_drops_and_checks_the_hash(api_storage, tmp_path):
    from rcx import gdrive

    raw = os.urandom(3_000_000)
    src, out = tmp_path / "a.bin", tmp_path / "b.bin"
    src.write_bytes(raw)
    s = gdrive.session("primary")
    fid, sha = gdrive.upload_file(s, "root", src, "a.bin")["id"], hashlib.sha256(raw).hexdigest()
    api_storage.get_cuts = [200_000] * 8
    assert gdrive.download_file(s, fid, out, expected_sha256=sha, attempts=3) == len(raw)
    assert out.read_bytes() == raw
    assert api_storage.served < len(raw) + 8 * 65536         # only the chunk that was cut is fetched again
    with pytest.raises(gdrive.DriveError, match="mismatch"):
        gdrive.download_file(s, fid, tmp_path / "c.bin", expected_sha256="0" * 64)
    api_storage.get_cuts = [0] * 10
    with pytest.raises(gdrive.DriveError):
        gdrive.download_file(s, fid, tmp_path / "c.bin", expected_sha256=sha, attempts=3)
    assert len(api_storage.get_cuts) == 7 and sorted(p.name for p in tmp_path.glob("*c.bin*")) == []


def test_transfers_run_in_parallel_and_the_registry_stays_free(api_storage, tmp_path, monkeypatch):
    import threading

    from rcx import gdrive, storage

    big = tmp_path / "big"
    big.mkdir()
    for i in range(4):
        (big / f"{i}.bin").write_bytes(os.urandom(1000))
    real, together, other = gdrive.upload_file, threading.Barrier(4, timeout=20), []

    def upload(s, parent, src, name, **kw):
        if name.endswith(".bin"):
            if together.wait() == 0:            # passes only when four uploads run at the same time
                small = _folder(tmp_path, "small", b"y")
                monkeypatch.setattr(gdrive, "upload_file", real)
                other.append(storage.dataset_add(small, "small"))       # would deadlock under one registry lock
        return real(s, parent, src, name, **kw)

    monkeypatch.setattr(gdrive, "upload_file", upload)
    storage.dataset_add(str(big), "big")
    assert other and {d["name"] for d in storage.dataset_list()} == {"big", "small"}
    assert storage.restore("big", tmp_path / "back")["ok"]


def test_first_failure_stops_the_other_transfers(api_storage):
    from rcx import gdrive

    ended = []

    def work(_s, item, stop):
        if item == "bad":
            raise gdrive.DriveError("boom")
        assert stop.wait(20)
        ended.append(item)
        raise gdrive.Cancelled("stopped")

    with pytest.raises(gdrive.DriveError, match="boom"):
        gdrive.parallel(["a", "b", "bad", *range(50)], work, 3)
    assert set(ended) <= {"a", "b"}             # queued ones never started, running ones were told to stop


def test_corrupted_upload_is_never_registered(api_storage, tmp_path, monkeypatch):
    from rcx import gdrive, storage

    real = gdrive.upload_file

    def corrupt(s, parent, src, name, **kw):
        out = real(s, parent, src, name, **kw)
        if name == "a.bin":
            api_storage.items[out["id"]]["sha256Checksum"] = "0" * 64
        return out

    monkeypatch.setattr(gdrive, "upload_file", corrupt)
    with pytest.raises(SystemExit, match="nothing was registered"):
        storage.dataset_add(str(_data(tmp_path)), "corpus")
    assert storage.dataset_list() == []


def test_quota_and_disk_space_are_checked_before_any_transfer(api_storage, tmp_path, monkeypatch):
    from rcx import gdrive, storage, util

    monkeypatch.setattr(gdrive, "quota", lambda a: {"limit_bytes": 10, "used_bytes": 9, "remaining_bytes": 1,
                                                    "source": "test", "ts": time.time()})
    with pytest.raises(SystemExit, match="1 B|free, the dataset needs"):
        storage.dataset_add(str(_data(tmp_path)), "corpus")
    assert not any("/datasets/corpus/" in p for p in api_storage.files())
    monkeypatch.setattr(host, "disk_free", lambda p: int(2e9))
    with pytest.raises(SystemExit, match="kept in reserve"):
        util.require_space(tmp_path, 1.5e9, "the restore")


# ------------------------------------------------------------------- two machines ----

def _as_host(monkeypatch, name):
    from rcx import hostid

    monkeypatch.setattr(hostid, "host_id", lambda: name)
    monkeypatch.setattr(hostid, "record", lambda: {"id": name, "legacy": False})


def _folder(tmp_path, name, content):
    d = tmp_path / name
    d.mkdir(exist_ok=True)
    (d / "x").write_bytes(content)
    return str(d)


def test_two_machines_register_without_overwriting_each_other(api_storage, tmp_path, monkeypatch):
    from rcx import storage

    def registry(name):
        return json.loads(next(v for k, v in api_storage.files().items() if k.endswith(f"registry/{name}")))

    _as_host(monkeypatch, "host-a")
    storage.claim_registry()
    a = storage.dataset_add(_folder(tmp_path, "one", b"1"), "one")
    base = registry("datasets.json")

    _as_host(monkeypatch, "host-b")
    storage.dataset_add(_folder(tmp_path, "two", b"2"), "two")
    assert registry("datasets.json") == base                          # B never writes A's file
    assert set(registry("datasets-host-b.json")["datasets"]) == {"two"}
    assert storage.dataset_add(_folder(tmp_path, "one", b"1"), "one")["dedup"]
    assert storage.dataset_add(_folder(tmp_path, "one", b"1"), "one-again")["dedup"]
    assert storage.dataset_resolve("one-again")["version"] == a["version"]
    newer = storage.dataset_add(_folder(tmp_path, "one", b"1b"), "one")
    assert storage.restore("one", tmp_path / "back")["ok"]

    _as_host(monkeypatch, "host-a")
    assert {d["name"] for d in storage.dataset_list()} == {"one", "two", "one-again"}
    assert storage.dataset_resolve("one")["version"] == newer["version"]        # B's newer version is latest
    assert storage.dataset_resolve(f"one@{a['version']}")["files"]
    storage.record_share("two", storage.dataset_resolve("two")["version"], "secondary", {"ok": True})
    _as_host(monkeypatch, "host-b")
    assert storage.dataset_resolve("two")["info"]["shared_with"]["secondary"]["ok"]
    storage.forget_share("two", storage.dataset_resolve("two")["version"], "secondary")
    _as_host(monkeypatch, "host-a")
    assert not storage.dataset_resolve("two")["info"].get("shared_with")


def test_damaged_registry_file_is_not_read_as_empty(monkeypatch, tmp_path):
    from rcx import storage

    (tmp_path / "registry").mkdir()
    (tmp_path / "registry" / "datasets-host-b.json").write_text("{half", encoding="utf-8")
    with pytest.raises(SystemExit, match="not valid JSON"):
        storage._registry(tmp_path)


def test_existing_dataset_folder_is_filled_in_not_deleted(monkeypatch, tmp_path):
    from rcx import storage, util

    monkeypatch.setattr(util, "require_space", lambda *a, **k: None)
    src = Path(_folder(tmp_path, "src", b"1"))
    man = storage._tree_manifest(src)
    other = tmp_path / "root" / "datasets" / "n" / "v" / "from-the-other-machine"
    other.parent.mkdir(parents=True)
    other.write_bytes(b"keep")
    storage._copy_into_mount(tmp_path / "root", src, "n", "v", man)
    assert other.read_bytes() == b"keep" and (other.parent / "x").read_bytes() == b"1"


def test_mounted_drive_of_another_account_is_refused(monkeypatch, tmp_path):
    from rcx import gdrive, storage

    (tmp_path / "ResearchCompute").mkdir()
    monkeypatch.setattr(storage, "local_mount", lambda a: tmp_path)
    monkeypatch.setattr(gdrive, "local_item_id", lambda p: "folder-id")
    monkeypatch.setattr(gdrive, "ready", lambda a: True)
    monkeypatch.setattr(gdrive, "session", lambda a: None)

    def not_found(*a, **k):
        raise gdrive.DriveError("not found", 404)

    monkeypatch.setattr(gdrive, "_get", not_found)
    monkeypatch.setattr(gdrive, "scopes_for", lambda a: ["https://www.googleapis.com/auth/drive"])
    with pytest.raises(SystemExit, match="refusing"):
        storage.init()
    monkeypatch.setattr(gdrive, "scopes_for", lambda a: ["https://www.googleapis.com/auth/drive.file"])
    assert storage.mount_identity("primary")[0] is None      # that token sees only its own files: no evidence
    monkeypatch.setattr(gdrive, "_get", lambda *a, **k: {"id": "folder-id", "ownedByMe": True})
    assert storage.mount_identity("primary")[0] is True


def test_copied_state_directory_manages_nothing(monkeypatch):
    from rcx import hostid, jobs, reaper

    monkeypatch.setattr(hostid, "_machine", lambda: "somewhere-else")
    monkeypatch.setattr(hostid, "record", lambda: {"id": "x", "machine": "origin"})
    assert "another machine" in hostid.foreign_state()
    for action in (lambda: reaper.reap(quiet=True), lambda: jobs.spawn_engine("j-x"), reaper.install_agent):
        with pytest.raises(SystemExit, match="another machine"):
            action()


def test_runtime_of_another_machine_is_not_adopted(monkeypatch):
    pytest.importorskip("colab_cli")
    import requests

    from rcx import adopt_session, ledger

    class R:
        status_code = 200

        def json(self):
            return {"content": [{"name": "j-20260101-101010-abc123"}, {"name": "notes"}]}

    monkeypatch.setattr(requests, "get", lambda *a, **k: R())
    monkeypatch.setattr(ledger, "get_job", lambda j: None)
    assert adopt_session.foreign_jobs("http://vm", "t") == ["j-20260101-101010-abc123"]
    monkeypatch.setattr(ledger, "get_job", lambda j: {"id": j})
    assert adopt_session.foreign_jobs("http://vm", "t") == []


# ------------------------------------------------------------- skills, periodic task ----

@windows
def test_skill_copies_track_ownership(tmp_path, monkeypatch):
    from rcx import skills

    src, dst = tmp_path / "src", tmp_path / "agent" / "research-compute"
    src.mkdir()
    dst.parent.mkdir()
    (src / "SKILL.md").write_text("v1")
    assert skills._install_copy(src, dst, "a", "research-compute").startswith("new")
    (src / "SKILL.md").write_text("v2")
    assert skills._install_copy(src, dst, "a", "research-compute").startswith("upd")
    assert (dst / "SKILL.md").read_text() == "v2"
    (dst / "SKILL.md").write_text("edited by the user")
    (src / "SKILL.md").write_text("v3")
    assert skills._install_copy(src, dst, "a", "research-compute").startswith("SKIP")
    assert (dst / "SKILL.md").read_text() == "edited by the user"


@windows
@pytest.mark.skipif(not (os.environ.get("CI") or os.environ.get("RCX_TEST_TASKS")),
                    reason="creates a real scheduled task; set RCX_TEST_TASKS=1")
def test_scheduled_task_install_replace_status_uninstall():
    from rcx import reaper

    try:
        reaper.install_agent(900)
        reaper.install_agent(1800)                          # replaces, never duplicates
        assert reaper.agent_ok(), reaper.agent_status()
    finally:
        assert reaper.uninstall_agent() is True
    assert not reaper.agent_ok()


def test_reaper_interval_has_a_floor():
    from rcx import reaper

    with pytest.raises(SystemExit, match="300"):
        reaper.install_agent(10)


def test_mcp_stdio_is_one_json_line_per_reply_in_utf8():
    p = subprocess.run([sys.executable, "-X", "utf8", "-c", f"import sys; sys.path.insert(0, {SRC!r})\n"
                        "from rcx import mcp_server; mcp_server.serve()"],
                       input='\ufeff{"jsonrpc":"2.0","id":"ü","method":"ping"}\nnot json\n'.encode(), capture_output=True)
    lines = p.stdout.split(b"\n")
    assert b"\r" not in p.stdout and len(lines) == 3 and lines[2] == b""
    assert json.loads(lines[0])["id"] == "ü" and json.loads(lines[1])["error"]["code"] == -32700


@conftest.needs_symlinks
def test_file_links_out_of_a_dataset_are_refused(tmp_path):
    from rcx import storage

    (tmp_path / "secret").write_text("s")
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "l").symlink_to(tmp_path / "secret")
    with pytest.raises(SystemExit, match="outside the dataset"):
        storage._tree_manifest(tmp_path / "d")


def test_registry_read_downloads_only_changed_files(api_storage, tmp_path, monkeypatch):
    from rcx import gdrive, storage

    real, got = gdrive.download_file, []
    storage.dataset_add(str(_data(tmp_path)), "corpus")
    monkeypatch.setattr(gdrive, "download_file", lambda s, fid, dst, **kw: (got.append(dst.name), real(s, fid, dst, **kw))[1])
    assert storage.dataset_list() and not got                       # the cache already matches Drive
    for p in storage._registry_files(storage._api_cache()):
        if p.exists():
            p.write_text("stale", encoding="utf-8")
    assert [d["name"] for d in storage.dataset_list()] == ["corpus"] and got


def test_skill_status_ignores_agents_that_are_not_installed(monkeypatch, tmp_path):
    from rcx import skills

    (tmp_path / "here").mkdir()
    monkeypatch.setattr(skills, "targets", lambda: {"here": tmp_path / "here" / "skills",
                                                    "gone": tmp_path / "gone" / "skills"})
    assert {line.split()[1] for line in skills.status()} == {"here"}
