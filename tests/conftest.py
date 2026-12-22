"""Test harness: isolated RCX_HOME, fake Colab CLI, fake VM filesystem, no keychain, no dialogs."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
TMP = Path(tempfile.mkdtemp(prefix="rcx-test-"))
LOCAL_DRIVE = TMP / "local-drive" / "My Drive"
LOCAL_DRIVE.mkdir(parents=True)
WINDOWS = os.name == "nt"
if WINDOWS:
    # The Colab CLI must be one executable file: put the fake behind a launcher. The fake VM runs rcx's Linux runner,
    # which calls `bash`: Git Bash plays that part (System32/WindowsApps bash.exe would start WSL).
    from distlib.scripts import ScriptMaker

    if not sys.flags.utf8_mode:
        raise SystemExit("run the tests in UTF-8 mode on Windows: python -X utf8 -m pytest")
    _bin = TMP / "bin"
    _bin.mkdir()
    _maker = ScriptMaker(str(TESTS), str(_bin))
    _maker.executable, _maker.variants = sys._base_executable, {""}    # stdlib only; saves a process per call
    _maker.script_template = f"import runpy, sys; sys.argv[0] = r'{TESTS / 'fake_colab.py'}'; " \
                             "runpy.run_path(sys.argv[0], run_name='__main__')"
    _maker.make("fake-colab = x:y")
    FAKE_COLAB = _bin / "fake-colab.exe"
    _git = Path(shutil.which("git") or "").resolve()
    _bash = next((p / "bin" for p in _git.parents if (p / "bin" / "bash.exe").is_file()), None)
    if _bash:
        os.environ["PATH"] = f"{_bash}{os.pathsep}{os.environ['PATH']}"
    os.environ["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}"   # `python` in job commands
    os.environ["PYTHONUTF8"] = "1"
else:
    FAKE_COLAB = TESTS / "fake_colab.py"
os.environ.update({
    "RCX_HOME": str(TMP / "home"),
    "RCX_COLAB_BIN": str(FAKE_COLAB),
    "RCX_VM_CONTENT": (TMP / "vm" / "content").as_posix(),
    "FAKE_COLAB_STATE": str(TMP / "fake"),
    "RCX_POLL_S": "0.4",
    "RCX_NO_GUI": "1",
    "RCX_VM_FAKE_INSTALL": "1",          # the fake VM records dependency installs instead of running them
    "RCX_RELEASE_WAIT_S": "0.05",
    "FAKE_EMAIL_PRIMARY": "p@example.com",
    "FAKE_EMAIL_SECONDARY": "s@example.com",
    "RCX_CCU_PROBE": f"{sys.executable} {TESTS / 'fake_colab.py'} _ccu-info",
})
(TMP / "home").mkdir()
(TMP / "vm" / "content").mkdir(parents=True)
(TMP / "home" / "config.toml").write_text(f"""
[accounts.primary]
email = "p@example.com"
role = "primary"
drive_root = "ResearchCompute"
local_drive_mount = {json.dumps(str(LOCAL_DRIVE))}
[accounts.secondary]
email = "s@example.com"
role = "secondary"
drive_root = "ResearchCompute-secondary"
local_drive_mount = ""
[budget]
reserve_cu = 10
max_job_cu = 40
max_job_hours = 6
max_concurrent_per_account = 2
checkpoint_sync_minutes = 0.02
[approval]
mode = "ask"
[capacity]
wait_minutes = 0.05
retry_minutes = 0.01
[storage]
dataset_sync_wait_minutes = 0.01
persist_verify_minutes = 0.01
""")
os.chmod(TESTS / "fake_colab.py", 0o755)
sys.path.insert(0, str(TESTS.parent / "src"))


def load_runner():
    """The runner module (Linux code) in this process; on Windows with the POSIX shim of the fake VM."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("runner", TESTS.parent / "src/rcx/remote/runner.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if WINDOWS:
        vm = sys.modules.get("vm_shim")
        if vm is None:
            shim = importlib.util.spec_from_file_location("vm_shim", TESTS / "vm_shim" / "sitecustomize.py")
            vm = sys.modules["vm_shim"] = importlib.util.module_from_spec(shim)
            shim.loader.exec_module(vm)
        mod.Path = vm.PosixStrPath
        mod.subprocess = vm.private_subprocess()
    return mod


def shell_tool(folder: Path, name: str, script: str) -> None:
    """A fake command for the fake VM, written as a POSIX shell script."""
    folder.mkdir(parents=True, exist_ok=True)
    if not WINDOWS:
        (folder / name).write_text(script)
        (folder / name).chmod(0o755)
        return
    (folder / f"{name}.sh").write_text(script, newline="\n")
    _maker2 = ScriptMaker(None, str(folder))
    _maker2.executable, _maker2.variants = sys._base_executable, {""}
    _maker2.script_template = "import subprocess, sys; sys.exit(subprocess.run(" \
                              f"['{(_bash / 'bash.exe').as_posix()}', r'{folder / name}.sh', *sys.argv[1:]]).returncode)"
    _maker2.make(f"{name} = x:y")


def can_symlink() -> bool:
    try:
        (TMP / "link-probe").symlink_to(TMP / "nowhere")
    except OSError:
        return False
    (TMP / "link-probe").unlink()
    return True


needs_symlinks = pytest.mark.skipif(not can_symlink(), reason="this Windows account may not create symbolic links")


def link_dir(link: Path, target: Path) -> None:
    """A directory link; on Windows a junction, which needs no privilege and is what users really have there."""
    if WINDOWS:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))
    else:
        link.symlink_to(target, target_is_directory=True)


class DictKC:
    """Keychain stand-in for gdrive tests."""

    def __init__(self, items=None):
        self.items = dict(items or {})

    def get_password(self, service, user):
        return self.items.get((service, user))

    def set_password(self, service, user, value):
        self.items[(service, user)] = value

    def delete_password(self, service, user):
        self.items.pop((service, user), None)


_EMPTY_KC = DictKC()


def paths_profiles():
    from rcx import paths

    return list(paths.PROFILES.glob("*/ccu_info.json"))


@pytest.fixture(autouse=True)
def no_keychain_no_dialog(monkeypatch):
    from rcx import accounts, approval, colabcli

    calls = []
    monkeypatch.setattr(approval, "_hmac_key", lambda: b"k" * 32)
    monkeypatch.setattr(colabcli, "signed_in", lambda account: True)
    monkeypatch.setattr(accounts, "has_token", lambda account: True)
    from rcx import hardware, storage

    # The suite describes the Mac the project started on, wherever it runs; CUDA hosts have their own tests.
    monkeypatch.setattr(hardware, "local_gpu", lambda: "mps")
    monkeypatch.setattr(hardware, "local_devices", lambda: ["cpu", "mps", "mlx"])
    monkeypatch.setattr(storage, "primary_storage_synced", lambda: (True, "test: Drive sync assumed"))
    monkeypatch.setattr(storage, "datasets_shared", lambda: (True, "test: datasets share assumed"))
    monkeypatch.setattr(storage, "sync_state", lambda path: {"known": False})   # never call fileproviderctl
    from rcx import gdrive

    monkeypatch.setattr(gdrive, "_kc", lambda: _EMPTY_KC)        # never touch the real keychain
    for f in paths_profiles():
        f.unlink(missing_ok=True)  # eligibility cache is per test

    def fake_human(req):
        calls.append(req)
        if getattr(fake_human, "deny", False):
            raise approval.NotApproved("denied in test")
        return {"method": "test-human"}

    real_human = approval.human
    monkeypatch.setattr(approval, "human", fake_human)
    yield {"human_calls": calls, "human": fake_human, "real_human": real_human}


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "myrepo"
    (r / "src").mkdir(parents=True)
    (r / "data").mkdir()
    (r / "src" / "train.py").write_text(
        "import os, json, time, sys\n"
        "out = os.environ['RCX_OUTPUT_DIR']\n"
        "ck = os.environ['RCX_CKPT_DIR']\n"
        "open(os.path.join(out, 'result.json'), 'w').write(json.dumps({'ok': True, 'argv': sys.argv[1:],"
        " 'params': os.environ.get('RCX_PARAMS')}))\n"
        "open(os.path.join(ck, 'ckpt-1.bin'), 'wb').write(b'x' * 1000)\n"
        "print('training done', flush=True)\n")
    (r / "src" / "slow.py").write_text("import time\nprint('start', flush=True)\ntime.sleep(60)\n")
    (r / "src" / "fail.py").write_text("raise SystemExit(3)\n")
    (r / "data" / "loader.py").write_text("def load(): pass\n")
    (r / "data" / "big.csv").write_text("a,b\n1,2\n")
    (r / "model.pt").write_bytes(b"\0" * 100)
    (r / ".env").write_text("SECRET=1\n")
    (r / "pyproject.toml").write_text('[project]\nname="x"\nversion="0"\ndependencies=["numpy>=1", "torch==2.5.0"]\n')
    g = ["git", "-C", str(r), "-c", "user.name=t", "-c", "user.email=t@t"]
    subprocess.run(["git", "init", "-q", str(r)], check=True)
    subprocess.run(g + ["add", "-A"], check=True)
    subprocess.run(g + ["commit", "-qm", "init"], check=True)
    return r
