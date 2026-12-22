"""Windows host: Win32 calls through ctypes only (no third-party module, no PowerShell for security decisions)."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import uuid
from ctypes import wintypes as w
from pathlib import Path
from xml.sax.saxutils import escape

from rcx.platform.base import Host, ProcessGroup

_k32 = ctypes.WinDLL("kernel32", use_last_error=True)
_adv = ctypes.WinDLL("advapi32", use_last_error=True)
_shell32 = ctypes.WinDLL("shell32", use_last_error=True)
_ole32 = ctypes.WinDLL("ole32", use_last_error=True)
_user32 = ctypes.WinDLL("user32", use_last_error=True)

_HANDLE_BAD = ctypes.c_void_p(-1).value
_k32.OpenProcess.restype = w.HANDLE
_k32.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
_k32.CloseHandle.argtypes = [w.HANDLE]
_k32.GetCurrentProcess.restype = w.HANDLE
_k32.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
_k32.LocalFree.argtypes = [ctypes.c_void_p]
_k32.CreateFileW.restype = w.HANDLE
_k32.CreateFileW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.c_void_p, w.DWORD, w.DWORD, w.HANDLE]
_k32.SetFileInformationByHandle.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]

PROCESS_QUERY_LIMITED_INFORMATION, SYNCHRONIZE = 0x1000, 0x00100000
WAIT_TIMEOUT = 0x102
ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, ERROR_IO_PENDING = 5, 32, 33, 997
CREATE_SUSPENDED, CREATE_BREAKAWAY_FROM_JOB = 0x00000004, 0x01000000


def _winerr(what: str) -> OSError:
    code = ctypes.get_last_error()
    return OSError(None, f"{what}: {ctypes.FormatError(code).strip()}", None, code)


# ------------------------------------------------------------------ locks ----

class _OVERLAPPED(ctypes.Structure):
    _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", w.DWORD),
                ("OffsetHigh", w.DWORD), ("hEvent", w.HANDLE)]


_k32.LockFileEx.argtypes = [w.HANDLE, w.DWORD, w.DWORD, w.DWORD, w.DWORD, ctypes.POINTER(_OVERLAPPED)]
_k32.UnlockFileEx.argtypes = [w.HANDLE, w.DWORD, w.DWORD, w.DWORD, ctypes.POINTER(_OVERLAPPED)]


def _range() -> _OVERLAPPED:
    # Windows locks are mandatory for the locked bytes. One byte far beyond any real content behaves like an advisory
    # flock: the file stays readable, and SQLite's own lock bytes (near 1 GiB, used by the Colab CLI's session
    # lock file) are never touched.
    return _OVERLAPPED(None, None, 0, 0x7FFFFFFF, None)


def _handle(f) -> int:
    import msvcrt

    return msvcrt.get_osfhandle(f if isinstance(f, int) else f.fileno())


# -------------------------------------------------------------- job object ----

class _BASIC_LIMIT(ctypes.Structure):
    _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", w.DWORD),
                ("Affinity", ctypes.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD)]


class _EXTENDED_LIMIT(ctypes.Structure):
    _fields_ = [("Basic", _BASIC_LIMIT), ("IoInfo", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t)]


_KILL_ON_JOB_CLOSE = 0x2000
_k32.CreateJobObjectW.restype = w.HANDLE
_k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
_k32.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
_k32.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
_k32.TerminateJobObject.argtypes = [w.HANDLE, w.UINT]


class WindowsGroup(ProcessGroup):
    """A kill-on-close job object: the tree dies with `terminate`, and also if rcx itself dies."""

    def __init__(self, proc, job):
        super().__init__(proc)
        self._job = job

    def terminate(self, grace_s=5.0):
        _k32.TerminateJobObject(self._job, 1)
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.proc.wait(grace_s)

    def close(self):
        if self._job:
            _k32.CloseHandle(self._job)
            self._job = None


# --------------------------------------------------------------- toolhelp ----

class _PROCESSENTRY32W(ctypes.Structure):
    _fields_ = [("dwSize", w.DWORD), ("cntUsage", w.DWORD), ("th32ProcessID", w.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t), ("th32ModuleID", w.DWORD), ("cntThreads", w.DWORD),
                ("th32ParentProcessID", w.DWORD), ("pcPriClassBase", ctypes.c_long), ("dwFlags", w.DWORD),
                ("szExeFile", ctypes.c_wchar * 260)]


_k32.CreateToolhelp32Snapshot.restype = w.HANDLE
_k32.Process32FirstW.argtypes = _k32.Process32NextW.argtypes = [w.HANDLE, ctypes.POINTER(_PROCESSENTRY32W)]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", w.DWORD), ("dwMemoryLoad", w.DWORD), ("ullTotalPhys", ctypes.c_uint64),
                ("ullAvailPhys", ctypes.c_uint64), ("rest", ctypes.c_uint64 * 5)]


# --------------------------------------------------------------- security ----

_adv.OpenProcessToken.argtypes = [w.HANDLE, w.DWORD, ctypes.POINTER(w.HANDLE)]
_adv.GetTokenInformation.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD, ctypes.POINTER(w.DWORD)]
_adv.ConvertSidToStringSidW.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
_adv.ConvertStringSecurityDescriptorToSecurityDescriptorW.argtypes = [
    w.LPCWSTR, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_adv.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
    ctypes.c_void_p, w.DWORD, w.DWORD, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
_adv.GetSecurityDescriptorDacl.argtypes = [ctypes.c_void_p, ctypes.POINTER(w.BOOL), ctypes.POINTER(ctypes.c_void_p),
                                           ctypes.POINTER(w.BOOL)]
_adv.SetNamedSecurityInfoW.argtypes = [w.LPWSTR, ctypes.c_int, w.DWORD, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_void_p, ctypes.c_void_p]
_adv.SetNamedSecurityInfoW.restype = w.DWORD
_adv.GetNamedSecurityInfoW.argtypes = [w.LPCWSTR, ctypes.c_int, w.DWORD, ctypes.c_void_p, ctypes.c_void_p,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
_adv.GetNamedSecurityInfoW.restype = w.DWORD
_DACL, _PROTECTED_DACL, _SE_FILE = 0x4, 0x80000000, 1
_sid_cache: str | None = None


def user_sid() -> str:
    global _sid_cache
    if _sid_cache is None:
        tok = w.HANDLE()
        if not _adv.OpenProcessToken(_k32.GetCurrentProcess(), 0x8, ctypes.byref(tok)):
            raise _winerr("OpenProcessToken")
        try:
            n = w.DWORD()
            _adv.GetTokenInformation(tok, 1, None, 0, ctypes.byref(n))
            buf = ctypes.create_string_buffer(n.value)
            if not _adv.GetTokenInformation(tok, 1, buf, n, ctypes.byref(n)):
                raise _winerr("GetTokenInformation")
            sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]
            out = ctypes.c_void_p()
            if not _adv.ConvertSidToStringSidW(sid, ctypes.byref(out)):
                raise _winerr("ConvertSidToStringSid")
            _sid_cache = ctypes.wstring_at(out)
            _k32.LocalFree(out)
        finally:
            _k32.CloseHandle(tok)
    return _sid_cache


def dacl(path: str) -> str:
    """The DACL of a file or directory as SDDL."""
    sd, out = ctypes.c_void_p(), ctypes.c_void_p()
    rc = _adv.GetNamedSecurityInfoW(path, _SE_FILE, _DACL, None, None, None, None, ctypes.byref(sd))
    if rc:
        raise OSError(None, f"reading permissions of {path}: {ctypes.FormatError(rc).strip()}", None, rc)
    try:
        if not _adv.ConvertSecurityDescriptorToStringSecurityDescriptorW(sd, 1, _DACL, ctypes.byref(out), None):
            raise _winerr("ConvertSecurityDescriptorToString")
        text = ctypes.wstring_at(out)
        _k32.LocalFree(out)
        return text
    finally:
        _k32.LocalFree(sd)


def _posix_rename(src: str, dst: str) -> bool:
    """Rename over `dst` even while readers that allow it have it open (NTFS, Windows 10 1709 or later). False: this
    volume or system cannot; the caller uses the classic call."""
    target = os.path.abspath(dst)
    name = target.encode("utf-16-le")

    class Info(ctypes.Structure):
        _fields_ = [("Flags", w.DWORD), ("RootDirectory", w.HANDLE), ("FileNameLength", w.DWORD),
                    ("FileName", ctypes.c_ubyte * (len(name) + 2))]      # not c_char: that stops at a zero byte

    h = _k32.CreateFileW(src, 0x00010000 | 0x00100000, 0x7, None, 3, 0x02000080, None)       # DELETE | SYNCHRONIZE
    if h is None or h == w.HANDLE(-1).value:
        return False
    try:
        info = Info(0x3, None, len(name), (ctypes.c_ubyte * (len(name) + 2)).from_buffer_copy(name + b"\0\0"))  # REPLACE_IF_EXISTS | POSIX_SEMANTICS
        return bool(_k32.SetFileInformationByHandle(h, 22, ctypes.byref(info), ctypes.sizeof(info)))
    finally:
        _k32.CloseHandle(h)


def _is_sid(text: str, sid: str) -> bool:
    """SDDL abbreviates well-known accounts (the built-in administrator is "LA"): compare the full SIDs."""
    if text == sid:
        return True
    p, out = ctypes.c_void_p(), ctypes.c_void_p()
    if len(text) != 2 or not _adv.ConvertStringSidToSidW(text, ctypes.byref(p)):
        return False
    try:
        if not _adv.ConvertSidToStringSidW(p, ctypes.byref(out)):
            return False
        try:
            return ctypes.wstring_at(out) == sid
        finally:
            _k32.LocalFree(out)
    finally:
        _k32.LocalFree(p)


def _aces(sddl: str) -> list[list[str]]:
    return [a.split(";") for a in re.findall(r"\(([^)]*)\)", sddl)]


# -------------------------------------------------------------------- host ----

class WindowsHost(Host):
    name = "windows"
    label = "Windows"
    credential_store = "Windows Credential Manager"
    periodic_task = "scheduled task"
    local_devices = ("cpu", "cuda")

    def real_home(self):
        fid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("{5E6C858F-0E22-4760-9AFE-EA3317B67173}").bytes_le)
        out = ctypes.c_void_p()
        _shell32.SHGetKnownFolderPath.argtypes = [ctypes.c_void_p, w.DWORD, w.HANDLE, ctypes.POINTER(ctypes.c_void_p)]
        _ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
        if _shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(out)) != 0:
            raise OSError("cannot resolve the user profile folder of this Windows account")
        try:
            return Path(ctypes.wstring_at(out))
        finally:
            _ole32.CoTaskMemFree(out)

    def pin_home(self, env, home):
        env["HOME"] = env["USERPROFILE"] = str(home)     # Python's expanduser reads USERPROFILE on Windows

    # venv
    def venv_python(self, venv):
        return venv / "Scripts" / "python.exe"

    def venv_script(self, venv, name):
        return venv / "Scripts" / f"{name}.exe"

    def venv_site_packages(self, venv):
        p = venv / "Lib" / "site-packages"
        return [p] if p.is_dir() else []

    def launcher(self, root, name):
        return root / "bin" / f"{name}.exe"

    def self_command(self, root, venv, name="rcx"):
        return [str(self.venv_python(venv)), "-X", "utf8", "-I", "-m", "rcx" if name == "rcx" else "rcx.guard"]

    # files
    def restrict(self, path):
        path = str(path)
        inherit = "OICI" if os.path.isdir(path) else ""
        if self.is_private(path) and dacl(path).startswith("D:P"):
            return
        sddl = f"D:P(A;{inherit};FA;;;{user_sid()})(A;{inherit};FA;;;SY)"
        sd, acl, present, defaulted = ctypes.c_void_p(), ctypes.c_void_p(), w.BOOL(), w.BOOL()
        if not _adv.ConvertStringSecurityDescriptorToSecurityDescriptorW(sddl, 1, ctypes.byref(sd), None):
            raise _winerr("building an owner-only ACL")
        try:
            _adv.GetSecurityDescriptorDacl(sd, ctypes.byref(present), ctypes.byref(acl), ctypes.byref(defaulted))
            rc = _adv.SetNamedSecurityInfoW(path, _SE_FILE, _DACL | _PROTECTED_DACL, None, None, acl, None)
            if rc:
                raise OSError(None, f"restricting {path} to its owner: {ctypes.FormatError(rc).strip()}", None, rc)
        finally:
            _k32.LocalFree(sd)

    def is_private(self, path):
        """Only this user and the operating system itself (SYSTEM) are granted access."""
        aces = _aces(dacl(str(path)))
        return bool(aces) and all(a[0] == "D" or a[5] == "SY" or _is_sid(a[5], user_sid()) for a in aces)

    def set_mode(self, path, mode):
        if mode & 0o077 == 0 and not self.is_private(path):    # files inherit the ACL of rcx's own folders
            self.restrict(path)

    def read_bytes(self, path):
        # Python's open() forbids others to replace the file meanwhile; FILE_SHARE_DELETE allows it.
        h = _k32.CreateFileW(str(path), 0x80000000, 0x7, None, 3, 0x80, None)
        if h is None or h == w.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        import msvcrt

        with os.fdopen(msvcrt.open_osfhandle(h, os.O_RDONLY | os.O_BINARY), "rb") as f:
            return f.read()

    def replace(self, src, dst):
        # Virus scanners, indexers and concurrent readers hold files open for milliseconds; Windows then refuses to
        # replace them. Retry for about two seconds, then report the real error.
        for i in range(12):
            try:
                if not _posix_rename(str(src), str(dst)):
                    os.replace(src, dst)
                return
            except PermissionError:
                if i == 11 or os.path.isdir(dst):
                    raise
                time.sleep(min(0.01 * 2 ** i, 0.3))

    _DEVICE_NAMES = re.compile(r"^(con|prn|aux|nul|conin\$|conout\$|com[0-9\u00b9\u00b2\u00b3]|lpt[0-9\u00b9\u00b2\u00b3])(\..*)?$",
                               re.I)

    def local_name(self, rel):
        """Percent-escape what Windows cannot store: `<>:"|?*\\`, control characters, a trailing dot or space, and
        device names such as `aux.txt`. `a:b` would otherwise silently become a hidden stream of `a`."""
        out = []
        for part in rel.split("/"):
            if part in ("", ".", ".."):
                out.append(part)
                continue
            p = re.sub(r'[<>:"|?*\\\x00-\x1f]', lambda m: f"%{ord(m.group()):02X}", part)
            if p[-1] in ". ":
                p = f"{p[:-1]}%{ord(p[-1]):02X}"
            if self._DEVICE_NAMES.match(p):
                p = f"%{ord(p[0]):02X}{p[1:]}"
            out.append(p)
        return "/".join(out)

    def long_path(self, path):
        s = os.path.abspath(path)
        if s.startswith("\\\\?\\"):
            return Path(s)
        return Path("\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s)

    def machine_id(self):
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography", 0,
                                winreg.KEY_READ | winreg.KEY_WOW64_64KEY) as k:
                return str(winreg.QueryValueEx(k, "MachineGuid")[0])
        except OSError:
            return None

    def lock(self, f, *, shared=False, blocking=True):
        flags = (0 if shared else 0x2) | (0 if blocking else 0x1)
        ov = _range()
        if _k32.LockFileEx(_handle(f), flags, 0, 1, 0, ctypes.byref(ov)):
            return True
        if not blocking and ctypes.get_last_error() in (ERROR_LOCK_VIOLATION, ERROR_IO_PENDING):
            return False
        raise _winerr("LockFileEx")

    def unlock(self, f):
        ov = _range()
        if not _k32.UnlockFileEx(_handle(f), 0, 1, 0, ctypes.byref(ov)):
            raise _winerr("UnlockFileEx")

    def file_id(self, path):
        # Drive for desktop exposes the item id as an alternate data stream on its virtual volume.
        try:
            with open(f"{path}:user.drive.id", encoding="utf-8") as f:
                return f.read(200).strip() or None
        except (OSError, ValueError):
            return None

    # processes
    def pid_alive(self, pid):
        if not pid or int(pid) <= 0:
            return False
        h = _k32.OpenProcess(SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED    # exists, owned by somebody else
        try:
            return _k32.WaitForSingleObject(h, 0) == WAIT_TIMEOUT
        finally:
            _k32.CloseHandle(h)

    def process_started(self, pid):
        if not self.pid_alive(pid):
            return None
        h = _k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid))
        if not h:
            return None
        try:
            t = [w.FILETIME() for _ in range(4)]
            if not _k32.GetProcessTimes(w.HANDLE(h), *(ctypes.byref(x) for x in t)):
                return None
            return ((t[0].dwHighDateTime << 32) | t[0].dwLowDateTime) / 1e7 - 11644473600.0
        finally:
            _k32.CloseHandle(h)

    def ancestors(self, depth=8):
        snap = _k32.CreateToolhelp32Snapshot(0x2, 0)
        if not snap or snap == _HANDLE_BAD:
            return []
        table, e = {}, _PROCESSENTRY32W(dwSize=ctypes.sizeof(_PROCESSENTRY32W))
        try:
            ok = _k32.Process32FirstW(snap, ctypes.byref(e))
            while ok:
                table[e.th32ProcessID] = (e.th32ParentProcessID, e.szExeFile)
                ok = _k32.Process32NextW(snap, ctypes.byref(e))
        finally:
            _k32.CloseHandle(snap)
        chain, pid, seen = [], os.getppid(), set()
        while pid in table and pid not in seen and len(chain) < depth:
            seen.add(pid)
            pid, exe = table[pid]
            chain.append(exe)
        return chain

    def spawn_detached(self, argv, *, env, stdout):
        # A hidden console of its own: it survives the caller's terminal, and console children open no windows.
        # Breaking away keeps the engine alive when an agent runs rcx inside a kill-on-close job object.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        for extra in (CREATE_BREAKAWAY_FROM_JOB, 0):
            try:
                return subprocess.Popen(list(argv), stdin=subprocess.DEVNULL, stdout=stdout, stderr=subprocess.STDOUT,
                                        env=env, creationflags=flags | extra).pid
            except PermissionError:
                if not extra:
                    raise
        raise AssertionError("unreachable")

    def run_group(self, argv, *, stdout, **kw):
        job = _k32.CreateJobObjectW(None, None)
        if not job:
            raise _winerr("CreateJobObject")
        try:
            info = _EXTENDED_LIMIT()
            info.Basic.LimitFlags = _KILL_ON_JOB_CLOSE
            if not _k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
                raise _winerr("SetInformationJobObject")
            # Suspended until it is inside the job, so no grandchild can escape.
            p = subprocess.Popen(argv if isinstance(argv, str) else list(argv), stdout=stdout,
                                 stderr=subprocess.STDOUT, creationflags=CREATE_SUSPENDED, **kw)
            h = w.HANDLE(int(p._handle))
            if not _k32.AssignProcessToJobObject(job, h):
                err = _winerr("AssignProcessToJobObject")
                p.kill()
                raise err
            ntdll = ctypes.WinDLL("ntdll")
            ntdll.NtResumeProcess.argtypes = [w.HANDLE]
            if ntdll.NtResumeProcess(h) != 0:
                p.kill()
                raise OSError("could not start the suspended child process")
            return WindowsGroup(p, job)
        except BaseException:
            _k32.CloseHandle(job)
            raise

    def exec_replace(self, argv, env):
        # os.exec* on Windows returns control to the caller's shell immediately; run and forward the exit code.
        p = subprocess.Popen(list(argv), env=env)
        while True:
            try:
                return p.wait()
            except KeyboardInterrupt:       # the child got the same Ctrl-C; let it decide
                continue

    @contextlib.contextmanager
    def keep_awake(self):
        # Per-thread request (ES_CONTINUOUS | ES_SYSTEM_REQUIRED): no power plan changes; gone when the thread ends.
        _k32.SetThreadExecutionState.restype = w.DWORD
        _k32.SetThreadExecutionState.argtypes = [w.DWORD]
        ok = bool(_k32.SetThreadExecutionState(0x80000001))
        try:
            yield ok
        finally:
            _k32.SetThreadExecutionState(0x80000000)

    # shells
    def git_bash(self) -> str | None:
        """Git for Windows' bash; never System32/WindowsApps bash.exe, which starts WSL."""
        git = shutil.which("git")
        roots = [p for p in Path(git).resolve().parents][:3] if git else []
        roots.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Git")
        for r in roots:
            if (r / "bin" / "bash.exe").is_file():
                return str(r / "bin" / "bash.exe")
        return None

    def shell_argv(self, command, shell="auto"):
        if shell in ("auto", "cmd"):
            # cmd /s strips exactly the outer quotes and passes the rest through untouched, so this must be the raw
            # command line (a list would be re-quoted by CreateProcess rules that cmd does not follow).
            comspec = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "cmd.exe"
            return f'"{comspec}" /d /s /c "{command}"'
        if shell == "powershell":
            exe = shutil.which("pwsh") or str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
                                              / "WindowsPowerShell" / "v1.0" / "powershell.exe")
            return [exe, "-NoProfile", "-NonInteractive", "-Command",
                    f"{command}\nif ($null -ne $LASTEXITCODE) {{ exit $LASTEXITCODE }} "
                    "elseif (-not $?) { exit 1 }"]
        if shell == "bash":
            bash = self.git_bash()
            if not bash:
                raise ValueError("Git Bash was not found; install Git for Windows or use --shell cmd|powershell")
            return [bash, "-lc", command]
        raise ValueError(f"unknown local shell {shell!r} (auto, cmd, powershell, bash)")

    def join(self, argv):
        out = []
        for a in argv:
            q = subprocess.list2cmdline([a])
            if not q.startswith('"') and re.search(r"[&|<>^()%!;,=]", a):
                q = f'"{q}"'
            out.append(q)
        return " ".join(out)

    def split(self, text):
        import shlex

        lex = shlex.shlex(text, posix=True, punctuation_chars=False)
        lex.whitespace_split, lex.escape, lex.commenters = True, "", ""
        return list(lex)

    # dialogs
    def gui_available(self):
        if os.environ.get("RCX_NO_GUI") or os.environ.get("SSH_CONNECTION"):
            return False

        class FLAGS(ctypes.Structure):
            _fields_ = [("fInherit", w.BOOL), ("fReserved", w.BOOL), ("dwFlags", w.DWORD)]

        _user32.GetProcessWindowStation.restype = w.HANDLE
        _user32.GetUserObjectInformationW.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD,
                                                      ctypes.POINTER(w.DWORD)]
        f, n = FLAGS(), w.DWORD()
        return bool(_user32.GetUserObjectInformationW(_user32.GetProcessWindowStation(), 1, ctypes.byref(f),
                                                      ctypes.sizeof(f), ctypes.byref(n)) and f.dwFlags & 1)

    def confirm(self, title, text, timeout_s):
        try:
            box = _user32.MessageBoxTimeoutW
        except AttributeError:
            return "unavailable"
        box.argtypes = [w.HWND, w.LPCWSTR, w.LPCWSTR, w.UINT, w.WORD, w.DWORD]
        # Yes/No, warning icon, default button No, foreground, topmost
        r = box(None, text + "\n\nApprove this request?", title, 0x4 | 0x30 | 0x100 | 0x10000 | 0x40000, 0,
                int(timeout_s * 1000))
        return {6: "approve", 7: "deny", 32000: "timeout", 0: "unavailable"}.get(r, "deny")

    def notify(self, title, message):
        # Text travels in the environment, never inside the script.
        script = ("$ErrorActionPreference='Stop';"
                  "[void][Windows.UI.Notifications.ToastNotificationManager,Windows.UI.Notifications,"
                  "ContentType=WindowsRuntime];"
                  "$x=[Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent(1);"
                  "$t=$x.GetElementsByTagName('text');"
                  "[void]$t.Item(0).AppendChild($x.CreateTextNode($env:RCX_NOTE_TITLE));"
                  "[void]$t.Item(1).AppendChild($x.CreateTextNode($env:RCX_NOTE_TEXT));"
                  "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
                  "'{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe').Show("
                  "[Windows.UI.Notifications.ToastNotification]::new($x))")
        exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
        with contextlib.suppress(OSError):
            subprocess.Popen([str(exe), "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", script],
                             env=dict(os.environ, RCX_NOTE_TITLE=title, RCX_NOTE_TEXT=message),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=subprocess.CREATE_NO_WINDOW)

    # periodic task
    def _task_name(self, root: Path) -> str:
        key = f"{user_sid()}|{str(root).lower()}"
        return "research-compute-reaper-" + hashlib.sha256(key.encode()).hexdigest()[:10]

    def _schtasks(self, *args: str) -> subprocess.CompletedProcess:
        exe = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "schtasks.exe"
        return subprocess.run([str(exe), *args], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW,
                              timeout=60)

    def task_xml(self, argv, *, interval_s: int, log: Path, env: dict[str, str]) -> str:
        """The task runs as this user with ordinary rights, only while they are logged on, one instance at a time."""
        pyw = Path(argv[0]).with_name("pythonw.exe")
        args = ["-X", "utf8", "-I", "-m", "rcx.platform.hidden", "--log", str(log)]
        for k, v in sorted(env.items()):
            args += ["--env", f"{k}={v}"]
        args += ["--", *argv]
        start = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + 60))
        return f"""<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>rcx reap: idle Colab runtime cleanup for this Windows user</Description></RegistrationInfo>
  <Triggers><TimeTrigger><Repetition><Interval>PT{max(1, int(interval_s) // 60)}M</Interval></Repetition>
    <StartBoundary>{start}</StartBoundary><Enabled>true</Enabled></TimeTrigger></Triggers>
  <Principals><Principal id="Author"><UserId>{user_sid()}</UserId><LogonType>InteractiveToken</LogonType>
    <RunLevel>LeastPrivilege</RunLevel></Principal></Principals>
  <Settings><MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries><StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable><RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <ExecutionTimeLimit>PT1H</ExecutionTimeLimit><Enabled>true</Enabled></Settings>
  <Actions Context="Author"><Exec><Command>{escape(str(pyw))}</Command>
    <Arguments>{escape(subprocess.list2cmdline(args))}</Arguments></Exec></Actions>
</Task>
"""

    def task_install(self, argv, *, interval_s, log, env):
        from rcx import paths

        name = self._task_name(paths.ROOT)
        fd, tmp = tempfile.mkstemp(suffix=".xml")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(self.task_xml(argv, interval_s=interval_s, log=log, env=env).encode("utf-16"))
            r = self._schtasks("/Create", "/TN", name, "/XML", tmp, "/F")     # /F: replace our own earlier task
        finally:
            os.unlink(tmp)
        if r.returncode != 0:
            raise SystemExit("rcx: Task Scheduler refused the task: "
                             + (r.stderr or r.stdout).decode("mbcs", "replace").strip())
        return name

    def task_uninstall(self):
        from rcx import paths

        name = self._task_name(paths.ROOT)
        if not self.task_status()["installed"]:
            return ""
        r = self._schtasks("/Delete", "/TN", name, "/F")
        if r.returncode != 0:
            raise SystemExit(f"rcx: could not remove scheduled task {name}: "
                             + (r.stderr or r.stdout).decode("mbcs", "replace").strip())
        return name

    def task_status(self):
        from rcx import paths

        name = self._task_name(paths.ROOT)
        r = self._schtasks("/Query", "/TN", name, "/XML")
        if r.returncode != 0:
            return {"installed": False, "name": name, "detail": "not installed"}
        xml = r.stdout.decode("utf-16" if r.stdout[:2] in (b"\xff\xfe", b"\xfe\xff") else "mbcs", "replace")
        m = re.search(r"<Interval>PT(?:(\d+)H)?(?:(\d+)M)?</Interval>", xml)
        minutes = int(m.group(1) or 0) * 60 + int(m.group(2) or 0) if m else None
        settings = xml.partition("<Settings>")[2]
        enabled = "<Enabled>false</Enabled>" not in settings
        return {"installed": True, "name": name, "enabled": enabled, "interval_minutes": minutes,
                "detail": f"{'enabled' if enabled else 'disabled'}, every {minutes} min"}

    # Drive for desktop
    def drivefs_dir(self):
        return Path(os.environ.get("LOCALAPPDATA") or self.real_home() / "AppData" / "Local") / "Google" / "DriveFS"

    def _drive_account_id(self, email: str) -> str | None:
        import sqlite3

        for db in self.drivefs_dir().glob("*/metadata_sqlite_db"):
            try:
                con = sqlite3.connect(f"{db.as_uri()}?mode=ro&immutable=1", uri=True)
                row = con.execute("SELECT value FROM properties WHERE property='driveway_account'").fetchone()
                con.close()
            except sqlite3.Error:
                continue
            if row and email.lower().encode() in bytes(row[0]).lower():
                return db.parent.name
        return None

    def drive_mounts(self, email):
        """Mount points Drive for desktop recorded for this account; no drive letter is ever assumed."""
        import winreg

        acct = self._drive_account_id(email)
        if not acct:
            return []
        points: list[str] = []
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Google\DriveFS") as key:
                prefs = json.loads(winreg.QueryValueEx(key, "PerAccountPreferences")[0])
            for p in prefs.get("per_account_preferences", []):
                if str(p.get("key")) == acct:
                    mp = (p.get("value") or {}).get("mount_point_path")
                    if mp:
                        points.append(f"{mp}:\\" if re.fullmatch(r"[A-Za-z]", mp) else mp)
        except (OSError, ValueError, AttributeError):
            pass
        return [p for p in (Path(x) / "My Drive" for x in points) if p.is_dir()]

    def drive_app_running(self):
        if not self.drivefs_dir().is_dir():
            return None
        r = subprocess.run(["tasklist", "/FI", "IMAGENAME eq GoogleDriveFS.exe", "/NH"], capture_output=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        return b"googledrivefs.exe" in r.stdout.lower()

    # hardware
    def total_ram(self):
        m = _MEMORYSTATUSEX(dwLength=ctypes.sizeof(_MEMORYSTATUSEX))
        return int(m.ullTotalPhys) if _k32.GlobalMemoryStatusEx(ctypes.byref(m)) else None

    def nvidia_smi(self):
        sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        return shutil.which("nvidia-smi") or (str(sys32) if sys32.is_file() else None)
