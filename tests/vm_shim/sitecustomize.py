"""Lets a Windows test machine play the Colab VM.

rcx's runner (src/rcx/remote/runner.py) only ever runs on Linux. The tests run the real runner as part of the fake VM,
so on Windows its Python processes load this module (through PYTHONPATH, see conftest.py) and get the few POSIX calls
the runner uses. rcx itself never imports it: host code is tested exactly as it ships."""

import importlib.util
import os
import pathlib
import shutil
import signal
import subprocess
import time

_native_str = pathlib.PurePath.__str__


_groups = {}        # pid -> (Popen, job object): a "process group" that also holds what Git Bash detaches


def _k32():
    import ctypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateJobObjectW.restype = ctypes.c_void_p
    k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.TerminateJobObject.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    return k


def new_group(proc):
    job = _k32().CreateJobObjectW(None, None)
    if job and _k32().AssignProcessToJobObject(job, int(proc._handle)):
        _groups[proc.pid] = (proc, job)


def killpg(pid, sig):
    if pid not in _groups:
        raise ProcessLookupError(pid)
    _k32().TerminateJobObject(_groups[pid][1], 128 + int(sig))


class PosixStrPath(type(pathlib.Path())):
    """A path that prints with "/", like every path on the runtime."""

    def __str__(self):
        return _native_str(self).replace("\\", "/")

    def __eq__(self, other):
        return isinstance(other, pathlib.PurePath) and os.path.normcase(str(self)) == os.path.normcase(str(other))

    def __hash__(self):
        return hash(os.path.normcase(str(self)))


def retry_sharing(fn):
    """Linux replaces and opens files that others have open; Windows refuses for as long as they do."""
    def call(*a, **kw):
        end = time.time() + 10
        while True:
            try:
                return fn(*a, **kw)
            except PermissionError:
                if time.time() > end:
                    raise
                time.sleep(0.02)
    return call


def posix_lookup(module):
    """Make a subprocess module find commands on PATH first, as Linux does (Windows prefers System32)."""
    start = module.Popen.__init__

    def init(self, args, *a, **kw):
        if isinstance(args, list) and args and not os.path.dirname(args[0]):
            args = [shutil.which(args[0]) or args[0], *args[1:]]
        start(self, args, *a, **kw)
        if kw.get("start_new_session"):
            new_group(self)

    module.Popen.__init__ = init
    return module


def private_subprocess():
    """A separate copy of the subprocess module with that lookup, for the runner loaded inside the test process."""
    spec = importlib.util.find_spec("subprocess")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return posix_lookup(mod)


if os.name == "nt":
    if not hasattr(signal, "SIGKILL"):
        signal.SIGKILL = signal.SIGTERM
    if not hasattr(os, "killpg"):
        os.killpg = killpg
    if os.environ.get("RCX_FAKE_VM"):          # a process of the fake VM, not the test process
        pathlib.WindowsPath.__str__ = PosixStrPath.__str__
        posix_lookup(subprocess)
        os.replace = retry_sharing(os.replace)
