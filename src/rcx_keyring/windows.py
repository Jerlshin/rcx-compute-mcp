"""Windows Credential Manager store for rcx (generic credentials of the signed-in Windows user).

Why not keyring's own WinVaultKeyring: it stores UTF-16 text in one credential, and Windows caps one credential at
2560 bytes, so a Google token (JSON with an ID token) can exceed the limit; it also lets the credential roam with a
domain profile. This store writes UTF-8, splits long secrets over several credentials, checks a SHA-256 when it puts
them together again, and keeps everything on this machine (CRED_PERSIST_LOCAL_MACHINE). Every failure raises
KeyringError: nothing is ever written anywhere else.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import secrets
from ctypes import wintypes as w

from keyring.errors import KeyringError, PasswordDeleteError

_GENERIC, _LOCAL_MACHINE = 1, 2
_NOT_FOUND = 1168
MAX_BLOB = 2560                       # CRED_MAX_CREDENTIAL_BLOB_SIZE
_MAGIC = "rcx-parts-1"


class _CREDENTIAL(ctypes.Structure):
    _fields_ = [("Flags", w.DWORD), ("Type", w.DWORD), ("TargetName", w.LPWSTR), ("Comment", w.LPWSTR),
                ("LastWritten", w.FILETIME), ("CredentialBlobSize", w.DWORD),
                ("CredentialBlob", ctypes.POINTER(ctypes.c_ubyte)), ("Persist", w.DWORD),
                ("AttributeCount", w.DWORD), ("Attributes", ctypes.c_void_p), ("TargetAlias", w.LPWSTR),
                ("UserName", w.LPWSTR)]


_adv = ctypes.WinDLL("advapi32", use_last_error=True)
_adv.CredReadW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, ctypes.POINTER(ctypes.POINTER(_CREDENTIAL))]
_adv.CredWriteW.argtypes = [ctypes.POINTER(_CREDENTIAL), w.DWORD]
_adv.CredDeleteW.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD]
_adv.CredFree.argtypes = [ctypes.c_void_p]


def _fail(what: str) -> KeyringError:
    code = ctypes.get_last_error()
    return KeyringError(f"Windows Credential Manager: {what} failed ({ctypes.FormatError(code).strip()}, code {code})")


def _read(target: str) -> bytes | None:
    p = ctypes.POINTER(_CREDENTIAL)()
    if not _adv.CredReadW(target, _GENERIC, 0, ctypes.byref(p)):
        if ctypes.get_last_error() == _NOT_FOUND:
            return None
        raise _fail("read")
    try:
        c = p.contents
        return ctypes.string_at(c.CredentialBlob, c.CredentialBlobSize) if c.CredentialBlobSize else b""
    finally:
        _adv.CredFree(p)


def _write(target: str, user: str, blob: bytes) -> None:
    buf = (ctypes.c_ubyte * max(1, len(blob))).from_buffer_copy(blob or b"\0")
    c = _CREDENTIAL(Type=_GENERIC, TargetName=target, UserName=user, Persist=_LOCAL_MACHINE,
                    Comment="rcx (research-compute)", CredentialBlobSize=len(blob),
                    CredentialBlob=ctypes.cast(buf, ctypes.POINTER(ctypes.c_ubyte)))
    if not _adv.CredWriteW(ctypes.byref(c), 0):
        raise _fail("write")


def _delete(target: str) -> bool:
    if _adv.CredDeleteW(target, _GENERIC, 0):
        return True
    if ctypes.get_last_error() == _NOT_FOUND:
        return False
    raise _fail("delete")


def _header(blob: bytes | None) -> dict | None:
    if not blob or not blob.startswith(b'{"rcx": "' + _MAGIC.encode()):
        return None
    try:
        return json.loads(blob)
    except ValueError as e:
        raise KeyringError("Windows Credential Manager: damaged rcx credential header; sign in again") from e


class CredentialManager:
    """The three keyring operations rcx needs, addressed by (service, user)."""

    @staticmethod
    def target(service: str, user: str) -> str:
        return f"{service}/{user}"

    def get_password(self, service: str, user: str) -> str | None:
        t = self.target(service, user)
        for attempt in range(2):
            blob = _read(t)
            h = _header(blob)
            if h is None:
                return None if blob is None else blob.decode("utf-8")
            parts = [_read(f"{t}#{h['gen']}.{i}") for i in range(int(h["n"]))]
            data = b"".join(p or b"" for p in parts)
            if hashlib.sha256(data).hexdigest() == h["sha256"]:
                return data.decode("utf-8")
            # a concurrent rewrite removes the old parts after switching the header: read once more
        raise KeyringError("Windows Credential Manager: an rcx credential is incomplete; sign in again")

    def set_password(self, service: str, user: str, password: str) -> None:
        t, data = self.target(service, user), password.encode("utf-8")
        old = _header(_read(t))
        if len(data) <= MAX_BLOB and _header(data) is None:
            _write(t, user, data)
        else:
            gen = secrets.token_hex(4)
            chunks = [data[i:i + MAX_BLOB] for i in range(0, len(data), MAX_BLOB)]
            written = []
            try:
                for i, c in enumerate(chunks):
                    _write(f"{t}#{gen}.{i}", user, c)
                    written.append(f"{t}#{gen}.{i}")
                # The header is written last: until then the previous secret stays valid.
                _write(t, user, json.dumps({"rcx": _MAGIC, "gen": gen, "n": len(chunks),
                                            "sha256": hashlib.sha256(data).hexdigest()}).encode())
            except BaseException:
                for name in written:
                    _delete(name)
                raise
        self._drop_parts(t, old)

    def delete_password(self, service: str, user: str) -> None:
        t = self.target(service, user)
        h = _header(_read(t))
        if not _delete(t):
            raise PasswordDeleteError("no such credential")
        self._drop_parts(t, h)

    def exists(self, service: str, user: str) -> bool:
        return _read(self.target(service, user)) is not None

    @staticmethod
    def _drop_parts(target: str, header: dict | None) -> None:
        for i in range(int(header["n"]) if header else 0):
            _delete(f"{target}#{header['gen']}.{i}")
