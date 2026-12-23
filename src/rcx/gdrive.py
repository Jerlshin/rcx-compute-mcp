"""Google Drive API access for primary storage transfers and least-privilege cross-account dataset sharing.

Each research-compute account has its OWN OAuth "Desktop app" client in its own Google Cloud
project (Google Auth Platform "Personal mode": only the creating account can authorise it; Drive
API only, no billing account). Client and long-lived refresh token live exclusively in the OS
credential store (macOS Keychain or Windows Credential Manager) under ``research-compute/drive/<account>`` (users ``oauth_client`` and ``oauth_token``).

Credential boundary (exact implementation):
- Refresh tokens and OAuth client secrets NEVER leave the credential store.
- One storage, many compute accounts: the primary's My Drive/<drive_root> holds every durable byte (datasets,
  checkpoints, outputs, HF cache) whichever account's runtime computes. When `[autonomy] drive_api_upload` is
  on, the laptop engine mints a short-lived (~1 h) OAuth access token for the PRIMARY (`access_token()`),
  pushes it to the job's runtime (`0600`), refreshes it before expiry while the runner works, stops refreshing
  once it finalises, and the runner scrubs it on exit. With `[autonomy] drive_api_all_accounts = true`
  (default) that includes runtimes of non-primary accounts, which therefore never mount their own Drive.
  All accounts are the same person's; the token grants a runtime what a primary Drive mount would.
- `drive_api_all_accounts = false` restores the older isolation: non-primary runtimes get no primary token
  and use least-privilege read-only dataset shares (with their own Drive mount) or the laptop relay.
  `drive_api_upload = false` disables Drive API tokens on runtimes entirely.

Scopes: the least privilege that works.
- primary: ``drive``. ``drive.file`` cannot act on files created by Drive for desktop, which is
  how all of ``My Drive/ResearchCompute`` is created, so sharing them needs the full scope. The
  code below only ever shares one registered dataset version folder at a time. Its parent chain
  ``ResearchCompute/datasets/<name>/<version>`` is checked by file ID before every share.
- secondary (any non-primary account): ``drive.file`` + ``drive.metadata.readonly``. It creates and
  manages only its own ``ResearchCompute-shared`` folder and shortcuts, and can read (not download)
  metadata, which it uses to verify that it sees the shared files with the right sizes and sha256.

Folders are found by stable file IDs, not just names: Drive for desktop's
``com.google.drivefs.item-id`` attribute, an ID cache in ``state/drive_ids.json`` (locked and
re-verified on every use), and an ``appProperties`` tag on every folder rcx creates.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rcx import config, paths, util
from rcx.platform import host

API = "https://www.googleapis.com/drive/v3"
FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
SCOPES = {
    "primary": ["https://www.googleapis.com/auth/drive"],
    "secondary": ["https://www.googleapis.com/auth/drive.file",
                  "https://www.googleapis.com/auth/drive.metadata.readonly"],
}
SHAREABLE = ("personal", "research", "open-source")   # same classes as repo authorisation
LEGACY_CLIENT_KC = ("research-compute/drive/client", "oauth_client")   # one shared client (superseded)
TAG = "rcx"                                           # appProperties key on folders rcx creates
FIELDS = "id,name,mimeType,parents,size,sha256Checksum,shortcutDetails,appProperties,trashed"


class DriveError(RuntimeError):
    def __init__(self, msg: str, status: int | None = None):
        super().__init__(msg)
        self.status = status


class NotConfigured(DriveError):
    pass


class Missing(DriveError):
    """The folder does not exist on Drive (yet): e.g. Drive for desktop is still uploading it."""


# --------------------------------------------------------------- keychain ----

def _kc():
    import rcx_keyring

    return rcx_keyring._default_inner()


def _token_kc(account: str) -> tuple[str, str]:
    return f"research-compute/drive/{account}", "oauth_token"


def _client_kc(account: str) -> tuple[str, str]:
    return f"research-compute/drive/{account}", "oauth_client"


def role(account: str) -> str:
    return "primary" if account == config.primary_account() else "secondary"


def scopes_for(account: str) -> list[str]:
    over = (config.load().get("drive") or {}).get(f"scopes_{role(account)}")
    return list(over) if over else list(SCOPES[role(account)])


def client_config(account: str) -> dict | None:
    """This account's own OAuth client (never another account's)."""
    raw = _kc().get_password(*_client_kc(account))
    return json.loads(raw) if raw else None


def has_token(account: str) -> bool:
    return bool(_kc().get_password(*_token_kc(account)))


def ready(account: str) -> bool:
    """Offline: is Drive API access set up for this account (client + token)? No network."""
    try:
        return client_config(account) is not None and has_token(account)
    except Exception:
        return False


def import_client(account: str, path: str) -> dict:
    """Store this account's downloaded Desktop-app OAuth client JSON in the keychain. A client already
    used by another account is refused: each account authorises only through its own project's client."""
    p = Path(path).expanduser()
    try:
        inst = json.loads(p.read_text()).get("installed")
    except (OSError, ValueError) as e:
        raise DriveError(f"cannot read {p}: {e}") from e
    if not inst or not inst.get("client_id") or not inst.get("client_secret"):
        raise DriveError(f"{p} is not a Desktop-app OAuth client (no 'installed' section). Create the client "
                         "with application type 'Desktop app'.")
    for other in config.accounts():
        oc = client_config(other) if other != account else None
        if oc and oc["installed"]["client_id"] == inst["client_id"]:
            raise DriveError(f"that client already belongs to {other}; every account needs its own client "
                             "(its own Personal-mode project)")
    old = client_config(account)
    _kc().set_password(*_client_kc(account), json.dumps({"installed": inst}))
    rotated = False
    raw = _kc().get_password(*_token_kc(account))
    if raw and old and old["installed"]["client_id"] == inst["client_id"]:
        tok = json.loads(raw)                       # same client, new secret: keep the consent
        tok["client_secret"] = inst["client_secret"]
        _kc().set_password(*_token_kc(account), json.dumps(tok))
        rotated = True
    elif raw:
        _kc().delete_password(*_token_kc(account))  # token of a different client: sign in again
    if _kc().get_password(*LEGACY_CLIENT_KC):
        _kc().delete_password(*LEGACY_CLIENT_KC)
    return {"account": account, "client_id": inst["client_id"], "project_id": inst.get("project_id"),
            "source": str(p), "secret_rotated": rotated}


# ------------------------------------------------------------------ login ----

def login(account: str, *, open_browser: bool = True) -> dict:
    """One-time interactive consent for one account. Verifies the identity before storing anything."""
    cfg = client_config(account)
    if not cfg:
        raise NotConfigured(f"rcx has no Drive OAuth client for {account} yet: run `rcx drive setup {account} "
                            "--client-json FILE` (docs/RUNBOOK.md section 5)")
    from google_auth_oauthlib.flow import InstalledAppFlow

    os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"   # partial consent -> our clear error, not a traceback
    email = config.account(account).email
    want = scopes_for(account)
    flow = InstalledAppFlow.from_client_config(cfg, scopes=want)
    util.notify("rcx: Drive access", f"approve Drive access as {email} in your browser")
    try:
        creds = flow.run_local_server(
            host="localhost", port=0, open_browser=open_browser, timeout_seconds=600,
            authorization_prompt_message=f"rcx: approve Drive access as {email} in your browser. "
                                         "If no tab opened, open: {url}",
            success_message=f"rcx: Drive access for {email} recorded. You can close this tab.",
            login_hint=email, prompt="consent", access_type="offline")
    except Exception as e:  # denied, timed out, or Google refused the account for this client
        if "Timeout" in type(e).__name__:
            raise DriveError(f"Drive consent for {email} timed out after 10 minutes; nothing was stored. Run "
                             f"`rcx drive login {account}` again and approve in the browser tab it opens.") from None
        raise DriveError(f"Drive consent for {email} did not complete ({type(e).__name__}: {str(e)[:160]}). "
                         "A Personal-mode client accepts only the account that created its project "
                         "(Google shows client_user_mismatch otherwise).") from None
    granted = set(getattr(creds, "granted_scopes", None) or creds.scopes or [])
    missing = [s for s in want if s not in granted]
    s = _authorized(creds)
    if missing:
        _revoke(creds)
        raise DriveError(f"Google granted {sorted(granted) or 'no scopes'}; rcx needs {want}. Nothing was "
                         "stored. Run again and keep every box ticked on the consent page.")
    me = _call(s, "GET", "/about", params={"fields": "user(emailAddress)"})["user"]["emailAddress"]
    if me.lower() != email.lower():
        _revoke(creds)
        raise DriveError(f"signed in as {me}, but the {account} account is {email}; nothing was stored. "
                         f"Run `rcx drive login {account}` again and choose {email}.")
    _kc().set_password(*_token_kc(account), creds.to_json())
    return {"account": account, "email": me, "scopes": sorted(granted)}


def logout(account: str) -> bool:
    raw = _kc().get_password(*_token_kc(account))
    if not raw:
        return False
    try:
        from google.oauth2.credentials import Credentials

        _revoke(Credentials.from_authorized_user_info(json.loads(raw)))
    finally:
        _kc().delete_password(*_token_kc(account))
    return True


def _revoke(creds) -> None:
    import requests

    tok = getattr(creds, "refresh_token", None) or getattr(creds, "token", None)
    if tok:
        try:
            requests.post("https://oauth2.googleapis.com/revoke", data={"token": tok}, timeout=20)
        except requests.RequestException:
            pass


def _authorized(creds):
    from google.auth.transport.requests import AuthorizedSession

    return AuthorizedSession(creds)


def session(account: str):
    """An authorised HTTP session for one account (refreshing and re-storing the token if needed)."""
    from google.auth.exceptions import RefreshError
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials

    if client_config(account) is None:
        raise NotConfigured(f"rcx has no Drive OAuth client for {account} yet: run `rcx drive setup {account} "
                            "--client-json FILE` (docs/RUNBOOK.md section 5)")
    raw = _kc().get_password(*_token_kc(account))
    if not raw:
        raise NotConfigured(f"rcx has no Drive access for {account} yet: run `rcx drive login {account}` "
                            "(one-time browser consent)")
    creds = Credentials.from_authorized_user_info(json.loads(raw))
    if not creds.valid:
        try:
            creds.refresh(Request())
        except RefreshError as e:
            reason = str(e.args[0]) if e.args else "refresh failed"
            raise DriveError(f"Drive access for {account} expired or was revoked ({reason[:120]}); run "
                             f"`rcx drive login {account}`") from None
        _kc().set_password(*_token_kc(account), creds.to_json())
    return _authorized(creds)


# ------------------------------------------------------------------- HTTP ----

def _call(s, method: str, path: str, *, params: dict | None = None, body: dict | None = None,
          ok: tuple[int, ...] = (200,)) -> dict:
    last_err: DriveError | None = None
    for attempt in range(3):
        try:
            r = s.request(method, API + path, params=params, json=body, timeout=60)
        except Exception as e:
            last_err = DriveError(f"Drive API {method} {path.split('?')[0]}: {e}")
            if attempt < 2:
                time.sleep(2 ** attempt)
                continue
            raise last_err from None
        if r.status_code in ok:
            return r.json() if r.content else {}
        try:
            err = r.json().get("error", {})
        except ValueError:
            err = {}
        msg = err.get("message") or (r.text or "")[:200]
        blob = json.dumps(err)
        if r.status_code == 403 and ("accessNotConfigured" in blob or "SERVICE_DISABLED" in blob):
            msg = ("the Google Drive API is not enabled in rcx's Google Cloud project: enable "
                   "drive.googleapis.com there (it is free; no billing needed)")
        last_err = DriveError(f"Drive API {method} {path.split('?')[0]}: HTTP {r.status_code}: {msg}", r.status_code)
        if (r.status_code in (429, 500, 502, 503, 504) or _rate_limited(r)) and attempt < 2:
            time.sleep(2 ** attempt)
            continue
        raise last_err
    assert last_err is not None
    raise last_err


def _esc(v: str) -> str:
    return v.replace("\\", "\\\\").replace("'", "\\'")


def _q(*, parent: str | None = None, name: str | None = None, mime: str | None = None,
       tag: str | None = None) -> str:
    parts = ["trashed = false"]
    if parent:
        parts.append(f"'{_esc(parent)}' in parents")
    if name is not None:
        parts.append(f"name = '{_esc(name)}'")
    if mime:
        parts.append(f"mimeType = '{mime}'")
    if tag:
        parts.append(f"appProperties has {{ key='{TAG}' and value='{_esc(tag)}' }}")
    return " and ".join(parts)


def _list(s, q: str, fields: str = FIELDS) -> list[dict]:
    out, token = [], None
    while True:
        params = {"q": q, "fields": f"nextPageToken,files({fields})", "pageSize": 1000, "spaces": "drive"}
        if token:
            params["pageToken"] = token
        d = _call(s, "GET", "/files", params=params)
        out += d.get("files", [])
        token = d.get("nextPageToken")
        if not token:
            return out


def _get(s, fid: str, fields: str = FIELDS) -> dict:
    return _call(s, "GET", f"/files/{fid}", params={"fields": fields})


def quota(account: str) -> dict | None:
    """Google's own storage numbers for this account. `limit_bytes` is None when Google reports no limit."""
    d = _call(session(account), "GET", "/about", params={"fields": "storageQuota,user(emailAddress)"})
    q = d.get("storageQuota") or {}
    if "usage" not in q:
        return None
    limit, used = int(q["limit"]) if q.get("limit") else None, int(q["usage"])
    return {"limit_bytes": limit, "used_bytes": used,
            "remaining_bytes": None if limit is None else max(0, limit - used),
            "source": "Google Drive API (about.storageQuota)", "ts": time.time()}


# ---------------------------------------------------- uploads from this machine ----

UPLOAD_CHUNK = 256 * 1024 * 1024       # most bytes per request (a multiple of 256 KiB, as Google requires)
# Every upload request uses its own connection. On a link that corrupted packets (Google answered bad_record_mac, Windows
# reported WSAECONNABORTED), data sent on a kept-alive connection failed far more often than on a new one, and with
# requests this large one more handshake costs nothing.
_CLOSE = {"Connection": "close"}


class Cancelled(DriveError):
    """The caller asked a running transfer to stop. What Google already holds stays usable."""


class _Body:
    """Bytes [pos, end) of an open file as a request body: streamed in small reads, never held in memory."""

    def __init__(self, f, pos: int, end: int, name: str, stop=None):
        f.seek(pos)
        self.f, self.left, self.name, self.stop = f, end - pos, name, stop

    def __len__(self) -> int:
        return self.left

    def __iter__(self):                 # requests streams a body only if it can be iterated
        while data := self.read(1 << 16):
            yield data

    def read(self, n: int = -1) -> bytes:
        if self.stop is not None and self.stop.is_set():
            raise Cancelled(f"upload of {self.name} was stopped")
        data = self.f.read(self.left if n is None or n < 0 else min(n, self.left))
        if not data and self.left:
            raise DriveError(f"{self.name} became shorter while it was being uploaded")
        self.left -= len(data)
        return data


def _backoff(errors: int, stop=None) -> None:
    """Wait before try number `errors` + 1; jitter keeps parallel transfers from retrying in step."""
    wait = min(30.0, RETRY_BASE_S * 2 ** errors) * random.uniform(0.5, 1.0)
    if stop is None:
        time.sleep(wait)
    elif stop.wait(wait):
        raise Cancelled("transfer was stopped")


def _upload_state(parent: str, name: str, sha256: str) -> Path:
    key = hashlib.sha256(f"{parent}/{name}/{sha256}".encode()).hexdigest()[:32]
    return paths.STATE / "uploads" / f"{key}.json"


def upload_file(s, parent: str, src: Path, name: str, *, sha256: str | None = None, replace: bool = True,
                attempts: int = 10, stop=None) -> dict:
    """Upload one file into a Drive folder and check the SHA-256 Google computed for it.

    A file that is already there with the same hash is reused. The upload is resumable: after a dropped connection,
    or a restart of rcx within Google's one-week session lifetime, it continues from the byte Google holds. The
    session address is kept in the owner-only state directory and removed when the upload ends.

    `attempts` failures in a row without Google holding one more byte end the upload. `stop` (a threading.Event)
    ends it early with `Cancelled`."""
    size, sha256 = src.stat().st_size, sha256 or _file_sha256(src)
    fields = "id,name,size,sha256Checksum"
    found = _list(s, _q(parent=parent, name=name), fields=fields)
    if len(found) > 1:
        raise DriveError(f"{len(found)} items named '{name}' in one Drive folder; keep one")
    if found and found[0].get("sha256Checksum") == sha256:
        return found[0] | {"reused": True}
    if found and not replace:
        raise DriveError(f"'{name}' already exists on Drive with different content; rcx does not overwrite it")
    state = _upload_state(parent, name, sha256)
    base = API.rsplit("/drive/v3", 1)[0] + "/upload/drive/v3/files"
    uri = (util.read_json(state, None) or {}).get("uri")
    pos: int | None = None if uri else 0        # next byte to send; None = ask Google how much it holds
    held = errors = 0                           # most bytes Google confirmed; failures since that last grew
    with open(src, "rb") as f:
        while True:
            if stop is not None and stop.is_set():
                raise Cancelled(f"upload of {name} was stopped")
            try:
                if not uri:
                    meta = {} if found else {"name": name, "parents": [parent]}
                    r = s.request("PATCH" if found else "POST", base + (f"/{found[0]['id']}" if found else ""),
                                  params={"uploadType": "resumable", "fields": fields}, json=meta, timeout=60,
                                  headers={"X-Upload-Content-Length": str(size),
                                           "X-Upload-Content-Type": "application/octet-stream", **_CLOSE})
                    if r.status_code != 200 or not r.headers.get("Location"):
                        raise _UploadError(r)
                    uri, pos, held = r.headers["Location"], 0, 0
                    util.write_json(state, {"uri": uri, "name": name, "size": size, "ts": time.time()})
                if pos is None:
                    r = s.request("PUT", uri, headers={"Content-Range": f"bytes */{size}", **_CLOSE}, timeout=60)
                elif not size:
                    r = s.request("PUT", uri, data=b"", headers=_CLOSE, timeout=60)
                else:
                    end = min(size, pos + UPLOAD_CHUNK)
                    r = s.request("PUT", uri, data=_Body(f, pos, end, name, stop), timeout=(60, 300),
                                  headers={"Content-Range": f"bytes {pos}-{end - 1}/{size}", **_CLOSE})
                if r.status_code in (200, 201):
                    done = r.json()
                    state.unlink(missing_ok=True)
                    if done.get("sha256Checksum") != sha256:
                        done = _get(s, done["id"], fields)
                    if done.get("sha256Checksum") and done["sha256Checksum"] != sha256:
                        raise DriveError(f"{name}: Google holds different content than this machine sent (sha256)")
                    return done | {"reused": False}
                if r.status_code == 308:
                    m = re.fullmatch(r"bytes=0-(\d+)", r.headers.get("Range") or "")
                    new, asked = int(m.group(1)) + 1 if m else 0, pos is None
                    pos = new
                    if new > held:                      # only real progress clears the failure count: an answered
                        held, errors = new, 0           # status query alone must not, or a dead link loops forever
                    elif not asked:
                        raise _UploadError(r)
                    continue
                if r.status_code in (404, 410):         # the session expired: start this file again
                    uri, pos, held = None, 0, 0
                    state.unlink(missing_ok=True)
                raise _UploadError(r)
            except DriveError as e:
                if not isinstance(e, _UploadError):
                    raise
                if e.fatal:
                    state.unlink(missing_ok=True)
                    raise DriveError(f"Drive upload of {name}: {e}", e.status) from None
                last = str(e)
            except OSError as e:                        # requests' errors are OSErrors
                last = f"{type(e).__name__}: {str(e)[:200]}"
            errors += 1
            util.log(f"Drive upload of {name}: failure {errors} of {attempts} in a row at byte {held}/{size}: {last}",
                     level="warning", component="gdrive")
            if errors >= attempts:
                raise DriveError(f"Drive upload of {name} did not finish ({last}); run the same command again to "
                                 "continue where it stopped")
            if uri:
                pos = None
            _backoff(errors, stop)


RETRY_BASE_S = 0.5


def _rate_limited(r) -> bool:
    return r.status_code == 403 and bool(re.search(r"rateLimitExceeded|userRateLimitExceeded", r.text or ""))


class _UploadError(DriveError):
    def __init__(self, r):
        body = (r.text or "")[:300]
        super().__init__(f"HTTP {r.status_code}: {body}", r.status_code)
        self.fatal = r.status_code in (400, 401, 403, 413) and not _rate_limited(r)


# ------------------------------------------------- runtime upload support ----

def ensure_path(s, parent: str, names: list[str]) -> str:
    """Find-or-create a chain of folders below `parent` (existing folders are reused; two folders with the same
    name in one place are an error, never a guess). Returns the last folder's id."""
    fid = parent
    for n in names:
        found = _list(s, _q(parent=fid, name=n, mime=FOLDER), fields="id")
        if len(found) > 1:
            raise DriveError(f"{len(found)} folders named '{n}' in one place on Drive; keep one")
        fid = found[0]["id"] if found else _call(
            s, "POST", "/files", params={"fields": "id"}, body={"name": n, "mimeType": FOLDER, "parents": [fid]})["id"]
    return fid


def find_path(s, parent: str, names: list[str]) -> str | None:
    """Walk an existing folder chain below `parent`, returning its folder id or None if missing."""
    fid = parent
    for n in names:
        try:
            fid = _child_folder(s, fid, n, [])["id"]
        except Missing:
            return None
    return fid


def run_folder(account: str, names: list[str]) -> str:
    """The job's run folder (My Drive/<names...>), created if needed."""
    s = session(account)
    return ensure_path(s, _get(s, "root", "id")["id"], names)


def access_token(account: str, min_valid_s: float = 2700) -> dict:
    """A short-lived (about 1 h) access token for this account's Drive, pushed to job runtimes (of any account
    under shared primary storage). The refresh token and the OAuth client secret never leave the Keychain."""
    import calendar

    from google.auth.transport.requests import Request

    s = session(account)
    creds = s.credentials
    left = (calendar.timegm(creds.expiry.timetuple()) - time.time()) if creds.expiry else 0
    if not creds.token or left < min_valid_s:
        creds.refresh(Request())
        _kc().set_password(*_token_kc(account), creds.to_json())
    expiry = calendar.timegm(creds.expiry.timetuple()) if creds.expiry else time.time() + 3000
    return {"access_token": creds.token, "expiry": expiry}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(s, fid: str, dst: Path, *, expected_sha256: str | None = None,
                  timeout: float = 300, attempts: int = 6, stop=None) -> int:
    """Stream one Drive file to `dst`, verifying sha256 if given. A dropped connection continues from the byte already
    on disk. `attempts` failures in a row without a new byte (or 3 wrong hashes) end it; `stop` cancels it."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.rcx-part")
    h, n, errors, wrong = hashlib.sha256(), 0, 0, 0
    try:
        with open(tmp, "wb") as f:
            while True:
                before = n
                try:
                    r = s.request("GET", f"{API}/files/{fid}", params={"alt": "media"}, stream=True,
                                  timeout=(30, timeout), headers={"Accept-Encoding": "identity"} |
                                  ({"Range": f"bytes={n}-"} if n else {}))
                    try:
                        if r.status_code not in (200, 206):
                            err = DriveError(f"HTTP {r.status_code}: {(r.text or '')[:200]}", r.status_code)
                            if r.status_code not in (429, 500, 502, 503, 504) and not _rate_limited(r):
                                raise err
                            raise OSError(str(err))
                        got = re.match(r"bytes (\d+)-", r.headers.get("Content-Range") or "") if n else None
                        if n and (r.status_code != 206 or not got or int(got.group(1)) != n):
                            h, n = hashlib.sha256(), 0          # not the part that was asked for: start over
                            before = 0
                            f.seek(0)
                            f.truncate()
                            if r.status_code != 200:
                                raise OSError("unexpected byte range")
                        for chunk in r.iter_content(chunk_size=1 << 16):    # a drop loses the unfinished chunk
                            if stop is not None and stop.is_set():
                                raise Cancelled("transfer was stopped")
                            f.write(chunk)
                            h.update(chunk)
                            n += len(chunk)
                    finally:
                        r.close()
                    if not expected_sha256 or h.hexdigest() == expected_sha256:
                        break
                    wrong += 1
                    if wrong >= 3:
                        raise DriveError("sha256 mismatch")
                    h, n = hashlib.sha256(), 0
                    f.seek(0)
                    f.truncate()
                    raise OSError("sha256 mismatch")
                except DriveError as e:
                    raise type(e)(f"Drive download {fid}: {e}", e.status) from None
                except OSError as e:                            # requests' errors are OSErrors
                    if e.errno == errno.ENOSPC:
                        raise DriveError(f"Drive download {fid}: the disk is full") from None
                    errors = 1 if n > before else errors + 1
                    util.log(f"Drive download {fid}: failure {errors} of {attempts} in a row at byte {n}: "
                             f"{str(e)[:200]}", level="warning", component="gdrive")
                    if errors >= attempts:
                        raise DriveError(f"Drive download {fid}: {e}") from None
                    _backoff(errors, stop)
        host.replace(tmp, dst)
        return n
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def parallel(items: list, work, workers: int) -> None:
    """Run `work(session, item, stop)` for every item on up to `workers` threads, each with its own session.
    The first failure (or Ctrl-C) stops the running transfers and is raised; nothing keeps running afterwards."""
    if not items:
        return
    account, stop, local = config.primary_account(), threading.Event(), threading.local()
    failed: list[BaseException] = []

    def one(item):
        if stop.is_set():
            return
        try:
            if not hasattr(local, "s"):
                local.s = session(account)
            work(local.s, item, stop)
        except BaseException as e:
            failed.append(e)
            stop.set()                  # here, not only in the caller: this thread takes the next item at once
            raise

    with ThreadPoolExecutor(max_workers=max(1, min(workers, len(items))), thread_name_prefix="rcx-drive") as pool:
        futures = [pool.submit(one, i) for i in items]
        try:
            for fut in as_completed(futures):
                if fut.exception():
                    raise failed[0]     # the cause, not the "stopped" of a transfer it ended
        except BaseException:
            stop.set()
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def _case_clash(names) -> tuple[str, str] | None:
    seen: dict[str, str] = {}
    for n in names:
        other = seen.setdefault(host.local_name(n).lower(), n)
        if other != n:
            return other, n
    return None


def download_folder(account: str, folder_id: str, dst: Path, *, include_checkpoints: bool = False,
                    max_mb: float = 0, path_filter: str | None = None,
                    expected_files: dict[str, dict] | None = None) -> dict:
    """Download run files from a Drive folder into `dst` (streaming, idempotent, sha256-verified).

    max_mb <= 0 means unlimited. Checkpoints are skipped unless include_checkpoints=True
    (or explicitly matched by path_filter).
    """
    s = session(account)
    found = walk(s, folder_id)
    dst.mkdir(parents=True, exist_ok=True)
    limit = float(max_mb) * 1e6 if max_mb and float(max_mb) > 0 else None
    filt = path_filter.strip("/") if path_filter else None
    if host.name == "windows":
        clash = _case_clash(found)
        if clash:
            raise DriveError(f"'{clash[0]}' and '{clash[1]}' differ only in upper/lower case; Windows cannot store both")
    skipped: list[list] = []
    total_bytes, dl_bytes, downloaded, reused = 0, 0, 0, 0
    verified, mismatched = 0, []
    selected = sum(int(m.get("size") or 0) for r, m in found.items()
                   if (not filt or r == filt or r.startswith(filt + "/"))
                   and (include_checkpoints or filt or "checkpoints" not in Path(r).parts)
                   and not host.long_path(dst / host.local_name(r)).exists())
    util.require_space(dst, min(selected, int(limit)) if limit is not None else selected, "the download")
    # Always fetch small metadata (_rcx/*) first when not filtering to another subpath.
    ordered = sorted(found.items(), key=lambda kv: (0 if kv[0].startswith("_rcx/") else 1, kv[0]))
    for rel, meta in ordered:
        rel_p = Path(rel)
        if ".." in rel_p.parts or rel.startswith("/"):
            continue
        is_meta = rel_p.parts[:1] == ("_rcx",)
        if filt and not (rel == filt or rel.startswith(filt + "/")):
            continue
        if not is_meta and not include_checkpoints and "checkpoints" in rel_p.parts and not filt:
            skipped.append([rel, int(meta.get("size") or 0), "checkpoint (on Drive)"])
            continue
        size = int(meta.get("size") or 0)
        if not is_meta and limit is not None and total_bytes + size > limit:
            skipped.append([rel, size, f"over max_fetch_mb={max_mb:g}"])
            continue
        want_sha = (expected_files or {}).get(rel, {}).get("sha256") or meta.get("sha256Checksum")
        target = host.long_path(dst / host.local_name(rel))
        if target.is_file() and want_sha and target.stat().st_size == size and _file_sha256(target) == want_sha:
            reused += 1
            if not is_meta:
                total_bytes += size
                verified += 1
            continue
        try:
            n = download_file(s, meta["id"], target, expected_sha256=want_sha)
        except DriveError:
            if not is_meta:
                mismatched.append(rel)
            continue
        downloaded += 1
        dl_bytes += n
        if not is_meta:
            total_bytes += size
            if want_sha:
                verified += 1
    return {
        "fetched": True, "dir": str(dst), "bytes": total_bytes, "downloaded_bytes": dl_bytes,
        "downloaded_files": downloaded, "reused_files": reused, "skipped": skipped,
        "verified_files": verified, "mismatched_files": mismatched, "source": "drive-api",
    }


# -------------------------------------------------------------- discovery ----

def local_item_id(path: Path) -> str | None:
    """Drive file ID of a Drive for desktop path, as Drive for desktop itself reports it."""
    v = host.file_id(path) or ""
    return v if re.fullmatch(r"[A-Za-z0-9_-]{10,}", v) and not v.startswith("local") else None


def _ids() -> dict:
    return util.read_json(paths.STATE / "drive_ids.json", default={}) or {}


def _save_ids(acct_key: str, upd: dict) -> None:
    with util.file_lock(paths.STATE / "drive-ids.lock"):
        d = _ids()
        d.setdefault(acct_key, {}).update(upd)
        util.write_json(paths.STATE / "drive_ids.json", d)


def _child_folder(s, parent: str, name: str, candidates: list[str | None]) -> dict:
    """The unique non-trashed folder `name` directly under `parent`: try known IDs, then search."""
    for fid in candidates:
        if not fid:
            continue
        try:
            f = _get(s, fid)
        except DriveError:
            continue
        if f.get("name") == name and f.get("mimeType") == FOLDER and not f.get("trashed") \
                and parent in (f.get("parents") or []):
            return f
    found = _list(s, _q(parent=parent, name=name, mime=FOLDER))
    if not found:
        raise Missing(f"folder '{name}' is not on Google Drive (yet)")
    if len(found) > 1:
        raise DriveError(f"expected exactly one folder '{name}' (parent {parent}), found {len(found)}")
    return found[0]


def primary_tree(s) -> dict:
    """{'my_drive', 'root', 'datasets'} file IDs of the primary's My Drive/<drive_root>, verified."""
    from rcx import storage

    acct = config.primary_account()
    root_name = config.account(acct).drive_root
    all_ids = _ids()
    cache = all_ids.get(acct) or all_ids.get("primary") or {}
    my_drive = _get(s, "root", "id")["id"]
    local = storage.local_root(acct)
    root = _child_folder(s, my_drive, root_name, [cache.get("root"), local_item_id(local) if local else None])
    ds = _child_folder(s, root["id"], "datasets",
                       [cache.get("datasets"), local_item_id(local / "datasets") if local else None])
    _save_ids(acct, {"my_drive": my_drive, "root": root["id"], "datasets": ds["id"]})
    return {"my_drive": my_drive, "root": root["id"], "datasets": ds["id"]}


def dataset_folder(s, tree: dict, name: str, version: str) -> dict:
    """The dataset version folder. Its parent chain must be ResearchCompute/datasets/<name>/<version>."""
    from rcx import storage

    local = storage.local_root(config.primary_account())
    lname = local / "datasets" / name if local else None
    nf = _child_folder(s, tree["datasets"], name, [local_item_id(lname) if lname and lname.exists() else None])
    vf = _child_folder(s, nf["id"], version,
                       [local_item_id(lname / version) if lname and (lname / version).exists() else None])
    return vf


def walk(s, folder_id: str) -> dict[str, dict]:
    """Every file below a folder, keyed by path relative to it. Duplicate names raise."""
    found: dict[str, dict] = {}
    stack = [(folder_id, "")]
    while stack:
        fid, prefix = stack.pop()
        for f in _list(s, _q(parent=fid), fields="id,name,mimeType,size,sha256Checksum"):
            rel = prefix + f["name"]
            if f["mimeType"] == FOLDER:
                stack.append((f["id"], rel + "/"))
            elif rel in found:
                raise DriveError(f"two files named {rel} in the dataset folder on Drive; rcx cannot tell which "
                                 "is the dataset file")
            else:
                found[rel] = f
    return found


def verify_files(s, folder_id: str, files: list[dict]) -> dict:
    """Compare a manifest (path, size, sha256) with what this account sees on Drive."""
    found = walk(s, folder_id)
    res = {"files": len(files), "verified": 0, "missing": [], "mismatched": [], "pending": []}
    listed = {m["path"] for m in files}
    res["extra"] = sorted(p for p in found if p not in listed and p != "manifest.json"
                          and not Path(p).name.startswith(("._", ".DS_Store")))
    for m in files:
        f = found.get(m["path"])
        if not f:
            res["missing"].append(m["path"])
        elif int(f.get("size", -1)) != int(m["size"]):
            res["mismatched"].append(m["path"])
        elif not f.get("sha256Checksum"):
            res["pending"].append(m["path"])          # Drive has not computed it yet
        elif f["sha256Checksum"] != m["sha256"]:
            res["mismatched"].append(m["path"])
        else:
            res["verified"] += 1
    res["ok"] = res["verified"] == len(files) and not res["extra"]
    return res


def _permissions(s, fid: str) -> list[dict]:
    out, token = [], None
    while True:
        params = {"fields": "nextPageToken,permissions(id,type,role,emailAddress,permissionDetails(inherited,"
                            "inheritedFrom))", "pageSize": 100}
        if token:
            params["pageToken"] = token
        r = _call(s, "GET", f"/files/{fid}/permissions", params=params)
        out += r.get("permissions", [])
        token = r.get("nextPageToken")
        if not token:
            return out


def _inherited(p: dict) -> bool:
    return any(d.get("inherited") for d in p.get("permissionDetails") or [])


# ---------------------------------------------------------------- sharing ----

def _ensure_folder(s, parent: str, name: str, tag: str, owner_email: str) -> tuple[str, bool]:
    mine = _list(s, _q(parent=parent, name=name, mime=FOLDER, tag=tag))
    if len(mine) > 1:
        raise DriveError(f"{owner_email}: {len(mine)} rcx folders named '{name}' in one place; keep one")
    if mine:
        return mine[0]["id"], False
    others = _list(s, _q(parent=parent, name=name))
    if others:
        raise DriveError(f"{owner_email} already has a '{name}' that rcx did not create, which would make the "
                         "path ambiguous on the runtime. Rename or remove it (rcx never changes it), then retry.")
    f = _call(s, "POST", "/files", params={"fields": "id"},
              body={"name": name, "mimeType": FOLDER, "parents": [parent], "appProperties": {TAG: tag}})
    return f["id"], True


def _ensure_shortcut(s, parent: str, name: str, target: str, owner_email: str) -> tuple[str, bool]:
    items = _list(s, _q(parent=parent, name=name), fields="id,name,mimeType,shortcutDetails")
    for it in items:
        if it["mimeType"] == SHORTCUT and (it.get("shortcutDetails") or {}).get("targetId") == target:
            return it["id"], False
    if items:
        raise DriveError(f"{owner_email}: '{name}' exists but is not a shortcut to this dataset; rename or remove it")
    f = _call(s, "POST", "/files", params={"fields": "id,shortcutDetails"},
              body={"name": name, "mimeType": SHORTCUT, "parents": [parent],
                    "shortcutDetails": {"targetId": target}})
    return f["id"], True


def ensure_shared(name: str, version: str, to_account: str, files: list[dict], classification: str) -> dict:
    """Idempotently give `to_account` read-only access to exactly one registered dataset version, plus a
    shortcut at its My Drive/<root>-shared/datasets/<name>/<version>, and verify both sides. Serialised, so
    two jobs never create two copies of the shared folders."""
    from rcx import paths, util

    with util.file_lock(paths.STATE / "drive-share.lock"):
        return _ensure_shared(name, version, to_account, files, classification)


def _ensure_shared(name: str, version: str, to_account: str, files: list[dict], classification: str) -> dict:
    primary = config.primary_account()
    if to_account == primary:
        raise DriveError("the primary owns the data; nothing to share")
    if classification not in SHAREABLE:
        raise DriveError(f"dataset {name} is classified '{classification}'; rcx only shares "
                         f"{', '.join(SHAREABLE)} datasets")
    email = config.account(to_account).email
    ps, ss = session(primary), session(to_account)
    tree = primary_tree(ps)
    vf = dataset_folder(ps, tree, name, version)
    rec: dict[str, Any] = {"account": to_account, "email": email, "folder_id": vf["id"],
                           "path": f"datasets/{name}/{version}"}

    perms = _permissions(ps, vf["id"])
    rec["public_exposure"] = [p["type"] for p in perms if p.get("type") in ("anyone", "domain")]
    mine = [p for p in perms if p.get("type") == "user" and (p.get("emailAddress") or "").lower() == email.lower()]
    stronger = [p["role"] for p in mine if p.get("role") not in ("reader", "commenter")]
    if stronger:
        raise DriveError(f"{email} already has '{stronger[0]}' access to datasets/{name}/{version} (granted outside "
                         "rcx); rcx only works with read-only access. Change it to Viewer in Drive, then retry.")
    rec["broader_access"] = bool(mine) and all(_inherited(p) for p in mine)
    own = [p for p in mine if not _inherited(p)]
    if own or mine:
        perm, rec["permission_created"] = (own or mine)[0], False
    else:
        perm = _call(ps, "POST", f"/files/{vf['id']}/permissions",
                     params={"sendNotificationEmail": "false", "fields": "id,type,role,emailAddress"},
                     body={"type": "user", "role": "reader", "emailAddress": email})
        rec["permission_created"] = True
    rec["permission_id"], rec["role"] = perm.get("id"), perm.get("role")

    shared = f"{config.account(primary).drive_root}-shared"
    top, c1 = _ensure_folder(ss, "root", shared, "shared-root", email)
    dsd, c2 = _ensure_folder(ss, top, "datasets", "shared-datasets", email)
    nd, c3 = _ensure_folder(ss, dsd, name, f"dataset:{name}", email)
    sc, c4 = _ensure_shortcut(ss, nd, version, vf["id"], email)
    rec.update(shared_root_id=top, shortcut_id=sc, created=[k for k, c in
               (("shared-root", c1), ("datasets", c2), (name, c3), ("shortcut", c4)) if c])
    _save_ids(to_account, {"shared_root": top, "shared_datasets": dsd})

    target = _get(ss, vf["id"], "id,name,capabilities(canDownload)")
    rec["secondary_can_download"] = bool((target.get("capabilities") or {}).get("canDownload"))
    rec["secondary_view"] = verify_files(ss, vf["id"], files)
    rec["ok"] = rec["secondary_can_download"] and rec["role"] in ("reader", "commenter") \
        and not rec["secondary_view"]["missing"] and not rec["secondary_view"]["mismatched"] \
        and not rec["secondary_view"]["extra"]
    rec["runtime_path"] = f"MyDrive/{shared}/datasets/{name}/{version}"
    return rec


def unshare(name: str, version: str, from_account: str) -> dict:
    """Remove `from_account`'s access to one dataset version and its rcx shortcut."""
    primary = config.primary_account()
    email = config.account(from_account).email
    ps, ss = session(primary), session(from_account)
    vf = dataset_folder(ps, primary_tree(ps), name, version)
    removed = 0
    for p in _permissions(ps, vf["id"]):
        if p.get("type") == "user" and (p.get("emailAddress") or "").lower() == email.lower() and not _inherited(p):
            _call(ps, "DELETE", f"/files/{vf['id']}/permissions/{p['id']}", ok=(200, 204))
            removed += 1
    shortcuts = 0
    for it in _list(ss, _q(name=version, mime=SHORTCUT), fields="id,shortcutDetails"):
        if (it.get("shortcutDetails") or {}).get("targetId") == vf["id"]:
            _call(ss, "DELETE", f"/files/{it['id']}", ok=(200, 204))
            shortcuts += 1
    return {"permissions_removed": removed, "shortcuts_removed": shortcuts}


# ----------------------------------------------------------------- status ----

def _status_one(name: str, acct: config.Account, *, live: bool) -> dict:
    try:
        client = client_config(name)
    except Exception:
        client = None
    row = {"account": name, "email": acct.email, "role": acct.role, "enabled": acct.enabled,
           "client": client is not None, "token": False,
           "project": (client or {}).get("installed", {}).get("project_id"),
           "scopes": scopes_for(name), "verified": None, "error": None}
    try:
        row["token"] = has_token(name)
        if live and acct.enabled and row["token"] and client:
            s = session(name)
            me = _call(s, "GET", "/about", params={"fields": "user(emailAddress)"})["user"]["emailAddress"]
            row["verified"] = me.lower() == acct.email.lower()
            if not row["verified"]:
                row["error"] = f"token belongs to {me}"
    except DriveError as e:
        row["error"] = str(e)
    return row


def status(live: bool = True) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    accts = list(config.accounts(include_disabled=True).items())
    if not accts:
        return []
    if len(accts) == 1 or not live:
        return [_status_one(n, a, live=live) for n, a in accts]
    workers = max(1, min(int(config.resilience().get("probe_max_workers", 4)), len(accts)))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return [f.result() for f in [ex.submit(_status_one, n, a, live=live) for n, a in accts]]
