"""In-memory Google Drive API v3 (the subset rcx uses), with per-account identity and OAuth scope rules.

Rules modelled (the ones rcx's design depends on):
- drive.file: an app sees and writes only files it created itself; it may create in 'root' and in
  its own folders.
- drive.metadata.readonly: metadata of everything the user can access (own + shared) is visible, but
  nothing can be written through it.
- drive: everything the user can access.
- permissions on a folder apply to everything below it; only the owner (with a write scope) shares.
- Creating a shortcut needs the target to be visible to the app.
Shortcuts created in the secondary's My Drive are mirrored as symlinks into the fake runtime mount,
which is what Colab's Drive mount shows.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from pathlib import Path

from conftest import link_dir

FOLDER = "application/vnd.google-apps.folder"
SHORTCUT = "application/vnd.google-apps.shortcut"
FULL = "https://www.googleapis.com/auth/drive"
FILE = "https://www.googleapis.com/auth/drive.file"
META_RO = "https://www.googleapis.com/auth/drive.metadata.readonly"


class Resp:
    def __init__(self, status, data=None):
        self.status_code = status
        self._data = data
        self.content = b"" if data is None else json.dumps(data).encode()
        self.text = self.content.decode()

    def json(self):
        return self._data


class FakeDrive:
    def __init__(self, vm_mydrive: Path):
        self.files: dict[str, dict] = {}
        self.perms: dict[str, list[dict]] = {}
        self.roots: dict[str, str] = {}
        self.local_ids: dict[str, str] = {}
        self.vm = vm_mydrive
        self._n = itertools.count(1)
        self.calls: list[tuple] = []
        self.vm_uploads: dict[str, list[Path]] = {}   # email -> runtime folders Colab's Drive mount uploads

    def _id(self):
        return f"id{next(self._n):06d}xyz"

    def root(self, email):
        if email not in self.roots:
            rid = self._id()
            self.roots[email] = rid
            self.files[rid] = {"id": rid, "name": "My Drive", "mimeType": FOLDER, "parents": [], "owner": email,
                               "app": None, "trashed": False}
        return self.roots[email]

    # --- Drive for desktop: mirror a local tree as files the rcx app did NOT create
    def mirror_local(self, email, local_dir: Path, parent: str | None = None, *, compute_sha=True):
        parent = parent or self.root(email)
        fid = self._existing(parent, local_dir.name) or self._add(email, local_dir.name, FOLDER, parent, app=None)
        self.local_ids[str(local_dir)] = fid
        for p in sorted(local_dir.iterdir()):
            if p.is_dir():
                self.mirror_local(email, p, fid, compute_sha=compute_sha)
            else:
                cid = self._existing(fid, p.name)
                data = p.read_bytes()
                meta = {"size": str(len(data)),
                        "sha256Checksum": hashlib.sha256(data).hexdigest() if compute_sha else None}
                if cid:
                    self.files[cid].update(meta)
                else:
                    cid = self._add(email, p.name, "application/octet-stream", fid, app=None, **meta)
                self.local_ids[str(p)] = cid
        return fid

    def _existing(self, parent, name):
        for f in self.files.values():
            if parent in f["parents"] and f["name"] == name and not f["trashed"]:
                return f["id"]
        return None

    def _add(self, owner, name, mime, parent, app, **extra):
        fid = self._id()
        self.files[fid] = {"id": fid, "name": name, "mimeType": mime, "parents": [parent], "owner": owner,
                           "app": app, "trashed": False, **{k: v for k, v in extra.items() if v is not None}}
        return fid

    def item_id_for(self, path: Path):
        return self.local_ids.get(str(path))

    # --- access model
    def _ancestors(self, fid):
        seen = []
        while fid in self.files:
            seen.append(fid)
            ps = self.files[fid]["parents"]
            fid = ps[0] if ps else None
        return seen

    def user_access(self, email, fid):
        f = self.files.get(fid)
        if not f or f["trashed"]:
            return None
        if f["owner"] == email:
            return "owner"
        for a in self._ancestors(fid):
            for p in self.perms.get(a, []):
                if p["type"] == "user" and p["emailAddress"].lower() == email.lower():
                    return p["role"]
        return None

    def visible(self, email, scopes, fid):
        if not self.user_access(email, fid):
            return False
        if FULL in scopes or META_RO in scopes:
            return True
        return FILE in scopes and self.files[fid]["app"] == "rcx" and self.files[fid]["owner"] == email

    def writable(self, email, scopes, fid):
        if fid == self.roots.get(email):
            return FULL in scopes or FILE in scopes
        acc = self.user_access(email, fid)
        if acc not in ("owner", "writer"):
            return False
        return FULL in scopes or (FILE in scopes and self.files[fid]["app"] == "rcx")

    def session(self, email, scopes):
        return FakeSession(self, email, list(scopes))

    # --- runtime mount mirror
    def path_in_mydrive(self, fid, email):
        parts = []
        root = self.roots[email]
        while fid != root:
            f = self.files[fid]
            parts.append(f["name"])
            fid = f["parents"][0]
        return self.vm.joinpath(*reversed(parts))


class FakeSession:
    def __init__(self, drive: FakeDrive, email: str, scopes: list[str]):
        self.d, self.email, self.scopes = drive, email, scopes
        drive.root(email)

    def _pub(self, f, fields=None):
        out = {k: v for k, v in f.items() if k not in ("owner", "app")}
        out["ownedByMe"] = f["owner"] == self.email
        out["capabilities"] = {"canDownload": bool(self.d.user_access(self.email, f["id"]))}
        return out

    def request(self, method, url, params=None, json=None, timeout=None):
        d = self.d
        path = url.split("/drive/v3", 1)[1]
        params = params or {}
        d.calls.append((self.email, method, path, dict(params), json))
        for local in d.vm_uploads.get(self.email, []):     # what the runtime wrote has reached Google Drive
            if local.is_dir():
                d.mirror_local(self.email, local)
        if path == "/about":
            return Resp(200, {"user": {"emailAddress": self.email}})
        m = re.fullmatch(r"/files/([^/]+)/permissions(?:/([^/]+))?", path)
        if m:
            fid, pid = m.groups()
            if not d.visible(self.email, self.scopes, fid):
                return Resp(404, {"error": {"message": f"File not found: {fid}."}})
            if method == "GET":
                return Resp(200, {"permissions": [dict(p) for p in d.perms.get(fid, [])]
                                  + [{"id": "owner", "type": "user", "role": "owner",
                                      "emailAddress": d.files[fid]["owner"]}]})
            if not (FULL in self.scopes or (FILE in self.scopes and d.files[fid]["app"] == "rcx")) \
                    or d.user_access(self.email, fid) != "owner":
                return Resp(403, {"error": {"message": "Insufficient permissions for this file"}})
            if method == "POST":
                p = {"id": f"perm{len(d.perms.get(fid, [])) + 1}", "type": json["type"], "role": json["role"],
                     "emailAddress": json.get("emailAddress"), "notify": params.get("sendNotificationEmail")}
                d.perms.setdefault(fid, []).append(p)
                return Resp(200, {k: p[k] for k in ("id", "type", "role", "emailAddress")})
            if method == "DELETE":
                d.perms[fid] = [p for p in d.perms.get(fid, []) if p["id"] != pid]
                return Resp(204)
        if path == "/files" and method == "GET":
            q = params["q"]
            want = []
            for parent in re.findall(r"'((?:[^'\\]|\\.)*)' in parents", q):
                want.append(lambda f, parent=parent: (d.roots.get(self.email) if parent == "root" else parent)
                            in f["parents"])
            for name in re.findall(r"name = '((?:[^'\\]|\\.)*)'", q):
                name = name.replace("\\'", "'").replace("\\\\", "\\")
                want.append(lambda f, name=name: f["name"] == name)
            for mime in re.findall(r"mimeType = '([^']*)'", q):
                want.append(lambda f, mime=mime: f["mimeType"] == mime)
            for key, val in re.findall(r"appProperties has \{ key='([^']*)' and value='([^']*)' \}", q):
                want.append(lambda f, key=key, val=val: (f.get("appProperties") or {}).get(key) == val)
            hits = [self._pub(f) for f in d.files.values() if not f["trashed"]
                    and d.visible(self.email, self.scopes, f["id"]) and all(w(f) for w in want)]
            return Resp(200, {"files": hits})
        if path == "/files" and method == "POST":
            parent = json["parents"][0]
            parent = d.roots.get(self.email) if parent == "root" else parent
            if not d.writable(self.email, self.scopes, parent):
                return Resp(404, {"error": {"message": f"File not found: {parent}."}})
            extra = {}
            if json["mimeType"] == SHORTCUT:
                tgt = json["shortcutDetails"]["targetId"]
                if not d.visible(self.email, self.scopes, tgt):
                    return Resp(404, {"error": {"message": f"File not found: {tgt}."}})
                extra["shortcutDetails"] = {"targetId": tgt, "targetMimeType": d.files[tgt]["mimeType"]}
            fid = d._add(self.email, json["name"], json["mimeType"], parent, app="rcx",
                         appProperties=json.get("appProperties"), **extra)
            if json["mimeType"] == SHORTCUT:   # what the runtime's Drive mount shows
                link = d.path_in_mydrive(fid, self.email)
                link.parent.mkdir(parents=True, exist_ok=True)
                owner = d.files[extra["shortcutDetails"]["targetId"]]["owner"]
                link_dir(link, d.path_in_mydrive(extra["shortcutDetails"]["targetId"], owner))
            elif json["mimeType"] == FOLDER:
                d.path_in_mydrive(fid, self.email).mkdir(parents=True, exist_ok=True)
            return Resp(200, self._pub(d.files[fid]))
        m = re.fullmatch(r"/files/([^/]+)", path)
        if m:
            fid = m.group(1)
            if fid == "root":
                return Resp(200, {"id": d.root(self.email)})
            if not d.visible(self.email, self.scopes, fid):
                return Resp(404, {"error": {"message": f"File not found: {fid}."}})
            if method == "GET":
                return Resp(200, self._pub(d.files[fid]))
            if method == "DELETE":
                if not d.writable(self.email, self.scopes, fid) and d.files[fid]["app"] != "rcx":
                    return Resp(403, {"error": {"message": "Insufficient permissions"}})
                d.files[fid]["trashed"] = True
                link = d.path_in_mydrive(fid, self.email) if d.files[fid]["owner"] == self.email else None
                if link is not None and (link.is_symlink() or os.path.isjunction(link)):
                    link.unlink()
                return Resp(204)
        return Resp(400, {"error": {"message": f"fake drive: unsupported {method} {path}"}})
