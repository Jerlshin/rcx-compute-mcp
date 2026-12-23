"""A small in-memory Google Drive v3 HTTP server for tests: folder/file metadata, list queries, resumable uploads
(create and replace), trashing and Google-computed sha256. Only bearer tokens in `tokens` are accepted.
`fail()` injects error answers (rate limits, 5xx, 308 without Range, errors after the request took effect)."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

FOLDER = "application/vnd.google-apps.folder"


class FakeDrive:
    def __init__(self, tokens: set[str]):
        self.tokens = set(tokens)
        self.items: dict[str, dict] = {"root": {"id": "root", "name": "My Drive", "mimeType": FOLDER, "parents": []}}
        self.blobs: dict[str, bytes] = {}
        self.sessions: dict[str, dict] = {}
        self.ids = itertools.count(1)
        self.lock = threading.Lock()
        self.faults: list[dict] = []
        self.put_cuts: list[int] = []      # drop the next data PUTs / downloads after this many bytes
        self.get_cuts: list[int] = []
        self.received = self.served = 0    # file bytes that crossed the wire
        fake = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body=None, headers=None):
                f, self._apply = getattr(self, "_apply", None), None
                if f is not None:   # the request took effect, but the client sees the injected error
                    code, body, headers = f["code"], f["body"], f["headers"]
                data = json.dumps(body).encode() if body is not None else b""
                self.send_response(code)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def _auth(self):
                tok = (self.headers.get("Authorization") or "").removeprefix("Bearer ")
                if tok not in fake.tokens:
                    self._send(401, {"error": {"message": "bad token"}})
                    return False
                with fake.lock:
                    f = fake._fault(self.command, self.path)
                if f is None or f["apply"]:
                    self._apply = f
                    return True
                self._body()
                self._send(f["code"], f["body"], f["headers"])
                return False

            def do_GET(self):
                if not self._auth():
                    return
                u = urlparse(self.path)
                qs = {k: v[0] for k, v in parse_qs(u.query).items()}
                m = re.fullmatch(r"/drive/v3/files/([^/]+)", u.path)
                with fake.lock:
                    if m:
                        fid = m.group(1)
                        it = fake.items.get(fid)
                        if not it:
                            return self._send(404, {"error": {"message": "nf"}})
                        if qs.get("alt") == "media":
                            raw = fake.blobs.get(fid, b"")
                            off = re.fullmatch(r"bytes=(\d+)-", self.headers.get("Range") or "")
                            off = int(off.group(1)) if off else 0
                            self.send_response(206 if off else 200)
                            if off:
                                self.send_header("Content-Range", f"bytes {off}-{len(raw) - 1}/{len(raw)}")
                            self.send_header("Content-Length", str(len(raw) - off))
                            self.end_headers()
                            part = raw[off:off + fake.get_cuts.pop(0)] if fake.get_cuts else raw[off:]
                            fake.served += len(part)
                            self.wfile.write(part)
                            return
                        return self._send(200, it)
                    if u.path == "/drive/v3/files":
                        return self._send(200, {"files": fake.query(qs.get("q", ""))})
                self._send(404, {"error": {"message": "unknown"}})

            def do_POST(self):
                if not self._auth():
                    return
                u = urlparse(self.path)
                body = self._body()
                meta = json.loads(body) if body else {}
                with fake.lock:
                    if u.path == "/drive/v3/files":
                        fid = fake.new(meta)
                        return self._send(200, {"id": fid})
                    if u.path == "/upload/drive/v3/files":
                        return self._session(None, meta)
                self._send(404, {"error": {"message": "unknown"}})

            def do_PATCH(self):
                if not self._auth():
                    return
                u = urlparse(self.path)
                body = self._body()
                m = re.fullmatch(r"/upload/drive/v3/files/([^/]+)", u.path)
                meta_m = re.fullmatch(r"/drive/v3/files/([^/]+)", u.path)
                with fake.lock:
                    if m and m.group(1) in fake.items:
                        return self._session(m.group(1), {})
                    if meta_m and meta_m.group(1) in fake.items:
                        meta = json.loads(body) if body else {}
                        fake.items[meta_m.group(1)].update({k: meta[k] for k in ("name", "trashed") if k in meta})
                        return self._send(200, {"id": meta_m.group(1)})
                self._send(404, {"error": {"message": "unknown"}})

            def _session(self, fid, meta):
                sid = f"s{next(fake.ids)}"
                fake.sessions[sid] = {"fid": fid, "meta": meta, "data": b"",
                                      "total": int(self.headers.get("X-Upload-Content-Length") or 0)}
                host = self.headers.get("Host")
                self._send(200, {}, {"Location": f"http://{host}/upload/session/{sid}"})

            def do_PUT(self):
                if not self._auth():
                    return
                sid = urlparse(self.path).path.rsplit("/", 1)[-1]
                if int(self.headers.get("Content-Length") or 0) and fake.put_cuts:
                    with fake.lock:             # like Google: whole 256 KiB blocks that arrived are kept
                        data = self.rfile.read(fake.put_cuts.pop(0))
                        fake.received += len(data)
                        s = fake.sessions[sid]
                        if int(re.match(r"bytes (\d+)-", self.headers["Content-Range"]).group(1)) == len(s["data"]):
                            s["data"] += data[:len(data) // 262144 * 262144]
                    self.connection.close()     # no answer: the client sees a broken connection
                    return
                data = self._body()
                with fake.lock:
                    fake.received += len(data)
                with fake.lock:
                    s = fake.sessions.get(sid)
                    if not s:
                        return self._send(404, {"error": {"message": "no session"}})
                    rng = self.headers.get("Content-Range", "")
                    m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", rng)
                    if m and int(m.group(1)) == len(s["data"]):
                        s["data"] += data
                    if len(s["data"]) < s["total"]:   # like Google: no Range header while nothing is held
                        return self._send(308, None, {"Range": f"bytes=0-{len(s['data']) - 1}"} if s["data"] else {})
                    fid = s["fid"] or fake.new(s["meta"])
                    fake.blobs[fid] = s["data"]
                    it = fake.items[fid]
                    it["size"] = str(len(s["data"]))
                    it["sha256Checksum"] = hashlib.sha256(s["data"]).hexdigest()
                    del fake.sessions[sid]
                    return self._send(200, {"id": fid, "size": it["size"], "sha256Checksum": it["sha256Checksum"]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def fail(self, method: str, path: str, code: int, body: dict | None = None, headers: dict | None = None, *,
             times: int = 1, skip: int = 0, apply: bool = False) -> None:
        """Answer the next `times` `method` requests whose path matches regex `path` (after letting `skip` of them
        through) with `code`. apply=True processes the request first: the error reaches the client only."""
        with self.lock:
            self.faults.append({"method": method, "path": re.compile(path), "code": code, "body": body,
                                "headers": headers or {}, "times": times, "skip": skip, "apply": apply})

    def _fault(self, method: str, path: str) -> dict | None:
        for f in self.faults:
            if f["method"] == method and f["path"].search(path):
                if f["skip"]:
                    f["skip"] -= 1
                    return None
                f["times"] -= 1
                if f["times"] <= 0:
                    self.faults.remove(f)
                return f
        return None

    def named(self, name: str) -> list[dict]:
        """Every non-trashed item called `name`."""
        return [it for it in self.items.values() if it.get("name") == name and not it.get("trashed")]

    def new(self, meta: dict) -> str:
        fid = f"f{next(self.ids)}"
        self.items[fid] = {"id": fid, "name": meta.get("name"), "mimeType": meta.get("mimeType", "application/x"),
                           "parents": list(meta.get("parents") or []), "trashed": False}
        return fid

    def query(self, q: str) -> list[dict]:
        parent = re.search(r"'([^']+)' in parents", q)
        name = re.search(r"name = '((?:[^'\\]|\\.)*)'", q)
        mime = re.search(r"mimeType = '([^']+)'", q)
        out = []
        for it in self.items.values():
            if it["id"] == "root" or it.get("trashed"):
                continue
            if parent and parent.group(1) not in it["parents"]:
                continue
            if name and it["name"] != name.group(1).replace("\\'", "'"):
                continue
            if mime and it["mimeType"] != mime.group(1):
                continue
            out.append(dict(it))
        return out

    def path_of(self, fid: str) -> str:
        parts = []
        while fid != "root":
            it = self.items[fid]
            parts.append(it["name"])
            fid = it["parents"][0]
        return "/".join(reversed(parts))

    def files(self) -> dict[str, bytes]:
        return {self.path_of(fid): data for fid, data in self.blobs.items() if not self.items[fid].get("trashed")}

    def close(self):
        self.server.shutdown()
