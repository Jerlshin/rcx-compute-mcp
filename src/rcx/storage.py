"""Persistent storage manager (Google Drive of the PRIMARY account).

Locally the primary Drive is reached through Google Drive for desktop
(~/Library/CloudStorage/GoogleDrive-<email>/My Drive); on a Colab runtime the
same tree is at /content/drive/MyDrive after `colab drivemount`.

  <drive_root>/                       (default "ResearchCompute")
    README.md
    datasets/<name>/<hash12>/...      immutable, content-addressed versions
    registry/datasets.json            name -> versions (hash, size, files, created)
    models/                           exported/fine-tuned model weights
    hf-cache/hub/                     optional Hugging Face hub cache (models--*)
    runs/<repo>/<experiment>/<job>/   outputs, checkpoints, logs, metrics, _rcx/ metadata
    archives/                         cold storage you move things into
    exchange/secondary/               (optional) folders you share read-only with the secondary account

Runtime disks are ephemeral: the runner syncs run/ to Drive every
checkpoint_sync_minutes and once more at the end, and datasets are copied from
Drive to the runtime SSD before training instead of being read through the mount.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

from rcx import config, paths, util

SUBDIRS = ("datasets", "registry", "models", "hf-cache/hub", "runs", "checkpoints", "exports", "archives", "exchange/secondary")
README = """# ResearchCompute (managed by research-compute / rcx)

Authoritative persistent storage for experiments run from the laptop's repositories
across any number of configured compute accounts.

- datasets/<name>/<hash12>/  immutable dataset versions (content-hashed; see registry/datasets.json)
- runs/<repo>/<experiment>/<job_id>/  outputs, checkpoints, logs, metrics (+ _rcx/ provenance)
- checkpoints/  promoted or shared cross-run checkpoints
- models/, hf-cache/hub/  model weights and cached Hugging Face downloads
- exports/<project>/  final deliverables (exported/merged models, ONNX, reports) copied from runs/
- archives/  cold storage
- exchange/secondary/  optional folders shared read-only with secondary compute accounts (least privilege)

Do not rename folders by hand; rcx records paths in its ledger.
"""


def _registry_lock():
    """Lock dataset registry mutations on local APFS (avoiding flock caveats on DriveFS mounts)."""
    return util.file_lock(paths.STATE / "dataset-registry.lock")


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy a file atomically via a same-directory temp file + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.rcx-part")
    try:
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def slug(text: str) -> str:
    s = re.sub(r"[^A-Za-z0-9._-]+", "-", text.strip()).strip("-")
    return s[:80] or "default"


def local_mount(account: str) -> Path | None:
    acct = config.account(account)
    if not acct.local_drive_mount:
        return None
    p = paths.expand(acct.local_drive_mount)
    return p if p.is_dir() else None


def local_root(account: str) -> Path | None:
    m = local_mount(account)
    if not m:
        return None
    return m / config.account(account).drive_root


def vm_root(account: str) -> str:
    return f"{paths.VM_DRIVE}/MyDrive/{config.account(account).drive_root}"


def init(account: str | None = None) -> Path:
    account = account or config.primary_account()
    m = local_mount(account)
    if not m:
        raise SystemExit(f"rcx: Google Drive for desktop is not mounted for '{account}' "
                         f"(expected {config.account(account).local_drive_mount}). Sign in to Drive for "
                         "desktop with that account or set accounts.<name>.local_drive_mount.")
    root = local_root(account)
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    rd = root / "README.md"
    if not rd.exists() or (rd.read_text().startswith("# ResearchCompute (managed by research-compute")
                           and rd.read_text() != README):
        rd.write_text(README)  # rcx's own file; a README the user wrote is left alone
    reg = root / "registry" / "datasets.json"
    if not reg.exists():
        reg.write_text(json.dumps({"schema": 1, "datasets": {}}, indent=2))
    return root


# ------------------------------------------------------------- datasets ----

def _tree_manifest(path: Path) -> dict:
    files = []
    h = hashlib.sha256()
    base = path if path.is_dir() else path.parent
    if path.is_dir():
        root = path.resolve()
        for p in path.rglob("*"):
            if p.is_symlink() and not p.resolve().is_relative_to(root):
                raise SystemExit(f"rcx: {p} is a symlink to {p.resolve()}, outside the dataset; refusing (copy the "
                                 "data in or remove the link: rcx uploads exactly the files it hashed)")
    items = sorted(p for p in path.rglob("*") if p.is_file()) if path.is_dir() else [path]
    for p in items:
        if p.name in (".DS_Store",) or p.name.startswith("._"):
            continue
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        rel = str(p.relative_to(base))
        digest = fh.hexdigest()
        files.append({"path": rel, "size": p.stat().st_size, "sha256": digest})
        h.update(f"{rel}\0{digest}\n".encode())
    return {"hash": h.hexdigest(), "files": files, "bytes": sum(f["size"] for f in files)}


def _registry(root: Path) -> dict:
    return util.read_json(root / "registry" / "datasets.json", {"schema": 1, "datasets": {}})


SHAREABLE = ("personal", "research", "open-source")


def dataset_add(src: str, name: str, *, note: str = "", move: bool = False, classification: str = "research",
                manifest: dict | None = None) -> dict:
    account = config.primary_account()
    root = init(account)
    srcp = Path(src).expanduser().resolve()
    if not srcp.exists():
        raise SystemExit(f"rcx: {srcp} does not exist")
    if classification not in SHAREABLE + ("corporate", "confidential"):
        raise SystemExit(f"rcx: unknown classification {classification}")
    if classification in ("corporate", "confidential"):
        raise SystemExit("rcx: corporate / confidential data is never uploaded by rcx; that needs a decision "
                         "outside this tool")
    name = slug(name)
    util.eprint(f"rcx: hashing {srcp} ...")
    man = manifest or _tree_manifest(srcp)
    version = man["hash"][:12]
    with _registry_lock():
        reg = _registry(root)
        entry = reg["datasets"].setdefault(name, {"versions": {}})
        for other, e in reg["datasets"].items():
            for v, info in e["versions"].items():
                if info["hash"] == man["hash"]:
                    util.eprint(f"rcx: identical content already registered as {other}@{v}; not copying again")
                    if other != name:
                        entry["versions"][v] = dict(info, alias_of=f"{other}@{v}")
                        util.write_json(root / "registry" / "datasets.json", reg, mode=0o644)
                    return {"name": name, "version": v, "dedup": True, **info}
        dst = root / "datasets" / name / version
        if dst.exists():
            shutil.rmtree(dst)
        util.eprint(f"rcx: copying {man['bytes']/1e6:.1f} MB into Drive ({dst}); Drive for desktop uploads it "
                    "in the background")
        # Copy exactly the files that were hashed (never a symlinked directory's contents or other extras).
        dst.mkdir(parents=True)
        base = srcp if srcp.is_dir() else srcp.parent
        for f in man["files"]:
            out = dst / f["path"]
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / f["path"], out)
            if out.stat().st_size != f["size"]:
                raise SystemExit(f"rcx: {base / f['path']} changed while it was being registered; try again")
        util.write_json(dst / "manifest.json", {"name": name, "version": version, **man}, mode=0o644)
        info = {"hash": man["hash"], "bytes": man["bytes"], "files": len(man["files"]), "created": time.time(),
                "source": str(srcp), "path": f"datasets/{name}/{version}", "note": note,
                "classification": classification}
        entry["versions"][version] = info
        entry["latest"] = version
        util.write_json(root / "registry" / "datasets.json", reg, mode=0o644)
    if move:
        util.eprint("rcx: --move was given but rcx never deletes your source data; remove it yourself once "
                    "Drive shows the upload as complete.")
    return {"name": name, "version": version, "dedup": False, **info}


def dataset_list() -> list[dict]:
    root = local_root(config.primary_account())
    if not root or not (root / "registry" / "datasets.json").exists():
        return []
    out = []
    for name, e in _registry(root)["datasets"].items():
        for v, info in e["versions"].items():
            out.append({"name": name, "version": v, "latest": e.get("latest") == v, **info})
    return out


def find_by_hash(content_hash: str) -> tuple[str, str] | None:
    """(name, version) of an already registered dataset with this content, if any."""
    root = local_root(config.primary_account())
    if not root:
        return None
    for name, e in _registry(root)["datasets"].items():
        for v, info in e["versions"].items():
            if info.get("hash") == content_hash and not info.get("alias_of"):
                return name, v
    return None


def dataset_resolve(ref: str) -> dict:
    """Registry entry + manifest file list for 'name' or 'name@version' (follows dedup aliases)."""
    name, _, version = ref.partition("@")
    name = slug(name)
    root = local_root(config.primary_account())
    reg = _registry(root) if root else {"datasets": {}}
    e = reg["datasets"].get(name)
    if not e:
        raise SystemExit(f"rcx: dataset '{name}' is not registered (rcx data add PATH --name {name})")
    version = version or e.get("latest")
    info = e["versions"].get(version)
    if not info:
        raise SystemExit(f"rcx: dataset {name} has no version {version}")
    if info.get("alias_of"):
        return dataset_resolve(info["alias_of"]) | {"alias": f"{name}@{version}"}
    man = util.read_json(root / info.get("path", f"datasets/{name}/{version}") / "manifest.json", default=None)
    return {"name": name, "version": version, "info": info, "files": (man or {}).get("files"),
            "classification": info.get("classification", "research"), "root": root}


def record_share(name: str, version: str, account: str, rec: dict) -> None:
    root = local_root(config.primary_account())
    with _registry_lock():
        reg = _registry(root)
        info = reg["datasets"][name]["versions"][version]
        keep = {k: rec.get(k) for k in ("email", "folder_id", "permission_id", "role", "shortcut_id", "ok")}
        info.setdefault("shared_with", {})[account] = keep | {"ts": time.time()}
        util.write_json(root / "registry" / "datasets.json", reg, mode=0o644)


def forget_share(name: str, version: str, account: str) -> None:
    root = local_root(config.primary_account())
    with _registry_lock():
        reg = _registry(root)
        reg["datasets"][name]["versions"][version].get("shared_with", {}).pop(account, None)
        util.write_json(root / "registry" / "datasets.json", reg, mode=0o644)


def cloud_copy_state(ref: str) -> dict:
    """Is the primary's Google-side copy of a dataset complete and identical? Uses the Drive API
    (sha256 of every file, as Google reports it) when rcx has primary Drive access, otherwise Drive for
    desktop's per-file upload state (sizes and hashes then rely on the runtime's own sha256 check)."""
    from rcx import gdrive

    d = dataset_resolve(ref)
    files = d["files"]
    if files is None:
        return {"ok": False, "method": "none", "error": "manifest.json of the dataset is missing"}
    if gdrive.ready(config.primary_account()):
        try:
            s = gdrive.session(config.primary_account())
            vf = gdrive.dataset_folder(s, gdrive.primary_tree(s), d["name"], d["version"])
            return gdrive.verify_files(s, vf["id"], files) | {"method": "drive-api sha256", "folder_id": vf["id"]}
        except gdrive.Missing:
            return {"ok": False, "method": "drive-api sha256", "files": len(files), "verified": 0,
                    "missing": [f["path"] for f in files], "pending": [], "mismatched": []}
        except gdrive.DriveError as e:
            return {"ok": False, "method": "drive-api sha256", "error": str(e), "pending": [], "missing": [],
                    "mismatched": []}
    base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
    res = {"files": len(files), "verified": 0, "missing": [], "mismatched": [], "pending": [],
           "method": "Drive for desktop upload state (no Drive API access)"}
    res["unknown"] = 0
    for f in files:
        p = base / f["path"]
        st = sync_state(p) if p.exists() else {"known": True, "uploaded": False}
        if not p.exists():
            res["missing"].append(f["path"])
        elif st.get("known") and not st.get("uploaded"):
            res["pending"].append(f["path"])
        else:
            res["verified"] += 1
            res["unknown"] += 0 if st.get("known") else 1
    if res["unknown"]:
        res["method"] += f"; upload state unknown for {res['unknown']} file(s): the runtime's sha256 check decides"
    res["ok"] = res["verified"] == len(files)
    return res


def dataset_for_job(ref: str, account: str) -> dict:
    """Resolve 'name' or 'name@version' to the runtime path for a job on `account`."""
    d = dataset_resolve(ref)
    name, version, info = d["name"], d["version"], d["info"]
    primary = config.primary_account()
    rel = info.get("path") or f"datasets/{name}/{version}"
    if account == primary:
        drive_path = f"{vm_root(primary)}/{rel}"
    else:
        # Least privilege: secondary accounts only see dataset versions the primary explicitly shared
        # and linked via a shortcut under My Drive/<primary drive_root>-shared.
        drive_path = f"{paths.VM_DRIVE}/MyDrive/{config.account(primary).drive_root}-shared/{rel}"
    files = d.get("files")
    out = {"name": name, "version": version, "drive_path": drive_path, "verify": True}
    if files is not None and len(files) <= 20000:
        out["files"] = files       # the runner verifies against this, not only against Drive's manifest.json
    return out


# --------------------------------------------------------------- status ----

def usage_summary() -> dict:
    account = config.primary_account()
    root = local_root(account)
    out: dict = {"account": account, "root": str(root) if root else None, "sections": {}}
    if not root or not root.exists():
        return out
    for sub in ("datasets", "runs", "models", "hf-cache", "archives"):
        total = 0
        p = root / sub
        if p.exists():
            for dp, _, fns in os.walk(p):
                for fn in fns:
                    try:
                        total += os.lstat(os.path.join(dp, fn)).st_size
                    except OSError:
                        pass
        out["sections"][sub] = total
    du = shutil.disk_usage(root)
    out["volume_free_bytes"] = du.free
    return out


def prune_checkpoints(keep_last: int, *, apply: bool = False) -> list[str]:
    """List (or delete with apply=True) older checkpoint files per run in primary storage."""
    root = local_root(config.primary_account())
    if not root:
        return []
    victims = []
    for ckdir in (root / "runs").glob("*/*/*/*/checkpoints"):
        items = sorted(ckdir.iterdir(), key=lambda p: p.stat().st_mtime)
        for p in items[:-keep_last] if keep_last else items:
            victims.append(str(p))
            if apply:
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    return victims


# ---------------------------------------------------------------- quota ----

def _varint(b: bytes, i: int) -> tuple[int, int]:
    r = sh = 0
    while True:
        c = b[i]
        i += 1
        r |= (c & 0x7F) << sh
        sh += 7
        if c < 0x80:
            return r, i


def _proto_ints(b: bytes, path: str = "", depth: int = 0, out: dict | None = None) -> dict:
    """Schema-less protobuf walk: {field_path: int} for every varint (best effort)."""
    out = {} if out is None else out
    i = 0
    try:
        while i < len(b):
            key, i = _varint(b, i)
            f, wt = key >> 3, key & 7
            if f == 0:
                return out
            if wt == 0:
                v, i = _varint(b, i)
                out[f"{path}.{f}"] = v
            elif wt == 1:
                i += 8
            elif wt == 5:
                i += 4
            elif wt == 2:
                ln, i = _varint(b, i)
                if depth < 6:
                    _proto_ints(b[i:i + ln], f"{path}.{f}", depth + 1, out)
                i += ln
            else:
                return out
    except IndexError:
        pass
    return out


def drivefs_quota(email: str) -> dict | None:
    """Quota from Google Drive for desktop's cached account record (read-only, local).

    Drive for desktop stores Google's account metadata (quota limit / usage / remaining) in
    its own SQLite DB. The field layout is not documented, so the triple is accepted only if
    it is self-consistent: limit - used == remaining.
    """
    import sqlite3

    base = paths.REAL_HOME / "Library" / "Application Support" / "Google" / "DriveFS"
    for db in base.glob("*/metadata_sqlite_db"):
        try:
            con = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
            row = con.execute("SELECT value FROM properties WHERE property='driveway_account'").fetchone()
            con.close()
        except sqlite3.Error:
            continue
        if not row or email.lower().encode() not in bytes(row[0]).lower():
            continue
        ints = _proto_ints(bytes(row[0]))
        big = {k: v for k, v in ints.items() if v > 10**6}
        for lk, limit in big.items():
            for uk, used in big.items():
                for rk, rem in big.items():
                    if len({lk, uk, rk}) == 3 and limit > used and limit - used == rem:
                        return {"limit_bytes": limit, "used_bytes": used, "remaining_bytes": rem,
                                "source": "Google Drive for desktop account record (provider data, "
                                          "decoded locally; limit - used == remaining)",
                                "ts": db.stat().st_mtime}
    return None


def quota(account: str) -> list[dict]:
    """All available quota observations for an account, newest source first."""
    out = []
    acct = config.account(account)
    q = drivefs_quota(acct.email)
    if q:
        out.append(q)
    # No runtime-side source: df of the Colab Drive mount reports the VM disk, not the quota (observed 2026-12-05).
    return out


# ------------------------------------------------------------ sync state ----

def drive_app_running() -> bool:
    import subprocess

    r = subprocess.run(["pgrep", "-x", "Google Drive"], capture_output=True)
    return r.returncode == 0


def sync_state(path: Path) -> dict:
    """macOS File Provider view of a Drive for desktop item: is it really on Google's servers?"""
    import subprocess

    try:
        r = subprocess.run(["fileproviderctl", "evaluate", str(path)], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"known": False, "error": str(e)}
    out = r.stdout + r.stderr

    def flag(name):
        m = re.search(rf"\b{name} = (\d);", out)
        return None if not m else m.group(1) == "1"

    err = re.search(r'uploadingError = "(.*?)";', out)
    reason = re.search(r"NSLocalizedFailureReason=([^,}]+)", out)
    return {"known": flag("isUploaded") is not None, "uploaded": flag("isUploaded"),
            "uploading": flag("isUploading"), "shared": flag("isShared"),
            "error": (reason.group(1).strip() if reason else (err.group(1)[:200] if err else None))}


def datasets_shared() -> tuple[bool | None, str]:
    """Offline check before a secondary job reads datasets: has the primary shared its datasets/ folder?
    False is definitive (shared with nobody). True only means shared with someone: the secondary's
    shortcut (RUNBOOK section 5) cannot be seen from this Mac. None means unknown."""
    root = local_root(config.primary_account())
    if root is None:
        return None, "primary Drive folder not found"
    st = sync_state(root / "datasets")
    if st.get("shared") is None:
        return None, f"sharing state of {root.name}/datasets is unknown"
    if not st["shared"]:
        return False, (f"{root.name}/datasets in the primary Drive is not shared with anyone, so a secondary "
                       "runtime cannot read the dataset")
    return True, f"{root.name}/datasets is shared (the secondary's shortcut is checked on the runtime)"


def primary_storage_synced() -> tuple[bool, str]:
    """(ok, explanation). ok=False means local Drive writes are not reaching Google Drive."""
    root = local_root(config.primary_account())
    if root is None:
        return False, "primary Drive for desktop folder not found"
    if not drive_app_running():
        return False, ("Google Drive for desktop is not running, so nothing written under "
                       f"{root} reaches Google Drive. Start it (and enable 'Launch at login').")
    st = sync_state(root)
    if st.get("known") and not st.get("uploaded"):
        return False, f"{root.name} is not uploaded yet ({st.get('error') or 'upload in progress'})"
    return True, "Drive for desktop running; storage root uploaded"
