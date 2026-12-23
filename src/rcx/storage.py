"""Persistent storage manager (Google Drive of the PRIMARY account).

Locally the primary Drive is reached in one of two ways, over the same folder tree:

  mount  Google Drive for desktop ([accounts.<primary>] local_drive_mount: a folder, or "auto" to use the mount
         Drive for desktop recorded for that account);
  api    the Google Drive API, when there is no mount and `rcx drive login <primary>` was done. File contents go
         straight from their source to Google; only the registry and manifests are cached under state/drive-api/.

On a Colab runtime the tree is at /content/drive/MyDrive after `colab drivemount`.

  <drive_root>/                       (default "ResearchCompute")
    README.md
    datasets/<name>/<hash12>/...      immutable, content-addressed versions
    registry/datasets*.json           name -> versions (hash, size, files, created), one file per writing machine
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
import threading
import time
from pathlib import Path

from rcx import config, hostid, paths, util
from rcx.platform import host

SUBDIRS = ("datasets", "registry", "models", "hf-cache/hub", "runs", "checkpoints", "exports", "archives", "exchange/secondary")
README = """# ResearchCompute (managed by research-compute / rcx)

Authoritative persistent storage for experiments run from the laptop's repositories
across any number of configured compute accounts.

- datasets/<name>/<hash12>/  immutable dataset versions (content-hashed; see registry/*.json)
- runs/<repo>/<experiment>/<job_id>/  outputs, checkpoints, logs, metrics (+ _rcx/ provenance)
- checkpoints/  promoted or shared cross-run checkpoints
- models/, hf-cache/hub/  model weights and cached Hugging Face downloads
- exports/<project>/  final deliverables (exported/merged models, ONNX, reports) copied from runs/
- archives/  cold storage
- exchange/secondary/  optional folders shared read-only with secondary compute accounts (least privilege)

Do not rename folders by hand; rcx records paths in its ledger.
"""


BASE_REGISTRY = "datasets.json"
_SHARD_RE = re.compile(r"^datasets-[A-Za-z0-9_-]+\.json$")


def _registry_lock():
    """Lock dataset registry mutations on local APFS (avoiding flock caveats on DriveFS mounts)."""
    return util.file_lock(paths.STATE / "dataset-registry.lock")


def atomic_copy_file(src: Path, dst: Path) -> None:
    """Copy a file atomically via a same-directory temp file + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{os.getpid()}.rcx-part")
    try:
        shutil.copy2(src, tmp)
        host.replace(tmp, dst)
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
    if acct.local_drive_mount.strip().lower() == "auto":
        found = host.drive_mounts(acct.email) if acct.email else []
        return found[0] if len(found) == 1 else None
    p = paths.expand(acct.local_drive_mount)
    return p if p.is_dir() else None


def mode() -> str | None:
    """How this machine reaches the primary storage: 'mount', 'api', or None (not at all)."""
    from rcx import gdrive

    if local_root(config.primary_account()) is not None:
        return "mount"
    return "api" if gdrive.ready(config.primary_account()) else None


def mount_identity(account: str) -> tuple[bool | None, str]:
    """Whose Drive is the mounted folder? True/False only on evidence: Google's answer for the folder's own file id,
    or Drive for desktop's record of the mount for this account. A folder name alone proves nothing."""
    from rcx import gdrive

    root, email = local_root(account), config.account(account).email
    if root is None:
        return None, "not mounted"
    fid = gdrive.local_item_id(root) if root.is_dir() else None
    if fid and gdrive.ready(account):
        try:
            f = gdrive._get(gdrive.session(account), fid, "id,ownedByMe")
            if f.get("ownedByMe") is not False:
                return True, "the Drive API confirms the folder's file id for this account"
            return False, f"the mounted folder is not owned by {email}"
        except gdrive.DriveError as e:
            sees_all = any(x.rsplit("/", 1)[-1] in ("drive", "drive.readonly") for x in gdrive.scopes_for(account))
            if e.status == 404 and sees_all:        # a drive.file token cannot see files other apps made
                return False, f"the Drive API of {email} does not know the mounted folder: it is another account's Drive"
    if any(m.resolve() == local_mount(account).resolve() for m in host.drive_mounts(email)):
        return True, "Drive for desktop records this mount for the account"
    return None, "whose Drive this is could not be checked (set up Drive API access to verify it)"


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
    if not m and mode() == "api" and account == config.primary_account():
        return _api_init()
    if m and mount_identity(account)[0] is False:
        raise SystemExit(f"rcx: refusing to use {m} as the storage of '{account}': {mount_identity(account)[1]}")
    if not m:
        raise SystemExit(f"rcx: Google Drive for desktop is not mounted for '{account}' "
                         f"(expected {config.account(account).local_drive_mount}). Sign in to Drive for "
                         "desktop with that account and set accounts.<name>.local_drive_mount, or use the Drive API "
                         f"without a mount (`rcx drive setup {account} --client-json FILE`, `rcx drive login {account}`).")
    root = local_root(account)
    for sub in SUBDIRS:
        (root / sub).mkdir(parents=True, exist_ok=True)
    rd = root / "README.md"
    if not rd.exists() or (rd.read_text(encoding="utf-8").startswith("# ResearchCompute (managed by research-compute")
                           and rd.read_text(encoding="utf-8") != README):
        util.write_text(rd, README)  # rcx's own file; a README the user wrote is left alone
    reg = root / "registry" / "datasets.json"
    if not reg.exists():
        util.write_text(reg, json.dumps({"schema": 1, "datasets": {}}, indent=2))
    return root


# ------------------------------------------------------- storage without a mount ----

def _api_cache() -> Path:
    """Registry and manifests of the primary Drive as last read through the Drive API (metadata only)."""
    d = paths.STATE / "drive-api" / config.primary_account()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _api_folder(s, *names: str) -> str:
    from rcx import gdrive

    return gdrive.ensure_path(s, gdrive._get(s, "root", "id")["id"],
                              [config.account(config.primary_account()).drive_root, *names])


def _api_init() -> Path:
    from rcx import gdrive

    s = gdrive.session(config.primary_account())
    for sub in SUBDIRS:
        _api_folder(s, *sub.split("/"))
    cache = _api_cache()
    if _api_read(s, "registry/datasets.json") is None:
        _api_write(s, "registry/datasets.json", json.dumps({"schema": 1, "datasets": {}}, indent=2))
    root = _api_folder(s)
    if not gdrive._list(s, gdrive._q(parent=root, name="README.md"), fields="id"):
        _api_write(s, "README.md", README)
    return cache


def _api_read(s, rel: str) -> bytes | None:
    """One small file of the storage tree, fresh from Google, also kept in the cache. None = it does not exist."""
    from rcx import gdrive

    *dirs, name = [config.account(config.primary_account()).drive_root, *rel.split("/")]
    parent = gdrive.find_path(s, gdrive._get(s, "root", "id")["id"], dirs)
    found = gdrive._list(s, gdrive._q(parent=parent, name=name), fields="id,sha256Checksum") if parent else []
    if not found:
        return None
    if len(found) > 1:
        raise gdrive.DriveError(f"{len(found)} files named {rel} in the primary storage; keep one")
    dst = _api_cache() / rel
    gdrive.download_file(s, found[0]["id"], dst, expected_sha256=found[0].get("sha256Checksum"))
    return dst.read_bytes()


def _api_write(s, rel: str, text: str) -> None:
    from rcx import gdrive

    dst = _api_cache() / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    util.write_text_atomic(dst, text)
    *dirs, name = rel.split("/")
    gdrive.upload_file(s, _api_folder(s, *dirs), dst, name)


def _api_read_registry(s) -> None:
    """Refresh every registry file (one per writing machine) into the cache; drop files Drive no longer has."""
    from rcx import gdrive

    top = gdrive.find_path(s, gdrive._get(s, "root", "id")["id"],
                           [config.account(config.primary_account()).drive_root, "registry"])
    found = gdrive._list(s, gdrive._q(parent=top), fields="id,name,sha256Checksum") if top else []
    names: set[str] = set()
    for f in found:         # one listing serves every file; only changed ones are downloaded
        name = f["name"]
        if name != BASE_REGISTRY and not _SHARD_RE.match(name):
            continue
        if name in names:
            raise gdrive.DriveError(f"several files named registry/{name} in the primary storage; keep one")
        names.add(name)
        dst, sha = _api_cache() / "registry" / name, f.get("sha256Checksum")
        if not (sha and dst.is_file() and gdrive._file_sha256(dst) == sha):
            gdrive.download_file(s, f["id"], dst, expected_sha256=sha)
    for p in _registry_files(_api_cache()):
        if p.name not in names:
            p.unlink(missing_ok=True)


def _meta_root() -> Path | None:
    """Where registry and manifests can be read: the mounted tree, or the cache just refreshed from the Drive API."""
    from rcx import gdrive

    how = mode()
    if how != "api":
        return local_root(config.primary_account())
    try:
        _api_read_registry(gdrive.session(config.primary_account()))
    except gdrive.DriveError as e:
        raise SystemExit(f"rcx: cannot read the dataset registry on Google Drive: {e}") from None
    return _api_cache()


def _registry_files(root: Path) -> list[Path]:
    d = root / "registry"
    return [d / BASE_REGISTRY, *sorted(p for p in d.glob("datasets-*.json") if _SHARD_RE.match(p.name))]


def _read_registry_file(path: Path) -> dict:
    reg = util.read_json(path, None)
    if reg is None:
        if path.exists():       # never treat a damaged file as empty: the next save would erase its datasets
            raise SystemExit(f"rcx: the dataset registry file {path} is not valid JSON; restore it (Drive keeps "
                             "earlier versions) before using datasets")
        return {"schema": 1, "datasets": {}}
    return reg


def _own_name(base: dict) -> str:
    """The one registry file this machine writes. Drive has no locks, so no two machines ever write the same file:
    datasets.json belongs to the machine named in it (or an installation older than host ids), every other machine
    writes datasets-<host id>.json."""
    me, w = hostid.host_id(), (base.get("writer") or {}).get("host")
    if w == me or (not w and hostid.record().get("legacy")):
        return BASE_REGISTRY
    return f"datasets-{me}.json"


def _own_registry(root: Path) -> tuple[str, dict]:
    base = _read_registry_file(root / "registry" / BASE_REGISTRY)
    name = _own_name(base)
    if name != BASE_REGISTRY:
        return name, _read_registry_file(root / "registry" / name)
    if (base.get("writer") or {}).get("host") != hostid.host_id():
        base["writer"] = {"host": hostid.host_id(), "since": time.time()}
    return name, base


def _save_registry(root: Path, name: str, reg: dict) -> None:
    from rcx import gdrive

    if mode() == "api":
        text = json.dumps(reg, indent=2, sort_keys=True, default=str) + "\n"
        _api_write(gdrive.session(config.primary_account()), f"registry/{name}", text)
    else:
        util.write_json(root / "registry" / name, reg, mode=0o644)


def registry_writer() -> dict:
    """Which machine owns datasets.json, and which registry file this machine writes."""
    root = _meta_root()
    base = _read_registry_file(root / "registry" / BASE_REGISTRY) if root else {}
    c = base.get("writer") or {}
    return {"host": c.get("host"), "since": c.get("since"), "this_machine": c.get("host") == hostid.host_id(),
            "writes": _own_name(base)}


def claim_registry() -> None:
    """Make this machine the owner of datasets.json. Not needed to register datasets."""
    init()
    with _registry_lock():
        root = _meta_root()
        reg = _read_registry_file(root / "registry" / BASE_REGISTRY)
        reg["writer"] = {"host": hostid.host_id(), "since": time.time()}
        _save_registry(root, BASE_REGISTRY, reg)


# ------------------------------------------------------------- datasets ----

def _tree_manifest(path: Path) -> dict:
    files = []
    h = hashlib.sha256()
    base = path if path.is_dir() else path.parent
    if path.is_dir():
        root = path.resolve()
        for p in (Path(dp) / n for dp, dns, fns in util.walk(path) for n in (*dns, *fns)):
            if (p.is_symlink() or os.path.isjunction(p)) and not p.resolve().is_relative_to(root):
                raise SystemExit(f"rcx: {p} is a link to {p.resolve()}, outside the dataset; refusing (copy the "
                                 "data in or remove the link: rcx uploads exactly the files it hashed)")
    # Component-wise, case-sensitive order and "/" on every host: the same files give the same version everywhere.
    items = sorted((p for dp, _, fns in util.walk(path) for n in fns if (p := Path(dp) / n).is_file()),
                   key=lambda p: p.relative_to(path).parts) if path.is_dir() else [path]
    for p in items:
        if p.name in (".DS_Store",) or p.name.startswith("._"):
            continue
        fh = hashlib.sha256()
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                fh.update(chunk)
        rel = p.relative_to(base).as_posix()
        digest = fh.hexdigest()
        files.append({"path": rel, "size": p.stat().st_size, "sha256": digest})
        h.update(f"{rel}\0{digest}\n".encode())
    return {"hash": h.hexdigest(), "files": files, "bytes": sum(f["size"] for f in files)}


def _merge_version(a: dict, b: dict) -> dict:
    """One version as recorded by two machines: a real upload beats an alias, the newest share record wins."""
    out = dict(b if a.get("alias_of") and not b.get("alias_of") else a)
    shares = dict(a.get("shared_with") or {})
    for account, rec in (b.get("shared_with") or {}).items():
        if rec.get("ts", 0) >= shares.get(account, {}).get("ts", 0):
            shares[account] = rec
    if shares:
        out["shared_with"] = shares
    return out


def _registry(root: Path) -> dict:
    """The registry as everyone sees it: all machines' files merged. Read only; see `_own_registry` for writing."""
    datasets: dict = {}
    for path in _registry_files(root):
        for name, e in _read_registry_file(path)["datasets"].items():
            for v, info in e["versions"].items():
                versions = datasets.setdefault(name, {"versions": {}})["versions"]
                versions[v] = _merge_version(versions[v], info) if v in versions else dict(info)
    for e in datasets.values():
        for info in e["versions"].values():
            if "shared_with" in info:
                info["shared_with"] = {k: r for k, r in info["shared_with"].items() if not r.get("removed")}
        real = [v for v, i in e["versions"].items() if not i.get("alias_of")] or list(e["versions"])
        e["latest"] = max(real, key=lambda v: e["versions"][v].get("created", 0))
    return {"schema": 1, "datasets": datasets}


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
    known = _known_version(root, name, version, man)
    if known:
        return known
    # The transfer can take hours: hold a lock for this content only, so other datasets can be registered meanwhile.
    with util.file_lock(paths.STATE / "uploads" / f"dataset-{version}.lock"):
        known = _known_version(root, name, version, man)        # another process may have just finished it
        if known:
            return known
        _require_quota(account, man["bytes"])
        base = srcp if srcp.is_dir() else srcp.parent
        if mode() == "api":
            _api_upload_dataset(base, name, version, man)
        else:
            _copy_into_mount(root, base, name, version, man)
        info = {"hash": man["hash"], "bytes": man["bytes"], "files": len(man["files"]), "created": time.time(),
                "source": str(srcp), "path": f"datasets/{name}/{version}", "note": note,
                "classification": classification}
        with _registry_lock():
            root = _meta_root() if mode() == "api" else root
            own_name, own = _own_registry(root)
            entry = own["datasets"].setdefault(name, {"versions": {}})
            entry["versions"][version] = info
            entry["latest"] = version
            _save_registry(root, own_name, own)
    if move:
        util.eprint("rcx: --move was given but rcx never deletes your source data; remove it yourself once "
                    "Drive shows the upload as complete.")
    return {"name": name, "version": version, "dedup": False, **info}


def _known_version(root: Path, name: str, version: str, man: dict) -> dict | None:
    """The registered dataset with exactly this content, if any (recorded under `name` too when it has another name)."""
    with _registry_lock():
        root = _meta_root() if mode() == "api" else root
        reg = _registry(root)
        have = reg["datasets"].get(name, {}).get("versions", {}).get(version)
        if have and have["hash"] == man["hash"]:
            util.eprint(f"rcx: identical content already registered as {name}@{version}; not copying again")
            return {"name": name, "version": version, "dedup": True, **have}
        own_name, own = _own_registry(root)
        for other, e in reg["datasets"].items():
            for v, info in e["versions"].items():
                if info["hash"] == man["hash"]:
                    util.eprint(f"rcx: identical content already registered as {other}@{v}; not copying again")
                    own["datasets"].setdefault(name, {"versions": {}})["versions"][v] = dict(
                        info, alias_of=f"{other}@{v}")
                    _save_registry(root, own_name, own)
                    return {"name": name, "version": v, "dedup": True, **info}
    return None


def _transfer_workers() -> int:
    """Files moved to or from Google Drive at the same time ([storage] transfer_workers)."""
    return min(32, max(1, int((config.load().get("storage") or {}).get("transfer_workers", 4))))


def _require_quota(account: str, need: int) -> None:
    for q in quota(account)[:1]:
        left = q.get("remaining_bytes")
        if left is not None and left < need:
            raise SystemExit(f"rcx: the primary Drive has {util.human_mb(left)} free, the dataset needs "
                             f"{util.human_mb(need)} [{q['source']}]")


def _copy_into_mount(root: Path, base: Path, name: str, version: str, man: dict) -> None:
    dst = root / "datasets" / name / version
    # Drive for desktop keeps every new file in its local cache until it is uploaded, so the disk needs the room.
    util.require_space(host.drivefs_dir() or dst, man["bytes"], "copying the dataset into Drive for desktop")
    util.eprint(f"rcx: copying {man['bytes']/1e6:.1f} MB into Drive ({dst}); Drive for desktop uploads it "
                "in the background")
    # Copy exactly the files that were hashed (never a symlinked directory's contents or other extras). An existing
    # folder is filled in, never deleted: it may be the same version another machine is uploading right now.
    dst.mkdir(parents=True, exist_ok=True)
    for f in man["files"]:
        out = dst / f["path"]
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / f["path"], out)
        if out.stat().st_size != f["size"]:
            raise SystemExit(f"rcx: {base / f['path']} changed while it was being registered; try again")
    util.write_json(dst / "manifest.json", {"name": name, "version": version, **man}, mode=0o644)


def _api_upload_dataset(base: Path, name: str, version: str, man: dict) -> None:
    """Upload exactly the hashed files through the Drive API and verify them there before anything is registered.
    Safe to repeat: finished files are recognised by their SHA-256, an interrupted one continues where it stopped."""
    from rcx import gdrive

    s = gdrive.session(config.primary_account())
    top = _api_folder(s, "datasets", name, version)
    util.eprint(f"rcx: uploading {man['bytes']/1e6:.1f} MB to Google Drive (datasets/{name}/{version})")
    folders = {"": top}
    lock, done = threading.Lock(), [0, 0]

    def send(session, f: dict, stop) -> None:
        d, _, leaf = f["path"].rpartition("/")
        src = host.long_path(base / f["path"])
        if src.stat().st_size != f["size"]:
            raise SystemExit(f"rcx: {base / f['path']} changed while it was being registered; try again")
        gdrive.upload_file(session, folders[d], src, leaf, sha256=f["sha256"], stop=stop)
        with lock:
            done[0] += 1
            done[1] += f["size"]
            if done[0] % 50 == 0 or f["size"] > 100e6:
                util.eprint(f"rcx: {done[0]}/{len(todo)} file(s), {util.human_mb(done[1])} uploaded")

    try:
        there = gdrive.walk(s, top)             # one listing instead of one lookup per finished file on a repeat
        todo = [f for f in man["files"] if there.get(f["path"], {}).get("sha256Checksum") != f["sha256"]]
        for d in sorted({f["path"].rpartition("/")[0] for f in todo} - {""}):
            folders[d] = gdrive.ensure_path(s, top, d.split("/"))
        # Largest first, so that no single big file is left for the end.
        gdrive.parallel(sorted(todo, key=lambda f: -f["size"]), send, _transfer_workers())
        deadline = time.time() + 120
        while True:                       # Google computes checksums a moment after an upload
            st = gdrive.verify_files(s, top, man["files"])
            if st["ok"] or not st["pending"] or time.time() > deadline:
                break
            time.sleep(3)
        if not st["ok"]:
            raise SystemExit(f"rcx: Google Drive does not hold an identical copy of {name}@{version} (missing "
                             f"{st['missing'][:3]}, different {st['mismatched'][:3]}, unexpected {st['extra'][:3]}, "
                             f"no checksum yet {st['pending'][:3]}); nothing was registered. Run the command again")
        _api_write(s, f"datasets/{name}/{version}/manifest.json",
                   json.dumps({"name": name, "version": version, **man}, indent=2, sort_keys=True) + "\n")
    except gdrive.DriveError as e:
        raise SystemExit(f"rcx: {e}. Nothing was registered; run the command again to continue") from None


def restore(ref: str, dest: str | Path) -> dict:
    """Copy a registered dataset back to a local folder and verify count, size and SHA-256 against its manifest.
    Files already there with the right hash are kept, so an interrupted restore continues; other files of the same
    name are never overwritten."""
    from rcx import gdrive

    d = dataset_resolve(ref)
    files = d["files"]
    if not files:
        raise SystemExit(f"rcx: {ref} has no manifest in the primary storage; it cannot be verified")
    out = Path(dest).expanduser().absolute()
    if out.exists() and not out.is_dir():
        raise SystemExit(f"rcx: {out} is not a folder")
    if host.name == "windows":
        clash = gdrive._case_clash([f["path"] for f in files])
        if clash:
            raise SystemExit(f"rcx: '{clash[0]}' and '{clash[1]}' differ only in upper/lower case; Windows cannot "
                             "store both")
    todo, kept, conflict = [], 0, []
    for f in files:
        rel = Path(f["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise SystemExit(f"rcx: the manifest of {ref} contains an unsafe path: {f['path']}")
        p = host.long_path(out / host.local_name(f["path"]))
        if p.is_file() and p.stat().st_size == f["size"] and gdrive._file_sha256(p) == f["sha256"]:
            kept += 1
        elif p.exists():
            conflict.append(f["path"])
        else:
            todo.append((f, p))
    if conflict:
        raise SystemExit(f"rcx: {out} already has {len(conflict)} file(s) with other content ({conflict[:3]}); choose "
                         "an empty folder. Nothing was changed")
    util.require_space(out, sum(f["size"] for f, _ in todo), "the restore")
    acct = config.primary_account()
    base = d["root"] / d["info"].get("path", f"datasets/{d['name']}/{d['version']}")
    bad = []
    if todo and gdrive.ready(acct):
        try:
            s = gdrive.session(acct)
            found = gdrive.walk(s, gdrive.dataset_folder(s, gdrive.primary_tree(s), d["name"], d["version"])["id"])
        except gdrive.DriveError as e:
            raise SystemExit(f"rcx: {e}") from None

        def fetch(session, item: tuple[dict, Path], stop) -> None:
            f, p = item
            try:
                if f["path"] not in found:
                    raise gdrive.Missing("not on Google Drive")
                gdrive.download_file(session, found[f["path"]]["id"], p, expected_sha256=f["sha256"], stop=stop)
            except gdrive.Cancelled:
                raise
            except gdrive.DriveError as e:      # one bad file does not stop the others; the count below reports it
                bad.append(f"{f['path']}: {e}")

        gdrive.parallel(sorted(todo, key=lambda i: -i[0]["size"]), fetch, _transfer_workers())
    elif todo and mode() == "mount":
        for f, p in todo:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                atomic_copy_file(base / f["path"], p)
            except OSError as e:
                bad.append(f"{f['path']}: {e}")
    verified = sum(1 for f in files if (p := host.long_path(out / host.local_name(f["path"]))).is_file()
                   and p.stat().st_size == f["size"] and gdrive._file_sha256(p) == f["sha256"])
    return {"name": d["name"], "version": d["version"], "dir": str(out), "files": len(files), "verified": verified,
            "reused": kept, "bytes": sum(f["size"] for f in files), "failed": bad[:20],
            "renamed": [f["path"] for f in files if host.local_name(f["path"]) != f["path"]][:20],
            "ok": verified == len(files)}


def dataset_list() -> list[dict]:
    root = _meta_root()
    if not root:
        return []
    out = []
    for name, e in _registry(root)["datasets"].items():
        for v, info in e["versions"].items():
            out.append({"name": name, "version": v, "latest": e.get("latest") == v, **info})
    return out


def find_by_hash(content_hash: str) -> tuple[str, str] | None:
    """(name, version) of an already registered dataset with this content, if any."""
    root = _meta_root()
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
    root = _meta_root()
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
    rel = info.get("path", f"datasets/{name}/{version}")
    if mode() == "api" and not (root / rel / "manifest.json").exists():      # versions are immutable: read once
        from rcx import gdrive

        try:
            _api_read(gdrive.session(config.primary_account()), f"{rel}/manifest.json")
        except gdrive.DriveError as e:
            raise SystemExit(f"rcx: cannot read the manifest of {name}@{version} on Google Drive: {e}") from None
    man = util.read_json(root / rel / "manifest.json", default=None)
    return {"name": name, "version": version, "info": info, "files": (man or {}).get("files"),
            "classification": info.get("classification", "research"), "root": root}


def _set_share(name: str, version: str, account: str, rec: dict) -> None:
    with _registry_lock():
        root = _meta_root()
        own_name, own = _own_registry(root)
        info = _registry(root)["datasets"][name]["versions"][version]
        mine = own["datasets"].setdefault(name, {"versions": {}})["versions"].setdefault(
            version, {k: v for k, v in info.items() if k != "shared_with"})
        mine.setdefault("shared_with", {})[account] = rec | {"ts": time.time()}
        _save_registry(root, own_name, own)


def record_share(name: str, version: str, account: str, rec: dict) -> None:
    _set_share(name, version, account,
               {k: rec.get(k) for k in ("email", "folder_id", "permission_id", "role", "shortcut_id", "ok")})


def forget_share(name: str, version: str, account: str) -> None:
    _set_share(name, version, account, {"removed": True})   # another machine's file may still hold the record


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
            for dp, _, fns in util.walk(p):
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

    base = host.drivefs_dir()
    for db in base.glob("*/metadata_sqlite_db") if base else ():
        try:
            con = sqlite3.connect(f"{db.absolute().as_uri()}?mode=ro&immutable=1", uri=True)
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
    from rcx import gdrive

    out = []
    acct = config.account(account)
    if gdrive.ready(account):
        try:
            q = gdrive.quota(account)
            if q:
                out.append(q)
        except gdrive.DriveError as e:
            util.log(f"Drive API quota of {account} unavailable: {e}", level="warn")
    q = drivefs_quota(acct.email)
    if q:
        out.append(q)
    # No runtime-side source: df of the Colab Drive mount reports the VM disk, not the quota (observed 2026-12-05).
    return out


# ------------------------------------------------------------ sync state ----

def drive_app_running() -> bool:
    return bool(host.drive_app_running())


def sync_state(path: Path) -> dict:
    """Is a Drive for desktop item really on Google's servers? Only macOS (File Provider) can tell per item."""
    return host.sync_state(path)


def datasets_shared() -> tuple[bool | None, str]:
    """Offline check before a secondary job reads datasets: has the primary shared its datasets/ folder?
    False is definitive (shared with nobody). True only means shared with someone: the secondary's
    shortcut (RUNBOOK section 5) cannot be seen from this machine. None means unknown."""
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
        if mode() == "api":
            return True, "no Drive for desktop mount: this machine writes straight to Google Drive through the Drive API"
        return False, "primary Drive for desktop folder not found"
    if not drive_app_running():
        return False, ("Google Drive for desktop is not running, so nothing written under "
                       f"{root} reaches Google Drive. Start it (and enable 'Launch at login').")
    st = sync_state(root)
    if st.get("known") and not st.get("uploaded"):
        return False, f"{root.name} is not uploaded yet ({st.get('error') or 'upload in progress'})"
    return True, "Drive for desktop running; storage root uploaded"
