"""Repository snapshot & synchronisation manager.

The local repository is the source of truth. A snapshot is a filtered,
content-hashed, deterministic tar.gz of exactly what will be uploaded:

  committed (default)  files at HEAD (git archive semantics), no local edits
  worktree             tracked files as they are on disk (uncommitted edits included)
  + includes           explicitly named untracked files/dirs (never implicit)

Every candidate file passes through, in order:
  1. secret-file rules  (.env, keys, credentials...)   -> always excluded
  2. env/cache rules    (.venv, __pycache__, node_modules...) -> excluded
  3. data/weights rules (*.pt, *.safetensors, /data/...) -> excluded (stage via Drive)
  4. repo rules         (.rcxignore, gitignore syntax; '!' may re-include non-secret files)
  5. size limits
  6. content scan for credentials -> the snapshot is BLOCKED until the file is excluded
"""

from __future__ import annotations

import fnmatch
import gzip
import hashlib
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path

from rcx import config, util
from rcx.platform import host

SECRET_FILES = [
    ".env", ".env.*", "*.env", ".envrc", "*.pem", "*.key", "*.p12", "*.pfx", "*.keystore", "*.jks",
    "id_rsa*", "id_dsa*", "id_ecdsa*", "id_ed25519*", "*.ppk", ".netrc", "_netrc", ".npmrc", ".pypirc",
    ".git-credentials", "credentials", "credentials*.json", "*credentials*.json", "client_secret*.json",
    "service-account*.json", "*service_account*.json", "*serviceaccount*.json", "token.json",
    "*_token.json", "*-token.json", "auth_token*", "access_token*", "refresh_token*", "oauth_token*",
    "api_token*", "id_token*", "token.txt", "*_token.txt", "*-token.txt", "oauth*.json", "*.kdbx",
    "secrets.*", "*secret*.json", "*secret*.yaml", "*secret*.yml", "*secret*.toml", "*secret*.txt",
    "kaggle.json", ".htpasswd", ".ssh/", ".aws/", ".gnupg/", ".kaggle/", ".docker/", ".config/gcloud/",
    ".streamlit/secrets.toml",
]
ENV_CACHE = [
    ".git/", ".venv/", "venv/", ".conda/", "conda-env/", "__pycache__/", "*.pyc", "*.pyo",
    ".mypy_cache/", ".pytest_cache/", ".ruff_cache/", ".tox/", ".nox/", "node_modules/",
    ".ipynb_checkpoints/", ".DS_Store", "*.egg-info/", "/build/", "/dist/", ".cache/", ".idea/",
    ".vscode/", "wandb/", "mlruns/", "lightning_logs/", ".rcx/", ".hypothesis/", ".coverage",
    "htmlcov/", "*.log",
]
DATA_WEIGHTS = [
    "*.ckpt", "*.pt", "*.pth", "*.safetensors", "*.onnx", "*.gguf", "*.h5", "*.hdf5", "*.npz",
    "*.npy", "*.parquet", "*.arrow", "*.feather", "*.tfrecord", "*.tfrecords", "*.lmdb", "*.pkl",
    "*.pickle", "*.joblib", "*.zip", "*.tar", "*.tar.gz", "*.tgz", "*.7z", "*.rar", "*.mp4", "*.mov",
    "*.wav", "*.flac", "/data/", "/datasets/", "/dataset/", "/raw_data/", "/outputs/", "/checkpoints/",
    "/runs/", "/weights/",
]
# Source files inside data-like directories are still code; keep them.
CODE_SUFFIXES = (".py", ".pyi", ".md", ".sh", ".toml", ".yaml", ".yml", ".cfg", ".ini")

SECRET_CONTENT = [
    ("private key", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    ("Anthropic key", re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}")),
    ("OpenAI key", re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}")),
    ("GitHub token", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{40,})")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("Google OAuth token", re.compile(r"\bya29\.[0-9A-Za-z_-]{20,}")),
    ("Google refresh token", re.compile(r"\b1//0[0-9A-Za-z_-]{30,}")),
    ("Hugging Face token", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("AWS access key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("Slack token", re.compile(r"\bxox[abposr]-[A-Za-z0-9-]{10,}")),
    ("service account JSON", re.compile(r'"private_key"\s*:\s*"-----BEGIN')),
    ("Kaggle key", re.compile(r"(?i)kaggle_key\W{1,4}[0-9a-f]{32}")),
    ("W&B key", re.compile(r"(?i)wandb_api_key\W{1,4}[0-9a-f]{40}")),
]
SUSPECT_CONTENT = re.compile(
    r"(?i)\b(api[_-]?key|secret|passw(or)?d|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*['\"][^'\"\s]{16,}['\"]")


@dataclass
class Snapshot:
    root: str
    mode: str
    files: list[dict] = field(default_factory=list)       # path, size, sha256, mode
    excluded: list[dict] = field(default_factory=list)    # path, reason
    blocked: list[dict] = field(default_factory=list)     # path, reason (secrets found)
    warnings: list[str] = field(default_factory=list)
    hash: str = ""
    total_bytes: int = 0
    provenance: dict = field(default_factory=dict)
    tar_path: str | None = None
    requirements: str | None = None   # path inside the snapshot, if any

    def manifest(self) -> dict:
        d = asdict(self)
        d["file_count"] = len(self.files)
        return d

    def summary(self) -> str:
        tops: dict[str, int] = {}
        for f in self.files:
            top = f["path"].split("/", 1)[0] if "/" in f["path"] else "."
            tops[top] = tops.get(top, 0) + 1
        top_s = ", ".join(f"{k}({v})" for k, v in sorted(tops.items(), key=lambda kv: -kv[1])[:8])
        reasons: dict[str, int] = {}
        for e in self.excluded:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        prov = self.provenance
        lines = [
            f"snapshot {self.hash[:16]}  mode={self.mode}  commit={prov.get('commit', '-')[:10]}"
            f"{' (dirty worktree)' if prov.get('dirty') else ''}",
            f"  {len(self.files)} files, {self.total_bytes/1e6:.2f} MB  [{top_s}]",
            f"  excluded: {len(self.excluded)} ({', '.join(f'{k}: {v}' for k, v in reasons.items()) or 'none'})",
        ]
        if self.blocked:
            lines.append(f"  BLOCKED: {len(self.blocked)} file(s) contain credentials: "
                         + ", ".join(f"{b['path']} ({b['reason']})" for b in self.blocked[:5]))
        for w in self.warnings[:6]:
            lines.append(f"  warning: {w}")
        return "\n".join(lines)


# ---------------------------------------------------------------- rules ----

def _component_match(rel: str, pat: str) -> bool:
    """gitignore-lite matching for one pattern."""
    anchored = pat.startswith("/")
    p = pat.lstrip("/")
    is_dir = p.endswith("/")
    p = p.rstrip("/")
    parts = rel.split("/")
    if is_dir:
        dirs = parts[:-1]
        if anchored or "/" in p:
            depth = p.count("/") + 1
            return len(dirs) >= depth and fnmatch.fnmatchcase("/".join(dirs[:depth]), p)
        return any(fnmatch.fnmatchcase(d, p) for d in dirs)
    if anchored or "/" in p:
        return fnmatch.fnmatchcase(rel, p) or fnmatch.fnmatchcase(rel, p + "/*")
    return fnmatch.fnmatchcase(parts[-1], p)


def _first_match(rel: str, patterns: list[str]) -> str | None:
    for pat in patterns:
        if _component_match(rel, pat):
            return pat
    return None


def load_repo_rules(root: Path) -> tuple[list[str], list[str], dict]:
    """Return (exclude patterns, re-include patterns, repo settings) for a repo."""
    excl: list[str] = []
    incl: list[str] = []
    ign = root / ".rcxignore"
    if ign.exists():
        for line in ign.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            (incl if line.startswith("!") else excl).append(line.lstrip("!"))
    settings: dict = {}
    rt = root / ".rcx.toml"
    if rt.exists():
        try:
            settings = tomllib.loads(rt.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            raise SystemExit(f"rcx: cannot parse {rt}: {e}")
    excl += list(settings.get("snapshot", {}).get("exclude", []))
    return excl, incl, settings


def classify(rel: str, repo_excl: list[str], repo_incl: list[str]) -> str | None:
    """Return an exclusion reason or None when the file may be uploaded."""
    if _first_match(rel, SECRET_FILES) or (host.name == "windows" and _first_match(rel.lower(), SECRET_FILES)):
        return "secret-file"
    if _first_match(rel, ENV_CACHE):
        return "env/cache"
    data_hit = _first_match(rel, DATA_WEIGHTS)
    if data_hit and data_hit.endswith("/") and rel.endswith(CODE_SUFFIXES):
        data_hit = None
    if data_hit and not _first_match(rel, repo_incl):
        return "data/weights"
    extra = list(config.load()["snapshot"].get("extra_excludes", []))
    if _first_match(rel, repo_excl + extra) and not _first_match(rel, repo_incl):
        return "repo-policy"
    return None


def scan_content(data: bytes) -> tuple[str | None, bool]:
    """(secret kind or None, suspicious) for text-like content."""
    if b"\x00" in data[:8192]:
        return None, False
    sample = data if len(data) <= 4_000_000 else (data[:2_000_000] + b"\n" + data[-2_000_000:])
    text = sample.decode("utf-8", errors="ignore")
    for name, rx in SECRET_CONTENT:
        if rx.search(text):
            return name, True
    return None, bool(SUSPECT_CONTENT.search(text))


# ------------------------------------------------------------------ git ----

def git(root: Path, *args: str, check: bool = True) -> str:
    res = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, encoding="utf-8",
                         errors="surrogateescape")
    if check and res.returncode != 0:
        raise SystemExit(f"rcx: git {' '.join(args)} failed: {res.stderr.strip()}")
    return res.stdout


def repo_root(path: str | Path) -> Path | None:
    res = subprocess.run(["git", "-C", str(path), "rev-parse", "--show-toplevel"],
                         capture_output=True, text=True, encoding="utf-8")
    return Path(res.stdout.strip()) if res.returncode == 0 else None


def _sanitize_url(url: str) -> str:
    return re.sub(r"//[^/@]+@", "//", url.strip())


def provenance(root: Path, mode: str) -> dict:
    p: dict = {"mode": mode, "created": time.time(), "root": str(root)}
    head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True)
    if head.returncode != 0:
        p["commit"] = None
        return p
    p["commit"] = head.stdout.strip()
    p["branch"] = git(root, "rev-parse", "--abbrev-ref", "HEAD", check=False).strip()
    status = git(root, "status", "--porcelain", check=False)
    p["dirty"] = bool(status.strip())
    remote = git(root, "config", "--get", "remote.origin.url", check=False).strip()
    p["remote"] = _sanitize_url(remote) if remote else None
    if mode == "worktree" and p["dirty"]:
        diff = subprocess.run(["git", "-C", str(root), "diff", "HEAD", "--binary"], capture_output=True)
        p["worktree_diff_sha256"] = hashlib.sha256(diff.stdout).hexdigest()
    return p


# The runtime is Linux: committed text is uploaded exactly as git stores it, whatever this host's line-ending settings.
_GIT_LF = ("-c", "core.autocrlf=false", "-c", "core.eol=lf")


def _executable(root: Path) -> set[str] | None:
    """Tracked files git records as executable. None = ask the file system (POSIX hosts keep the bit there)."""
    if host.name != "windows":
        return None
    raw = git(root, "ls-files", "-z", "--stage")
    return {e.partition("\t")[2] for e in raw.split("\0") if e.startswith("100755 ")}


def _crlf_checkout(root: Path) -> set[str]:
    """Tracked text files that git keeps with LF but checked out with CRLF (Windows, core.autocrlf)."""
    if host.name != "windows":
        return set()
    out = set()
    for e in git(root, "ls-files", "-z", "--eol").split("\0"):
        info, _, name = e.partition("\t")
        if info.startswith("i/lf") and " w/crlf" in info:
            out.add(name)
    return out


def _committed_files(root: Path, repo_excl: list[str], repo_incl: list[str],
                     max_file: float, max_file_mb: float, excluded: list[dict]) -> list[tuple[str, bytes, int]]:
    """(path, content, mode) for kept blobs at HEAD, filtering exclusions & size BEFORE reading content."""
    out = []
    proc = subprocess.Popen(["git", "-C", str(root), *_GIT_LF, "archive", "--format=tar", "HEAD"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout and proc.stderr
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                reason = classify(m.name, repo_excl, repo_incl)
                if reason:
                    excluded.append({"path": m.name, "reason": reason})
                    continue
                if m.size > max_file:
                    excluded.append({"path": m.name, "reason": f"size>{max_file_mb}MB"})
                    continue
                f = tf.extractfile(m)
                out.append((m.name, f.read() if f else b"", 0o755 if m.mode & 0o111 else 0o644))
    finally:
        err = proc.stderr.read().decode(errors="ignore").strip()
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"rcx: git archive failed: {err}")
    return out


def _worktree_files(root: Path) -> list[str]:
    raw = git(root, "ls-files", "-z", "--cached")
    return [p for p in raw.split("\0") if p]


def _inside(root_resolved: Path, fp: Path) -> bool:
    """True only for a regular file whose fully resolved path stays inside the repository.

    Guards against symlinked files *and* symlinked parent directories (a tracked `sub/x.py`
    where `sub` was later replaced by a link to ~/.ssh would otherwise be read).
    """
    try:
        real = fp.resolve(strict=True)
    except (OSError, RuntimeError):
        return False
    return (not fp.is_symlink()) and real.is_file() and real.is_relative_to(root_resolved)


def _expand_include(root: Path, inc: str) -> list[str]:
    p = (root / inc).resolve()
    if not p.is_relative_to(root.resolve()):
        raise SystemExit(f"rcx: --include {inc} is outside the repository")
    if p.is_file():
        return [p.relative_to(root.resolve()).as_posix()]
    if p.is_dir():
        out = []
        for dp, dns, fns in os.walk(p):
            dns[:] = [d for d in dns if d not in (".git", ".venv", "venv", "node_modules", "__pycache__")]
            for fn in fns:
                out.append((Path(dp) / fn).relative_to(root.resolve()).as_posix())
        return out
    raise SystemExit(f"rcx: --include {inc} does not exist")


# --------------------------------------------------------------- build ----

def build(path: str | Path, *, mode: str = "committed", includes: list[str] | None = None,
          out_dir: Path | None = None, write: bool = True) -> Snapshot:
    if mode not in ("committed", "worktree"):
        raise SystemExit("rcx: snapshot mode must be 'committed' or 'worktree'")
    root = repo_root(path)
    if root is None:
        raise SystemExit(f"rcx: {path} is not inside a git repository. Initialise one (git init) or "
                         "run from a repo; only explicit, reviewable file sets are uploaded.")
    scfg = config.load()["snapshot"]
    max_file = float(scfg["max_file_mb"]) * 1e6
    max_total = float(scfg["max_total_mb"]) * 1e6
    repo_excl, repo_incl, settings = load_repo_rules(root)
    snap = Snapshot(root=str(root), mode=mode, provenance=provenance(root, mode))
    if snap.provenance.get("commit") is None:
        raise SystemExit("rcx: repository has no commits yet; commit something or use a repo with history")
    if (root / ".gitmodules").exists():
        snap.warnings.append("repository has git submodules; their contents are NOT included")
    if mode == "committed" and snap.provenance.get("dirty"):
        snap.warnings.append("uncommitted changes are NOT included (use --snapshot worktree to include "
                             "edits to tracked files)")

    candidates: list[tuple[str, bytes, int, str]] = []
    if mode == "committed":
        for rel, data, fmode in _committed_files(root, repo_excl, repo_incl, max_file, scfg["max_file_mb"],
                                                 snap.excluded):
            candidates.append((rel, data, fmode, "head"))
    else:
        root_real = root.resolve()
        lf, exe = _crlf_checkout(root), _executable(root)
        for rel in _worktree_files(root):
            fp = root / rel
            if not _inside(root_real, fp):
                if fp.is_symlink() or (fp.exists() and fp.resolve() != fp.absolute()):
                    snap.excluded.append({"path": rel, "reason": "symlink/outside-repo"})
                continue
            reason = classify(rel, repo_excl, repo_incl)
            if reason:
                snap.excluded.append({"path": rel, "reason": reason})
                continue
            if fp.stat().st_size > max_file:
                snap.excluded.append({"path": rel, "reason": f"size>{scfg['max_file_mb']}MB"})
                continue
            data = fp.read_bytes()
            if rel in lf:
                data = data.replace(b"\r\n", b"\n")
            runnable = os.access(fp, os.X_OK) if exe is None else rel in exe
            candidates.append((rel, data, 0o755 if runnable else 0o644, "worktree"))
    seen = {c[0] for c in candidates} | {e["path"] for e in snap.excluded}
    for inc in includes or []:
        for rel in _expand_include(root, inc):
            if rel in seen:
                continue
            fp = root / rel
            if not _inside(root.resolve(), fp):
                snap.excluded.append({"path": rel, "reason": "symlink/outside-repo"})
                continue
            reason = classify(rel, repo_excl, repo_incl)
            if reason:
                snap.excluded.append({"path": rel, "reason": reason})
                continue
            if fp.stat().st_size > max_file:
                snap.excluded.append({"path": rel, "reason": f"size>{scfg['max_file_mb']}MB"})
                continue
            runnable = host.name != "windows" and os.access(fp, os.X_OK)
            candidates.append((rel, fp.read_bytes(), 0o755 if runnable else 0o644, "include"))
            seen.add(rel)

    kept: list[tuple[str, bytes, int]] = []
    for rel, data, fmode, source in sorted(candidates, key=lambda c: c[0]):
        secret, suspicious = scan_content(data)
        if secret:
            snap.blocked.append({"path": rel, "reason": secret})
            continue
        if suspicious:
            snap.warnings.append(f"{rel}: looks like it may hard-code a credential (not blocked)")
        sha = hashlib.sha256(data).hexdigest()
        snap.files.append({"path": rel, "size": len(data), "sha256": sha, "mode": fmode, "source": source})
        kept.append((rel, data, fmode))

    # Dependency manifest for the remote side.
    req = _requirements(root, kept, mode=mode, dirty=bool(snap.provenance.get("dirty")))
    if req is not None:
        name, content = req
        kept.append((name, content, 0o644))
        snap.files.append({"path": name, "size": len(content), "sha256": hashlib.sha256(content).hexdigest(),
                           "mode": 0o644, "source": "generated"})
        snap.requirements = name
    snap.total_bytes = sum(f["size"] for f in snap.files)
    if snap.total_bytes > max_total:
        snap.blocked.append({"path": "*", "reason": f"snapshot is {snap.total_bytes/1e6:.0f} MB > "
                                                    f"max_total_mb={scfg['max_total_mb']}"})
    h = hashlib.sha256()
    for f in sorted(snap.files, key=lambda f: f["path"]):
        h.update(f"{f['path']}\0{f['sha256']}\0{f['mode']:o}\n".encode())
    snap.hash = h.hexdigest()
    snap.provenance["settings"] = settings.get("cloud", {})

    if write and not snap.blocked:
        out_dir = out_dir or Path.cwd()
        out_dir.mkdir(parents=True, exist_ok=True)
        tar_path = out_dir / "snapshot.tar.gz"
        _write_tar(tar_path, kept)
        snap.tar_path = str(tar_path)
        util.write_text(out_dir / "manifest.json", json.dumps(snap.manifest(), indent=2, default=str))
    return snap


def _requirements(root: Path, kept: list[tuple[str, bytes, int]], *, mode: str = "committed",
                  dirty: bool = False) -> tuple[str, bytes] | None:
    """Produce rcx-requirements.txt from the repo's dependency manifests."""
    by_name = {k[0]: k[1] for k in kept}
    if "uv.lock" in by_name and "pyproject.toml" in by_name:
        res = None
        try:
            if mode == "committed" and dirty:
                # Export from the committed manifests, never from uncommitted local edits on disk.
                with tempfile.TemporaryDirectory(prefix="rcx-uv-") as td:
                    tdp = Path(td)
                    (tdp / "pyproject.toml").write_bytes(by_name["pyproject.toml"])
                    (tdp / "uv.lock").write_bytes(by_name["uv.lock"])
                    res = subprocess.run(["uv", "export", "--frozen", "--no-hashes", "--no-dev",
                                          "--no-emit-project", "--no-header"],
                                         cwd=tdp, capture_output=True, text=True, timeout=120)
            else:
                res = subprocess.run(["uv", "export", "--frozen", "--no-hashes", "--no-dev",
                                      "--no-emit-project", "--no-header"],
                                     cwd=root, capture_output=True, text=True, timeout=120)
        except (FileNotFoundError, subprocess.TimeoutExpired):
            res = None
        if res is not None and res.returncode == 0 and res.stdout.strip():
            # The lock pins every transitive dependency. Record what the repo itself declares, so
            # the VM (env-mode colab) can keep compatible preinstalled versions instead of
            # reinstalling Colab's whole stack (see runner.colab_requirements).
            try:
                deps = tomllib.loads(by_name["pyproject.toml"].decode()).get("project", {}).get("dependencies", [])
            except (tomllib.TOMLDecodeError, UnicodeDecodeError):
                deps = []
            head = "# generated by rcx from uv.lock\n" + "".join(f"# rcx-declared: {d}\n" for d in deps)
            return "rcx-requirements.txt", (head + res.stdout).encode()
    if "pyproject.toml" in by_name:
        try:
            deps = tomllib.loads(by_name["pyproject.toml"].decode()).get("project", {}).get("dependencies", [])
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            deps = []
        if deps:
            return "rcx-requirements.txt", ("# generated by rcx from pyproject.toml\n"
                                            + "\n".join(deps) + "\n").encode()
    for cand in ("requirements.txt", "requirements/base.txt"):
        if cand in by_name:
            return "rcx-requirements.txt", (f"# copied by rcx from {cand}\n").encode() + by_name[cand]
    return None


def _write_tar(path: Path, files: list[tuple[str, bytes, int]]) -> None:
    with open(path, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w") as tf:
        for rel, data, fmode in sorted(files, key=lambda f: f[0]):
            ti = tarfile.TarInfo(rel)
            ti.size = len(data)
            ti.mode = fmode
            ti.mtime = 0
            ti.uid = ti.gid = 0
            ti.uname = ti.gname = ""
            tf.addfile(ti, io.BytesIO(data))
