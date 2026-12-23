"""Agent integration layer: expose the rcx skills to every coding agent on this machine.

Canonical copies live in <install root>/skills/<name>/SKILL.md and are symlinked into each agent's skill directory listed in config `[agents] skill_dirs`
(never overwriting anything
that is not ours). Windows needs a privilege for symlinks, so there each skill is copied, with an ownership record
(`.rcx-skill.json`: source and file hashes); a copy somebody edited is left alone. Defaults: (Claude Code ~/.claude/skills, Codex/open-standard ~/.agents/skills, Antigravity CLI
~/.gemini/config/skills). `colab-operator` is generated at install time from the official Colab
CLI package (Apache-2.0) with a local-policy preface; it is not stored in the repository.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

from rcx import config, paths, util
from rcx.platform import host

NAMES = ("research-compute", "colab-operator")


def targets() -> dict[str, Path]:
    dirs = config.load().get("agents", {}).get("skill_dirs", [])
    out = {}
    for d in dirs:
        p = Path(str(d).replace("~", str(paths.REAL_HOME), 1) if str(d).startswith("~") else d)
        out[str(d)] = p
    return out


def refresh_official() -> bool:
    found = [f for sp in host.venv_site_packages(paths.VENV) if (f := sp / "colab_cli" / "SKILL.md").is_file()]
    if not found:
        return False
    dst = paths.SKILLS / "colab-operator" / "SKILL.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = found[0].read_text(encoding="utf-8")
    # Keep Google's skill verbatim; insert this machine's policy right after the frontmatter.
    if text.startswith("---"):
        end = text.index("\n---", 3) + len("\n---\n")
        text = text[:end] + LOCAL_POLICY + text[end:]
    util.write_text(dst, text)
    return True


LOCAL_POLICY = """
> **Local policy on this machine (research-compute).** The `colab` on PATH is the official CLI behind a
> guard. It differs from the text below in these ways:
> - Accounts are separate credential profiles chosen with `RCX_ACCOUNT=<alias>` (default: configured
>   default/primary; run `rcx accounts list`). For GPU jobs prefer `rcx run`: it pools compute across the
>   enabled accounts (budget-checked failover) and always stores in the primary Drive. Don't hand-switch raw
>   `colab` sessions between accounts; let rcx choose.
> - `--auth=adc`, `-c`, `colab stop --all` and `colab pay` are **disabled**. Ignore the ADC advice
>   below. If a profile is not signed in, ask the user to run `rcx auth login <account>` in their own
>   terminal.
> - `colab new`, `colab run` and runtime-creating `colab ssh` go through the budget checks (approved
>   automatically when `[approval] mode = "auto"`, or via grant/dialog when `mode = "ask"`; exit code
>   77 means not approved).
> - For experiments, prefer the `research-compute` skill (`rcx plan` / `rcx run` / `rcx sweep`). It
>   handles snapshots, scheduling, priority queues, checkpoints, Drive sync, failure classification,
>   artifact retrieval, and verified runtime release.

"""


OWNER_FILE = ".rcx-skill.json"


def _hashes(d: Path) -> dict[str, str]:
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(d.rglob("*")) if p.is_file() and p.name != OWNER_FILE}


def _copy_state(src: Path, dst: Path) -> str:
    """absent | foreign (not made by rcx) | edited (ours, changed by somebody) | outdated | current"""
    if not dst.exists():
        return "absent"
    rec = util.read_json(dst / OWNER_FILE, None)
    if not isinstance(rec, dict) or rec.get("owner") != "rcx":
        return "foreign"
    have = _hashes(dst)
    if have != rec.get("files"):
        return "edited"
    return "current" if have == _hashes(src) else "outdated"


def _install_copy(src: Path, dst: Path, label: str, name: str) -> str:
    state = _copy_state(src, dst)
    if state == "current":
        return f"ok   {label}: {name}"
    if state in ("foreign", "edited"):
        why = "already exists (not ours)" if state == "foreign" else "was edited after rcx installed it"
        return f"SKIP {label}: {dst} {why}; left untouched"
    tmp = dst.with_name(f".{name}.rcx-new")
    shutil.rmtree(tmp, ignore_errors=True)
    shutil.copytree(src, tmp)
    util.write_text(tmp / OWNER_FILE, json.dumps({"owner": "rcx", "source": str(src), "files": _hashes(src)}, indent=1))
    if state == "outdated":
        shutil.rmtree(dst)                  # verified above: exactly the files rcx wrote
    tmp.rename(dst)
    return f"{'new ' if state == 'absent' else 'upd '} {label}: {dst} (copy of {src})"


def uninstall() -> list[str]:
    """Remove the skills rcx installed (its own links, or unedited copies); nothing else."""
    out = []
    for label, tdir in targets().items():
        for name in NAMES:
            src, dst = paths.SKILLS / name, tdir / name
            if dst.is_symlink() and dst.resolve() == src.resolve():
                dst.unlink()
            elif not dst.is_symlink() and _copy_state(src, dst) in ("current", "outdated"):
                shutil.rmtree(dst)
            else:
                continue
            out.append(f"removed {label}: {name}")
    return out


def install(quiet: bool = False) -> list[str]:
    refresh_official()
    out = []
    for label, tdir in targets().items():
        if not tdir.parent.exists():
            out.append(f"skip {label}: {tdir.parent} does not exist")
            continue
        tdir.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            src = paths.SKILLS / name
            link = tdir / name
            if link.is_symlink():
                if link.resolve() == src.resolve():
                    out.append(f"ok   {label}: {name}")
                else:
                    out.append(f"SKIP {label}: {link} links elsewhere ({link.resolve()}); left untouched")
                continue
            if host.name == "windows":
                out.append(_install_copy(src, link, label, name))
                continue
            if link.exists():
                out.append(f"SKIP {label}: {link} already exists (not ours); left untouched")
                continue
            link.symlink_to(src)
            out.append(f"new  {label}: {link} -> {src}")
    if not quiet:
        print("\n".join(out))
    return out


def status() -> list[str]:
    lines = []
    for label, tdir in targets().items():
        if not tdir.parent.exists():    # that agent is not installed: `install` skips it too
            continue
        for name in NAMES:
            link = tdir / name
            ok = (link.is_symlink() and link.resolve() == (paths.SKILLS / name).resolve()) or (
                host.name == "windows" and _copy_state(paths.SKILLS / name, link) == "current")
            lines.append(f"{'ok ' if ok else 'MISSING'} {label:<26} {link}")
    return lines
