"""Agent integration layer: expose the rcx skills to every coding agent on this machine.

Canonical copies live in <install root>/skills/<name>/SKILL.md and are symlinked (never copied over,
never overwriting anything) into each agent's skill directory listed in config `[agents] skill_dirs`
(defaults: Claude Code ~/.claude/skills, Codex/open-standard ~/.agents/skills, Antigravity CLI
~/.gemini/config/skills). `colab-operator` is generated at install time from the official Colab
CLI package (Apache-2.0) with a local-policy preface; it is not stored in the repository.
"""

from __future__ import annotations

from pathlib import Path

from rcx import config, paths

NAMES = ("research-compute", "colab-operator")


def targets() -> dict[str, Path]:
    dirs = config.load().get("agents", {}).get("skill_dirs", [])
    out = {}
    for d in dirs:
        p = Path(str(d).replace("~", str(paths.REAL_HOME), 1) if str(d).startswith("~") else d)
        out[str(d)] = p
    return out


def refresh_official() -> bool:
    src = paths.VENV / "lib"
    found = list(src.glob("python3*/site-packages/colab_cli/SKILL.md"))
    if not found:
        return False
    dst = paths.SKILLS / "colab-operator" / "SKILL.md"
    dst.parent.mkdir(parents=True, exist_ok=True)
    text = found[0].read_text()
    # Keep Google's skill verbatim; insert this machine's policy right after the frontmatter.
    if text.startswith("---"):
        end = text.index("\n---", 3) + len("\n---\n")
        text = text[:end] + LOCAL_POLICY + text[end:]
    dst.write_text(text)
    return True


LOCAL_POLICY = """
> **Local policy on this machine (research-compute).** The `colab` on PATH is the official CLI behind a
> guard. It differs from the text below in these ways:
> - Accounts are separate keychain profiles chosen with `RCX_ACCOUNT=<alias>` (default: configured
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
        for name in NAMES:
            link = tdir / name
            ok = link.is_symlink() and link.resolve() == (paths.SKILLS / name).resolve()
            lines.append(f"{'ok ' if ok else 'MISSING'} {label:<26} {link}")
    return lines
