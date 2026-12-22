"""The `colab` command on PATH: the official Google Colab CLI behind a policy guard.

Agents keep using the official CLI and its colab-operator skill unchanged.
This wrapper adds only what a shared, two-account machine needs:

  * account selection: RCX_ACCOUNT=<name> (default: the configured default,
    i.e. primary). Each account has its own keychain slot and sessions file;
  * provisioning (`new`, `run`, and `ssh` when it would create a runtime) needs
    approval (dialog / grant / terminal) and passes budget policy first;
  * `pay` is refused (rcx never buys compute units) and so is `--auth adc` /
    `-c` (they would bypass account isolation); `update --install` is routed
    to `rcx self-update`;
  * `--config PATH` from agents is honoured but remapped into the account's
    profile directory so every session stays visible to the reaper.
Everything else is passed through untouched (exec on POSIX; a waited child with the same exit code on Windows).
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from typing import NoReturn
import time
from pathlib import Path

from rcx import paths
from rcx.platform import host

PROVISIONING = {"new", "run"}
VALUE_GLOBALS = {"--auth", "-c", "--client-oauth-config", "--config"}


def _die(msg: str, code: int = 2) -> NoReturn:
    print(f"colab (research-compute guard): {msg}", file=sys.stderr)
    sys.exit(code)


def split_globals(argv: list[str]) -> tuple[dict, list[str], str | None, list[str]]:
    """Return (globals dict, raw global tokens, subcommand, rest)."""
    g: dict = {}
    raw: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if not a.startswith("-"):
            return g, raw, a, argv[i + 1:]
        key, eq, val = a.partition("=")
        if key in VALUE_GLOBALS:
            if not eq:
                if i + 1 >= len(argv):
                    _die(f"{key} needs a value")
                val = argv[i + 1]
                i += 1
            g[key] = val
        else:
            raw.append(a)
        i += 1
    return g, raw, None, []


def _opt(rest: list[str], *names: str) -> str | None:
    for i, a in enumerate(rest):
        if a == "--":
            break
        for n in names:
            if a == n and i + 1 < len(rest):
                return rest[i + 1]
            if a.startswith(n + "="):
                return a.split("=", 1)[1]
    return None


def _sessions_in(path: Path) -> set[str]:
    try:
        return set(json.loads(path.read_text(encoding="utf-8")).keys())
    except (OSError, json.JSONDecodeError):
        return set()


def main(argv: list[str] | None = None) -> int:
    paths.pin_real_home()
    argv = list(sys.argv[1:] if argv is None else argv)
    from rcx import config

    account = os.environ.get("RCX_ACCOUNT") or config.default_account()
    all_accts = config.accounts(include_disabled=True)
    if account not in all_accts:
        _die(f"unknown RCX_ACCOUNT {account!r}; configured: {', '.join(all_accts)}")
    acct_obj = all_accts[account]
    g, raw_globals, sub, rest = split_globals(argv)
    if not acct_obj.enabled and sub not in ("stop", "sessions", "status", "logout", "version", "help", "--help", "-h"):
        _die(f"account {account!r} is disabled in config.toml; enable it with `rcx accounts enable {account}`")

    if g.get("--auth", "oauth2").lower() != "oauth2":
        enabled_list = "|".join(config.enabled_accounts()) or "primary"
        _die("--auth adc is disabled here: Application Default Credentials would bypass per-account "
             f"isolation. Accounts are selected with RCX_ACCOUNT=<alias> ({enabled_list}).")
    if "-c" in g or "--client-oauth-config" in g:
        _die("-c/--client-oauth-config is disabled; the bundled official OAuth client is used.")
    if sub == "pay":
        _die("`colab pay` is disabled: research-compute never purchases compute units or upgrades. "
             "Open https://colab.research.google.com/signup yourself if you decide to.")
    if sub == "update" and "--install" in rest:
        _die("upgrade with `rcx self-update` (keeps the account-isolation backend installed).")
    if sub == "stop" and "--all" in rest:
        _die("`colab stop --all` is disabled: it would also stop runtimes rcx does not own (e.g. your "
             "browser notebooks). Stop sessions one at a time: colab stop -s NAME_OR_ENDPOINT.")
    if sub == "logout":
        print(f"colab: signing out research-compute account '{account}' only.", file=sys.stderr)

    profile = paths.profile_dir(account)
    if "--config" in g:
        h = hashlib.sha256(str(Path(g["--config"]).expanduser().resolve()).encode()).hexdigest()[:10]
        cfg = profile / f"agent-{h}.json"
    else:
        cfg = paths.sessions_file(account)

    from rcx.colabcli import colab_env

    env = colab_env(account)
    cmd = [str(paths.COLAB_BIN), "--config", str(cfg), *raw_globals]
    if sub:
        cmd += [sub, *rest]

    session = _opt(rest, "-s", "--session")
    creates = sub in PROVISIONING
    if sub == "ssh" and "--" not in rest:
        known = set()
        for f in [profile / "sessions.json", *profile.glob("agent-*.json")]:
            known |= _sessions_in(f)
        creates = (session is None and not known) or (session is not None and session not in known)
    if sub in PROVISIONING and ("-h" in rest or "--help" in rest):
        creates = False

    from rcx.colabcli import NO_AUTH_COMMANDS, signed_in

    if sub and sub not in NO_AUTH_COMMANDS and not signed_in(account) and not sys.stdin.isatty():
        _die(f"account '{account}' is not signed in. The human must run `rcx auth login {account}` "
             "in a terminal (agents cannot complete Google sign-in).", 4)
    if not creates:
        return host.exec_replace(cmd, env)

    # ---- provisioning path: verify identity, check budget, obtain approval ----
    from rcx import accounts, approval, budget, ledger

    accounts.require_verified(account, live=True)
    gpu, tpu = _opt(rest, "--gpu"), _opt(rest, "--tpu")
    accel = (tpu or gpu or "CPU").upper()
    b = config.effective_budget(account)
    hours = min(float(b["max_job_hours"]), float(b.get("raw_colab_max_hours", 2.0)))
    chk, est, rate = budget.check_job(account, accel, hours)
    if not chk.ok:
        _die("budget policy refused this runtime:\n  " + "\n  ".join(chk.violations + chk.facts), 3)
    what = {"new": "a new runtime", "run": "a one-shot runtime for a script", "ssh": "a runtime via ssh"}[sub]
    summary = (f"An agent/terminal requests {what} with the raw Colab CLI.\n"
               f"  account: {account} ({config.account(account).email})\n"
               f"  accelerator: {accel}{' (high-mem)' if '--high-mem' in rest else ''}\n"
               f"  command: colab {sub} {' '.join(rest)[:200]}\n"
               f"  rate: {rate.cu_per_hour:.2f} CU/h [{rate.source}]\n"
               f"  {chk.facts[-1] if chk.facts else ''}\n"
               f"The reaper stops it after {b['idle_stop_minutes']} idle minutes; "
               f"worst case over {hours:g} h ≈ {est:.1f} CU [estimate].")
    approval.obtain(approval.Request("raw-colab", account, summary, accelerator=accel, est_cu=est,
                                     max_hours=hours))
    from rcx import util

    before_names = _sessions_in(cfg)
    lock = util.provision_lock(account)
    lock.__enter__()  # same per-account lock as the job engine: re-check fresh numbers, then allocate
    try:
        try:
            u0 = budget.balance(account, max_age_s=0)
        except Exception as e:
            _die(f"cannot read the provider balance for {account}: {e}", 3)
        chk2, _, _ = budget.check_job(account, accel, hours, usage=u0)
        if not chk2.ok:
            _die("budget policy refused this runtime at allocation time:\n  " + "\n  ".join(chk2.violations), 3)
        t_start = time.time()
        if sub == "new":
            res = subprocess.run(cmd, env=env)  # returns once the runtime is allocated
        else:
            lock.__exit__(None, None, None)  # `run`/`ssh` hold the runtime for a long time
            lock = None
            res = subprocess.run(cmd, env=env)
    finally:
        if lock is not None:
            lock.__exit__(None, None, None)
    after_names = _sessions_in(cfg)
    created = sorted(after_names - before_names) or ([session] if session else [])
    if sub == "run" and "--keep" not in rest:
        name = session or f"colab-run-{int(t_start)}"
        ledger.runtime_started(account, name, accel, None, "wrapper-run", rate=rate.cu_per_hour,
                               rate_source=rate.source, created=t_start)
        ledger.runtime_stopped(account, name)
        ledger.event("wrapper", f"colab run finished (exit {res.returncode})", account=account,
                     data={"argv": rest[:20], "seconds": time.time() - t_start})
        return res.returncode
    if res.returncode == 0 and created:
        rate_val, rate_src = rate.cu_per_hour, rate.source
        from rcx import colabcli

        try:
            u1 = colabcli.usage(account)
            ledger.record_usage(account, u1.balance, u1.rate_hourly, u1.assignments)
            if u0 and u1.assignments == u0.assignments + 1 and u1.rate_hourly > u0.rate_hourly:
                rate_val = u1.rate_hourly - u0.rate_hourly
                rate_src = "observed (provider burn-rate delta)"
                ledger.record_rate(account, accel, "high" if "--high-mem" in rest else "std", rate_val,
                                   "provider burn-rate delta")
        except Exception:
            pass
        for name in created:
            ep = colabcli.session_endpoint(account, name, cfg)
            ledger.runtime_started(account, name, accel, None, "wrapper", rate=rate_val, rate_source=rate_src,
                                   endpoint=ep)
            ledger.event("wrapper", f"runtime {name} created via raw colab", account=account)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())
