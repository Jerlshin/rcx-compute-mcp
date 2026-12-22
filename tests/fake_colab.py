#!/usr/bin/env python3
"""A fake `colab` CLI for tests: simulates Colab runtimes on the local disk.

Environment:
  FAKE_COLAB_STATE   directory for fake server state (per profile)
  RCX_VM_CONTENT     local directory that plays the VM's /content
  RCX_COLAB_PROFILE  account profile (set by rcx)
  FAKE_UNAVAILABLE   comma list of accelerators that fail to allocate
  FAKE_503           e.g. G4=99,L4=2: answer HTTP 503 (no capacity) for the first N attempts
  FAKE_RATES         e.g. "T4=1.5,L4=2.2" provider burn rates per accelerator
  FAKE_NO_DRIVE      if set, drivemount fails
  FAKE_EMAIL_<PROFILE> email reported by whoami
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

state_root = Path(os.environ["FAKE_COLAB_STATE"]) / os.environ.get("RCX_COLAB_PROFILE", "none")
state_root.mkdir(parents=True, exist_ok=True)
server_file = state_root / "server.json"
calls_file = Path(os.environ["FAKE_COLAB_STATE"]) / "calls.log"


def load():
    if server_file.exists():
        return json.loads(server_file.read_text())
    bal_env = os.environ.get(f"FAKE_BALANCE_{os.environ.get('RCX_COLAB_PROFILE', '').upper()}")
    return {"balance": float(bal_env) if bal_env is not None else 100.0, "sessions": {}}


def save(s):
    server_file.write_text(json.dumps(s))


def rates():
    out = {"NONE": 0.1, "T4": 1.5, "L4": 2.2, "A100": 9.0}
    for kv in filter(None, os.environ.get("FAKE_RATES", "").split(",")):
        k, v = kv.split("=")
        out[k.upper()] = float(v)
    return out


def copy(src, dst):
    for i in range(200):
        try:
            return shutil.copy(src, dst)
        except PermissionError:          # Windows, while the runner replaces the file; never happens on a Linux VM
            if os.name != "nt" or i == 199:
                raise
            time.sleep(0.02)


def opt(args, name):
    if name in args:
        i = args.index(name)
        return args[i + 1]
    return None


argv = sys.argv[1:]
cfg = None
if argv and argv[0] == "--config":
    cfg = Path(argv[1])
    argv = argv[2:]
with open(calls_file, "a") as f:
    f.write(json.dumps({
        "profile": os.environ.get("RCX_COLAB_PROFILE"),
        "argv": argv,
        "env": {
            k: os.environ[k]
            for k in ("COLAB_CLI_ASSIGN_RETRIES", "COLAB_CLI_RETRY_BACKOFF", "COLAB_CLI_REQUEST_TIMEOUT")
            if k in os.environ
        },
    }) + "\n")
sub, rest = (argv[0], argv[1:]) if argv else ("", [])
s = load()
local = json.loads(cfg.read_text()) if cfg and cfg.exists() else {}


def _resolve_server_key(name):
    if name in s["sessions"]:
        return name
    rec = local.get(name) if isinstance(local, dict) else None
    ep = rec.get("endpoint") if isinstance(rec, dict) else None
    if ep:
        for k, v in s["sessions"].items():
            if v.get("endpoint") == ep:
                return k
    for k, v in s["sessions"].items():
        if v.get("endpoint") == name:
            return k
    return None

if sub == "version":
    print("Version: 0.0-fake")
elif sub == "whoami":
    email = os.environ.get(f"FAKE_EMAIL_{os.environ.get('RCX_COLAB_PROFILE', '').upper()}", "nobody@example.com")
    print(f"Auth provider: oauth2\nEmail:         {email}\nAudience:      x\nExpires in:    59m\nScopes:\n  - openid")
elif sub == "usage":
    r = rates()
    rate = sum(r.get(v["acc"], 1.0) for v in s["sessions"].values())
    print(f"Current balance: {s['balance']:.2f} compute units\nUsage rate: {rate:.2f}/hr\n"
          f"Active assignments: {len(s['sessions'])}")
elif sub == "new":
    name = opt(rest, "-s")
    acc = (opt(rest, "--gpu") or opt(rest, "--tpu") or "NONE").upper()
    prof = os.environ.get("RCX_COLAB_PROFILE", "")
    # Optional fault injection for resilience tests (non-breaking; unset by default).
    if prof in filter(None, os.environ.get("FAKE_RESTRICTED", "").split(",")):
        print("[colab] HTTP 403: This account has been blocked from accessing Colab runtimes due to suspected abusive activity.",
              file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_AUTH_FAIL", "").split(",")):
        print("[colab] HTTP 401: Token expired or revoked. To authorize colab-cli, run colab whoami.", file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_429", "").split(",")):
        print("[colab] HTTP 429: Too many requests / rate limit exceeded.", file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_USAGE_LIMIT", "").split(",")):
        print("[colab] Cannot connect to GPU backend: you have exceeded usage limits on this account.", file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_AMBIGUOUS_503", "").split(",")):
        print(f"[colab] Backend returned HTTP 503 while allocating {acc}. If this is a newly entitled or "
              "first-time Colab account, open https://colab.research.google.com/ once in a browser to accept "
              "the Colab Terms of Service.", file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_503_ORPHAN_AFTER_CREATE", "").split(",")):
        ep = f"ep-orphan-{name}"
        # Simulates real google-colab-cli: server created the VM after the 30s frontend 503 cutoff,
        # so sessions.json was NEVER written (shows up as [?] in `colab sessions`).
        s["sessions"][f"server-{ep}"] = {"acc": acc, "endpoint": ep}
        save(s)
        print(f"[colab] Backend returned HTTP 503 while allocating {acc}. Otherwise, capacity for this "
              "runtime may be temporarily unavailable; wait and retry.", file=sys.stderr)
        sys.exit(1)
    if prof in filter(None, os.environ.get("FAKE_TIMEOUT_AFTER_CREATE", "").split(",")):
        ep = f"ep-{name}"
        s["sessions"][name] = {"acc": acc, "endpoint": ep}
        save(s)
        local[name] = {"name": name, "token": "t", "url": "u", "endpoint": ep, "accelerator": acc}
        cfg.write_text(json.dumps(local))
        print(f"[colab] Allocation request for {acc} timed out (ReadTimeout).", file=sys.stderr)
        sys.exit(1)
    for kv in filter(None, os.environ.get("FAKE_503", "").upper().split(",")):   # e.g. G4=99,L4=2 or PRIMARY:G4=99
        lhs, _, times = kv.partition("=")
        if ":" in lhs:
            target_prof, _, busy_acc = lhs.partition(":")
            if target_prof != prof.upper():
                continue
            counter = Path(os.environ["FAKE_COLAB_STATE"]) / f"503-{target_prof}-{busy_acc}"
        else:
            busy_acc = lhs
            counter = Path(os.environ["FAKE_COLAB_STATE"]) / f"503-{busy_acc}"
        n = int(counter.read_text()) if counter.exists() else 0
        if busy_acc in (acc, "*") and n < int(times or 10**9):
            counter.write_text(str(n + 1))
            print(f"[colab] Backend returned HTTP 503 while allocating {acc}. Otherwise, capacity for this "
                  "runtime may be temporarily unavailable; wait and retry.", file=sys.stderr)
            sys.exit(1)
    if acc in os.environ.get("FAKE_UNAVAILABLE", "").upper().split(","):
        print("[colab] 412: requested accelerator is not available", file=sys.stderr)
        sys.exit(1)
    print(f"[colab] Creating session '{name}'...")
    ep = f"ep-{name}"
    s["sessions"][name] = {"acc": acc, "endpoint": ep}
    save(s)
    local[name] = {"name": name, "token": "t", "url": "u", "endpoint": ep, "accelerator": acc}
    cfg.write_text(json.dumps(local))
elif sub == "sessions":
    names = {v["endpoint"]: k for k, v in local.items()}
    if not s["sessions"]:
        print("[colab] No active sessions found on server.")
    for n, v in s["sessions"].items():
        hw = "CPU" if v["acc"] == "NONE" else v["acc"]
        print(f"[{names.get(v['endpoint'], '?')}] {v['endpoint']} | Hardware: {hw} | Shape: Standard | Variant: GPU")
elif sub == "stop":
    target = opt(rest, "-s")
    name = _resolve_server_key(target) or target
    leak = os.environ.get("FAKE_STOP_LEAK_ONCE")
    if leak and not Path(leak).exists() and target == name:
        Path(leak).write_text("leaked")  # server keeps the runtime, local record is dropped anyway
        print("[colab] Stopping session... (server error swallowed)")
    else:
        s["sessions"].pop(name, None)
        save(s)
    local.pop(target, None)
    local.pop(name, None)
    if cfg:
        cfg.write_text(json.dumps(local))
    print(f"[colab] Stopping session '{target}'...")
elif sub in ("exec",):
    name = opt(rest, "-s")
    if _resolve_server_key(name) is None:
        print("[colab] session not found", file=sys.stderr)
        sys.exit(1)
    f = opt(rest, "-f")
    code = Path(f).read_text() if f else sys.stdin.read()
    env = dict(os.environ, RCX_FAKE_VM="1")
    if os.name == "nt":          # this machine plays a Linux VM
        env["PYTHONPATH"] = str(Path(__file__).parent / "vm_shim")
    sys.exit(subprocess.run([sys.executable, "-c", code], env=env).returncode)
elif sub == "upload":
    name = opt(rest, "-s")
    pos = [a for a in rest if a not in ("-s", name)]
    if _resolve_server_key(name) is None:
        sys.exit(1)
    Path(pos[1]).parent.mkdir(parents=True, exist_ok=True)
    copy(pos[0], pos[1])
elif sub == "download":
    name = opt(rest, "-s")
    pos = [a for a in rest if a not in ("-s", name)]
    if _resolve_server_key(name) is None or not Path(pos[0]).exists():
        print("not found", file=sys.stderr)
        sys.exit(1)
    copy(pos[0], pos[1])
elif sub == "drivemount":
    consent = os.environ.get("FAKE_DRIVE_CONSENT_FILE")
    if consent and not Path(consent).exists():
        print("\n[colab] REQUIRED: Google Drive Authorization needed.\nPlease visit:\n\n"
              "https://accounts.example.test/consent?x=1\n")
        with open(Path(consent).with_suffix(".asked"), "a") as f:
            f.write(os.environ.get("BROWSER", "default-browser") + "\n")
        sys.exit(1)
    if os.environ.get("FAKE_NO_DRIVE"):
        print("drive auth needed", file=sys.stderr)
        sys.exit(1)
    (Path(os.environ["RCX_VM_CONTENT"]) / "drive" / "MyDrive").mkdir(parents=True, exist_ok=True)
    print("Mounted at /content/drive")
elif sub == "_ccu-info":
    inel = [x for x in os.environ.get("FAKE_INELIGIBLE", "H100").split(",") if x]
    print(json.dumps({"currentBalance": s["balance"], "consumptionRateHourly": 0, "assignmentsCount":
                      len(s["sessions"]), "eligibleGpus": [g for g in ("G4", "A100", "L4", "T4") if g not in inel],
                      "ineligibleGpus": inel, "eligibleTpus": ["V6E1", "V5E1"]}))
elif sub == "logout":
    print("signed out")
else:
    print(f"fake colab: unsupported {sub}", file=sys.stderr)
    sys.exit(2)
