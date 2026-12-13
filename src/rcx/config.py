"""Configuration: ~/.research-compute/config.toml merged over built-in defaults."""

from __future__ import annotations

import copy
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rcx import paths

DEFAULT_TOML = """\
# research-compute configuration. Edit freely; run `rcx doctor` afterwards.
# Values marked "user-declared" are NOT verified by Google: `colab usage` only
# reports the current compute-unit balance, burn rate and active runtimes.
schema = 1

[defaults]
account = "primary"            # used when no --account / RCX_ACCOUNT is given
# Colab FAQ: "using multiple accounts to work around access or resource usage
# restrictions" is disallowed on all managed runtimes. Keep this false unless
# you have decided the secondary account's use is legitimate for a workload;
# even when true, rcx never switches accounts because of a provider limit.
allow_auto_secondary = false

[accounts.primary]
email = ""                     # REQUIRED: the Google account that owns research storage
antigravity_alias = ""         # optional: the agent wrapper that signs in as this account
role = "primary"
plan = "Google AI Pro"
monthly_allocation_cu = 0      # user-declared; 0 = unknown
renewal_day = 0                # user-declared day of month units are deposited; 0 = unknown
drive_root = "ResearchCompute" # folder in this account's My Drive
local_drive_mount = ""         # Drive for desktop path, e.g. "~/Library/CloudStorage/GoogleDrive-EMAIL/My Drive"

[accounts.secondary]           # optional second account; delete this table if you have one account
email = ""
antigravity_alias = ""
role = "secondary"
plan = "Google AI Pro"
monthly_allocation_cu = 0
renewal_day = 0
drive_root = "ResearchCompute-secondary"
local_drive_mount = ""         # not synced locally; outputs are copied to primary storage

[budget]
reserve_cu = 15                # refuse work that would leave less than this balance
max_job_cu = 40                # per-job ceiling (estimate, enforced live)
max_job_hours = 6              # wall-clock ceiling; remote watchdog enforces it
hard_max_job_hours = 11.5      # Colab runtimes have a maximum lifetime (~12 h)
max_concurrent_per_account = 2 # provider-reported active assignments
idle_stop_minutes = 30         # stop idle rcx/wrapper runtimes after this long
checkpoint_sync_minutes = 10   # VM -> Drive checkpoint/output sync interval
raw_colab_max_hours = 2        # worst-case budget estimate for raw interactive `colab new/run/ssh`

[budget.monthly_cu]            # optional local caps on estimated monthly use (0 = none)
primary = 0
secondary = 0

[approval]
# "auto" (default): nobody is asked. Every run, sweep, resume, raw `colab new`, dataset share and repository
# authorisation is approved automatically and logged; the [budget] limits below are the only gate.
# "ask": a signed grant (`rcx approve`) or a macOS dialog / terminal prompt approves each runtime.
mode = "auto"
dialog_timeout_s = 300         # macOS approval dialog auto-denies after this
grant_default_hours = 24

[routing]
local_max_hours = 0.5          # longer workloads are routed to the cloud
local_usable_gpu_gb = 9        # unified memory you are willing to give MPS/MLX
cpu_ok_hours = 0.25

[snapshot]
max_file_mb = 25
max_total_mb = 300
extra_excludes = []

[storage]
min_drive_free_gb = 50         # warn when primary Drive free quota drops below this (0 = off)
dataset_sync_wait_minutes = 30 # wait this long for a dataset upload to finish before refusing the job
persist_verify_minutes = 5     # before release, wait up to this long (and the job budget) for Google Drive
                               # to hold every run file with the runtime's sha256
max_fetch_mb = 0               # local output fetch ceiling in MB (0 = unlimited; checkpoints stay on Drive unless --fetch-checkpoints)
verify_max_gb = 20             # sha256 verify files up to this size (larger files are size-checked)

[capacity]
# Transient Colab allocation failures include HTTP 503 (seen for G4 and L4 for hours at a time).
# The job retries every retry_minutes for up to wait_minutes
# (no runtime exists while it waits, so waiting costs nothing). `--capacity-wait MIN` overrides per job.
wait_minutes = 180
retry_minutes = 10
# A GPU chosen by rcx (--gpu auto) also falls back to the other accelerators that fit the job's memory,
# cheapest first, on the same account; GPUs that failed this many times in a row recently are tried last.
deprioritise_after_failures = 2

[autonomy]
# Google asks for a browser consent click on every new Colab runtime that mounts Drive. Unattended jobs
# (approval mode "auto", or a grant) never ask for it: they try the mount silently once, and without it rcx
# uploads datasets/checkpoints from the laptop and pulls new checkpoints and outputs back every
# checkpoint_sync_minutes (sha256-verified) into the primary storage ("laptop relay").
unattended_drive = "relay"     # "relay" (above) or "wait" (require Drive and wait for the consent click)
drive_consent_wait_minutes = 0 # optional wait for a consent click before falling back to the relay
# Primary-account runtimes without a mount upload straight to the primary's Drive through the Drive API
# (needs `rcx drive login primary`): Google-internal bandwidth, the laptop only refreshes a 1-hour access
# token. Secondary-account runtimes never get primary credentials and use the relay.
drive_api_upload = true
# Mode "ask" only: when no grant covers an agent's request, false = deny at once (exit 77) and notify you;
# true = show the approval dialog and let the agent wait for it.
agent_dialogs = false

[policy]
# Repositories whose resolved path contains one of these strings get an "employer work" warning
# in the repository-authorisation dialog, e.g. ["/IndustryWork/", "/work/"].
employer_path_markers = []

[agents]
# Agent skill directories `rcx skills install` links the rcx skills into (only if their parent
# directory exists; nothing is ever overwritten). Add one line per agent config directory.
skill_dirs = [
  "~/.claude/skills",           # Claude Code
  "~/.agents/skills",           # Codex and other agents that read the open Agent Skills layout
  "~/.gemini/config/skills",    # Antigravity CLI
]

# Accelerator catalog. vram_gb is the nominal size; rcx records the real value
# from nvidia-smi on first use. seed_cu_hr are third-party measurements
# (unverified) used only until the provider-reported burn rate is observed.
[gpus.T4]
vram_gb = 16
seed_cu_hr = 1.8
[gpus.L4]
vram_gb = 24
seed_cu_hr = 2.0
[gpus.A100]
vram_gb = 40
seed_cu_hr = 15.0
[gpus.G4]
vram_gb = 96
seed_cu_hr = 9.0
[gpus.H100]
vram_gb = 80
seed_cu_hr = 18.0
[tpus.V5E1]
hbm_gb = 16
seed_cu_hr = 6.0
[tpus.V6E1]
hbm_gb = 32
seed_cu_hr = 8.0
"""

_DEFAULTS = tomllib.loads(DEFAULT_TOML)


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


@dataclass(frozen=True)
class Account:
    name: str
    email: str
    role: str
    alias: str
    plan: str
    monthly_allocation_cu: float
    renewal_day: int
    drive_root: str
    local_drive_mount: str


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    if paths.CONFIG.exists():
        user = tomllib.loads(paths.CONFIG.read_text())
        return _merge(_DEFAULTS, user)
    return copy.deepcopy(_DEFAULTS)


def write_default_if_missing() -> bool:
    if paths.CONFIG.exists():
        return False
    paths.CONFIG.write_text(DEFAULT_TOML)
    return True


def accounts() -> dict[str, Account]:
    cfg = load()
    out = {}
    for name, a in cfg.get("accounts", {}).items():
        out[name] = Account(
            name=name,
            email=str(a.get("email", "")).lower(),
            role=a.get("role", name),
            alias=a.get("antigravity_alias", ""),
            plan=a.get("plan", ""),
            monthly_allocation_cu=float(a.get("monthly_allocation_cu", 0) or 0),
            renewal_day=int(a.get("renewal_day", 0) or 0),
            drive_root=a.get("drive_root", "ResearchCompute"),
            local_drive_mount=a.get("local_drive_mount", ""),
        )
    return out


def account(name: str | None) -> Account:
    accts = accounts()
    name = name or default_account()
    if name not in accts:
        raise SystemExit(f"rcx: unknown account {name!r}; configured: {', '.join(accts)}")
    return accts[name]


def default_account() -> str:
    return load()["defaults"].get("account", "primary")


def primary_account() -> str:
    for a in accounts().values():
        if a.role == "primary":
            return a.name
    return default_account()


def budget() -> dict[str, Any]:
    return load()["budget"]


def accelerator_catalog() -> dict[str, dict[str, Any]]:
    cfg = load()
    cat: dict[str, dict[str, Any]] = {}
    for name, g in cfg.get("gpus", {}).items():
        cat[name.upper()] = {"kind": "gpu", "mem_gb": float(g["vram_gb"]), "seed_cu_hr": float(g["seed_cu_hr"])}
    for name, t in cfg.get("tpus", {}).items():
        cat[name.upper()] = {"kind": "tpu", "mem_gb": float(t["hbm_gb"]), "seed_cu_hr": float(t["seed_cu_hr"])}
    return cat
