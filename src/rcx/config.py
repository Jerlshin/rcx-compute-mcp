"""Configuration: ~/.research-compute/config.toml merged over built-in defaults.

Supports schema v1 (legacy primary/secondary configs) and schema v2 (arbitrary N-account
registry, scheduling policy, resilience settings, and per-account resource constraints).
"""

from __future__ import annotations

import copy
import re
import tomllib
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from rcx import paths

SCHEMA_VERSION = 2
VALID_ALIAS_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
RESERVED_ALIASES = frozenset({"all", "local", "auto", "none", "cpu", "mps", "mlx", "cuda", "default"})
VALID_ROLES = frozenset({"primary", "secondary"})
VALID_SCHEDULING_MODES = frozenset({
    "explicit",
    "primary_preference",
    "lowest_cost",
    "earliest_available",
    "load_aware",
    "authorized_multi_account",
})
VALID_FAIRNESS_POLICIES = frozenset({"fifo", "priority", "round_robin", "fair_share"})


class ConfigError(ValueError):
    """Raised when configuration violates an RCX registry or policy invariant."""


DEFAULT_TOML = """\
# research-compute configuration. Edit freely; run `rcx doctor` or `rcx config validate` afterwards.
# Values marked "user-declared" are NOT verified by Google: `colab usage` only
# reports the current compute-unit balance, burn rate and active runtimes.
# Supports 1, 2, 3, 4 or any number of accounts with arbitrary lowercase aliases
# ([accounts.<alias>]). Exactly one enabled account must have role = "primary"
# to serve as the authoritative Google Drive storage account.
schema = 2

[defaults]
account = "primary"            # preferred account alias when --account / RCX_ACCOUNT is omitted
# Legacy: `allow_auto_secondary` in this table is an alias of [scheduling] allow_account_failover, the
# canonical cross-account failover switch. It is still honoured: an explicit false in either key disables
# failover (false wins). Prefer setting only [scheduling] allow_account_failover.

[scheduling]
# Scheduling modes:
#   primary_preference       (default) prefer primary first, seamlessly fail over to other enabled accounts if busy/unavailable
#   explicit                 strictly pin to --account (or defaults.account) with no cross-account failover
#   lowest_cost              pick the authorized account with lowest estimated CU cost
#   earliest_available       prefer authorized accounts with open slots and healthy availability
#   load_aware               spread independent jobs across authorized accounts by load & fairness
#   authorized_multi_account balanced multi-account pool placement across all authorized accounts
mode = "primary_preference"
# Enable automatic multi-account scheduling and cross-account failover across all enabled accounts
# when a runtime returns HTTP 503, usage/quota/concurrency/rate errors, or is out of CU.
# allow_account_failover is THE cross-account failover switch: set it to false to strictly stay on a single
# account without switching (a legacy [defaults] allow_auto_secondary = false has the same effect).
allow_multi_account = true
allow_account_failover = true
authorized_accounts = []       # optional allowlist of account aliases for multi-account modes ([] = all enabled)
global_max_concurrent = 0      # global concurrent cloud jobs cap across all accounts (0 = sum of account limits)
fairness = "round_robin"       # fifo | priority | round_robin | fair_share
queue_poll_seconds = 10

[accounts.primary]
email = ""                     # REQUIRED: the Google account that owns authoritative research storage
role = "primary"               # exactly one enabled account must have role = "primary"
enabled = true
provider = "colab"
priority = 10                  # lower number = higher scheduling preference on ties
antigravity_alias = ""         # optional: the agent wrapper that signs in as this account
plan = "Google AI Pro"
monthly_allocation_cu = 0      # user-declared; 0 = unknown
renewal_day = 0                # user-declared day of month units are deposited; 0 = unknown
drive_root = "ResearchCompute" # folder in this account's My Drive
local_drive_mount = ""         # Drive for desktop path, e.g. "~/Library/CloudStorage/GoogleDrive-EMAIL/My Drive"
quota_project = ""             # optional GCP quota project ID with colaboratory.googleapis.com enabled (free, no billing needed)
tags = []                      # optional labels, e.g. ["storage", "default"]

[accounts.secondary]           # optional additional account; delete this table or add [accounts.compute_02], etc.
email = ""
role = "secondary"
enabled = true
provider = "colab"
priority = 100
antigravity_alias = ""
plan = "Google AI Pro"
monthly_allocation_cu = 0
renewal_day = 0
drive_root = "ResearchCompute-secondary"
local_drive_mount = ""         # not synced locally; outputs are archived to primary storage
quota_project = ""             # optional GCP quota project ID with colaboratory.googleapis.com enabled
tags = []

[budget]
reserve_cu = 15                # refuse work that would leave less than this balance
max_job_cu = 40                # per-job ceiling (estimate, enforced live)
max_job_hours = 6              # wall-clock ceiling; remote watchdog enforces it
hard_max_job_hours = 11.5      # Colab runtimes have a maximum lifetime (~12 h)
max_concurrent_per_account = 2 # provider-reported active assignments + in-flight reservations
idle_stop_minutes = 30         # stop idle rcx/wrapper runtimes after this long
checkpoint_sync_minutes = 10   # VM -> Drive checkpoint/output sync interval
raw_colab_max_hours = 2        # worst-case budget estimate for raw interactive `colab new/run/ssh`

[budget.monthly_cu]            # optional local caps on estimated monthly use per account alias (0 = none)

[approval]
# "auto" (default): nobody is asked. Every run, sweep, resume, raw `colab new`, dataset share and repository
# authorisation is approved automatically and logged; the [budget] limits below are the only gate.
# "ask": a signed grant (`rcx approve`) or a native dialog / terminal prompt approves each runtime.
mode = "auto"
dialog_timeout_s = 300         # approval dialog auto-denies after this
grant_default_hours = 24

[routing]
local_max_hours = 0.5          # longer workloads are routed to the cloud
local_usable_gpu_gb = 9        # unified memory you are willing to give MPS/MLX (Apple Silicon)
local_cuda_gb = 0              # VRAM local CUDA jobs may plan with (0 = what the NVIDIA GPU has, minus 1 GB)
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
transfer_workers = 4           # files `rcx data add` / `restore` move at the same time (1-32); more is not faster on a poor link
verify_max_gb = 20             # sha256 verify files up to this size (larger files are size-checked)

[capacity]
# Transient Colab allocation failures include HTTP 503 (seen for G4 and L4 for hours at a time).
# The job retries with exponential backoff + jitter up to wait_minutes
# (no runtime exists while it waits, so waiting costs nothing). `--capacity-wait MIN` overrides per job.
wait_minutes = 180
retry_minutes = 10
# Prefer the official Colab Public API (colaboratory.googleapis.com LRO with up to 200s wait)
# whenever an account has `quota_project` configured, falling back to legacy /tun/m/assign if denied.
use_public_api = true
# When requesting a dual-shape GPU (e.g. A100) without --high-mem and SHAPE_STANDARD returns
# NO_RUNTIMES on the Public API, also try SHAPE_HIGHMEM on the same account (still gated by budget).
allow_high_mem_fallback = true
# A GPU chosen by rcx (--gpu auto) also falls back to the other accelerators that fit the job's memory,
# cheapest first, on the same account; GPUs that failed this many times in a row recently are tried last.
deprioritise_after_failures = 2

[resilience]
base_backoff_seconds = 30          # initial backoff on transient failure (bounded by retry_minutes)
max_backoff_seconds = 180          # cap on exponential backoff delay between capacity rounds
jitter_fraction = 0.25             # +/- random jitter fraction on retry sleep
circuit_breaker_threshold = 3      # consecutive failures before opening per-(account, accelerator) breaker
circuit_breaker_cooldown_seconds = 1800
transient_circuit_breaker_cooldown_seconds = 300  # shorter cooldown for transient HTTP 503 capacity scarcity
rate_limit_cooldown_seconds = 600  # cooldown after HTTP 429 rate-limit response
availability_cache_ttl_seconds = 300
ambiguous_503_max_retries = 3      # cap retries on ambiguous HTTP 503 when account has never succeeded
assign_retries = 2                 # in-process COLAB_CLI_ASSIGN_RETRIES on same notebook hash (when no fallbacks)
assign_retry_backoff_seconds = 5   # COLAB_CLI_RETRY_BACKOFF between same-nbh retries
assign_request_timeout_seconds = 120  # COLAB_CLI_REQUEST_TIMEOUT for slow /tun/m/assign responses
probe_max_workers = 4              # bounded parallelism for non-allocating account health probes
probe_timeout_seconds = 30
reservation_ttl_seconds = 1800     # stale un-provisioned reservation expiry for crash recovery

[autonomy]
# Google asks for a browser consent click on every new Colab runtime that mounts Drive. Unattended jobs
# (approval mode "auto", or a grant) never ask for it: they try the mount silently once, and without it rcx
# uploads datasets/checkpoints from the laptop and pulls new checkpoints and outputs back every
# checkpoint_sync_minutes (sha256-verified) into the primary storage ("laptop relay").
unattended_drive = "relay"     # "relay" (above) or "wait" (require Drive and wait for the consent click)
drive_consent_wait_minutes = 0 # optional wait for a consent click before falling back to the relay
# Runtimes without a mount upload straight to the primary's Drive through the Drive API (needs
# `rcx drive login <primary>`): Google-internal bandwidth, the laptop only refreshes a 1-hour access token
# (refresh token and client secret never leave the OS credential store).
drive_api_upload = true
# One storage, many compute accounts: runtimes of EVERY enabled account (not only the primary's) get the
# primary's short-lived Drive token, so checkpoints, outputs, datasets, resume and the HF cache all live in
# the primary Drive whichever account's GPU ran the job. Non-primary runtimes never mount their own Drive.
# false = legacy isolation: non-primary runtimes get no primary token and fall back to the laptop relay.
drive_api_all_accounts = true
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
            out[k] = copy.deepcopy(v)
    return out


def _merge_config(base: dict, user: dict) -> dict:
    """Merge user config over defaults WITHOUT re-injecting phantom example accounts."""
    out = _merge(base, user)
    if "accounts" in user and isinstance(user["accounts"], dict):
        # User explicitly defined [accounts.*]: never inject phantom primary/secondary tables from defaults.
        out["accounts"] = copy.deepcopy(user["accounts"])
    if isinstance(user.get("budget"), dict) and "monthly_cu" in user["budget"]:
        out["budget"]["monthly_cu"] = copy.deepcopy(user["budget"]["monthly_cu"])
    elif "accounts" in user:
        out["budget"]["monthly_cu"] = {}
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
    enabled: bool = True
    provider: str = "colab"
    priority: int = 100
    max_concurrent: int | None = None
    reserve_cu: float | None = None
    max_job_cu: float | None = None
    max_job_hours: float | None = None
    monthly_cu_cap: float | None = None
    allowed_accelerators: tuple[str, ...] = ()
    denied_accelerators: tuple[str, ...] = ()
    tags: tuple[str, ...] = ()
    notes: str = ""
    quota_project: str = ""

    @property
    def is_primary(self) -> bool:
        return self.role == "primary"

    @property
    def is_secondary(self) -> bool:
        return self.role == "secondary"


@lru_cache(maxsize=1)
def load() -> dict[str, Any]:
    if paths.CONFIG.exists():
        user = tomllib.loads(paths.CONFIG.read_text(encoding="utf-8"))
        return _merge_config(_DEFAULTS, user)
    return copy.deepcopy(_DEFAULTS)


def reload() -> dict[str, Any]:
    """Clear the cached configuration and reload from disk."""
    load.cache_clear()
    return load()


def raw_user_config() -> dict[str, Any]:
    """Return the unmerged user config.toml dict (or empty dict if absent)."""
    if paths.CONFIG.exists():
        return tomllib.loads(paths.CONFIG.read_text(encoding="utf-8"))
    return {}


def write_default_if_missing() -> bool:
    if paths.CONFIG.exists():
        return False
    paths.CONFIG.write_text(DEFAULT_TOML, encoding="utf-8")
    reload()
    return True


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    return float(val)


def _opt_int(val: Any) -> int | None:
    if val is None or val == "":
        return None
    return int(val)


def _str_tuple(val: Any, *, upper: bool = False) -> tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        items = [x.strip() for x in val.split(",") if x.strip()]
    else:
        items = [str(x).strip() for x in val if str(x).strip()]
    return tuple(x.upper() if upper else x for x in items)


def accounts(*, include_disabled: bool = True) -> dict[str, Account]:
    """Return configured accounts as Account objects (ordered by config declaration)."""
    cfg = load()
    raw_accounts = cfg.get("accounts", {})
    explicit_primaries = {
        n for n, a in raw_accounts.items()
        if isinstance(a, dict) and str(a.get("role", "")).strip().lower() == "primary"
    }
    monthly_caps = (cfg.get("budget") or {}).get("monthly_cu") or {}
    out: dict[str, Account] = {}
    for name, a in raw_accounts.items():
        if not isinstance(a, dict):
            continue
        raw_role = str(a.get("role") or "").strip().lower()
        if not raw_role:
            # Backwards compatibility for legacy v1 configs that omitted role on [accounts.primary].
            raw_role = "primary" if (name == "primary" and not explicit_primaries) else "secondary"
        default_drive = "ResearchCompute" if raw_role == "primary" else f"ResearchCompute-{name}"
        default_prio = 10 if raw_role == "primary" else 100
        enabled = bool(a.get("enabled", True))
        if not include_disabled and not enabled:
            continue
        mcap = _opt_float(a.get("monthly_cu_cap"))
        if mcap is None and name in monthly_caps and monthly_caps[name]:
            mcap = float(monthly_caps[name])
        out[name] = Account(
            name=name,
            email=str(a.get("email", "")).strip().lower(),
            role=raw_role,
            alias=str(a.get("antigravity_alias", a.get("alias", "")) or ""),
            plan=str(a.get("plan", "") or ""),
            monthly_allocation_cu=float(a.get("monthly_allocation_cu", 0) or 0),
            renewal_day=int(a.get("renewal_day", 0) or 0),
            drive_root=str(a.get("drive_root", default_drive) or default_drive),
            local_drive_mount=str(a.get("local_drive_mount", "") or ""),
            enabled=enabled,
            provider=str(a.get("provider", "colab") or "colab").strip().lower(),
            priority=int(a.get("priority", default_prio) if a.get("priority") is not None else default_prio),
            max_concurrent=_opt_int(a.get("max_concurrent")),
            reserve_cu=_opt_float(a.get("reserve_cu")),
            max_job_cu=_opt_float(a.get("max_job_cu")),
            max_job_hours=_opt_float(a.get("max_job_hours")),
            monthly_cu_cap=mcap,
            allowed_accelerators=_str_tuple(a.get("allowed_accelerators"), upper=True),
            denied_accelerators=_str_tuple(a.get("denied_accelerators"), upper=True),
            tags=_str_tuple(a.get("tags")),
            notes=str(a.get("notes", "") or ""),
            quota_project=str(a.get("quota_project", "") or "").strip(),
        )
    return out


def enabled_accounts() -> dict[str, Account]:
    """Return only enabled configured accounts."""
    return accounts(include_disabled=False)


def secondary_accounts(*, include_disabled: bool = False) -> dict[str, Account]:
    """Return configured secondary compute accounts."""
    return {n: a for n, a in accounts(include_disabled=include_disabled).items() if a.role == "secondary"}


def account(name: str | None, *, require_enabled: bool = False) -> Account:
    accts = accounts(include_disabled=True)
    resolved = name or default_account()
    if resolved not in accts:
        raise SystemExit(f"rcx: unknown account {resolved!r}; configured: {', '.join(accts) or '(none)'}")
    acct = accts[resolved]
    if require_enabled and not acct.enabled:
        raise SystemExit(f"rcx: account {resolved!r} is disabled; enable it with `rcx accounts enable {resolved}`")
    return acct


def primary_account() -> str:
    """Return the single enabled account with role = 'primary' (never inferred from account name alone)."""
    accts = accounts(include_disabled=True)
    primaries = [a for a in accts.values() if a.role == "primary"]
    if not primaries:
        raise ConfigError(
            "no account with role = 'primary' is configured; exactly one enabled primary storage account is required"
        )
    if len(primaries) > 1:
        names = ", ".join(a.name for a in primaries)
        raise ConfigError(
            f"multiple accounts declare role = 'primary' ({names}); exactly one primary storage account is allowed"
        )
    if not primaries[0].enabled:
        raise ConfigError(
            f"primary storage account {primaries[0].name!r} is disabled; the designated primary account must be enabled"
        )
    return primaries[0].name


def default_account() -> str:
    cfg = load()
    accts = accounts(include_disabled=True)
    configured = (cfg.get("defaults") or {}).get("account")
    if configured and configured in accts:
        return str(configured)
    # If user renamed the primary account and left [defaults].account unset, use the primary account.
    try:
        return primary_account()
    except ConfigError:
        if configured:
            return str(configured)
        return next(iter(accts), "primary")


def budget() -> dict[str, Any]:
    return load()["budget"]


def effective_budget(account_name: str) -> dict[str, Any]:
    """Budget policy for a specific account, merging global [budget] with per-account overrides."""
    b = dict(budget())
    acct = account(account_name)
    if acct.reserve_cu is not None:
        b["reserve_cu"] = acct.reserve_cu
    if acct.max_job_cu is not None:
        b["max_job_cu"] = acct.max_job_cu
    if acct.max_job_hours is not None:
        b["max_job_hours"] = min(acct.max_job_hours, float(b["hard_max_job_hours"]))
    if acct.max_concurrent is not None:
        b["max_concurrent_per_account"] = acct.max_concurrent
    monthly_caps = dict(b.get("monthly_cu") or {})
    if acct.monthly_cu_cap is not None:
        monthly_caps[account_name] = acct.monthly_cu_cap
    b["monthly_cu"] = monthly_caps
    b["account_monthly_cap"] = float(monthly_caps.get(account_name, 0) or 0)
    return b


def scheduling() -> dict[str, Any]:
    return dict(load().get("scheduling") or {})


def storage_account() -> str:
    """The one account whose Google Drive holds every durable byte (datasets, checkpoints, outputs, HF cache),
    whichever account's runtime does the compute: the primary."""
    return primary_account()


def shared_primary_storage() -> bool:
    """True when runtimes of non-primary accounts may write straight to the primary Drive (Drive API with the
    primary's short-lived access token) instead of falling back to the slow laptop relay."""
    a = load().get("autonomy") or {}
    return bool(a.get("drive_api_upload", True)) and bool(a.get("drive_api_all_accounts", True))


def allow_account_failover() -> bool:
    """True when rcx may seamlessly fail over across enabled accounts on capacity/usage errors.

    The single source of truth for the cross-account failover switch. `[scheduling] allow_account_failover`
    is the canonical key; the legacy `[defaults] allow_auto_secondary` is honoured as an alias. Failover is
    off when either key is explicitly false (false wins), on otherwise.
    """
    if not bool(scheduling().get("allow_account_failover", True)):
        return False
    legacy = (load().get("defaults") or {}).get("allow_auto_secondary")
    return legacy is None or bool(legacy)


def resilience() -> dict[str, Any]:
    return dict(load().get("resilience") or {})


def accelerator_catalog() -> dict[str, dict[str, Any]]:
    cfg = load()
    cat: dict[str, dict[str, Any]] = {}
    for name, g in cfg.get("gpus", {}).items():
        cat[name.upper()] = {"kind": "gpu", "mem_gb": float(g["vram_gb"]), "seed_cu_hr": float(g["seed_cu_hr"])}
    for name, t in cfg.get("tpus", {}).items():
        cat[name.upper()] = {"kind": "tpu", "mem_gb": float(t["hbm_gb"]), "seed_cu_hr": float(t["seed_cu_hr"])}
    return cat
