"""Dynamic account registry, configuration validation, safe TOML editing, and v1 -> v2 migration.

Manages 1, 2, 4, 10 or more accounts purely through configuration without source-code changes.
Every mutation acquires a file lock, backs up the previous config.toml, validates TOML syntax
and registry invariants (e.g. exactly one enabled primary storage account, valid alias format,
no duplicate emails), and atomically replaces config.toml with mode 0600.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import time
import tomllib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from rcx import config, ledger, paths, util
from rcx.platform import host

BACKUPS_DIR = lambda: paths.STATE / "config-backups"  # noqa: E731


@dataclass
class ValidationResult:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    primary_account: str | None = None
    enabled_count: int = 0
    total_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_alias(name: str) -> str | None:
    """Return error string if `name` is not a valid account alias, else None."""
    if not name or not isinstance(name, str):
        return "account alias must be a non-empty string"
    if not config.VALID_ALIAS_RE.match(name):
        return (f"invalid account alias {name!r}: must match ^[a-z][a-z0-9_-]{{0,31}}$ "
                "(lowercase letters, digits, '-' or '_', starting with a letter)")
    if name in config.RESERVED_ALIASES:
        return f"account alias {name!r} is a reserved keyword"
    return None


def validate(cfg: dict[str, Any] | None = None) -> ValidationResult:
    """Validate registry invariants and configuration structure without side effects."""
    raw = copy.deepcopy(cfg) if cfg is not None else config.load()
    errors: list[str] = []
    warnings: list[str] = []

    raw_accounts = raw.get("accounts")
    if not isinstance(raw_accounts, dict) or not raw_accounts:
        return ValidationResult(
            ok=False,
            errors=["no accounts configured under [accounts.*]; at least one enabled primary account is required"],
            warnings=warnings,
        )

    explicit_primaries = {
        n for n, a in raw_accounts.items()
        if isinstance(a, dict) and str(a.get("role", "")).strip().lower() == "primary"
    }
    primaries: list[tuple[str, bool]] = []
    emails: dict[str, str] = {}
    enabled_names: list[str] = []
    known_accels = set(config.accelerator_catalog().keys()) | {"CPU", "NONE"}
    hard_max_h = float((raw.get("budget") or {}).get("hard_max_job_hours", 11.5) or 11.5)

    for name, a in raw_accounts.items():
        alias_err = validate_alias(name)
        if alias_err:
            errors.append(alias_err)
        if not isinstance(a, dict):
            errors.append(f"accounts.{name} must be a TOML table")
            continue
        raw_role = str(a.get("role") or "").strip().lower()
        if not raw_role:
            raw_role = "primary" if (name == "primary" and not explicit_primaries) else "secondary"
            warnings.append(f"accounts.{name} omits explicit role; inferred role = {raw_role!r}")
        elif raw_role not in config.VALID_ROLES:
            errors.append(f"accounts.{name}.role = {raw_role!r} is invalid; expected 'primary' or 'secondary'")
        enabled = bool(a.get("enabled", True))
        if enabled:
            enabled_names.append(name)
        if raw_role == "primary":
            primaries.append((name, enabled))
        email = str(a.get("email", "") or "").strip().lower()
        if not email:
            if enabled:
                warnings.append(f"accounts.{name}.email is not set")
        else:
            if "@" not in email or "." not in email.split("@", 1)[-1]:
                errors.append(f"accounts.{name}.email = {email!r} does not look like an e-mail address")
            elif email in emails:
                errors.append(f"duplicate email {email!r} shared by accounts {emails[email]!r} and {name!r}")
            else:
                emails[email] = name

        # Numeric constraints
        if a.get("max_concurrent") is not None and int(a["max_concurrent"]) < 1:
            errors.append(f"accounts.{name}.max_concurrent must be >= 1")
        if a.get("reserve_cu") is not None and float(a["reserve_cu"]) < 0:
            errors.append(f"accounts.{name}.reserve_cu must be >= 0")
        if a.get("max_job_cu") is not None and float(a["max_job_cu"]) <= 0:
            errors.append(f"accounts.{name}.max_job_cu must be > 0")
        if a.get("max_job_hours") is not None:
            mh = float(a["max_job_hours"])
            if mh <= 0 or mh > hard_max_h:
                errors.append(f"accounts.{name}.max_job_hours ({mh}) must be in (0, {hard_max_h}]")
        if a.get("monthly_cu_cap") is not None and float(a["monthly_cu_cap"]) < 0:
            errors.append(f"accounts.{name}.monthly_cu_cap must be >= 0")

        allowed = {str(x).upper() for x in (a.get("allowed_accelerators") or [])}
        denied = {str(x).upper() for x in (a.get("denied_accelerators") or [])}
        overlap = allowed & denied
        if overlap:
            errors.append(f"accounts.{name} lists {sorted(overlap)} in both allowed_accelerators and denied_accelerators")
        for acc in sorted((allowed | denied) - known_accels):
            warnings.append(f"accounts.{name} references unknown accelerator {acc!r}")

    primary_name: str | None = None
    if len(primaries) == 0:
        errors.append("no account has role = 'primary'; exactly one enabled primary storage account is required")
    elif len(primaries) > 1:
        names = ", ".join(n for n, _ in primaries)
        errors.append(f"multiple accounts have role = 'primary' ({names}); exactly one primary storage account is allowed")
    else:
        primary_name, prim_enabled = primaries[0]
        if not prim_enabled:
            errors.append(f"primary storage account {primary_name!r} is disabled; primary account must be enabled")

    if not enabled_names:
        errors.append("all configured accounts are disabled; at least the primary account must be enabled")

    def_acct = (raw.get("defaults") or {}).get("account")
    if def_acct:
        if def_acct not in raw_accounts:
            errors.append(f"defaults.account = {def_acct!r} is not in [accounts.*]")
        elif def_acct not in enabled_names:
            warnings.append(f"defaults.account = {def_acct!r} is currently disabled")

    sched = raw.get("scheduling") or {}
    mode = str(sched.get("mode", "primary_preference") or "primary_preference").lower()
    if mode not in config.VALID_SCHEDULING_MODES:
        errors.append(f"scheduling.mode = {mode!r} is invalid; expected one of {sorted(config.VALID_SCHEDULING_MODES)}")
    fair = str(sched.get("fairness", "round_robin") or "round_robin").lower()
    if fair not in config.VALID_FAIRNESS_POLICIES:
        errors.append(f"scheduling.fairness = {fair!r} is invalid; expected one of {sorted(config.VALID_FAIRNESS_POLICIES)}")
    for auth_a in sched.get("authorized_accounts") or []:
        if auth_a not in raw_accounts:
            errors.append(f"scheduling.authorized_accounts references unknown account {auth_a!r}")
    gmc = int(sched.get("global_max_concurrent", 0) or 0)
    if gmc < 0:
        errors.append("scheduling.global_max_concurrent must be >= 0")
    legacy_failover = (raw.get("defaults") or {}).get("allow_auto_secondary")
    canonical_failover = bool(sched.get("allow_account_failover", True))
    if legacy_failover is not None and bool(legacy_failover) != canonical_failover:
        if canonical_failover:
            warnings.append(
                "defaults.allow_auto_secondary = false (legacy alias) overrides scheduling.allow_account_failover = "
                "true: cross-account failover is DISABLED. Set [scheduling] allow_account_failover = false and "
                "remove defaults.allow_auto_secondary, or remove the legacy key to enable failover"
            )
        else:
            warnings.append(
                "defaults.allow_auto_secondary = true (legacy alias) has no effect: scheduling.allow_account_failover "
                "= false disables cross-account failover. Remove defaults.allow_auto_secondary"
            )

    res = raw.get("resilience") or {}
    if float(res.get("base_backoff_seconds", 60)) <= 0:
        errors.append("resilience.base_backoff_seconds must be > 0")
    if float(res.get("max_backoff_seconds", 900)) < float(res.get("base_backoff_seconds", 60)):
        errors.append("resilience.max_backoff_seconds must be >= base_backoff_seconds")
    if not (0.0 <= float(res.get("jitter_fraction", 0.25)) <= 1.0):
        errors.append("resilience.jitter_fraction must be in [0.0, 1.0]")
    if int(res.get("circuit_breaker_threshold", 3)) < 1:
        errors.append("resilience.circuit_breaker_threshold must be >= 1")

    return ValidationResult(
        ok=not errors,
        errors=errors,
        warnings=warnings,
        primary_account=primary_name,
        enabled_count=len(enabled_names),
        total_count=len(raw_accounts),
    )


def require_valid() -> ValidationResult:
    res = validate()
    if not res.ok:
        raise config.ConfigError("invalid configuration:\n  - " + "\n  - ".join(res.errors))
    return res


# ---------------------------------------------------------- TOML serialization ----

def _toml_key(k: str) -> str:
    if re_bare(k):
        return k
    return json.dumps(k)


def re_bare(k: str) -> bool:
    return bool(k) and all(c.isalnum() or c in ("_", "-") for c in k)


def _toml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_val(x) for x in v) + "]"
    raise TypeError(f"unsupported TOML value type: {type(v).__name__}")


def dump_toml(data: dict[str, Any]) -> str:
    """Deterministic, safe TOML serializer validated with tomllib.loads before writing."""
    lines: list[str] = []

    def emit_table(prefix: list[str], tbl: dict[str, Any]) -> None:
        scalars = [(k, v) for k, v in tbl.items() if not isinstance(v, dict) and v is not None]
        subtables = [(k, v) for k, v in tbl.items() if isinstance(v, dict)]
        if prefix:
            header = ".".join(_toml_key(p) for p in prefix)
            if scalars or not subtables:
                lines.append(f"[{header}]")
        for k, v in scalars:
            lines.append(f"{_toml_key(k)} = {_toml_val(v)}")
        if prefix and scalars:
            lines.append("")
        elif not prefix and scalars:
            lines.append("")
        for k, sub in subtables:
            emit_table([*prefix, k], sub)

    emit_table([], data)
    text = "\n".join(lines).rstrip() + "\n"
    # Round-trip safety check: guarantee serialized text is valid TOML.
    tomllib.loads(text)
    return text


def _load_raw_for_edit() -> dict[str, Any]:
    if paths.CONFIG.exists():
        return tomllib.loads(paths.CONFIG.read_text(encoding="utf-8"))
    return copy.deepcopy(config._DEFAULTS)


def _backup_config() -> Path | None:
    if not paths.CONFIG.exists():
        return None
    bdir = BACKUPS_DIR()
    bdir.mkdir(parents=True, exist_ok=True)
    host.restrict(bdir)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = bdir / f"config-{stamp}-{os.getpid()}.toml"
    shutil.copy2(paths.CONFIG, dst)
    host.restrict(dst)
    return dst


def save_config(new_cfg: dict[str, Any], *, backup: bool = True, validate_merged: bool = True) -> Path | None:
    """Atomically validate and write config.toml under a lock, creating a backup first."""
    text = dump_toml(new_cfg)
    parsed = tomllib.loads(text)
    if validate_merged:
        merged = config._merge_config(config._DEFAULTS, parsed)
        vr = validate(merged)
        if not vr.ok:
            raise config.ConfigError("refusing to write invalid config:\n  - " + "\n  - ".join(vr.errors))
    bpath = _backup_config() if backup else None
    util.write_text_atomic(paths.CONFIG, text, mode=0o600)
    config.reload()
    return bpath


# ---------------------------------------------------------- dynamic accounts ----

def add_account(
    name: str,
    *,
    email: str,
    role: str = "secondary",
    enabled: bool = True,
    provider: str = "colab",
    plan: str = "Google AI Pro",
    drive_root: str | None = None,
    local_drive_mount: str = "",
    priority: int | None = None,
    max_concurrent: int | None = None,
    reserve_cu: float | None = None,
    max_job_cu: float | None = None,
    max_job_hours: float | None = None,
    monthly_cu_cap: float | None = None,
    monthly_allocation_cu: float = 0.0,
    renewal_day: int = 0,
    alias: str = "",
    allowed_accelerators: list[str] | tuple[str, ...] = (),
    denied_accelerators: list[str] | tuple[str, ...] = (),
    tags: list[str] | tuple[str, ...] = (),
    notes: str = "",
    quota_project: str = "",
) -> dict[str, Any]:
    """Dynamically register a new compute account in config.toml without code changes."""
    err = validate_alias(name)
    if err:
        raise config.ConfigError(err)
    role = role.strip().lower()
    if role not in config.VALID_ROLES:
        raise config.ConfigError(f"invalid role {role!r}; expected 'primary' or 'secondary'")
    email_norm = (email or "").strip().lower()
    if not email_norm or "@" not in email_norm:
        raise config.ConfigError("a valid Google account email is required (--email)")

    with util.file_lock(paths.STATE / "config.lock"):
        raw = _load_raw_for_edit()
        accts = raw.setdefault("accounts", {})
        if name in accts:
            raise config.ConfigError(f"account {name!r} already exists in config.toml")
        entry: dict[str, Any] = {
            "email": email_norm,
            "role": role,
            "enabled": bool(enabled),
            "provider": provider.strip().lower() or "colab",
            "priority": int(priority if priority is not None else (10 if role == "primary" else 100)),
            "antigravity_alias": alias,
            "plan": plan,
            "monthly_allocation_cu": float(monthly_allocation_cu),
            "renewal_day": int(renewal_day),
            "drive_root": drive_root or ("ResearchCompute" if role == "primary" else f"ResearchCompute-{name}"),
            "local_drive_mount": local_drive_mount,
            "tags": list(tags),
        }
        if max_concurrent is not None:
            entry["max_concurrent"] = int(max_concurrent)
        if reserve_cu is not None:
            entry["reserve_cu"] = float(reserve_cu)
        if max_job_cu is not None:
            entry["max_job_cu"] = float(max_job_cu)
        if max_job_hours is not None:
            entry["max_job_hours"] = float(max_job_hours)
        if monthly_cu_cap is not None:
            entry["monthly_cu_cap"] = float(monthly_cu_cap)
        if allowed_accelerators:
            entry["allowed_accelerators"] = [a.upper() for a in allowed_accelerators]
        if denied_accelerators:
            entry["denied_accelerators"] = [a.upper() for a in denied_accelerators]
        if notes:
            entry["notes"] = notes
        if quota_project:
            entry["quota_project"] = str(quota_project).strip()
        accts[name] = entry
        backup = save_config(raw)
    ledger.event("registry", f"added account {name} (role={role}, enabled={enabled})", account=name)
    return {"account": name, "entry": entry, "backup": str(backup) if backup else None}


def set_enabled(name: str, enabled: bool) -> dict[str, Any]:
    """Dynamically enable or disable a configured account (primary storage account cannot be disabled)."""
    with util.file_lock(paths.STATE / "config.lock"):
        raw = _load_raw_for_edit()
        accts = raw.get("accounts") or {}
        if name not in accts:
            raise config.ConfigError(f"unknown account {name!r}; configured: {', '.join(accts)}")
        accts[name]["enabled"] = bool(enabled)
        backup = save_config(raw)
    action = "enabled" if enabled else "disabled"
    ledger.event("registry", f"{action} account {name}", account=name)
    return {"account": name, "enabled": bool(enabled), "backup": str(backup) if backup else None}


def remove_account(name: str, *, force: bool = False) -> dict[str, Any]:
    """Remove a non-primary account from config.toml (preserves Keychain/ledger history)."""
    with util.file_lock(paths.STATE / "config.lock"):
        raw = _load_raw_for_edit()
        accts = raw.get("accounts") or {}
        if name not in accts:
            raise config.ConfigError(f"unknown account {name!r}; configured: {', '.join(accts)}")
        if str(accts[name].get("role", "")).lower() == "primary" or (
            name == "primary" and not accts[name].get("role")
        ):
            raise config.ConfigError(f"cannot remove primary storage account {name!r}")
        if not force:
            open_rts = ledger.open_runtimes(name)
            if open_rts:
                raise config.ConfigError(
                    f"account {name!r} has {len(open_rts)} open runtime(s) in the ledger; "
                    "stop/reap them first or pass --force"
                )
        del accts[name]
        # Clean references in budget.monthly_cu and scheduling.authorized_accounts if present.
        b_mc = (raw.get("budget") or {}).get("monthly_cu")
        if isinstance(b_mc, dict):
            b_mc.pop(name, None)
        s_auth = (raw.get("scheduling") or {}).get("authorized_accounts")
        if isinstance(s_auth, list) and name in s_auth:
            raw["scheduling"]["authorized_accounts"] = [x for x in s_auth if x != name]
        if (raw.get("defaults") or {}).get("account") == name:
            prim = next(
                (n for n, a in accts.items() if str(a.get("role", "")).lower() == "primary"),
                next(iter(accts), "primary"),
            )
            raw.setdefault("defaults", {})["account"] = prim
        backup = save_config(raw)
    ledger.event("registry", f"removed account {name} from config", account=name)
    return {"account": name, "removed": True, "backup": str(backup) if backup else None}


def update_account(name: str, **updates: Any) -> dict[str, Any]:
    """Update mutable settings on an existing account safely."""
    allowed_fields = {
        "email", "enabled", "provider", "priority", "plan", "antigravity_alias",
        "monthly_allocation_cu", "renewal_day", "drive_root", "local_drive_mount",
        "max_concurrent", "reserve_cu", "max_job_cu", "max_job_hours", "monthly_cu_cap",
        "allowed_accelerators", "denied_accelerators", "tags", "notes", "quota_project",
    }
    unknown = set(updates) - allowed_fields
    if unknown:
        raise config.ConfigError(f"unsupported account fields: {', '.join(sorted(unknown))}")
    with util.file_lock(paths.STATE / "config.lock"):
        raw = _load_raw_for_edit()
        accts = raw.get("accounts") or {}
        if name not in accts:
            raise config.ConfigError(f"unknown account {name!r}")
        for k, v in updates.items():
            if v is None:
                accts[name].pop(k, None)
            elif k in ("allowed_accelerators", "denied_accelerators"):
                accts[name][k] = [str(x).upper() for x in v]
            elif k == "email":
                accts[name][k] = str(v).strip().lower()
            else:
                accts[name][k] = v
        backup = save_config(raw)
    ledger.event("registry", f"updated account {name}: {sorted(updates)}", account=name)
    return {"account": name, "updated": sorted(updates), "backup": str(backup) if backup else None}


# -------------------------------------------------------- migration & rollback ----

def needs_migration(raw: dict[str, Any] | None = None) -> bool:
    if raw is None:
        raw = config.raw_user_config()
    if not raw:
        return False
    if int(raw.get("schema", 1) or 1) < config.SCHEMA_VERSION:
        return True
    if "scheduling" not in raw or "resilience" not in raw:
        return True
    for a in (raw.get("accounts") or {}).values():
        if isinstance(a, dict) and ("enabled" not in a or "provider" not in a or "role" not in a):
            return True
    return False


def migrate_config(*, dry_run: bool = False) -> dict[str, Any]:
    """Idempotently migrate a schema v1 config.toml to schema v2, preserving all aliases,
    emails, budgets, and policies. Creates a timestamped backup for rollback."""
    with util.file_lock(paths.STATE / "config.lock"):
        if not paths.CONFIG.exists():
            return {"migrated": False, "reason": "config.toml does not exist", "changes": []}
        raw = tomllib.loads(paths.CONFIG.read_text(encoding="utf-8"))
        if not needs_migration(raw):
            vr = validate(config._merge_config(config._DEFAULTS, raw))
            return {"migrated": False, "already_current": True, "schema": raw.get("schema"),
                    "validation": vr.to_dict(), "changes": []}

        migrated = copy.deepcopy(raw)
        changes: list[str] = []
        old_schema = int(migrated.get("schema", 1) or 1)
        if old_schema < config.SCHEMA_VERSION:
            migrated["schema"] = config.SCHEMA_VERSION
            changes.append(f"schema: {old_schema} -> {config.SCHEMA_VERSION}")

        accts = migrated.get("accounts") or {}
        explicit_primaries = {
            n for n, a in accts.items()
            if isinstance(a, dict) and str(a.get("role", "")).strip().lower() == "primary"
        }
        for idx, (name, a) in enumerate(accts.items()):
            if not isinstance(a, dict):
                continue
            if "role" not in a or not a["role"]:
                inferred = "primary" if (name == "primary" and not explicit_primaries) else "secondary"
                a["role"] = inferred
                changes.append(f"accounts.{name}.role = {inferred!r}")
            if "enabled" not in a:
                a["enabled"] = True
                changes.append(f"accounts.{name}.enabled = true")
            if "provider" not in a:
                a["provider"] = "colab"
                changes.append(f"accounts.{name}.provider = 'colab'")
            if "priority" not in a:
                a["priority"] = 10 if a["role"] == "primary" else (100 + idx * 10)
                changes.append(f"accounts.{name}.priority = {a['priority']}")
            if "tags" not in a:
                a["tags"] = []

        # The legacy [defaults] allow_auto_secondary = false carries over to the canonical switch.
        legacy_failover = (migrated.get("defaults") or {}).get("allow_auto_secondary")
        failover = legacy_failover is None or bool(legacy_failover)
        if "scheduling" not in migrated:
            migrated["scheduling"] = {
                "mode": "primary_preference",
                "allow_multi_account": True,
                "allow_account_failover": failover,
                "authorized_accounts": [],
                "global_max_concurrent": 0,
                "fairness": "round_robin",
                "queue_poll_seconds": 10,
            }
            changes.append("added [scheduling] section (mode='primary_preference', "
                           f"allow_account_failover={str(failover).lower()}"
                           + ("" if failover else ", from defaults.allow_auto_secondary = false") + ")")
        elif not failover and "allow_account_failover" not in migrated["scheduling"]:
            migrated["scheduling"]["allow_account_failover"] = False
            changes.append("scheduling.allow_account_failover = false (from defaults.allow_auto_secondary = false)")

        if "resilience" not in migrated:
            migrated["resilience"] = copy.deepcopy(config._DEFAULTS["resilience"])
            changes.append("added [resilience] section")

        merged = config._merge_config(config._DEFAULTS, migrated)
        vr = validate(merged)
        if not vr.ok:
            raise config.ConfigError("migrated configuration failed validation:\n  - " + "\n  - ".join(vr.errors))

        backup_path = None
        if not dry_run:
            backup_path = save_config(migrated, backup=True, validate_merged=True)
            ledger.event("migration", f"migrated config schema {old_schema} -> {config.SCHEMA_VERSION}",
                         data={"changes": changes, "backup": str(backup_path) if backup_path else None})
        return {
            "migrated": not dry_run,
            "dry_run": dry_run,
            "from_schema": old_schema,
            "to_schema": config.SCHEMA_VERSION,
            "changes": changes,
            "backup": str(backup_path) if backup_path else None,
            "validation": vr.to_dict(),
        }


def list_backups() -> list[Path]:
    bdir = BACKUPS_DIR()
    if not bdir.exists():
        return []
    return sorted(bdir.glob("config-*.toml"), key=lambda p: p.stat().st_mtime, reverse=True)


def rollback_config(backup_path: str | Path | None = None) -> dict[str, Any]:
    """Restore config.toml from a previous backup snapshot."""
    with util.file_lock(paths.STATE / "config.lock"):
        if backup_path:
            src = Path(backup_path).expanduser().resolve()
        else:
            backups = list_backups()
            if not backups:
                raise config.ConfigError("no config backups found in state/config-backups/")
            src = backups[0]
        if not src.is_file():
            raise config.ConfigError(f"backup file not found: {src}")
        text = src.read_text(encoding="utf-8")
        # Ensure the backup parses cleanly before replacing.
        tomllib.loads(text)
        pre_rollback = _backup_config()
        util.write_text_atomic(paths.CONFIG, text, mode=0o600)
        config.reload()
    ledger.event("migration", f"rolled back config.toml from {src.name}")
    return {
        "restored_from": str(src),
        "pre_rollback_backup": str(pre_rollback) if pre_rollback else None,
        "schema": config.load().get("schema"),
    }
