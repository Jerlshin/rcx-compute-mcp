"""Tests for dynamic N-account registry (1, 2, 4, 10 accounts), validation, and v1->v2 migration/rollback."""
from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest


@pytest.fixture
def isolated_config(monkeypatch, tmp_path):
    """Temporarily point paths.CONFIG, paths.LEDGER, and FAKE_COLAB_STATE at isolated tmp paths."""
    from rcx import config, paths

    cfg_file = tmp_path / "config.toml"
    orig_cfg = paths.CONFIG
    shutil.copy2(orig_cfg, cfg_file)
    monkeypatch.setattr(paths, "CONFIG", cfg_file)
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "ledger.sqlite")
    monkeypatch.setenv("FAKE_COLAB_STATE", str(tmp_path / "fake"))
    config.reload()
    yield cfg_file
    monkeypatch.setattr(paths, "CONFIG", orig_cfg)
    config.reload()


def test_single_account_arbitrary_alias_has_no_phantom_secondary(isolated_config, tmp_path):
    from rcx import cli, config, registry

    mount = tmp_path / "drive"
    mount.mkdir()
    isolated_config.write_text(f"""
schema = 2
[defaults]
account = "lab_store"
[accounts.lab_store]
email = "lab@example.com"
role = "primary"
enabled = true
drive_root = "ResearchCompute"
local_drive_mount = '{mount}'
""")
    config.reload()
    accts = config.accounts()
    assert list(accts.keys()) == ["lab_store"]
    assert "primary" not in accts and "secondary" not in accts
    assert config.primary_account() == "lab_store"
    assert config.default_account() == "lab_store"
    assert config.secondary_accounts() == {}
    vr = registry.validate()
    assert vr.ok and vr.primary_account == "lab_store" and vr.enabled_count == 1 and vr.total_count == 1
    # `rcx data share` with 0 secondary accounts fails cleanly instead of StopIteration.
    from rcx import storage

    storage.init("lab_store")
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "a.txt").write_text("hi")
    storage.dataset_add(str(ds), "solo")
    with pytest.raises(SystemExit, match="no secondary compute accounts configured"):
        cli.main(["data", "share", "solo"])


def test_four_and_ten_account_registry_and_concurrent_inventory(isolated_config, monkeypatch, tmp_path):
    from rcx import config, inventory, registry

    mount = tmp_path / "drive"
    mount.mkdir()
    lines = [
        "schema = 2",
        "[defaults]",
        'account = "hub_storage"',
        "[resilience]",
        "probe_max_workers = 5",
        "[accounts.hub_storage]",
        'email = "hub@example.com"',
        'role = "primary"',
        "enabled = true",
        "priority = 10",
        'drive_root = "ResearchCompute"',
        f"local_drive_mount = '{mount}'",
    ]
    monkeypatch.setenv("FAKE_EMAIL_HUB_STORAGE", "hub@example.com")
    monkeypatch.setenv("FAKE_BALANCE_HUB_STORAGE", "400")

    # 10 total accounts: 1 primary + 9 secondaries (1 disabled to verify handling)
    for i in range(2, 11):
        alias = f"compute_{i:02d}"
        email = f"c{i:02d}@example.com"
        en = "false" if i == 10 else "true"
        monkeypatch.setenv(f"FAKE_EMAIL_{alias.upper()}", email)
        monkeypatch.setenv(f"FAKE_BALANCE_{alias.upper()}", str(100 + i * 10))
        lines += [
            f"[accounts.{alias}]",
            f'email = "{email}"',
            'role = "secondary"',
            f"enabled = {en}",
            f"priority = {100 + i}",
            f"max_concurrent = {1 if i % 2 == 0 else 2}",
            f"reserve_cu = {10 + i}",
            f'tags = ["pool", "tier-{i % 3}"]',
        ]
    isolated_config.write_text("\n".join(lines) + "\n")
    config.reload()

    vr = registry.validate()
    assert vr.ok, vr.errors
    assert vr.primary_account == "hub_storage"
    assert vr.total_count == 10 and vr.enabled_count == 9
    assert len(config.secondary_accounts(include_disabled=True)) == 9
    assert len(config.secondary_accounts(include_disabled=False)) == 8

    # Bounded concurrent live probe across all 10 accounts
    fleet = inventory.fleet_summary(live=True)
    agg = fleet["aggregate"]
    assert agg["total_accounts"] == 10
    assert agg["enabled_accounts"] == 9
    assert agg["healthy_accounts"] == 9
    assert agg["observability_only_non_transferable"] is True
    # Independent balances summed for observability only: 400 + sum(120..190)
    expected_sum = 400 + sum(100 + i * 10 for i in range(2, 10))
    assert agg["total_balance_cu"] == pytest.approx(expected_sum)
    by_name = {a["account"]: a for a in fleet["accounts"]}
    assert by_name["compute_10"]["health"] == "disabled"
    assert by_name["compute_10"]["enabled"] is False
    assert by_name["compute_02"]["constraints"]["max_concurrent"] == 1
    assert by_name["compute_03"]["constraints"]["max_concurrent"] == 2
    assert by_name["compute_04"]["balance_cu"] == pytest.approx(140.0)


def test_dynamic_account_add_disable_enable_remove_and_toml_injection_safety(isolated_config, tmp_path):
    from rcx import config, registry

    mount = tmp_path / "drive"
    mount.mkdir()
    isolated_config.write_text(f"""
schema = 2
[defaults]
account = "primary"
[accounts.primary]
email = "p@example.com"
role = "primary"
enabled = true
drive_root = "ResearchCompute"
local_drive_mount = '{mount}'
""")
    config.reload()

    # Add 3 arbitrary compute accounts dynamically (including hostile characters in note/tags)
    hostile_note = '"; rm -rf / # \n [accounts.evil]\nrole = "primary"'
    r2 = registry.add_account("worker_alpha", email="a@example.com", priority=50, max_concurrent=3,
                              reserve_cu=25.0, allowed_accelerators=["T4", "L4"], tags=["fast", 'x"y'], notes=hostile_note)
    assert r2["account"] == "worker_alpha"
    registry.add_account("worker_beta", email="b@example.com", priority=60)
    registry.add_account("worker_gamma", email="g@example.com", priority=70)
    assert len(config.accounts()) == 4
    # Hostile note was safely escaped as a TOML string and did NOT inject [accounts.evil]!
    assert "evil" not in config.accounts()
    assert config.account("worker_alpha").notes == hostile_note
    assert config.account("worker_alpha").allowed_accelerators == ("T4", "L4")
    assert config.effective_budget("worker_alpha")["max_concurrent_per_account"] == 3
    assert config.effective_budget("worker_alpha")["reserve_cu"] == 25.0

    # Disable / enable secondary
    registry.set_enabled("worker_beta", False)
    assert not config.account("worker_beta").enabled
    assert "worker_beta" not in config.enabled_accounts()
    with pytest.raises(SystemExit, match="is disabled"):
        config.account("worker_beta", require_enabled=True)
    registry.set_enabled("worker_beta", True)
    assert config.account("worker_beta").enabled

    # Cannot disable or remove primary storage account
    with pytest.raises(config.ConfigError, match="primary storage account"):
        registry.set_enabled("primary", False)
    with pytest.raises(config.ConfigError, match="cannot remove primary"):
        registry.remove_account("primary")

    # Remove secondary cleanly
    rem = registry.remove_account("worker_gamma")
    assert rem["removed"] is True
    assert "worker_gamma" not in config.accounts()


def test_invalid_primary_and_account_configurations_fail_validation(isolated_config):
    from rcx import config, registry

    # 1. Zero primary accounts
    isolated_config.write_text("""
schema = 2
[accounts.worker_a]
email = "a@example.com"
role = "secondary"
""")
    config.reload()
    vr = registry.validate()
    assert not vr.ok and any("no account has role = 'primary'" in e for e in vr.errors)
    with pytest.raises(config.ConfigError, match="no account with role = 'primary'"):
        config.primary_account()

    # 2. Multiple primary accounts
    isolated_config.write_text("""
schema = 2
[accounts.p1]
email = "p1@example.com"
role = "primary"
[accounts.p2]
email = "p2@example.com"
role = "primary"
""")
    config.reload()
    vr = registry.validate()
    assert not vr.ok and any("multiple accounts have role = 'primary'" in e for e in vr.errors)
    with pytest.raises(config.ConfigError, match="multiple accounts declare role = 'primary'"):
        config.primary_account()

    # 3. Disabled primary account
    isolated_config.write_text("""
schema = 2
[accounts.p1]
email = "p1@example.com"
role = "primary"
enabled = false
[accounts.s1]
email = "s1@example.com"
role = "secondary"
enabled = true
""")
    config.reload()
    vr = registry.validate()
    assert not vr.ok and any("is disabled" in e for e in vr.errors)
    with pytest.raises(config.ConfigError, match="is disabled"):
        config.primary_account()

    # 4. Duplicate emails & invalid alias
    isolated_config.write_text("""
schema = 2
[accounts.p1]
email = "same@example.com"
role = "primary"
[accounts.BadAlias]
email = "same@example.com"
role = "secondary"
""")
    config.reload()
    vr = registry.validate()
    assert not vr.ok
    assert any("duplicate email" in e for e in vr.errors)
    assert any("invalid account alias" in e for e in vr.errors)

    # 5. Reserved aliases rejected on add
    for bad in ("all", "local", "auto", "../escape", "UPPER", ""):
        assert registry.validate_alias(bad) is not None


def test_config_migration_v1_to_v2_is_idempotent_and_rollback_restores_verbatim(isolated_config, tmp_path):
    from rcx import config, registry

    mount = tmp_path / "drive"
    mount.mkdir()
    v1_text = f"""schema = 1

[defaults]
account = "primary"
allow_auto_secondary = false

[accounts.primary]
email = "p@example.com"
antigravity_alias = "agy"
role = "primary"
plan = "Google AI Pro"
drive_root = "ResearchCompute"
local_drive_mount = '{mount}'

[accounts.secondary]
email = "s@example.com"
antigravity_alias = "agy2"
role = "secondary"
plan = "Google AI Pro"
drive_root = "ResearchCompute-secondary"
local_drive_mount = ""

[budget]
reserve_cu = 20
max_job_cu = 75
max_job_hours = 8

[budget.monthly_cu]
primary = 200
secondary = 150
"""
    isolated_config.write_text(v1_text)
    config.reload()
    assert registry.needs_migration()

    # Dry run does not mutate file
    dry = registry.migrate_config(dry_run=True)
    assert dry["dry_run"] is True and dry["migrated"] is False and dry["changes"]
    assert isolated_config.read_text() == v1_text

    # Apply migration
    res = registry.migrate_config(dry_run=False)
    assert res["migrated"] is True and res["to_schema"] == 2
    assert res["backup"] and Path(res["backup"]).is_file()
    parsed = tomllib.loads(isolated_config.read_text())
    assert parsed["schema"] == 2
    assert parsed["accounts"]["primary"]["email"] == "p@example.com"
    assert parsed["accounts"]["secondary"]["email"] == "s@example.com"
    assert parsed["accounts"]["primary"]["enabled"] is True
    assert parsed["accounts"]["secondary"]["enabled"] is True
    assert parsed["budget"]["reserve_cu"] == 20
    assert parsed["budget"]["monthly_cu"] == {"primary": 200, "secondary": 150}
    assert "scheduling" in parsed and "resilience" in parsed
    # The v1 fixture opted out of failover with the legacy key: the canonical switch must carry it over
    # (never silently re-enable cross-account failover), and the legacy key itself is preserved.
    assert parsed["scheduling"]["allow_account_failover"] is False
    assert parsed["defaults"]["allow_auto_secondary"] is False
    assert any("allow_account_failover=false" in c for c in res["changes"])
    config.reload()
    assert config.allow_account_failover() is False
    assert not any("allow_auto_secondary" in w for w in registry.validate().warnings)

    # Idempotent: second run is a clean no-op
    res2 = registry.migrate_config(dry_run=False)
    assert res2["migrated"] is False and res2.get("already_current") is True

    # Rollback restores v1 verbatim
    rb = registry.rollback_config(res["backup"])
    assert rb["schema"] == 1
    assert isolated_config.read_text() == v1_text


def test_disabled_account_rejected_by_guard_but_checked_by_reaper_if_runtime_open(isolated_config, monkeypatch):
    from rcx import colabcli, config, guard, ledger, reaper, registry

    registry.set_enabled("secondary", False)
    monkeypatch.setenv("RCX_ACCOUNT", "secondary")
    with pytest.raises(SystemExit) as exc:
        guard.main(["new", "-s", "x", "--gpu", "T4"])
    assert exc.value.code == 2

    # If a runtime was opened before disabling, reaper STILL stops it instead of leaking!
    registry.set_enabled("secondary", True)
    colabcli.run("secondary", ["new", "-s", "pre-disable", "--gpu", "T4"], check=True)
    ep = colabcli.session_endpoint("secondary", "pre-disable")
    ledger.runtime_started("secondary", "pre-disable", "T4", None, "wrapper", rate=1.5, endpoint=ep)
    registry.set_enabled("secondary", False)
    monkeypatch.setattr(config, "budget", lambda: dict(config.load()["budget"], idle_stop_minutes=0))
    actions = reaper.reap(quiet=True)
    assert any("pre-disable" in a for a in actions), actions
    assert not ledger.open_runtimes("secondary")


def test_data_share_requires_explicit_to_when_multiple_secondaries_exist(isolated_config, tmp_path):
    from rcx import cli, registry, storage

    registry.add_account("compute_03", email="c3@example.com")
    storage.init("primary")
    ds = tmp_path / "ds2"
    ds.mkdir()
    (ds / "f.bin").write_bytes(b"123")
    storage.dataset_add(str(ds), "multi-ds")
    with pytest.raises(SystemExit, match="specify the target explicitly"):
        cli.main(["data", "share", "multi-ds"])


def test_keyring_isolates_ten_arbitrary_aliases(monkeypatch):
    import rcx_keyring

    class MemKR:
        def __init__(self):
            self.d = {}
        def get_password(self, s, u):
            return self.d.get((s, u))
        def set_password(self, s, u, p):
            self.d[(s, u)] = p
        def delete_password(self, s, u):
            self.d.pop((s, u), None)

    inner = MemKR()
    kr = rcx_keyring.ProfileKeyring(inner=inner)
    aliases = ["lab_storage"] + [f"compute_{i:02d}" for i in range(2, 11)]
    for a in aliases:
        monkeypatch.setenv("RCX_COLAB_PROFILE", a)
        kr.set_password("google-colab-cli", "oauth_token", f"TOK-{a}")
    for a in aliases:
        monkeypatch.setenv("RCX_COLAB_PROFILE", a)
        assert kr.get_password("google-colab-cli", "oauth_token") == f"TOK-{a}"
    assert len(inner.d) == 10
    assert ("google-colab-cli", "oauth_token") not in inner.d
