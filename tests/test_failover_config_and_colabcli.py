"""Failover switch semantics, HTTP 412 disambiguation, `colab exec` timeout/retry semantics and
non-raising runtime release."""

import shutil
import subprocess
import tomllib

import pytest

# Exact stderr line the official Colab CLI prints for an HTTP 412 on /tun/m/assign
# (colab_cli/commands/session.py, TooManyAssignmentsError).
CLI_412 = (
    "[colab] Allocation refused (precondition failed). This can mean too many active sessions, or a "
    "temporary usage or capacity limit for the requested runtime. Run `colab stop` to free up a session, "
    "wait and retry, or try a different accelerator."
)
# Exact idle-timeout error of `colab exec --timeout N` (colab_cli/runtime.py, _execute_streaming).
CLI_EXEC_IDLE_TIMEOUT = (
    "TimeoutError: Timeout waiting for output: no message from the kernel for 600s. "
    "Use --timeout to allow longer silences."
)


@pytest.fixture
def cfg(monkeypatch, tmp_path):
    """Isolated config.toml + ledger; yields a writer that replaces [defaults]/[scheduling] and reloads."""
    from rcx import config, paths

    cfg_file = tmp_path / "config.toml"
    orig_cfg = paths.CONFIG
    shutil.copy2(orig_cfg, cfg_file)
    base = cfg_file.read_text()
    monkeypatch.setattr(paths, "CONFIG", cfg_file)
    monkeypatch.setattr(paths, "LEDGER", tmp_path / "ledger.sqlite")
    monkeypatch.delenv("RCX_ACCOUNT", raising=False)
    config.reload()

    def write(extra: str) -> None:
        cfg_file.write_text(extra + "\n" + base)
        config.reload()

    yield write
    monkeypatch.setattr(paths, "CONFIG", orig_cfg)
    config.reload()


# ------------------------------------------------------ A. failover switch ----

@pytest.mark.parametrize("extra,expected", [
    ("", True),
    ("[scheduling]\nallow_account_failover = true\n", True),
    ("[scheduling]\nallow_account_failover = false\n", False),
    ("[defaults]\nallow_auto_secondary = false\n", False),
    ("[defaults]\nallow_auto_secondary = true\n", True),
    ("[defaults]\nallow_auto_secondary = false\n[scheduling]\nallow_account_failover = true\n", False),
    ("[defaults]\nallow_auto_secondary = true\n[scheduling]\nallow_account_failover = false\n", False),
])
def test_allow_account_failover_is_single_source_of_truth_and_false_wins(cfg, extra, expected):
    from rcx import config, provider, scheduler

    cfg(extra)
    assert config.allow_account_failover() is expected
    caps = provider.ColabProvider().capabilities()
    assert caps.supports_cross_account_failover is expected
    assert caps.supports_first_available_authorized is expected

    _mode, pool, checks, _errs = scheduler._resolve_pool(scheduler.ScheduleRequest(workload=None))
    assert len(pool) > 1
    pool_check = next(c for c in checks if c["check"] == "multi_account_pool_enabled")
    assert pool_check["allow_account_failover"] is expected


def test_builtin_defaults_only_carry_the_canonical_failover_key():
    from rcx import config

    assert "allow_auto_secondary" not in config._DEFAULTS["defaults"]
    assert config._DEFAULTS["scheduling"]["allow_account_failover"] is True


@pytest.mark.parametrize("extra,needle", [
    ("[defaults]\nallow_auto_secondary = false\n[scheduling]\nallow_account_failover = true\n", "DISABLED"),
    ("[defaults]\nallow_auto_secondary = false\n", "DISABLED"),
    ("[defaults]\nallow_auto_secondary = true\n[scheduling]\nallow_account_failover = false\n", "no effect"),
    ("[defaults]\nallow_auto_secondary = false\n[scheduling]\nallow_account_failover = false\n", None),
    ("[defaults]\nallow_auto_secondary = true\n", None),
    ("[scheduling]\nallow_account_failover = false\n", None),
])
def test_validate_and_doctor_warn_when_legacy_and_canonical_failover_keys_conflict(cfg, extra, needle):
    from rcx import registry

    cfg(extra)
    vr = registry.validate()
    assert vr.ok
    hits = [w for w in vr.warnings if "allow_auto_secondary" in w]
    if needle is None:
        assert hits == []
    else:
        assert len(hits) == 1 and needle in hits[0]


def test_doctor_reports_the_failover_key_conflict(cfg):
    from rcx import doctor

    cfg("[defaults]\nallow_auto_secondary = false\n[scheduling]\nallow_account_failover = true\n")
    warns = [c for c in doctor.check(live=False)["checks"]
             if c["check"] == "config warning" and "allow_auto_secondary" in c["detail"]]
    assert len(warns) == 1 and warns[0]["status"] == "warn"


def _v1(legacy_line: str, scheduling: str = "") -> str:
    return f"""schema = 1

[defaults]
account = "primary"
{legacy_line}
{scheduling}
[accounts.primary]
email = "p@example.com"
role = "primary"

[accounts.secondary]
email = "s@example.com"
role = "secondary"
"""


@pytest.mark.parametrize("legacy_line,scheduling,expected", [
    ("allow_auto_secondary = false", "", False),
    ("allow_auto_secondary = true", "", True),
    ("", "", True),
    # [scheduling] exists but lacks the canonical key: the legacy opt-out is carried over too.
    ("allow_auto_secondary = false", '[scheduling]\nmode = "primary_preference"\n', False),
])
def test_migration_carries_legacy_failover_opt_out_to_canonical_key(cfg, legacy_line, scheduling, expected):
    from rcx import config, paths, registry

    paths.CONFIG.write_text(_v1(legacy_line, scheduling))
    config.reload()
    assert registry.needs_migration()
    res = registry.migrate_config(dry_run=False)
    assert res["migrated"] is True
    parsed = tomllib.loads(paths.CONFIG.read_text())
    assert parsed["scheduling"]["allow_account_failover"] is expected
    config.reload()
    assert config.allow_account_failover() is expected
    assert not any("allow_auto_secondary" in w for w in registry.validate().warnings)


def test_migration_keeps_an_explicit_canonical_value(cfg):
    from rcx import config, paths, registry

    paths.CONFIG.write_text(_v1("allow_auto_secondary = false", "[scheduling]\nallow_account_failover = true\n"))
    config.reload()
    registry.migrate_config(dry_run=False)
    parsed = tomllib.loads(paths.CONFIG.read_text())
    assert parsed["scheduling"]["allow_account_failover"] is True   # user's explicit value is not rewritten
    config.reload()
    assert config.allow_account_failover() is False                 # ... but false still wins
    assert any("DISABLED" in w for w in registry.validate().warnings)


# ------------------------------------------- B/E. HTTP 412 classification ----

@pytest.mark.parametrize("active,max_conc,prior,expected", [
    (0, 2, True, "transient_capacity"),      # 0 active: never a concurrency limit
    (1, 2, True, "transient_capacity"),
    (0, 2, False, "ambiguous_provider"),     # never allocated: could be ToS/entitlement -> bounded ambiguous
    (0, 2, None, "ambiguous_provider"),
    (0, None, True, "transient_capacity"),   # 0 active is below any limit
    (2, 2, True, "concurrency_limit"),       # at the limit
    (3, 2, False, "concurrency_limit"),
    (None, None, True, "concurrency_limit"),  # counts unknown: keep the conservative reading of the text
    (1, None, True, "concurrency_limit"),
])
def test_cli_412_text_is_disambiguated_by_active_assignments(active, max_conc, prior, expected):
    from rcx import failures

    cf = failures.classify(CLI_412, provider="colab", account="acct", accelerator="L4",
                           has_prior_success=prior, active_assignments=active, max_concurrent=max_conc,
                           provider_allows_failover=True)
    assert cf.kind.value == expected
    assert cf.http_status == 412
    assert cf.retryable is True
    assert cf.reconcile_required is False
    assert cf.allow_provider_failover is True
    # Only a real concurrency limit skips the whole account; otherwise same-account fallback GPUs are tried.
    assert cf.allow_same_account_fallback is (expected != "concurrency_limit")


def test_explicit_concurrency_text_without_412_still_classifies_as_concurrency():
    from rcx import failures

    for text in ("TOO_MANY_ACTIVE_RUNTIMES", "L4 refused on acct at allocation time: 2/2 runtime(s) already active"):
        cf = failures.classify(text, account="acct", accelerator="L4", has_prior_success=True,
                               active_assignments=0, max_concurrent=2)
        assert cf.kind == failures.FailureKind.CONCURRENCY_LIMIT


def test_412_below_limit_counts_toward_the_breaker_but_concurrency_does_not(cfg):
    from rcx import failures

    cf_cap = failures.classify(CLI_412, account="acct412", accelerator="L4", has_prior_success=True,
                               active_assignments=0, max_concurrent=2)
    cf_conc = failures.classify(CLI_412, account="acct412", accelerator="T4", has_prior_success=True,
                                active_assignments=2, max_concurrent=2)
    st = failures.record_breaker_failure("acct412", "L4", cf_cap, now_ts=1_700_000_000.0)
    assert st["failure_count"] == 1
    st2 = failures.record_breaker_failure("acct412", "T4", cf_conc, now_ts=1_700_000_000.0)
    assert st2["failure_count"] == 0


def test_provider_allocate_412_with_zero_active_is_not_a_concurrency_limit(cfg, monkeypatch):
    from rcx import colabcli, failures, provider

    monkeypatch.setattr(colabcli, "public_api_quota_project", lambda acct: None)
    monkeypatch.setattr(colabcli, "run", lambda acct, args, **kw: subprocess.CompletedProcess(
        args, 1, stdout="", stderr=CLI_412 + "\n"))
    monkeypatch.setattr(failures, "has_prior_success", lambda acct: True)
    res = provider.ColabProvider().allocate("primary", "rcx-412", "L4", active_assignments=0, max_concurrent=2)
    assert res.ok is False
    assert res.failure.kind == failures.FailureKind.TRANSIENT_CAPACITY
    assert res.failure.allow_same_account_fallback is True

    monkeypatch.setattr(failures, "has_prior_success", lambda acct: False)
    res = provider.ColabProvider().allocate("primary", "rcx-412", "L4", active_assignments=0, max_concurrent=2)
    assert res.failure.kind == failures.FailureKind.AMBIGUOUS_PROVIDER

    res = provider.ColabProvider().allocate("primary", "rcx-412", "L4", active_assignments=2, max_concurrent=2)
    assert res.failure.kind == failures.FailureKind.CONCURRENCY_LIMIT


# ------------------------------------------------ C. colab exec timeouts ----

class _ExecRecorder:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []

    def __call__(self, cmd, **kw):
        self.calls.append((list(cmd), kw))
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if out == "expire":
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        rc, stdout, stderr = out
        return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr=stderr)

    def exec_calls(self):
        return [c for c in self.calls if "exec" in c[0]]


@pytest.fixture
def fake_exec(monkeypatch):
    from rcx import colabcli

    monkeypatch.setattr(colabcli, "colab_env", lambda account, base=None: {})
    monkeypatch.setattr(colabcli.time, "sleep", lambda s: None)

    def install(*outcomes):
        rec = _ExecRecorder(outcomes)
        monkeypatch.setattr(colabcli.subprocess, "run", rec)
        return rec

    return install


def test_exec_code_passes_the_full_timeout_as_the_idle_limit(fake_exec):
    from rcx import colabcli

    rec = fake_exec((0, "RCX_OK\n", ""))
    assert colabcli.exec_code("primary", "s1", "print('RCX_OK')", timeout=600) == "RCX_OK\n"
    cmd, kw = rec.exec_calls()[0]
    assert cmd[cmd.index("--timeout") + 1] == "600"          # never shortened to 90
    assert kw["timeout"] >= 600                               # subprocess bound is not below the idle limit


@pytest.mark.parametrize("outcome", ["expire", (1, "", CLI_EXEC_IDLE_TIMEOUT)])
def test_exec_code_retry_on_timeout_false_never_resubmits(fake_exec, outcome):
    from rcx import colabcli

    rec = fake_exec(outcome)
    with pytest.raises(colabcli.ColabError):
        colabcli.exec_code("primary", "s1", "unpack()", timeout=600, retries=3, restart_on_timeout=True,
                           retry_on_timeout=False)
    assert len(rec.exec_calls()) == 1
    assert not any("restart-kernel" in c[0] for c in rec.calls)


@pytest.mark.parametrize("outcome", ["expire", (1, "", CLI_EXEC_IDLE_TIMEOUT)])
def test_exec_code_default_still_retries_timeouts(fake_exec, outcome):
    from rcx import colabcli

    rec = fake_exec(outcome, outcome, (0, "ok\n", ""))
    assert colabcli.exec_code("primary", "s1", "print('ok')", timeout=60, retries=3) == "ok\n"
    assert len(rec.exec_calls()) == 3


def test_exec_code_retry_on_timeout_false_still_retries_transport_errors(fake_exec):
    from rcx import colabcli

    rec = fake_exec((1, "", "requests.exceptions.HTTPError: 502 Server Error: Bad Gateway"), (0, "ok\n", ""))
    out = colabcli.exec_code("primary", "s1", "print('ok')", timeout=600, retries=3, retry_on_timeout=False)
    assert out == "ok\n" and len(rec.exec_calls()) == 2


# ---------------------------------------- D. release_verified never raises ----

@pytest.fixture
def release_env(monkeypatch):
    from rcx import colabcli

    monkeypatch.setattr(colabcli, "public_api_quota_project", lambda acct: None)
    monkeypatch.setattr(colabcli, "_lookup_public_runtime_name", lambda *a, **kw: None)
    return colabcli


def test_release_verified_keychain_error_returns_unverified_instead_of_raising(release_env, monkeypatch):
    colabcli = release_env

    def locked(*a, **kw):
        raise colabcli.KeychainUnavailableError("macOS Keychain temporarily unavailable for 'primary': locked")

    monkeypatch.setattr(colabcli, "run", locked)
    monkeypatch.setattr(colabcli, "sessions", locked)
    rel = colabcli.release_verified("primary", "rcx-x", "ep-1", attempts=2, wait_s=0.0)
    assert rel["verified"] is False
    assert "Keychain" in rel["detail"]
    assert set(rel) >= {"verified", "log", "detail"}


def test_release_verified_stop_timeout_then_success_is_verified(release_env, monkeypatch):
    colabcli = release_env
    state = {"stops": 0, "alive": True}

    def run(acct, args, **kw):
        state["stops"] += 1
        if state["stops"] == 1:
            raise colabcli.ColabError("colab stop -s timed out after 300s")
        state["alive"] = False
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    monkeypatch.setattr(colabcli, "run", run)
    monkeypatch.setattr(colabcli, "endpoint_alive", lambda acct, ep: state["alive"])
    rel = colabcli.release_verified("primary", "rcx-x", "ep-1", attempts=3, wait_s=0.0)
    assert rel["verified"] is True and state["stops"] == 2
    assert any("timed out" in line for line in rel["log"])


def test_release_verified_unknown_endpoint_and_failing_cli_returns_unverified(release_env, monkeypatch):
    colabcli = release_env

    def missing(*a, **kw):
        raise FileNotFoundError("colab binary missing")

    monkeypatch.setattr(colabcli, "run", missing)
    monkeypatch.setattr(colabcli, "sessions", missing)
    rel = colabcli.release_verified("primary", "rcx-x", None, attempts=2, wait_s=0.0)
    assert rel["verified"] is False
    assert "endpoint unknown" in rel["detail"] and "colab binary missing" in rel["detail"]
