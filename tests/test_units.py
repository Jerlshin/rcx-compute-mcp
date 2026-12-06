import json
import os
import subprocess
import tomllib

import pytest


# ------------------------------------------------------------ keyring ----

class DictKeyring:
    def __init__(self):
        self.d = {}

    def get_password(self, s, u):
        return self.d.get((s, u))

    def set_password(self, s, u, p):
        self.d[(s, u)] = p

    def delete_password(self, s, u):
        from keyring.errors import PasswordDeleteError

        if (s, u) not in self.d:
            raise PasswordDeleteError("not found")
        del self.d[(s, u)]


def test_keyring_profiles_are_isolated(monkeypatch):
    import rcx_keyring

    inner = DictKeyring()
    kr = rcx_keyring.ProfileKeyring(inner=inner)
    monkeypatch.setenv("RCX_COLAB_PROFILE", "primary")
    kr.set_password("google-colab-cli", "oauth_token", "TOKEN-P")
    monkeypatch.setenv("RCX_COLAB_PROFILE", "secondary")
    assert kr.get_password("google-colab-cli", "oauth_token") is None
    kr.set_password("google-colab-cli", "oauth_token", "TOKEN-S")
    monkeypatch.setenv("RCX_COLAB_PROFILE", "primary")
    assert kr.get_password("google-colab-cli", "oauth_token") == "TOKEN-P"
    assert set(inner.d) == {("research-compute/colab/primary/google-colab-cli", "oauth_token"),
                            ("research-compute/colab/secondary/google-colab-cli", "oauth_token")}
    # the CLI's own global slot is never touched
    assert ("google-colab-cli", "oauth_token") not in inner.d
    kr.delete_password("google-colab-cli", "oauth_token")
    monkeypatch.setenv("RCX_COLAB_PROFILE", "secondary")
    assert kr.get_password("google-colab-cli", "oauth_token") == "TOKEN-S"


@pytest.mark.parametrize("bad", ["", "Primary", "../x", "a b", "x" * 40])
def test_keyring_fails_closed_without_valid_profile(monkeypatch, bad):
    import rcx_keyring
    from keyring.errors import KeyringError

    kr = rcx_keyring.ProfileKeyring(inner=DictKeyring())
    monkeypatch.setenv("RCX_COLAB_PROFILE", bad)
    for op in (lambda: kr.get_password("s", "u"), lambda: kr.set_password("s", "u", "p"),
               lambda: kr.delete_password("s", "u")):
        with pytest.raises(KeyringError):
            op()


# ------------------------------------------------------------ parsers ----

def test_parsers():
    from rcx import colabcli

    u = colabcli.parse_usage("Current balance: 187.25 compute units\nUsage rate: 1.76/hr\nActive assignments: 1\n")
    assert (u.balance, u.rate_hourly, u.assignments) == (187.25, 1.76, 1)
    ss = colabcli.parse_sessions("[rcx-1] ep1 | Hardware: L4 | Shape: High-RAM | Variant: GPU | Status: IDLE\n"
                                 "[?] ep2 | Hardware: CPU | Shape: Standard | Variant: DEFAULT\nnoise")
    assert [(s.name, s.endpoint, s.hardware, s.status) for s in ss] == [("rcx-1", "ep1", "L4", "IDLE"),
                                                                        ("?", "ep2", "CPU", None)]
    who = colabcli.parse_whoami("Auth provider: oauth2\nEmail:         A@EXAMPLE.com\nAudience: x\nExpires in: 59m\n"
                                "Scopes:\n  - openid\n  - https://www.googleapis.com/auth/colaboratory\n")
    assert who.email == "a@example.com" and len(who.scopes) == 2
    with pytest.raises(ValueError):
        colabcli.parse_usage("garbage")
    assert colabcli.hardware_to_accelerator("CPU") == "CPU"
    assert colabcli.hardware_to_accelerator("A100") == "A100"


# ------------------------------------------------------------ snapshot ----

def test_snapshot_exclusions_and_determinism(repo, tmp_path):
    from rcx import snapshot

    s1 = snapshot.build(repo, out_dir=tmp_path / "a")
    s2 = snapshot.build(repo, out_dir=tmp_path / "b")
    names = {f["path"] for f in s1.files}
    assert "src/train.py" in names and "data/loader.py" in names and "pyproject.toml" in names
    excl = {e["path"]: e["reason"] for e in s1.excluded}
    assert excl[".env"] == "secret-file"
    assert excl["model.pt"] == "data/weights"
    assert excl["data/big.csv"] == "data/weights"
    assert s1.hash == s2.hash and len(s1.hash) == 64
    assert (tmp_path / "a" / "snapshot.tar.gz").read_bytes() == (tmp_path / "b" / "snapshot.tar.gz").read_bytes()
    req = [f for f in s1.files if f["path"] == "rcx-requirements.txt"]
    assert req and s1.requirements == "rcx-requirements.txt"
    assert s1.provenance["commit"] and s1.provenance["dirty"] is False


def test_snapshot_blocks_credentials_and_respects_rcxignore(repo, tmp_path):
    from rcx import snapshot

    tok = "hf_" + "A" * 34
    (repo / "src" / "cfg.py").write_text(f"TOKEN = '{tok}'\n")
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "x"])
    subprocess.run(["git", "-C", str(repo), "add", "src/cfg.py"])
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "tok"])
    s = snapshot.build(repo, out_dir=tmp_path / "x")
    assert s.blocked and s.blocked[0]["path"] == "src/cfg.py" and s.tar_path is None
    assert not (tmp_path / "x" / "snapshot.tar.gz").exists()
    (repo / ".rcxignore").write_text("src/cfg.py\n")
    subprocess.run(["git", "-C", str(repo), "add", ".rcxignore"])
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "ign"])
    s = snapshot.build(repo, out_dir=tmp_path / "y")
    assert not s.blocked
    assert {"path": "src/cfg.py", "reason": "repo-policy"} in s.excluded


def test_snapshot_modes_and_includes(repo, tmp_path):
    from rcx import snapshot

    (repo / "src" / "train.py").write_text("print('edited')\n")
    (repo / "notes.txt").write_text("untracked\n")
    committed = snapshot.build(repo, write=False)
    work = snapshot.build(repo, mode="worktree", write=False)
    inc = snapshot.build(repo, mode="worktree", includes=["notes.txt"], write=False)
    sha = lambda s: {f["path"]: f["sha256"] for f in s.files}
    assert sha(committed)["src/train.py"] != sha(work)["src/train.py"]
    assert "notes.txt" not in sha(work) and "notes.txt" in sha(inc)
    assert committed.provenance["dirty"] and any("uncommitted" in w for w in committed.warnings)
    with pytest.raises(SystemExit):
        snapshot.build(repo, includes=["../../etc/passwd"], write=False)


def test_pattern_matching():
    from rcx.snapshot import _component_match as m

    assert m("a/b/.venv/x.py", ".venv/")
    assert m("data/x.csv", "/data/") and not m("src/data/x.csv", "/data/")
    assert m("deep/id_ed25519", "id_ed25519*")
    assert m("x/secrets.yaml", "secrets.*")
    assert not m("src/secret_sharing.py", "*secret*.json")


# ------------------------------------------------------------ router ----

def test_router_rules(repo):
    from rcx import router

    W = router.Workload
    assert router.route(W("pytest -q", repo=str(repo), kind="test")).target in ("cpu", "mps")
    d = router.route(W("python train.py", repo=str(repo), params_b=7, method="qlora"))
    assert d.target == "colab" and d.accelerator == "T4"
    d = router.route(W("python train.py", repo=str(repo), params_b=8, method="lora", precision="bf16"))
    assert d.accelerator in ("G4", "A100") and d.vram_est_gb > 16  # 22.5 GB x1.15 headroom > L4 24 GB
    assert router.route(W("x", repo=str(repo), accelerator="A100")).accelerator == "A100"
    with pytest.raises(SystemExit):
        router.route(W("x", repo=str(repo), params_b=70, method="full"))
    (repo / "src" / "q.py").write_text("import bitsandbytes\n")
    d = router.route(W("python src/q.py", repo=str(repo), kind="debug"))
    assert d.target == "colab" and "bitsandbytes" in d.scan["cuda_only"]
    (repo / "src" / "q.py").write_text("import mlx.core as mx\n")
    assert router.route(W("python src/q.py", repo=str(repo))).target == "mlx"


# ------------------------------------------------------------ budget ----

def test_budget_checks():
    from rcx import budget, colabcli

    ok, est, rate = budget.check_job("primary", "T4", 2, usage=colabcli.Usage(100, 0, 0))
    assert ok.ok and est == pytest.approx(rate.cu_per_hour * 2)
    low, *_ = budget.check_job("primary", "T4", 2, usage=colabcli.Usage(12, 0, 0))
    assert not low.ok and any("reserve" in v for v in low.violations)
    busy, *_ = budget.check_job("primary", "T4", 1, usage=colabcli.Usage(100, 3, 2))
    assert any("already active" in v for v in busy.violations)
    long, *_ = budget.check_job("primary", "T4", 20, usage=colabcli.Usage(500, 0, 0))
    assert any("lifetime" in v for v in long.violations)
    pricey, *_ = budget.check_job("primary", "A100", 5, usage=colabcli.Usage(500, 0, 0))
    assert any("per job" in v for v in pricey.violations)
    empty, *_ = budget.check_job("primary", "T4", 1, usage=colabcli.Usage(0, 0, 0))
    assert any("no compute units" in v for v in empty.violations)


# ------------------------------------------------------------ approvals ----

def test_grants_scope_signing_and_tamper(no_keychain_no_dialog):
    from rcx import approval, paths

    g = approval.create_grant(accounts=["primary"], accelerators=["T4", "L4"], max_jobs=2, max_cu=10,
                              max_hours_per_job=2, hours_valid=1, repos=None)
    R = approval.Request
    assert approval.consume_grant(R("run-job", "secondary", "", accelerator="T4", est_cu=1, max_hours=1)) is None
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="A100", est_cu=1, max_hours=1)) is None
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="T4", est_cu=1, max_hours=3)) is None
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="T4", est_cu=20, max_hours=1)) is None
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="T4", est_cu=4, max_hours=1))
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="L4", est_cu=4, max_hours=1))
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="L4", est_cu=1, max_hours=1)) is None
    # tampering invalidates the grant
    data = json.loads(paths.GRANTS.read_text())
    for x in data:
        if x["id"] == g["id"]:
            x["max_jobs"] = 99
    paths.GRANTS.write_text(json.dumps(data))
    assert not [x for x in approval.list_grants() if x["id"] == g["id"]][0]["valid_sig"]
    assert approval.consume_grant(R("run-job", "primary", "", accelerator="T4", est_cu=1, max_hours=1)) is None


def test_denied_approval_raises(no_keychain_no_dialog):
    from rcx import approval

    no_keychain_no_dialog["human"].deny = True
    try:
        with pytest.raises(approval.NotApproved) as e:
            approval.obtain(approval.Request("raw-colab", "primary", "x", accelerator="T4", max_hours=1))
        assert e.value.code == 77
    finally:
        no_keychain_no_dialog["human"].deny = False


def test_repo_authorisation(repo):
    from rcx import approval

    assert approval.repo_status(str(repo)) is None
    with pytest.raises(SystemExit):
        approval.authorize_repo(str(repo), "corporate")
    approval.authorize_repo(str(repo), "research")
    assert approval.repo_status(str(repo))["classification"] == "research"
    approval.revoke_repo(str(repo))
    assert approval.repo_status(str(repo)) is None


def test_agent_context_detection(monkeypatch):
    from rcx import approval

    for k in approval.AGENT_ENV_MARKERS:
        monkeypatch.delenv(k, raising=False)
    assert approval.agent_context() is None
    monkeypatch.setenv("CODEX_THREAD_ID", "x")
    assert approval.agent_context() == "CODEX_THREAD_ID"


# ------------------------------------------------------------ guard ----

def test_guard_parsing_and_passthrough(monkeypatch):
    from rcx import guard

    g, raw, sub, rest = guard.split_globals(["--config=/tmp/a.json", "--logtostderr", "exec", "-s", "x"])
    assert g == {"--config": "/tmp/a.json"} and raw == ["--logtostderr"] and sub == "exec"
    seen = {}

    def fake_execve(path, argv, env):
        seen.update(path=path, argv=argv, env=env)
        raise SystemExit(0)

    monkeypatch.setattr(os, "execve", fake_execve)
    monkeypatch.setenv("RCX_ACCOUNT", "secondary")
    with pytest.raises(SystemExit):
        guard.main(["--config", "/tmp/agent.json", "sessions"])
    assert seen["env"]["RCX_COLAB_PROFILE"] == "secondary"
    assert seen["env"]["PYTHON_KEYRING_BACKEND"] == "rcx_keyring.ProfileKeyring"
    cfg = seen["argv"][seen["argv"].index("--config") + 1]
    assert "/profiles/secondary/agent-" in cfg and seen["argv"][-1] == "sessions"
    monkeypatch.setenv("RCX_ACCOUNT", "nope")
    with pytest.raises(SystemExit):
        guard.main(["sessions"])


def test_guard_provisioning_requires_approval(monkeypatch, no_keychain_no_dialog):
    from rcx import accounts, guard

    monkeypatch.setattr(accounts, "require_verified", lambda a, live=True: None)
    monkeypatch.setattr(os, "execve", lambda *a: (_ for _ in ()).throw(AssertionError("must not exec")))
    monkeypatch.setenv("RCX_ACCOUNT", "primary")
    no_keychain_no_dialog["human"].deny = True
    try:
        with pytest.raises(SystemExit) as e:
            guard.main(["new", "-s", "g1", "--gpu", "T4"])
        assert e.value.code == 77
    finally:
        no_keychain_no_dialog["human"].deny = False
    rc = guard.main(["new", "-s", "g1", "--gpu", "T4"])
    assert rc == 0
    from rcx import ledger

    rts = [r for r in ledger.open_runtimes("primary") if r["session"] == "g1"]
    assert rts and rts[0]["source"] == "wrapper" and rts[0]["rate_hourly"] == pytest.approx(1.5)
    assert ledger.observed_rate("T4")["rate_hourly"] == pytest.approx(1.5)
    # exec on an existing session is a passthrough (no approval)
    no_keychain_no_dialog["human_calls"].clear()
    monkeypatch.setattr(os, "execve", lambda *a: (_ for _ in ()).throw(SystemExit(0)))
    with pytest.raises(SystemExit):
        guard.main(["ssh", "-s", "g1", "--", "nvidia-smi"])
    assert not no_keychain_no_dialog["human_calls"]
    from rcx import colabcli

    colabcli.run("primary", ["stop", "-s", "g1"])


def test_lockfile_transitive_deps_do_not_make_a_repo_cuda_only(tmp_path):
    from rcx import router

    (tmp_path / "pyproject.toml").write_text('[project]\nname="x"\ndependencies=["torch"]\n')
    (tmp_path / "uv.lock").write_text('[[package]]\nname = "triton"\n')
    (tmp_path / "train.py").write_text("import torch\n")
    assert router.scan_repo(str(tmp_path), "python train.py")["cuda_only"] == []
    (tmp_path / "requirements.txt").write_text("bitsandbytes\n")
    assert router.scan_repo(str(tmp_path), "python train.py")["cuda_only"] == ["bitsandbytes"]


def test_colab_env_mode_keeps_compatible_preinstalled_packages():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("runner", Path(__file__).parent.parent / "src/rcx/remote/runner.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    lock = """# generated by rcx from uv.lock
# rcx-declared: numpy>=1.26
# rcx-declared: torch>=2.4
# rcx-declared: peft>=0.13
# rcx-declared: transformers>=4.60
cuda-toolkit==13.0.2 ; sys_platform == 'linux'
cuda-bindings==13.0.3 ; sys_platform == 'linux'
nvidia-cublas==13.1.0 ; sys_platform == 'linux'
numpy==2.3.5
sympy==1.14.0
torch==2.15.0
triton==3.5.0 ; sys_platform == 'linux'
peft==0.17.0
transformers==4.61.0
""".splitlines()
    colab = {"numpy": "2.0.2", "sympy": "1.13.1", "torch": "2.8.0", "transformers": "4.57.0"}
    kept, st = runner.colab_requirements(lock, colab)
    body = [ln for ln in kept if ln and not ln.startswith("#")]
    # frameworks never reinstalled; compatible numpy and transitive sympy kept at Colab's versions;
    # missing peft installed; transformers too old for the declared >=4.60 -> pinned version installed
    assert body == ["peft==0.17.0", "transformers==4.61.0"]
    assert st == {"frameworks": 5, "kept_preinstalled": 2, "install": 2}
    plain = ["numpy>=1.26", "einops", "scipy==1.99"]
    kept, st = runner.colab_requirements(plain, {"numpy": "2.0.2", "scipy": "1.14.1"})
    assert kept == ["einops", "scipy==1.99"] and st["kept_preinstalled"] == 1


def test_config_example_matches_builtin_defaults_and_carries_no_identity():
    from rcx import config, paths

    example = (paths.REMOTE_SRC.parents[2] / "config.example.toml").read_text()
    assert example == config.DEFAULT_TOML
    accounts = tomllib.loads(example)["accounts"]
    assert all(a["email"] == "" and a["local_drive_mount"] == "" for a in accounts.values())
