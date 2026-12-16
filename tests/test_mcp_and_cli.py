"""Tests for new agent-native CLI subcommands (accounts, capacity, queue, config, doctor --json, mcp)
and the optional stdlib JSON-RPC 2.0 MCP server adapter."""
from __future__ import annotations

import io
import json
import shutil

import pytest


@pytest.fixture
def isolated_cli_config(monkeypatch, tmp_path):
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


def test_cli_accounts_capacity_queue_config_and_doctor_json(isolated_cli_config, capsys, monkeypatch):
    from rcx import cli

    # accounts list --json
    assert cli.main(["accounts", "list", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["accounts"]) == 2 and data["validation"]["ok"] is True

    # accounts add + disable + enable + remove via CLI
    assert cli.main(["accounts", "add", "compute_03", "--email", "c3@example.com",
                     "--priority", "30", "--max-concurrent", "1", "--json"]) == 0
    added = json.loads(capsys.readouterr().out)
    assert added["account"] == "compute_03"
    monkeypatch.setenv("FAKE_EMAIL_COMPUTE_03", "c3@example.com")

    assert cli.main(["accounts", "status", "--json"]) == 0
    st_list = json.loads(capsys.readouterr().out)
    assert {x["account"] for x in st_list} == {"primary", "secondary", "compute_03"}

    assert cli.main(["accounts", "disable", "compute_03", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is False
    assert cli.main(["accounts", "enable", "compute_03", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["enabled"] is True

    # capacity --json
    assert cli.main(["capacity", "--accelerator", "T4", "--json"]) == 0
    cap = json.loads(capsys.readouterr().out)
    assert cap["aggregate"]["total_accounts"] == 3
    assert cap["aggregate"]["observability_only_non_transferable"] is True
    assert "local" in cap and "queue" in cap

    # queue --json
    assert cli.main(["queue", "list", "--json"]) == 0
    q = json.loads(capsys.readouterr().out)
    assert "queue" in q and "reservations" in q

    # config validate & migrate --dry-run --json
    assert cli.main(["config", "validate", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["ok"] is True
    assert cli.main(["config", "migrate", "--dry-run", "--json"]) == 0
    mig = json.loads(capsys.readouterr().out)
    assert "validation" in mig

    # doctor --json
    rc_doc = cli.main(["doctor", "--json"])
    doc = json.loads(capsys.readouterr().out)
    assert rc_doc in (0, 1) and "checks" in doc and "validation" in doc

    # remove compute_03
    assert cli.main(["accounts", "remove", "compute_03", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["removed"] is True


def test_mcp_server_protocol_tools_resources_and_redaction(repo, capsys):
    from rcx import cli, mcp_server

    # CLI info subcommand
    assert cli.main(["mcp", "info", "--json"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["optional_adapter"] is True and "rcx_capacity" in info["tools"]

    # Full JSON-RPC 2.0 stdio session
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "rcx_capacity", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call",
         "params": {"name": "rcx_plan", "arguments": {"command": "pytest -q", "repo": str(repo), "kind": "test"}}},
        {"jsonrpc": "2.0", "id": 6, "method": "resources/list"},
        {"jsonrpc": "2.0", "id": 7, "method": "resources/read", "params": {"uri": "rcx://inventory"}},
        {"jsonrpc": "2.0", "id": 8, "method": "tools/call", "params": {"name": "nonexistent_tool", "arguments": {}}},
    ]
    inp = io.StringIO("\n".join(json.dumps(r) for r in reqs) + "\n")
    out = io.StringIO()
    assert mcp_server.serve(stdin=inp, stdout=out) == 0
    responses = [json.loads(line) for line in out.getvalue().strip().splitlines()]
    by_id = {r["id"]: r for r in responses}
    assert len(responses) == 8  # notification produces no response
    assert by_id[1]["result"]["serverInfo"]["name"] == "rcx-compute-mcp"
    assert by_id[2]["result"] == {}
    tool_names = {t["name"] for t in by_id[3]["result"]["tools"]}
    assert {"rcx_accounts_list", "rcx_capacity", "rcx_plan", "rcx_run", "rcx_status", "rcx_queue", "rcx_doctor"} <= tool_names
    # Interactive auth/billing tools must NEVER be exposed over MCP
    assert not any("login" in n or "pay" in n for n in tool_names)
    cap_payload = json.loads(by_id[4]["result"]["content"][0]["text"])
    assert cap_payload["aggregate"]["observability_only_non_transferable"] is True
    plan_payload = json.loads(by_id[5]["result"]["content"][0]["text"])
    assert plan_payload["route"]["target"] in ("cpu", "mps")
    assert len(by_id[6]["result"]["resources"]) >= 4
    inv_res = json.loads(by_id[7]["result"]["contents"][0]["text"])
    assert "accounts" in inv_res and "local" in inv_res
    assert by_id[8]["error"]["code"] == -32601
