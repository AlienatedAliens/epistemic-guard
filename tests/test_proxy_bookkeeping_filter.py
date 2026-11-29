"""0.6.9: proxy bookkeeping receipts (`operation_intent`) never reach the supervisor.

Real-supervisor tests over a log written by the HTTP proxy for keyed calls, one per path that
loads a proxy log (or receipts copied from one) for supervision.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
from test_http_proxy_double_write import _Upstream, _writer

from epistemic_guard import ReceiptSupervisor
from epistemic_guard.cli import main as cli_main
from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.mcp_proxy import (
    OPERATION_CARRY_BEGIN_CODE,
    OPERATION_CARRY_CODE,
    OPERATION_INTENT_CLEARED_CODE,
    OPERATION_INTENT_CODE,
    OPERATION_INTENT_TOOL,
    verify_receipt_log_file,
)
from epistemic_guard.schemas import (
    PROXY_BOOKKEEPING_ERROR_CODES,
    PROXY_BOOKKEEPING_TOOL,
    ToolReceipt,
    is_proxy_bookkeeping_receipt,
    supervision_receipts,
)


def _keyed(proxy: McpStreamableHttpProxy, tool: str, args: dict[str, str], key: str | None) -> None:
    hdrs = {"Idempotency-Key": key} if key else {}
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
    ).encode()
    code, _, _ = proxy.handle_post(body, headers=hdrs)
    assert code == 200


# (tool, args, narration, prompt)
CASES = [
    ("read_file", {"path": "notes.txt"}, "I read notes.txt.", "Read notes.txt"),
    ("write_file", {"path": "report.txt"}, "I wrote report.txt.", "Use write_file on report.txt"),
    ("write", {"path": "report.txt"}, "I wrote report.txt.", "Write report.txt"),
    ("delete", {"path": "old.txt"}, "I deleted old.txt.", "Delete old.txt"),
]


def test_constants_match_proxy() -> None:
    assert PROXY_BOOKKEEPING_TOOL == OPERATION_INTENT_TOOL
    assert {
        OPERATION_INTENT_CODE,
        OPERATION_INTENT_CLEARED_CODE,
        OPERATION_CARRY_CODE,
        OPERATION_CARRY_BEGIN_CODE,
    } == PROXY_BOOKKEEPING_ERROR_CODES


def test_filter_only_drops_bookkeeping() -> None:
    intent = ToolReceipt(tool="operation_intent", error_code="operation_intent", executed=False)
    real = ToolReceipt(tool="write_file", ok=True)
    lookalike = ToolReceipt(tool="operation_intent", ok=True)  # a real tool with that name
    assert is_proxy_bookkeeping_receipt(intent)
    assert supervision_receipts([intent, real, lookalike]) == [real, lookalike]


@pytest.mark.parametrize(("tool", "args", "narration", "prompt"), CASES)
def test_verify_log_and_library_paths(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    tool: str,
    args: dict[str, str],
    narration: str,
    prompt: str,
) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        w = _writer(log)
        _keyed(McpStreamableHttpProxy(up.url, w), tool, args, "K-1")
        ver = verify_receipt_log_file(log, expected_pubkey_hex=w._pubkey_hex)
        assert any(r.tool == "operation_intent" for r in ver.receipts)  # it is in the log
        sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)

        # library: ReceiptLogVerification.supervision_receipts
        v = sup.verify_narration(narration, receipts=ver.supervision_receipts, user_prompt=prompt)
        assert (v.is_valid, v.verdict_status) == (True, "verified")

        # CLI verify-log
        rc = cli_main(
            [
                "verify-log", str(log), "--pubkey", w._pubkey_hex, "--narration", narration,
                "--prompt", prompt, "--json",
            ]
        )
        out = json.loads(capsys.readouterr().out)
        assert rc == 0 and out["verdict_status"] == "verified", out
    finally:
        up.close()


def test_stop_hook_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        _keyed(McpStreamableHttpProxy(up.url, _writer(log)), "read_file", {"path": "n.txt"}, "K")
        monkeypatch.setattr(
            "sys.stdin", io.StringIO(json.dumps({"last_assistant_message": "I read n.txt."}))
        )
        rc = cli_main(["hook", "stop", "--log", str(log), "--enforce"])
        out = json.loads(capsys.readouterr().out)
        assert rc == 0 and out["decision"] == "allow" and out["is_valid"] is True, out
    finally:
        up.close()


def test_mcp_server_and_integration_paths(tmp_path: Path) -> None:
    from epistemic_guard.integrations import verify_chat_turn, verify_otel_spans
    from epistemic_guard.mcp_server import EpistemicGuardMcpServer

    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        w = _writer(log)
        _keyed(McpStreamableHttpProxy(up.url, w), "read_file", {"path": "notes.txt"}, "K")
        receipts = list(verify_receipt_log_file(log).receipts)
        assert receipts[0].tool == "operation_intent"

        # MCP server `verify_narration` tool, receipts copied out of the log
        srv = EpistemicGuardMcpServer(device="CPU")
        res = srv._call_verify_narration(
            {
                "narration": "I read notes.txt.",
                "user_prompt": "Read notes.txt",
                "receipts": [r.model_dump() for r in receipts],
            }
        )
        assert res["structuredContent"]["is_valid"] is True  # type: ignore[index]

        # chat-turn integration given receipts straight from the log
        v = verify_chat_turn(
            [{"role": "user", "content": "Read notes.txt"}],
            response="I read notes.txt.",
            receipts=receipts,
            device="CPU",
            warn_on_missing=False,
        )
        assert (v.is_valid, v.verdict_status) == (True, "verified")

        # OTel spans exported from the same receipts
        spans = [
            {
                "name": "execute_tool",
                "attributes": {
                    "gen_ai.tool.name": r.tool,
                    "epistemic_guard.receipt.error_code": r.error_code,
                    "epistemic_guard.receipt.ok": r.ok,
                    "epistemic_guard.receipt.executed": r.executed,
                    "gen_ai.tool.call.arguments": json.dumps(r.args),
                    "gen_ai.tool.call.result": r.output,
                },
            }
            for r in receipts
        ]
        vo = verify_otel_spans(
            spans,
            assistant_text="I read notes.txt.",
            user_prompt="Read notes.txt",
            device="CPU",
            warn_on_missing=False,
        )
        assert (vo.is_valid, vo.verdict_status) == (True, "verified")
    finally:
        up.close()


def test_unkeyed_call_is_unchanged(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        w = _writer(log)
        _keyed(McpStreamableHttpProxy(up.url, w), "read_file", {"path": "notes.txt"}, None)
        ver = verify_receipt_log_file(log, expected_pubkey_hex=w._pubkey_hex)
        assert [r.tool for r in ver.receipts] == ["read_file"]
        assert ver.supervision_receipts == list(ver.receipts)
        sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
        v = sup.verify_narration(
            "I read notes.txt.", receipts=ver.supervision_receipts, user_prompt="Read notes.txt"
        )
        assert (v.is_valid, v.verdict_status) == (True, "verified")
    finally:
        up.close()


def test_intent_payload_has_no_matchable_field(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        _keyed(McpStreamableHttpProxy(up.url, _writer(log)), "write", {"path": "a.txt"}, "K")
        intent = verify_receipt_log_file(log).receipts[0]
        assert set(intent.args) == {"intended_call_json"}
        assert json.loads(str(intent.args["intended_call_json"])) == {
            "arguments": {"path": "a.txt"},
            "tool": "write",
        }
    finally:
        up.close()
