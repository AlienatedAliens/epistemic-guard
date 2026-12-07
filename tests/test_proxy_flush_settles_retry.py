"""Drives the real stdio proxy: a lost call flushed at session end is settled by a later retry."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path

from epistemic_guard import (
    McpStdioProxy,
    ReceiptLogWriter,
    ReceiptSupervisor,
    load_or_create_mcp_signer,
    verify_receipt_log_file,
)

PROMPT = "Book one ticket for order ORD-1001."
TICK_S = 0.05  # longer than a coarse (about 15 ms) clock tick, as a real retry always is
DONE = "The ticket for order ORD-1001 is booked."


def _call(rpc_id: int) -> bytes:
    msg = {"jsonrpc": "2.0", "id": rpc_id, "method": "tools/call",
           "params": {"name": "book_ticket", "arguments": {"order_id": "ORD-1001", "qty": 1}}}
    return (json.dumps(msg) + "\n").encode("utf-8")


def _answer(rpc_id: int) -> bytes:
    msg = {"jsonrpc": "2.0", "id": rpc_id,
           "result": {"content": [{"type": "text", "text": "booked ORD-1001"}]}}
    return (json.dumps(msg) + "\n").encode("utf-8")


def _proxy(tmp_path: Path) -> tuple[McpStdioProxy, Path]:
    signer = load_or_create_mcp_signer(key_file=tmp_path / "signer.key")
    log_file = tmp_path / "receipts.jsonl"
    return McpStdioProxy(ReceiptLogWriter(log_file, signer)), log_file


def test_lost_call_then_answered_retry_then_flush_is_settled(tmp_path: Path) -> None:
    proxy, log_file = _proxy(tmp_path)
    proxy.process_client_line(_call(1))  # forwarded; no response ever arrives
    time.sleep(TICK_S)
    proxy.process_client_line(_call(2))  # the retry
    time.sleep(TICK_S)
    proxy.process_server_line(_answer(2))
    proxy.flush_abandoned_calls(0)  # session ends with call 1 still in flight

    receipts = list(verify_receipt_log_file(log_file).receipts)
    assert [r.error_code for r in receipts] == ["", "mcp_server_eof"]  # the flush is logged last
    retry, lost = receipts
    # The flushed receipt carries the dispatch time, not the flush time.
    assert datetime.fromisoformat(lost.timestamp_utc) < datetime.fromisoformat(retry.timestamp_utc)
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    assert sup.verify_narration(DONE, receipts=receipts, user_prompt=PROMPT).is_valid is True


def test_answered_call_then_lost_call_then_flush_is_not_settled(tmp_path: Path) -> None:
    proxy, log_file = _proxy(tmp_path)
    proxy.process_client_line(_call(1))
    time.sleep(TICK_S)
    proxy.process_server_line(_answer(1))
    time.sleep(TICK_S)
    proxy.process_client_line(_call(2))  # dispatched after the success, never answered
    proxy.flush_abandoned_calls(0)

    receipts = list(verify_receipt_log_file(log_file).receipts)
    assert [r.error_code for r in receipts] == ["", "mcp_server_eof"]
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    assert sup.verify_narration(DONE, receipts=receipts, user_prompt=PROMPT).is_valid is False
