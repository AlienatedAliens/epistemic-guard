"""0.7.1: a rotated log carries every completed operation, so replay protection survives N rotations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from test_http_proxy_double_write import _call, _codes, _crash_forward, _ec, _Upstream, _writer

from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.mcp_proxy import ReceiptLogWriter, verify_receipt_log_file
from epistemic_guard.schemas import ToolReceipt, is_proxy_bookkeeping_receipt


def _chain(tmp_path: Path, n: int) -> list[Path]:
    return [tmp_path / f"g{i}.jsonl" for i in range(n)]


def _rows(log: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]


def _carried_keys(log: Path) -> list[object]:
    return [r["operation_key"] for r in _rows(log) if r["receipt"]["error_code"] == "operation_carry"]  # type: ignore[index]


def _rotate_with_work(
    up: _Upstream, logs: list[Path], upto: int, start: int = 1
) -> McpStreamableHttpProxy:
    """Open logs[start..upto], each with prev = the one before it, one unrelated call in each."""
    proxy: McpStreamableHttpProxy | None = None
    for i in range(start, upto + 1):
        proxy = McpStreamableHttpProxy(up.url, _writer(logs[i], prev=logs[i - 1]))
        assert _call(proxy, f"other-{i}", rid=100 + i, path=f"o{i}.txt")[0] == 200
    assert proxy is not None
    return proxy


@pytest.mark.parametrize("rotations", [2, 3, 4])
def test_completed_key_replays_and_is_not_forwarded_at_every_generation(
    tmp_path: Path, rotations: int
) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, rotations + 1)
        first = McpStreamableHttpProxy(up.url, _writer(logs[0]))
        c, _, _ = _call(first, "K1")
        assert c == 200 and up.effects == 1
        for i in range(1, rotations + 1):
            proxy = McpStreamableHttpProxy(up.url, _writer(logs[i], prev=logs[i - 1]))
            before = up.effects
            code, hdrs, _ = _call(proxy, "K1", rid=10 + i)
            assert code == 200, i
            assert hdrs["X-Epistemic-Guard-Replayed"] == "true", i
            assert up.effects == before, f"generation {i} forwarded a completed key again"
            # The log is made self-sufficient: the key is in THIS log, once.
            assert _carried_keys(logs[i]).count("K1") == 1
            assert _call(proxy, f"other-{i}", rid=50 + i, path=f"o{i}.txt")[0] == 200
        assert up.effects == 1 + rotations  # one K1 write plus one unrelated call per generation
    finally:
        up.close()


def test_receipt_id_lookup_and_get_receipts_work_after_rotations(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 4)
        first = McpStreamableHttpProxy(up.url, _writer(logs[0]))
        _call(first, "K1")
        orig = next(r for r in _rows(logs[0]) if r["operation_key"] == "K1" and not r["receipt"]["error_code"])  # type: ignore[index]
        orig_id = orig["receipt"]["call_id"]  # type: ignore[index]
        proxy = _rotate_with_work(up, logs, 3)
        by_key = proxy.writer.lookup_receipt_or_operation("K1")
        by_id = proxy.writer.lookup_receipt_or_operation(str(orig_id))
        assert by_key is not None and by_id is not None
        assert by_id.receipt.call_id == orig_id == by_key.receipt.call_id
        assert by_key.receipt.tool == "write_file" and by_key.receipt.executed
        status, doc = proxy.recover_operation("K1")
        assert status == 200 and doc["call_id"] == orig_id and doc["status"] == "committed"
        status2, doc2 = proxy.recover_operation(str(orig_id))
        assert status2 == 200 and doc2["call_id"] == orig_id
        assert doc["cached_rpc_result"] is not None
    finally:
        up.close()


def test_same_key_with_different_args_is_refused_after_rotations(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 4)
        _call(McpStreamableHttpProxy(up.url, _writer(logs[0])), "K1", path="a.txt")
        proxy = _rotate_with_work(up, logs, 3)
        before = up.effects
        code, _, doc = _call(proxy, "K1", rid=9, path="DIFFERENT.txt")
        assert code == 409 and _ec(doc) == "idempotency_parameter_mismatch"
        assert up.effects == before
        # Identical arguments still replay.
        code2, hdrs2, _ = _call(proxy, "K1", rid=10, path="a.txt")
        assert code2 == 200 and hdrs2["X-Epistemic-Guard-Replayed"] == "true"
        assert up.effects == before
    finally:
        up.close()


def test_open_intent_still_carries_next_to_completed_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 4)
        w0 = McpStreamableHttpProxy(up.url, _writer(logs[0]))
        _call(w0, "K-done")
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(w0, "K-open", rid=2)
        proxy = _rotate_with_work(up, logs, 3)
        before = up.effects
        c, _, doc = _call(proxy, "K-open", rid=7)
        assert c == 409 and _ec(doc) == "operation_in_doubt"
        c2, h2, _ = _call(proxy, "K-done", rid=8)
        assert c2 == 200 and h2["X-Epistemic-Guard-Replayed"] == "true"
        assert up.effects == before
    finally:
        up.close()


@pytest.mark.parametrize("outcome", ["executed", "not-executed"])
def test_resolved_in_doubt_key_survives_two_rotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 4)
        w0 = McpStreamableHttpProxy(up.url, _writer(logs[0]))
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(w0, "K-res")
        p1 = McpStreamableHttpProxy(up.url, _writer(logs[1], prev=logs[0]))
        p1.resolve_operation("K-res", outcome)
        if outcome == "not-executed":
            # The retry is forwarded once and completes; THEN it must survive rotations.
            assert _call(p1, "K-res", rid=2)[0] == 200
        before = up.effects
        proxy = _rotate_with_work(up, logs, 3, start=2)
        c, h, _ = _call(proxy, "K-res", rid=9)
        assert c == 200 and h["X-Epistemic-Guard-Replayed"] == "true"
        assert up.effects == before + 2  # only the two unrelated calls
    finally:
        up.close()


def test_rotation_is_idempotent_when_the_head_log_is_opened_twice(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 3)
        _call(McpStreamableHttpProxy(up.url, _writer(logs[0])), "K1")
        _writer(logs[1], prev=logs[0])
        n1 = len(_rows(logs[1]))
        _writer(logs[1], prev=logs[0])
        _writer(logs[1], prev=logs[0])
        assert len(_rows(logs[1])) == n1 and _codes(logs[1]).count("operation_carry") == 1
        _writer(logs[2], prev=logs[1])
        n2 = len(_rows(logs[2]))
        _writer(logs[2], prev=logs[1])
        assert len(_rows(logs[2])) == n2 and _codes(logs[2]).count("operation_carry") == 1
        # Keys that are not carried: a rotation of a log with no completed keys adds nothing.
    finally:
        up.close()


def test_carried_entries_are_bookkeeping_not_tool_calls(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        logs = _chain(tmp_path, 4)
        _call(McpStreamableHttpProxy(up.url, _writer(logs[0])), "K1")
        _rotate_with_work(up, logs, 3)
        for i in range(1, 4):
            ver = verify_receipt_log_file(logs[i], prev_log_path=logs[i - 1])
            carries = [r for r in ver.receipts if r.error_code == "operation_carry"]
            assert carries, i
            assert all(is_proxy_bookkeeping_receipt(r) for r in carries)
            assert all(not r.ok and not r.executed for r in carries)
            sup = ver.supervision_receipts
            assert not any(r.error_code == "operation_carry" for r in sup)
            # No carried copy of the K1 write reaches the supervisor: only this log's own work.
            assert [r.args.get("path") for r in sup] == [f"o{i}.txt"]
        # The original write is counted once across the whole chain.
        executed_k1 = [
            r
            for p in logs
            for r in verify_receipt_log_file(p).supervision_receipts
            if r.args.get("path") == "a.txt" and r.executed
        ]
        assert len(executed_k1) == 1
    finally:
        up.close()


def test_growth_is_one_carry_per_completed_key_per_rotation(tmp_path: Path) -> None:
    signer = _writer(tmp_path / "x.jsonl").__dict__["_signer"]
    w0 = ReceiptLogWriter(tmp_path / "g0.jsonl", signer, session_id="s")
    for k in range(5):
        w0.append(
            ToolReceipt(call_id=f"c{k}", tool="t", args={"k": k}, output="o", ok=True, executed=True),
            operation_key=f"K{k}",
            operation_input_sha256=f"h{k}",
            cached_rpc_result={"result": {"content": []}},
        )
    prev = tmp_path / "g0.jsonl"
    for i in range(1, 4):
        cur = tmp_path / f"g{i}.jsonl"
        ReceiptLogWriter(cur, signer, prev_log_path=prev)
        assert len(_rows(cur)) == 5, i  # exactly the five keys, nothing else
        prev = cur
    last = ReceiptLogWriter(tmp_path / "g3.jsonl", signer, prev_log_path=tmp_path / "g2.jsonl")
    assert all(last.lookup_operation(f"K{k}") is not None for k in range(5))
