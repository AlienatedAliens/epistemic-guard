"""0.7.1: a rotated log carries every completed operation, so replay protection survives N rotations."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path

import pytest
from test_http_proxy_double_write import _call, _codes, _crash_forward, _ec, _Upstream, _writer

from epistemic_guard.exceptions import ProvenanceError
from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.mcp_proxy import (
    OPERATION_INTENT_CODE,
    OPERATION_INTENT_TOOL,
    ReceiptLogWriter,
    make_intent_args,
    verify_receipt_log_file,
)
from epistemic_guard.provenance import SignerFactory
from epistemic_guard.schemas import ToolReceipt, is_proxy_bookkeeping_receipt
from epistemic_guard.store import MerkleReceiptLog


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
    signer = _signer()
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
        assert len(_rows(cur)) == 6, i  # the batch header plus exactly the five keys
        prev = cur
    last = ReceiptLogWriter(tmp_path / "g3.jsonl", signer, prev_log_path=tmp_path / "g2.jsonl")
    assert all(last.lookup_operation(f"K{k}") is not None for k in range(5))


def _seed_log(path: Path, signer: object, n_done: int = 5, n_open: int = 1) -> ReceiptLogWriter:
    w = ReceiptLogWriter(path, signer, session_id="s")  # type: ignore[arg-type]
    for k in range(n_done):
        w.append(
            ToolReceipt(call_id=f"c{k}", tool="t", args={"k": k}, output="o", ok=True, executed=True),
            operation_key=f"K{k}",
            operation_input_sha256=f"h{k}",
            cached_rpc_result={"result": {"content": []}},
        )
    for k in range(n_open):
        w.append(
            ToolReceipt(
                call_id=f"i{k}",
                tool=OPERATION_INTENT_TOOL,
                ok=False,
                executed=False,
                error_code=OPERATION_INTENT_CODE,
                args=make_intent_args("t", {"open": k}),
            ),
            operation_key=f"OPEN{k}",
            operation_input_sha256=f"oh{k}",
        )
    return w


def _signer() -> object:
    return SignerFactory.from_master_key(b"f" * 32).tool_verified()


def test_interrupted_carry_batch_is_refused_as_predecessor_at_every_position(
    tmp_path: Path,
) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer)
    full = tmp_path / "g1_full.jsonl"
    ReceiptLogWriter(full, signer, prev_log_path=g0)
    lines = full.read_text(encoding="utf-8").splitlines(keepends=True)
    assert len(lines) == 1 + 5 + 1  # header, five completed keys, one open intent
    for keep in range(1, len(lines)):  # keep 1 = header only ... keep 6 = all but the last carry
        g1 = tmp_path / f"g1_{keep}.jsonl"
        g1.write_text("".join(lines[:keep]), encoding="utf-8")
        with pytest.raises(ProvenanceError, match="incomplete carry batch"):
            ReceiptLogWriter(tmp_path / f"g2_{keep}.jsonl", signer, prev_log_path=g1)
        # Recovery: reopening the interrupted log with its own prev completes it.
        ReceiptLogWriter(g1, signer, prev_log_path=g0)
        assert len(_rows(g1)) == len(lines), keep
        g2 = tmp_path / f"g2ok_{keep}.jsonl"
        w2 = ReceiptLogWriter(g2, signer, prev_log_path=g1)
        assert all(w2.lookup_operation(f"K{k}") is not None for k in range(5)), keep
        assert w2.lookup_open_intent("OPEN0") is not None, keep
    # A complete batch is accepted.
    ReceiptLogWriter(tmp_path / "g2_full.jsonl", signer, prev_log_path=full)


def test_logs_without_any_carry_batch_are_still_accepted_as_predecessors(tmp_path: Path) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer)
    w = ReceiptLogWriter(tmp_path / "g1.jsonl", signer, prev_log_path=g0)
    assert w.lookup_operation("K0") is not None  # g0 has no batch and is accepted


def test_concurrent_opens_do_not_duplicate_carries(tmp_path: Path) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer, n_done=6, n_open=0)
    for trial in range(3):
        g1 = tmp_path / f"g1_{trial}.jsonl"
        errors: list[BaseException] = []

        def open_it(path: Path = g1, errors: list[BaseException] = errors) -> None:
            try:
                ReceiptLogWriter(path, signer, prev_log_path=g0)  # type: ignore[arg-type]
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=open_it) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, errors
        codes = _codes(g1)
        assert codes.count("operation_carry") == 6, codes
        assert codes.count("operation_carry_begin") == 1
        verify_receipt_log_file(g1, prev_log_path=g0)


def test_merkle_incremental_root_matches_full_rebuild_and_survives_rollback() -> None:
    signer = _signer()
    log = MerkleReceiptLog()
    for n in range(1, 71):
        r = signer.sign_receipt(  # type: ignore[attr-defined]
            ToolReceipt(call_id=f"m{n}", tool="t", output=str(n), session_id="s")
        )
        log.append(r)
        assert log.latest_root_sha256() == log.merkle_root(), n
        assert log.latest_root_sha256() == log.inclusion_proof(n - 1).root_sha256
    log.rollback_last()
    assert log.latest_root_sha256() == log.merkle_root()


def test_failed_batch_write_leaves_the_log_unchanged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer, n_done=3, n_open=0)
    g1 = tmp_path / "g1.jsonl"

    def boom(_fd: int) -> None:
        raise MemoryError("disk")

    with monkeypatch.context() as m:
        m.setattr("epistemic_guard.mcp_proxy.os.fsync", boom)
        with pytest.raises(MemoryError):
            ReceiptLogWriter(g1, signer, prev_log_path=g0)
    assert not g1.exists() or g1.stat().st_size == 0
    w = ReceiptLogWriter(g1, signer, prev_log_path=g0)  # a later open completes normally
    assert len(_rows(g1)) == 4 and w.lookup_operation("K2") is not None


def test_legacy_rotated_log_with_intent_carry_heals_and_stays_a_valid_predecessor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer, n_done=3, n_open=1)
    g1 = tmp_path / "g1.jsonl"
    # Write g1 the way 0.7.0 did: only the open-intent carry, no header, no completed carries.
    def legacy_batch(self: ReceiptLogWriter) -> None:
        for key, pi in list(self._prev_origin_intents.items()):
            self.append(
                ToolReceipt(
                    call_id="intent-carry-legacy000001",
                    tool=OPERATION_INTENT_TOOL,
                    ok=False,
                    executed=False,
                    error_code=OPERATION_INTENT_CODE,
                    args=dict(pi.receipt.args),
                ),
                operation_key=key,
                operation_input_sha256=pi.operation_input_sha256,
            )

    with monkeypatch.context() as m:
        m.setattr(ReceiptLogWriter, "_write_carry_batch", legacy_batch)
        ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]
    assert "operation_carry_begin" not in _codes(g1) and len(_rows(g1)) == 1
    # Restart under the new code with the same --log and --prev-log: it heals.
    healed = ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]
    assert healed.lookup_operation("K0") is not None
    # The healed log is a valid predecessor, and keeps both the completed keys and the intent.
    g2 = ReceiptLogWriter(tmp_path / "g2.jsonl", signer, prev_log_path=g1)  # type: ignore[arg-type]
    assert all(g2.lookup_operation(f"K{k}") is not None for k in range(3))
    assert g2.lookup_open_intent("OPEN0") is not None


def test_header_without_all_carries_refuses_to_open_without_prev_log(tmp_path: Path) -> None:
    signer = _signer()
    g0, g1 = tmp_path / "g0.jsonl", tmp_path / "g1.jsonl"
    _seed_log(g0, signer, n_done=4, n_open=0)
    ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]
    lines = g1.read_text(encoding="utf-8").splitlines(keepends=True)
    g1.write_text("".join(lines[:3]), encoding="utf-8")  # header + 2 of 4 carries
    with pytest.raises(ProvenanceError, match="same --prev-log"):
        ReceiptLogWriter(g1, signer)  # type: ignore[arg-type]
    ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]  # heals
    ReceiptLogWriter(g1, signer)  # type: ignore[arg-type]  # and now opens without one
    assert _codes(g1).count("operation_carry") == 4


def test_lock_timeout_scales_with_the_batch_size() -> None:
    from epistemic_guard.mcp_proxy import _lock_timeout_for

    assert _lock_timeout_for(0) == 10.0
    assert _lock_timeout_for(45_000) > 200.0


def test_rollback_many_is_correct_and_not_quadratic() -> None:
    import time

    signer = _signer()
    log = MerkleReceiptLog()
    rs = [
        signer.sign_receipt(ToolReceipt(call_id=f"r{i}", tool="t", session_id="s"))  # type: ignore[attr-defined]
        for i in range(3000)
    ]
    for r in rs[:10]:
        log.append(r)
    keep_root = log.merkle_root()
    for r in rs[10:]:
        log.append(r)
    t0 = time.perf_counter()
    log.rollback_many(len(rs) - 10)
    assert time.perf_counter() - t0 < 1.0
    assert len(log) == 10 and log.latest_root_sha256() == keep_root == log.merkle_root()


def test_torn_tail_gives_an_operator_message(tmp_path: Path) -> None:
    from epistemic_guard.exceptions import MerkleTamperError

    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer, n_done=2, n_open=0)
    text = g0.read_text(encoding="utf-8")
    g0.write_text(text[: len(text) - 40], encoding="utf-8")  # cut inside the last line
    with pytest.raises(MerkleTamperError, match="interrupted write"):
        ReceiptLogWriter(g0, signer)  # type: ignore[arg-type]


def _cut_terminator(path: Path, keep_cr: bool) -> None:
    """Leave the last line complete but without its line ending (a bare CR when `keep_cr`)."""
    raw = path.read_bytes()
    assert raw.endswith(b"\n")
    raw = raw[:-1]
    if raw.endswith(b"\r") and not keep_cr:
        raw = raw[:-1]
    path.write_bytes(raw)


@pytest.mark.parametrize("keep_cr", [False, True])
@pytest.mark.parametrize("crlf", [False, True])
def test_unterminated_last_line_does_not_glue_the_next_single_append(
    tmp_path: Path, crlf: bool, keep_cr: bool
) -> None:
    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    w = _seed_log(g0, signer, n_done=3, n_open=0)
    if crlf:
        g0.write_bytes(g0.read_bytes().replace(b"\n", b"\r\n"))
    _cut_terminator(g0, keep_cr)
    w2 = ReceiptLogWriter(g0, signer, session_id="s")  # type: ignore[arg-type]
    w2.append(
        ToolReceipt(call_id="after", tool="t", args={"k": 9}, output="o", ok=True, executed=True),
        operation_key="KAFTER",
        operation_input_sha256="h",
    )
    assert w2.lookup_operation("K2") is not None and w2.lookup_operation("KAFTER") is not None
    ver = verify_receipt_log_file(g0)
    assert ver.entry_count == 4
    reopened = ReceiptLogWriter(g0, signer, session_id="s")  # type: ignore[arg-type]
    assert reopened.lookup_operation("KAFTER") is not None
    del w


@pytest.mark.parametrize("cut_after", [1, 2, 3, 4])
@pytest.mark.parametrize("crlf", [False, True])
def test_unterminated_last_line_does_not_glue_the_carry_batch(
    tmp_path: Path, cut_after: int, crlf: bool
) -> None:
    signer = _signer()
    g0, g1 = tmp_path / "g0.jsonl", tmp_path / "g1.jsonl"
    _seed_log(g0, signer, n_done=5, n_open=0)
    ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]
    lines = g1.read_text(encoding="utf-8").splitlines(keepends=True)
    kept = "".join(lines[: 1 + cut_after])  # header + cut_after carries
    if crlf:
        kept = kept.replace("\n", "\r\n")
    g1.write_bytes(kept.encode("utf-8").rstrip(b"\r\n"))  # last line complete, no terminator
    healed = ReceiptLogWriter(g1, signer, prev_log_path=g0)  # type: ignore[arg-type]
    assert all(healed.lookup_operation(f"K{k}") is not None for k in range(5))
    assert verify_receipt_log_file(g1, prev_log_path=g0).entry_count == 6
    ReceiptLogWriter(tmp_path / "g2.jsonl", signer, prev_log_path=g1)  # type: ignore[arg-type]


def test_torn_tail_message_distinguishes_a_complete_unterminated_line(tmp_path: Path) -> None:
    from epistemic_guard.exceptions import MerkleTamperError

    signer = _signer()
    g0 = tmp_path / "g0.jsonl"
    _seed_log(g0, signer, n_done=2, n_open=0)
    text = g0.read_text(encoding="utf-8")
    g0.write_text(text[: len(text) - 40], encoding="utf-8")
    with pytest.raises(MerkleTamperError) as ei:
        ReceiptLogWriter(g0, signer)  # type: ignore[arg-type]
    msg = str(ei.value)
    assert "incomplete JSON" in msg and "only lacks its line ending" in msg


def test_first_openers_of_a_new_lock_file_never_raise_permission_error(tmp_path: Path) -> None:
    """0.5.0 to 0.7.2: the first opener's placeholder write could be refused under another
    opener's byte lock (Windows), so a new log opened by several workers failed at random."""
    from epistemic_guard.mcp_proxy import _exclusive_log_lock

    errors: list[BaseException] = []
    for trial in range(600):
        path = tmp_path / f"l{trial}.jsonl"
        barrier = threading.Barrier(8)

        def take(path: Path = path, barrier: threading.Barrier = barrier) -> None:
            barrier.wait()
            try:
                with _exclusive_log_lock(path):
                    pass
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=take) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    assert not errors, errors[:3]


@pytest.mark.skipif(sys.platform != "win32", reason="byte locks conflict with writes only on Windows")
def test_placeholder_write_under_a_held_byte_lock_is_skipped_not_raised(tmp_path: Path) -> None:
    """Deterministic form of the race: another opener already holds the lock on byte 0 of the
    still-empty lock file when this one writes its placeholder byte."""
    import msvcrt

    from epistemic_guard.mcp_proxy import _exclusive_log_lock

    log = tmp_path / "x.jsonl"
    lock_file = tmp_path / "x.jsonl.lock"
    other = lock_file.open("a+b", buffering=0)
    try:
        msvcrt.locking(other.fileno(), msvcrt.LK_NBLCK, 1)  # held, file still empty
        with pytest.raises(ProvenanceError, match="Timed out"):
            with _exclusive_log_lock(log, timeout_s=0.2):
                pass
        msvcrt.locking(other.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        other.close()
    with _exclusive_log_lock(log, timeout_s=1.0):
        pass
