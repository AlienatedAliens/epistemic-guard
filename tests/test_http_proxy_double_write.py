"""0.6.9 wire-layer tests: in-flight same-key guard and crash-window intent record."""

from __future__ import annotations

import http.server
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest

from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.mcp_proxy import ReceiptLogWriter
from epistemic_guard.provenance import SignerFactory
from epistemic_guard.schemas import ToolReceipt


class _Upstream:
    """Slow fake MCP upstream that counts executed `tools/call` requests per key."""

    def __init__(self, delay_s: float = 0.0, status: int = 200, empty_ok: bool = False) -> None:
        self.empty_ok = empty_ok
        self.delay_s = delay_s
        self.status = status
        self.effects = 0
        self.lock = threading.Lock()
        outer = self

        class _H(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                del format, args

            def do_POST(self) -> None:  # noqa: N802
                n = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(n).decode("utf-8"))
                time.sleep(outer.delay_s)
                with outer.lock:
                    outer.effects += 1
                if outer.status != 200:
                    self.send_response(outer.status)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if outer.empty_ok:
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                body = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req.get("id"),
                        "result": {"content": [{"type": "text", "text": "done"}]},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _H)
        self.srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/mcp"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def _writer(path: Path, prev: Path | None = None) -> ReceiptLogWriter:
    signer = SignerFactory.from_master_key(b"\x66" * 32).tool_verified()
    if prev is not None:
        return ReceiptLogWriter(path, signer, prev_log_path=prev)
    return ReceiptLogWriter(path, signer, session_id="sess-double-write")


def _call(
    proxy: McpStreamableHttpProxy,
    key: str | None,
    *,
    rid: int = 1,
    path: str = "a.txt",
) -> tuple[int, dict[str, str], dict[str, object]]:
    hdrs = {"Idempotency-Key": key} if key else {}
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "tools/call",
            "params": {"name": "write_file", "arguments": {"path": path}},
        }
    ).encode("utf-8")
    code, out_hdrs, out = proxy.handle_post(body, headers=hdrs)
    return code, out_hdrs, (json.loads(out.decode("utf-8")) if out else {})


@pytest.fixture
def upstream() -> Iterator[_Upstream]:
    up = _Upstream(delay_s=0.4)
    yield up
    up.close()


def test_same_key_concurrent_calls_execute_once(tmp_path: Path, upstream: _Upstream) -> None:
    proxy = McpStreamableHttpProxy(upstream.url, _writer(tmp_path / "r.jsonl"))
    results: list[tuple[int, dict[str, str], dict[str, object]]] = []
    rlock = threading.Lock()

    def worker(i: int) -> None:
        r = _call(proxy, "K-race", rid=i)
        with rlock:
            results.append(r)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    assert len(results) == 6
    assert upstream.effects == 1
    replays = [h for _, h, _ in results if h.get("X-Epistemic-Guard-Replayed") == "true"]
    assert len(replays) == 5
    assert all(c == 200 for c, _, _ in results)
    assert all("result" in doc for _, _, doc in results)


def test_different_keys_stay_concurrent(tmp_path: Path, upstream: _Upstream) -> None:
    proxy = McpStreamableHttpProxy(upstream.url, _writer(tmp_path / "r.jsonl"))
    t0 = time.monotonic()
    threads = [
        threading.Thread(target=_call, args=(proxy, f"K-{i}"), kwargs={"rid": i})
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=20)
    elapsed = time.monotonic() - t0
    assert upstream.effects == 5
    # Serialised execution would take about 5 * 0.4 s; concurrent is close to one delay.
    assert elapsed < 1.5


def test_in_flight_waiter_sees_first_calls_indeterminate_outcome(tmp_path: Path) -> None:
    """If the first call's transport dies, the waiting duplicate is not forwarded."""
    up = _Upstream(delay_s=0.0)
    proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"), timeout_s=0.2)
    up.delay_s = 0.6  # first call times out at the proxy (indeterminate), upstream still applies
    out: list[tuple[int, dict[str, str], dict[str, object]]] = []
    t1 = threading.Thread(target=lambda: out.append(_call(proxy, "K-drop", rid=1)))
    t1.start()
    time.sleep(0.05)
    t2 = threading.Thread(target=lambda: out.append(_call(proxy, "K-drop", rid=2)))
    t2.start()
    t1.join(timeout=20)
    t2.join(timeout=20)
    time.sleep(0.8)
    try:
        assert up.effects == 1
        codes = sorted(
            str(doc.get("error", {}).get("data", {}).get("error_code"))  # type: ignore[union-attr]
            for _, _, doc in out
        )
        assert codes == ["mcp_http_upstream_indeterminate", "operation_in_doubt"]
    finally:
        up.close()


def test_crash_after_intent_before_completion_is_not_re_executed(tmp_path: Path) -> None:
    """Simulated crash: the intent is on disk, no completion. A new proxy/writer built from the
    log must refuse to execute a same-key retry and record an indeterminate receipt.
    """
    up = _Upstream(delay_s=0.0)
    log = tmp_path / "r.jsonl"
    try:
        # Process 1 dies after the intent append and before forwarding finishes.
        crashing = McpStreamableHttpProxy(up.url, _writer(log))

        def boom(*_a: object, **_k: object) -> object:
            raise SystemExit("simulated crash")

        original = McpStreamableHttpProxy._open_upstream
        McpStreamableHttpProxy._open_upstream = boom  # type: ignore[method-assign,assignment]
        try:
            with pytest.raises(SystemExit):
                _call(crashing, "K-crash")
        finally:
            McpStreamableHttpProxy._open_upstream = original  # type: ignore[method-assign]
        assert up.effects == 0
        lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
        assert [ln["receipt"]["error_code"] for ln in lines] == ["operation_intent"]

        # Process 2 starts from the same log.
        restarted = McpStreamableHttpProxy(up.url, _writer(log))
        code, hdrs, doc = _call(restarted, "K-crash", rid=9)
        assert code == 409
        assert doc["error"]["code"] == -32003  # type: ignore[index]
        assert doc["error"]["data"]["error_code"] == "operation_in_doubt"  # type: ignore[index]
        assert hdrs["X-Epistemic-Guard-Outcome"] == "operation_in_doubt"
        assert up.effects == 0
        last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        assert last["receipt"]["error_code"] == "mcp_http_upstream_indeterminate"
        assert last["receipt"]["executed"] is True and last["receipt"]["ok"] is False
        # A retry with different parameters keeps the existing refusal.
        code2, _, doc2 = _call(restarted, "K-crash", rid=10, path="other.txt")
        assert code2 == 409 and doc2["error"]["code"] == -32602  # type: ignore[index]
        assert up.effects == 0
    finally:
        up.close()


def test_normal_completion_closes_intent_and_replays(tmp_path: Path) -> None:
    up = _Upstream(delay_s=0.0)
    log = tmp_path / "r.jsonl"
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        c1, h1, _ = _call(proxy, "K-ok")
        assert c1 == 200 and h1["X-Epistemic-Guard-Idempotency"] == "miss"
        # Fresh process from the log: replays, does not report in doubt.
        again = McpStreamableHttpProxy(up.url, _writer(log))
        c2, h2, _ = _call(again, "K-ok", rid=2)
        assert c2 == 200 and h2["X-Epistemic-Guard-Replayed"] == "true"
        assert h2["X-Epistemic-Guard-Idempotency"] == "hit"
        assert up.effects == 1
        _, h3, _ = _call(again, None, rid=3)
        assert h3["X-Epistemic-Guard-Idempotency"] == "none"
    finally:
        up.close()


def test_upstream_rejection_before_execution_clears_intent(tmp_path: Path) -> None:
    """HTTP 4xx from the upstream means it was not executed, so a retry may be forwarded."""
    up = _Upstream(delay_s=0.0, status=401)
    log = tmp_path / "r.jsonl"
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        c1, _, _ = _call(proxy, "K-401")
        assert c1 == 401
        up.status = 200
        c2, _, doc = _call(proxy, "K-401", rid=2)
        assert c2 == 200 and "result" in doc
        assert up.effects == 2
    finally:
        up.close()


def test_get_receipts_reports_in_doubt_for_unfinished_key(tmp_path: Path) -> None:
    up = _Upstream(delay_s=0.0)
    log = tmp_path / "r.jsonl"
    try:
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        with pytest.MonkeyPatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(proxy, "K-get")
        code, doc = proxy.recover_operation("K-get")
        assert code == 409 and doc["status"] == "in_doubt"
    finally:
        up.close()



# ---- 0.6.9 review follow-ups -------------------------------------------------------------


def _crash_forward(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*_a: object, **_k: object) -> object:
        raise SystemExit("simulated crash")

    monkeypatch.setattr(McpStreamableHttpProxy, "_open_upstream", boom)


def _codes(log: Path) -> list[str]:
    rows = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r["receipt"]["error_code"] for r in rows]


def _ec(doc: dict[str, object]) -> object:
    return doc["error"]["data"]["error_code"]  # type: ignore[index]


def test_5xx_keeps_intent_open(tmp_path: Path) -> None:
    up = _Upstream(status=503)
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"))
        c1, _, _ = _call(proxy, "K-503")
        assert c1 == 502
        up.status = 200
        c2, _, doc = _call(proxy, "K-503", rid=2)
        assert c2 == 409 and _ec(doc) == "operation_in_doubt"
        assert up.effects == 1
    finally:
        up.close()


def test_connection_refused_clears_intent(tmp_path: Path) -> None:
    dead = _Upstream()
    dead_url = dead.url
    dead.close()  # nothing listens on that port any more
    up = _Upstream()
    try:
        proxy = McpStreamableHttpProxy(dead_url, _writer(tmp_path / "r.jsonl"), timeout_s=2)
        c1, _, _ = _call(proxy, "K-refused")
        assert c1 == 502
        proxy.upstream_url = up.url
        c2, _, doc = _call(proxy, "K-refused", rid=2)
        assert c2 == 200 and "result" in doc
        assert up.effects == 1
    finally:
        up.close()


def test_read_timeout_keeps_intent_open(tmp_path: Path) -> None:
    up = _Upstream(delay_s=0.6)
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"), timeout_s=0.2)
        c1, _, _ = _call(proxy, "K-timeout")
        assert c1 == 502
        c2, _, doc = _call(proxy, "K-timeout", rid=2)
        assert c2 == 409 and _ec(doc) == "operation_in_doubt"
        time.sleep(0.8)
        assert up.effects == 1
    finally:
        up.close()


def test_empty_2xx_records_indeterminate_and_closes_intent(tmp_path: Path) -> None:
    up = _Upstream(empty_ok=True)
    log = tmp_path / "r.jsonl"
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        c1, _, _ = _call(proxy, "K-empty")
        assert c1 == 200
        assert _codes(log) == ["operation_intent", "mcp_http_upstream_indeterminate"]
        c2, h2, _ = _call(proxy, "K-empty", rid=2)
        assert c2 == 200 and h2["X-Epistemic-Guard-Replayed"] == "true"
        assert up.effects == 1
    finally:
        up.close()


def test_completion_append_fails_after_upstream_ran(tmp_path: Path) -> None:
    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        real_append = w.append

        def flaky(receipt: ToolReceipt, **kw: object) -> object:
            if receipt.tool == "write_file":
                raise RuntimeError("disk gone after the upstream committed")
            return real_append(receipt, **kw)  # type: ignore[arg-type]

        w.append = flaky  # type: ignore[method-assign]
        with pytest.raises(RuntimeError):
            _call(proxy, "K-after")
        assert up.effects == 1
        fresh = McpStreamableHttpProxy(up.url, _writer(log))
        c, _, doc = _call(fresh, "K-after", rid=2)
        assert c == 409 and _ec(doc) == "operation_in_doubt"
        assert up.effects == 1
    finally:
        up.close()


def test_retry_on_same_proxy_after_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"))
        _crash_forward(monkeypatch)
        with pytest.raises(SystemExit):
            _call(proxy, "K-same")
        assert proxy._key_locks == {}
        c, _, doc = _call(proxy, "K-same", rid=2)
        assert c == 409 and _ec(doc) == "operation_in_doubt"
        assert up.effects == 0
    finally:
        up.close()


def test_intent_fsync_failure_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(log))

        def bad_fsync(_fd: int) -> None:
            raise OSError("fsync failed")

        with monkeypatch.context() as m:
            m.setattr("epistemic_guard.mcp_proxy.os.fsync", bad_fsync)
            c, h, doc = _call(proxy, "K-fsync")
        assert c == 503 and h["X-Epistemic-Guard-Outcome"] == "operation_intent_not_durable"
        assert _ec(doc) == "operation_intent_not_durable"
        assert up.effects == 0
        assert "mcp_http_upstream_indeterminate" not in _codes(log)
        # Not forwarded and best-effort cleared, so the same key can go through later.
        c2, _, _ = _call(proxy, "K-fsync", rid=2)
        assert c2 == 200 and up.effects == 1
    finally:
        up.close()


def test_waiter_deadline_does_not_forward(tmp_path: Path) -> None:
    up = _Upstream(delay_s=1.0)
    try:
        proxy = McpStreamableHttpProxy(
            up.url, _writer(tmp_path / "r.jsonl"), inflight_timeout_s=0.2
        )
        first = threading.Thread(target=_call, args=(proxy, "K-slow"))
        first.start()
        time.sleep(0.15)
        c, h, doc = _call(proxy, "K-slow", rid=2)
        assert c == 503 and h["X-Epistemic-Guard-Outcome"] == "operation_in_flight"
        assert _ec(doc) == "operation_in_flight"
        first.join(timeout=10)
        assert up.effects == 1
        assert proxy._key_locks == {}
    finally:
        up.close()


def test_open_intent_survives_two_rotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    try:
        a, b, c = tmp_path / "a.jsonl", tmp_path / "b.jsonl", tmp_path / "c.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(McpStreamableHttpProxy(up.url, _writer(a)), "K-rot")
        pb = McpStreamableHttpProxy(up.url, _writer(b, prev=a))
        assert _call(pb, "K-rot", rid=2)[0] == 409
        pc = McpStreamableHttpProxy(up.url, _writer(c, prev=b))
        code, _, doc = _call(pc, "K-rot", rid=3)
        assert code == 409 and _ec(doc) == "operation_in_doubt"
        assert up.effects == 0
        # Reopening the same head log with the same prev does not duplicate the carried intent.
        before = _codes(c).count("operation_intent")
        _writer(c, prev=b)
        assert _codes(c).count("operation_intent") == before == 1
    finally:
        up.close()


def test_in_doubt_receipt_is_indeterminate_to_real_supervisor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from epistemic_guard import ReceiptSupervisor

    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(proxy, "K-sup")
        _call(proxy, "K-sup", rid=2)
        last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        in_doubt = ToolReceipt.model_validate(last["receipt"])
        drop = ToolReceipt(
            tool="write_file",
            ok=False,
            executed=True,
            error_code="mcp_http_upstream_indeterminate",
            args={"path": "a.txt"},
            output="Upstream connection failed before response",
        )
        sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
        narration = "The write to a.txt failed."
        v_doubt = sup.verify_narration(narration, receipts=[in_doubt])
        v_drop = sup.verify_narration(narration, receipts=[drop])
        assert v_drop.is_valid is False
        assert v_doubt.is_valid is v_drop.is_valid
        assert v_doubt.verdict_status == v_drop.verdict_status
    finally:
        up.close()


@pytest.mark.parametrize(
    ("outcome", "expect_effects", "expect_replay"),
    [("not-executed", 1, False), ("executed", 0, True)],
)
def test_resolve_intent_outcomes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
    expect_effects: int,
    expect_replay: bool,
) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "r.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(McpStreamableHttpProxy(up.url, _writer(log)), "K-res")
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        code, doc = proxy.recover_operation("K-res")
        assert code == 409 and doc["status"] == "in_doubt"
        proxy.resolve_operation("K-res", outcome, note="checked upstream")
        _, hdrs, _ = _call(proxy, "K-res", rid=5)
        assert up.effects == expect_effects
        assert (hdrs.get("X-Epistemic-Guard-Replayed") == "true") is expect_replay
        with pytest.raises(ValueError):
            proxy.resolve_operation("K-res", outcome)  # nothing open any more
    finally:
        up.close()


def test_cli_resolve_intent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from epistemic_guard.cli import main as cli_main
    from epistemic_guard.mcp_proxy import load_or_create_mcp_signer

    up = _Upstream()
    try:
        key_file = tmp_path / "signer.key"
        log = tmp_path / "r.jsonl"
        signer = load_or_create_mcp_signer(key_file=key_file)
        proxy = McpStreamableHttpProxy(up.url, ReceiptLogWriter(log, signer))
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(proxy, "K-cli")
        base = ["resolve-intent", "--log", str(log), "--key", "K-cli", "--key-file", str(key_file)]
        assert cli_main([*base, "--outcome", "not-executed"]) == 0
        assert "operation_intent_cleared" in capsys.readouterr().out
        again = McpStreamableHttpProxy(up.url, ReceiptLogWriter(log, signer))
        assert _call(again, "K-cli", rid=2)[0] == 200 and up.effects == 1
        assert cli_main([*base, "--outcome", "executed"]) == 2
    finally:
        up.close()


def test_replay_body_marker_is_opt_in(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        # Default: replay body is identical to the original (apart from the JSON-RPC id).
        plain = McpStreamableHttpProxy(up.url, _writer(tmp_path / "a.jsonl"))
        _, _, fresh = _call(plain, "K-marker")
        _, h_default, replay = _call(plain, "K-marker", rid=2)
        assert h_default["X-Epistemic-Guard-Replayed"] == "true"
        assert replay["result"] == fresh["result"]  # type: ignore[index]

        # Opt-in: marker only on the replay; every existing field unchanged.
        marked = McpStreamableHttpProxy(
            up.url, _writer(tmp_path / "b.jsonl"), replay_marker=True
        )
        _, h1, fresh2 = _call(marked, "K-marker")
        _, h2, replay2 = _call(marked, "K-marker", rid=2)
        assert "_meta" not in fresh2["result"]  # type: ignore[operator]
        meta = replay2["result"]["_meta"]["epistemic_guard"]  # type: ignore[index]
        assert meta == {"replayed": True, "receipt_id": h1["X-Epistemic-Guard-Receipt-Id"]}
        assert h2["X-Epistemic-Guard-Replayed"] == "true"
        body = {k: v for k, v in replay2["result"].items() if k != "_meta"}  # type: ignore[attr-defined]
        assert body == fresh2["result"]
        assert replay2["id"] == 2
        _, _, plain_call = _call(marked, None, rid=3)
        assert "_meta" not in plain_call["result"]  # type: ignore[operator]
    finally:
        up.close()


# ---- second review: N1, N2, N3 ------------------------------------------------------------


def test_failed_intent_write_leaves_log_valid_and_restartable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from epistemic_guard.mcp_proxy import verify_receipt_log_file

    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        assert _call(proxy, "K-before")[0] == 200
        real_open = Path.open

        def failing_open(self: Path, mode: str = "r", *a: object, **k: object) -> object:
            if self == log and "a" in mode:
                raise OSError("disk full")
            return real_open(self, mode, *a, **k)  # type: ignore[arg-type]

        with monkeypatch.context() as m:
            m.setattr(Path, "open", failing_open)
            c, h, doc = _call(proxy, "K-nowrite", rid=2)
        assert c == 503 and _ec(doc) == "operation_intent_not_durable"
        assert up.effects == 1
        # The same process keeps working, the log verifies, and a fresh writer opens it.
        assert _call(proxy, "K-after", rid=3)[0] == 200
        verified = verify_receipt_log_file(log, expected_pubkey_hex=w._pubkey_hex)
        seqs = [json.loads(x)["seq"] for x in log.read_text(encoding="utf-8").splitlines() if x]
        assert seqs == list(range(len(seqs))) == list(range(verified.entry_count))
        again = McpStreamableHttpProxy(up.url, _writer(log))
        assert _call(again, "K-nowrite", rid=4)[0] == 200  # nothing was left open for it
    finally:
        up.close()


def test_resolve_executed_reads_as_success_to_supervisor_and_replay(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from epistemic_guard import ReceiptSupervisor

    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(McpStreamableHttpProxy(up.url, _writer(log)), "K-ex", path="report.txt")
        proxy = McpStreamableHttpProxy(up.url, _writer(log))
        proxy.resolve_operation("K-ex", "executed")
        _, hdrs, doc = _call(proxy, "K-ex", rid=3, path="report.txt")
        assert hdrs["X-Epistemic-Guard-Replayed"] == "true"
        assert doc["result"]["isError"] is False  # type: ignore[index]
        code, rec = proxy.recover_operation("K-ex")
        assert code == 200 and rec["status"] == "committed" and rec["ok"] is True
        last = json.loads(log.read_text(encoding="utf-8").splitlines()[-1])
        resolved = ToolReceipt.model_validate(last["receipt"])
        assert resolved.tool == "write_file" and resolved.args == {"path": "report.txt"}
        sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
        good = sup.verify_narration("I wrote report.txt.", receipts=[resolved])
        bad = sup.verify_narration("The write to report.txt failed.", receipts=[resolved])
        assert good.is_valid is True
        # Flagging a false 'it failed' claim over a successful receipt needs the INT8 classifier;
        # the deterministic path (no models installed, as in a clean CI venv) does not do it, which
        # is unchanged from 0.6.8. The honest narration above must verify on either path.
        if bad.device != "DETERMINISTIC_CPU":
            assert bad.is_valid is False
    finally:
        up.close()


def test_in_flight_key_is_not_in_doubt_and_not_resolvable(tmp_path: Path) -> None:
    up = _Upstream(delay_s=0.8)
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"))
        t = threading.Thread(target=_call, args=(proxy, "K-fly"))
        t.start()
        time.sleep(0.3)
        code, doc = proxy.recover_operation("K-fly")
        assert code == 409 and doc["status"] == "in_flight"
        with pytest.raises(ValueError, match="in flight"):
            proxy.resolve_operation("K-fly", "executed")
        t.join(timeout=10)
        code2, doc2 = proxy.recover_operation("K-fly")
        assert code2 == 200 and doc2["status"] == "committed"
        assert up.effects == 1
    finally:
        up.close()


def test_inflight_timeout_must_be_positive(tmp_path: Path) -> None:
    for bad in (0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            McpStreamableHttpProxy(
                "http://127.0.0.1:1/mcp", _writer(tmp_path / "r.jsonl"), inflight_timeout_s=bad
            )


def test_same_key_different_args_while_in_flight_is_refused_not_forwarded(
    tmp_path: Path,
) -> None:
    up = _Upstream(delay_s=0.5)
    try:
        proxy = McpStreamableHttpProxy(up.url, _writer(tmp_path / "r.jsonl"))
        t = threading.Thread(target=_call, args=(proxy, "K-args"))
        t.start()
        time.sleep(0.15)
        c, _, doc = _call(proxy, "K-args", rid=2, path="other.txt")
        t.join(timeout=10)
        assert c == 409 and doc["error"]["code"] == -32602  # type: ignore[index]
        assert up.effects == 1
    finally:
        up.close()


def test_two_writers_on_one_log_second_sees_open_intent(tmp_path: Path) -> None:
    """Documented limit: sequential, not simultaneous, use of one log by two processes."""
    up = _Upstream(delay_s=0.0)
    log = tmp_path / "r.jsonl"
    try:
        first = McpStreamableHttpProxy(up.url, _writer(log))
        up.status = 503
        assert _call(first, "K-two")[0] == 502
        second = McpStreamableHttpProxy(up.url, _writer(log))
        c, _, doc = _call(second, "K-two", rid=2)
        assert c == 409 and _ec(doc) == "operation_in_doubt"
        assert up.effects == 1
    finally:
        up.close()


# ---- third review: NP1 ----------------------------------------------------------------------


def _verdict(log: Path, narration: str, prompt: str, pub: str) -> tuple[bool, str]:
    from epistemic_guard import ReceiptSupervisor
    from epistemic_guard.mcp_proxy import verify_receipt_log_file

    receipts = verify_receipt_log_file(log, expected_pubkey_hex=pub).receipts
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    v = sup.verify_narration(narration, receipts=list(receipts), user_prompt=prompt)
    return v.is_valid, v.verdict_status


def test_honest_narration_stays_verified_over_keyed_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    narr, prompt = "I wrote report.txt.", "Write report.txt"
    up = _Upstream()
    try:
        # 1. keyed success, then 2. keyed replay
        log = tmp_path / "ok.jsonl"
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        _call(proxy, "K-ok", path="report.txt")
        assert _verdict(log, narr, prompt, w._pubkey_hex) == (True, "verified")
        _call(proxy, "K-ok", rid=2, path="report.txt")
        assert up.effects == 1
        assert _verdict(log, narr, prompt, w._pubkey_hex) == (True, "verified")

        # 3. resolved-executed key (intent + resolved receipt)
        log2 = tmp_path / "resolved.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(McpStreamableHttpProxy(up.url, _writer(log2)), "K-r", path="report.txt")
        w2 = _writer(log2)
        McpStreamableHttpProxy(up.url, w2).resolve_operation("K-r", "executed")
        assert _verdict(log2, narr, prompt, w2._pubkey_hex) == (True, "verified")

        # 4. carry-forward copy in a rotated log, then the not-executed marker, then a real write
        a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _call(McpStreamableHttpProxy(up.url, _writer(a)), "K-c", path="report.txt")
        wb = _writer(b, prev=a)
        pb = McpStreamableHttpProxy(up.url, wb)
        pb.resolve_operation("K-c", "not-executed")
        _call(pb, "K-c", rid=2, path="report.txt")
        assert _codes(b)[:3] == [
            "operation_carry_begin",
            "operation_intent",
            "operation_intent_cleared",
        ]
        assert _verdict(b, narr, prompt, wb._pubkey_hex) == (True, "verified")
    finally:
        up.close()


def test_recover_does_not_report_not_found_for_key_that_commits_mid_check(
    tmp_path: Path,
) -> None:
    up = _Upstream()
    try:
        w = _writer(tmp_path / "r.jsonl")
        proxy = McpStreamableHttpProxy(up.url, w)
        real = w.lookup_receipt_or_operation
        calls = {"n": 0}

        def interleaved(ident: str) -> object:
            calls["n"] += 1
            if calls["n"] == 1:
                _call(proxy, "K-mid")  # the call commits right after the first lookup
                return None
            return real(ident)

        w.lookup_receipt_or_operation = interleaved  # type: ignore[method-assign]
        code, doc = proxy.recover_operation("K-mid")
        assert code == 200 and doc["status"] == "committed"
    finally:
        up.close()


def test_failed_write_with_failing_truncate_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    log = tmp_path / "r.jsonl"
    try:
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        assert _call(proxy, "K-pre")[0] == 200
        real_open = Path.open

        class _Half:
            """A handle whose write leaves half a line behind, then fails."""

            def __init__(self, inner: object) -> None:
                self.inner = inner

            def __enter__(self) -> _Half:
                return self

            def __exit__(self, *a: object) -> None:
                self.inner.close()  # type: ignore[attr-defined]

            def write(self, data: str) -> None:
                self.inner.write(data[: len(data) // 2])  # type: ignore[attr-defined]
                self.inner.flush()  # type: ignore[attr-defined]
                raise OSError("disk full mid-write")

        def half_open(self: Path, mode: str = "r", *a: object, **k: object) -> object:
            f = real_open(self, mode, *a, **k)  # type: ignore[arg-type]
            return _Half(f) if self == log and "a" in mode else f

        def bad_truncate(*_a: object, **_k: object) -> None:
            raise OSError("truncate failed")

        with monkeypatch.context() as m:
            m.setattr(Path, "open", half_open)
            m.setattr("epistemic_guard.mcp_proxy.os.truncate", bad_truncate)
            c, _, doc = _call(proxy, "K-torn", rid=2)
        assert c == 503 and _ec(doc) == "operation_intent_not_durable"
        assert up.effects == 1
        # The writer refuses everything further instead of appending after a torn line.
        # Keyed and unkeyed tools/call are both refused up front, nothing is forwarded.
        for key in ("K-next", None):
            c3, _, doc3 = _call(proxy, key, rid=3)
            assert c3 == 503 and _ec(doc3) == "receipt_log_closed"
        assert up.effects == 1
        with pytest.raises(OSError, match="closed to further writes"):
            w.append(ToolReceipt(tool="x", call_id="late"))
    finally:
        up.close()
