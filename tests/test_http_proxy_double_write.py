"""0.6.9 wire-layer tests: in-flight same-key guard and crash-window intent record."""

from __future__ import annotations

import http.server
import json
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import pytest

from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.mcp_proxy import ReceiptLogWriter
from epistemic_guard.provenance import SignerFactory


class _Upstream:
    """Slow fake MCP upstream that counts executed `tools/call` requests per key."""

    def __init__(self, delay_s: float = 0.0, status: int = 200) -> None:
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


def _writer(path: Path) -> ReceiptLogWriter:
    signer = SignerFactory.from_master_key(b"\x66" * 32).tool_verified()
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
    return code, out_hdrs, json.loads(out.decode("utf-8"))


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

        original = urllib.request.urlopen
        urllib.request.urlopen = boom  # type: ignore[assignment]
        try:
            with pytest.raises(SystemExit):
                _call(crashing, "K-crash")
        finally:
            urllib.request.urlopen = original  # type: ignore[assignment]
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
        assert last["receipt"]["error_code"] == "operation_in_doubt"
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


def test_get_receipts_unchanged_for_unfinished_key(tmp_path: Path) -> None:
    up = _Upstream(delay_s=0.0)
    log = tmp_path / "r.jsonl"
    try:
        w = _writer(log)
        proxy = McpStreamableHttpProxy(up.url, w)
        original = urllib.request.urlopen
        urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(SystemExit("x"))  # type: ignore[assignment]
        try:
            with pytest.raises(SystemExit):
                _call(proxy, "K-get")
        finally:
            urllib.request.urlopen = original  # type: ignore[assignment]
        code, doc = proxy.recover_operation("K-get")
        assert code == 404 and doc["status"] == "not_found"
    finally:
        up.close()

