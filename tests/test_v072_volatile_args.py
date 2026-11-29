"""0.7.2: opt-in volatile arguments. A declared field is left out of the RETRY comparison only."""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path

import pytest
from test_http_proxy_double_write import _crash_forward, _ec, _Upstream, _writer

import epistemic_guard.cli as cli_mod
from epistemic_guard.http_proxy import McpStreamableHttpProxy
from epistemic_guard.volatile_args import VolatileArgWarning, VolatileDeclaration


def _send(
    proxy: McpStreamableHttpProxy,
    key: str | None,
    args: dict[str, object],
    *,
    tool: str = "pay",
    rid: int = 1,
) -> tuple[int, dict[str, str], dict[str, object]]:
    hdrs = {"Idempotency-Key": key} if key else {}
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": rid,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
    ).encode("utf-8")
    code, out_hdrs, out = proxy.handle_post(body, headers=hdrs)
    return code, out_hdrs, (json.loads(out.decode("utf-8")) if out else {})


def _rows(log: Path) -> list[dict[str, object]]:
    return [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines() if x.strip()]


def _proxy(
    up: _Upstream, log: Path, vol: list[str] | None, prev: Path | None = None, **kw: object
) -> McpStreamableHttpProxy:
    return McpStreamableHttpProxy(up.url, _writer(log, prev=prev), volatile_args=vol, **kw)  # type: ignore[arg-type]


BASE = {"amount": 5, "to": "acct-1", "ts": "2026-11-29T10:00:00Z"}


# ---------------------------------------------------------------- default behaviour is unchanged


def test_default_hash_is_the_plain_full_hash_and_a_regenerated_ts_still_409s(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "a.jsonl"
        proxy = _proxy(up, log, None)
        assert _send(proxy, "K1", BASE)[0] == 200
        expected = hashlib.sha256(
            json.dumps(
                {"tool": "pay", "arguments": BASE}, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        stored = {r["operation_input_sha256"] for r in _rows(log) if r.get("operation_key") == "K1"}
        assert stored == {expected}
        code, hdrs, doc = _send(proxy, "K1", {**BASE, "ts": "2026-11-29T10:00:05Z"}, rid=2)
        assert code == 409 and doc["error"]["code"] == -32602  # type: ignore[index]
        assert _ec(doc) == "idempotency_parameter_mismatch"
        assert hdrs["X-Epistemic-Guard-Outcome"] == "conflict_parameter_mismatch"
        assert up.effects == 1
        # an identical retry still replays, with no volatile marker
        c3, h3, _ = _send(proxy, "K1", BASE, rid=3)
        assert c3 == 200 and "X-Epistemic-Guard-Volatile-Args" not in h3
    finally:
        up.close()


def test_mismatch_text_tells_the_client_to_retry_with_the_same_arguments(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", None)
        _send(proxy, "K1", BASE)
        code, _, doc = _send(proxy, "K1", {**BASE, "amount": 6}, rid=2)
        assert code == 409
        err = doc["error"]  # type: ignore[assignment]
        assert err["code"] == -32602  # unchanged
        assert "SAME arguments" in err["message"] and "NOT executed" in err["message"]
        assert err["data"]["retry_with_same_arguments"] is True
        assert err["data"]["this_request_executed"] is False
        assert "executed" not in err["data"]
        assert err["data"]["error_code"] == "idempotency_parameter_mismatch"
    finally:
        up.close()


# ---------------------------------------------------------------- the option


def test_regenerated_timestamp_replays_the_original_and_is_not_forwarded(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["ts"], replay_marker=True)
        c1, h1, d1 = _send(proxy, "K1", BASE)
        assert c1 == 200 and up.effects == 1 and "X-Epistemic-Guard-Volatile-Args" not in h1
        c2, h2, d2 = _send(proxy, "K1", {**BASE, "ts": "2026-11-29T10:00:09Z"}, rid=2)
        assert c2 == 200 and up.effects == 1
        assert h2["X-Epistemic-Guard-Replayed"] == "true"
        assert h2["X-Epistemic-Guard-Volatile-Args"] == "ignored"
        assert d2["result"]["_meta"]["epistemic_guard"]["volatile_args_ignored"] is True  # type: ignore[index]
        assert d2["result"]["content"] == d1["result"]["content"]  # type: ignore[index]
        # byte-identical retry: plain replay, no volatile marker
        c3, h3, d3 = _send(proxy, "K1", BASE, rid=3)
        assert c3 == 200 and "X-Epistemic-Guard-Volatile-Args" not in h3
        assert "volatile_args_ignored" not in d3["result"]["_meta"]["epistemic_guard"]  # type: ignore[index]
    finally:
        up.close()


def test_a_changed_amount_in_the_same_call_still_409s(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["ts"])
        _send(proxy, "K1", BASE)
        code, hdrs, doc = _send(
            proxy, "K1", {**BASE, "amount": 500, "ts": "2026-11-29T10:00:09Z"}, rid=2
        )
        assert code == 409 and doc["error"]["code"] == -32602  # type: ignore[index]
        assert _ec(doc) == "idempotency_parameter_mismatch"
        assert hdrs["X-Epistemic-Guard-Outcome"] == "conflict_parameter_mismatch"
        assert up.effects == 1
    finally:
        up.close()


def test_a_field_that_appears_or_vanishes_on_retry_is_a_declared_difference(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["ts"])
        _send(proxy, "K1", {"amount": 5, "to": "acct-1"})
        c, h, _ = _send(proxy, "K1", BASE, rid=2)
        assert c == 200 and h["X-Epistemic-Guard-Volatile-Args"] == "ignored" and up.effects == 1
    finally:
        up.close()


def test_nested_field(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["meta.sent_at"])
        first = {"amount": 5, "meta": {"sent_at": "t1", "account": "A"}}
        _send(proxy, "K1", first)
        c, h, _ = _send(proxy, "K1", {"amount": 5, "meta": {"sent_at": "t2", "account": "A"}}, rid=2)
        assert c == 200 and h["X-Epistemic-Guard-Volatile-Args"] == "ignored"
        c, _, doc = _send(proxy, "K1", {"amount": 5, "meta": {"sent_at": "t2", "account": "B"}}, rid=3)
        assert c == 409 and _ec(doc) == "idempotency_parameter_mismatch"
        # a top-level field with the same leaf name is NOT covered by the nested path
        c, _, _ = _send(proxy, "K1", {"amount": 5, "sent_at": "x", "meta": {"account": "A"}}, rid=4)
        assert c == 409
        assert up.effects == 1
    finally:
        up.close()


def test_tool_scoped_declaration(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["pay:ts"])
        _send(proxy, "K1", BASE, tool="pay")
        c, _, _ = _send(proxy, "K1", {**BASE, "ts": "t2"}, tool="pay", rid=2)
        assert c == 200
        _send(proxy, "K2", BASE, tool="refund", rid=3)
        c, _, doc = _send(proxy, "K2", {**BASE, "ts": "t2"}, tool="refund", rid=4)
        assert c == 409 and _ec(doc) == "idempotency_parameter_mismatch"
        assert up.effects == 2
    finally:
        up.close()


def test_global_declaration_covers_every_tool_and_two_patterns_combine(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["ts", "pay:nonce"])
        _send(proxy, "K1", {**BASE, "nonce": "n1"}, tool="pay")
        c, _, _ = _send(proxy, "K1", {**BASE, "ts": "t2", "nonce": "n2"}, tool="pay", rid=2)
        assert c == 200
        _send(proxy, "K2", {**BASE, "nonce": "n1"}, tool="refund", rid=3)
        c, _, _ = _send(proxy, "K2", {**BASE, "ts": "t3", "nonce": "n1"}, tool="refund", rid=4)
        assert c == 200
        c, _, _ = _send(proxy, "K2", {**BASE, "nonce": "n2"}, tool="refund", rid=5)
        assert c == 409  # nonce is declared for pay only
        assert up.effects == 2
    finally:
        up.close()


# ---------------------------------------------------------------- rotation and restarts


def test_rotation_depth_3_with_a_declaration(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        logs = [tmp_path / f"g{i}.jsonl" for i in range(4)]
        _send(_proxy(up, logs[0], ["ts"]), "K1", BASE)
        for i in range(1, 4):
            p = _proxy(up, logs[i], ["ts"], prev=logs[i - 1])
            c, h, _ = _send(p, "K1", {**BASE, "ts": f"gen-{i}"}, rid=10 + i)
            assert c == 200 and h["X-Epistemic-Guard-Volatile-Args"] == "ignored", i
            c, _, doc = _send(p, "K1", {**BASE, "amount": 6, "ts": f"gen-{i}"}, rid=20 + i)
            assert c == 409 and _ec(doc) == "idempotency_parameter_mismatch", i
            assert _send(p, f"other-{i}", {"amount": 1}, rid=30 + i)[0] == 200
        assert up.effects == 1 + 3
        # the carry in the last log holds the stored hash as the first log wrote it
        first = next(r for r in _rows(logs[0]) if r.get("operation_key") == "K1")
        carried = next(r for r in _rows(logs[3]) if r.get("operation_key") == "K1")
        assert carried["operation_input_sha256"] == first["operation_input_sha256"]
        assert str(first["operation_input_sha256"]).startswith("vol1:")
    finally:
        up.close()


def test_restart_on_the_same_log_keeps_the_option(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "a.jsonl"
        _send(_proxy(up, log, ["ts"]), "K1", BASE)
        again = McpStreamableHttpProxy(
            up.url, _writer(log), volatile_args=["ts"]
        )
        c, h, _ = _send(again, "K1", {**BASE, "ts": "t9"}, rid=2)
        assert c == 200 and h["X-Epistemic-Guard-Volatile-Args"] == "ignored" and up.effects == 1
    finally:
        up.close()


def test_declaration_changed_between_runs_refuses_and_never_forwards(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        g0, g1, g2 = (tmp_path / f"g{i}.jsonl" for i in range(3))
        _send(_proxy(up, g0, ["ts"]), "K1", BASE)
        changed = _proxy(up, g1, ["nonce"], prev=g0)
        c, hdrs, doc = _send(changed, "K1", {**BASE, "ts": "t2"}, rid=2)
        assert c == 409 and doc["error"]["code"] == -32602  # type: ignore[index]
        assert _ec(doc) == "volatile_declaration_changed"
        assert hdrs["X-Epistemic-Guard-Outcome"] == "conflict_volatile_declaration_changed"
        assert "declaration" in doc["error"]["message"]  # type: ignore[index]
        assert doc["error"]["data"]["retry_with_same_arguments"] is True  # type: ignore[index]
        # byte-identical arguments are still provably the same call and replay
        c, _, _ = _send(changed, "K1", BASE, rid=3)
        assert c == 200
        # running with NO declaration afterwards: differing ts refused, never forwarded
        none = _proxy(up, g2, None, prev=g1)
        c, _, doc = _send(none, "K1", {**BASE, "ts": "t3"}, rid=4)
        assert c == 409 and _ec(doc) == "volatile_declaration_changed"
        c, _, _ = _send(none, "K1", BASE, rid=5)
        assert c == 200
        assert up.effects == 1
    finally:
        up.close()


def test_first_call_logged_without_a_declaration_is_never_reduced_later(tmp_path: Path) -> None:
    up = _Upstream()
    try:
        g0, g1 = tmp_path / "g0.jsonl", tmp_path / "g1.jsonl"
        _send(_proxy(up, g0, None), "K1", BASE)
        p = _proxy(up, g1, ["ts"], prev=g0)
        c, _, doc = _send(p, "K1", {**BASE, "ts": "t2"}, rid=2)
        assert c == 409 and _ec(doc) == "idempotency_parameter_mismatch"
        assert _send(p, "K1", BASE, rid=3)[0] == 200
        assert up.effects == 1
    finally:
        up.close()


def test_in_doubt_key_is_unaffected_by_the_option(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "a.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _send(_proxy(up, log, ["ts"]), "K1", BASE)
        p = _proxy(up, log, ["ts"])
        c, _, doc = _send(p, "K1", {**BASE, "ts": "t2"}, rid=2)
        assert c == 409 and _ec(doc) == "operation_in_doubt"
        c, _, doc = _send(p, "K1", {**BASE, "amount": 9}, rid=3)
        assert c == 409 and _ec(doc) == "idempotency_parameter_mismatch"
        assert up.effects == 0
    finally:
        up.close()


# ---------------------------------------------------------------- declaration validation


@pytest.mark.parametrize(
    "bad",
    [
        "*", "pay:*", "a.*", "a*", "", "  ", "pay:", ":ts", "a..b", ".a", "a.", "a?", "a[0]", "**",
        " ts ", "ts\n", "ts,nonce", "ts nonce", "ts|nonce", "ts;nonce", "a. b", "pay :ts",
    ],
)
def test_patterns_that_could_match_everything_or_are_malformed_are_refused(bad: str) -> None:
    with pytest.raises(ValueError):
        VolatileDeclaration.parse([bad])


def test_empty_declaration_is_no_declaration() -> None:
    assert VolatileDeclaration.parse([]) is None
    assert VolatileDeclaration.parse(None) is None


_RISKY = [
    "recipient_id", "path", "pay:target", "account", "url", "id", "recipient", "recipients",
    "email", "amount", "amount_cents", "amountCents", "filepath", "pathname", "account_number",
    "iban", "payee", "value", "quantity", "price", "body", "content", "payload", "command",
    "query", "sql", "meta.userId",
]


@pytest.mark.parametrize("risky", _RISKY)
def test_declaring_an_id_or_path_like_field_warns(risky: str) -> None:
    with pytest.warns(VolatileArgWarning, match="target of the operation"):
        VolatileDeclaration.parse([risky])


def test_plain_timestamp_fields_do_not_warn() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        VolatileDeclaration.parse([
                "ts", "pay:timestamp", "meta.sent_at", "nonce", "request_id", "trace_id",
                "requestId", "traceId", "valid", "paid", "grid", "meta.span_id", "correlation_id",
            ]
        )


def test_fingerprint_ignores_order_and_duplicates() -> None:
    a = VolatileDeclaration.parse(["ts", "pay:nonce"])
    b = VolatileDeclaration.parse(["pay:nonce", "ts", "ts"])
    c = VolatileDeclaration.parse(["ts"])
    assert a is not None and b is not None and c is not None
    assert a.fingerprint == b.fingerprint != c.fingerprint


def test_proxy_constructor_refuses_a_bad_declaration(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        McpStreamableHttpProxy(
            "http://127.0.0.1:9/mcp", _writer(tmp_path / "x.jsonl"), volatile_args=["*"]
        )


# ---------------------------------------------------------------- CLI


def test_cli_flag_is_repeatable_and_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake(upstream: str, **kw: object) -> int:
        seen.update(kw)
        return 0

    monkeypatch.setattr(cli_mod, "run_mcp_http_proxy", fake)
    rc = cli_mod.main(
        [
            "mcp-http-proxy",
            "--upstream",
            "http://127.0.0.1:9/mcp",
            "--log",
            "x.jsonl",
            "--volatile-arg",
            "ts",
            "--volatile-arg",
            "pay:nonce",
        ]
    )
    assert rc == 0 and seen["volatile_args"] == ["ts", "pay:nonce"]
    seen.clear()
    cli_mod.main(["mcp-http-proxy", "--upstream", "http://127.0.0.1:9/mcp", "--log", "x.jsonl"])
    assert seen["volatile_args"] is None


def test_declaring_a_parent_object_warns_on_the_first_request_and_hides_the_subtree(
    tmp_path: Path,
) -> None:
    up = _Upstream()
    try:
        proxy = _proxy(up, tmp_path / "a.jsonl", ["meta"])
        with pytest.warns(VolatileArgWarning, match="everything under it"):
            _send(proxy, "K1", {"amount": 5, "meta": {"recipient": "bob"}})
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # once per pattern
            c, h, _ = _send(
                proxy, "K1", {"amount": 5, "meta": {"recipient": "eve"}}, rid=2
            )
        assert c == 200 and h["X-Epistemic-Guard-Volatile-Args"] == "ignored" and up.effects == 1
    finally:
        up.close()


def test_in_doubt_refusal_carries_the_volatile_header_only_when_a_declared_field_differed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    up = _Upstream()
    try:
        log = tmp_path / "a.jsonl"
        with monkeypatch.context() as m:
            _crash_forward(m)
            with pytest.raises(SystemExit):
                _send(_proxy(up, log, ["ts"]), "K1", BASE)
        p = _proxy(up, log, ["ts"])
        _, h, doc = _send(p, "K1", {**BASE, "ts": "t2"}, rid=2)
        assert _ec(doc) == "operation_in_doubt"
        assert h["X-Epistemic-Guard-Volatile-Args"] == "ignored"
        _, h2, doc2 = _send(p, "K1", BASE, rid=3)
        assert _ec(doc2) == "operation_in_doubt" and "X-Epistemic-Guard-Volatile-Args" not in h2
    finally:
        up.close()
