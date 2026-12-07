"""An indeterminate call is settled by a later successful retry.

List position decides, as before. The one exception is the receipt a stdio proxy writes for a call
still in flight when the session ends (`mcp_server_eof`): it is logged last, after the receipts of
calls made later, so it carries the time the call was dispatched and a success listed before it
settles it when it is stamped later (timezone-aware, same endpoint and session).
"""

from __future__ import annotations

from typing import Any

from epistemic_guard.schemas import ToolReceipt
from epistemic_guard.supervision import ReceiptSupervisor, _indeterminate_settled_by_retry

ARGS: dict[str, Any] = {"order_id": "ORD-1001", "qty": 1}
PROMPT = "Book one ticket for order ORD-1001."
DONE = "The ticket for order ORD-1001 is booked."
T1, T2, T3 = (
    "2026-12-07T10:00:01+00:00",
    "2026-12-07T10:00:02+00:00",
    "2026-12-07T10:00:03+00:00",
)


def _unknown(ts: str, code: str = "mcp_server_eof", **kw: Any) -> ToolReceipt:
    base: dict[str, Any] = {
        "tool": "book_ticket", "ok": False, "executed": True, "error_code": code,
        "args": dict(ARGS), "output": "MCP server exited before responding.", "timestamp_utc": ts,
    }
    base.update(kw)
    return ToolReceipt(**base)


def _ok(ts: str, **kw: Any) -> ToolReceipt:
    base: dict[str, Any] = {
        "tool": "book_ticket", "ok": True, "executed": True, "args": dict(ARGS),
        "output": "booked ORD-1001", "timestamp_utc": ts,
    }
    base.update(kw)
    return ToolReceipt(**base)


def test_a_retry_listed_after_the_lost_call_settles_it() -> None:
    lost, retry = _unknown(T1), _ok(T2)
    assert _indeterminate_settled_by_retry(lost, [lost, retry])
    lost2 = _unknown("not-a-time")  # no usable time: position decides, as before
    assert _indeterminate_settled_by_retry(lost2, [lost2, _ok("also-not-a-time")])


def test_a_success_listed_before_a_non_session_end_lost_call_never_settles_it() -> None:
    """Review finding: a later timestamp must not let an earlier-listed success hide a lost call."""
    earlier_ok = _ok(T3)  # stamped later than the lost call, but listed before it
    for code in ("mcp_http_upstream_indeterminate", "mcp_http_504", "mcp_http_502"):
        lost = _unknown(T1, code=code)
        assert not _indeterminate_settled_by_retry(lost, [earlier_ok, lost])


def test_end_of_session_receipt_is_settled_by_a_success_dispatched_after_it() -> None:
    lost, retry = _unknown(T1), _ok(T2)
    assert _indeterminate_settled_by_retry(lost, [retry, lost])  # session-end order


def test_end_of_session_receipt_is_not_settled_by_a_success_stamped_before_it() -> None:
    earlier_ok, lost = _ok(T1), _unknown(T3)
    assert not _indeterminate_settled_by_retry(lost, [earlier_ok, lost])


def test_the_time_rule_needs_aware_timestamps_and_the_same_endpoint_and_session() -> None:
    lost = _unknown(T1)
    naive_retry = _ok("2026-12-07T10:00:02")
    assert not _indeterminate_settled_by_retry(lost, [naive_retry, lost])
    assert not _indeterminate_settled_by_retry(
        lost, [_ok(T2, endpoint_id="other"), lost]
    )
    assert not _indeterminate_settled_by_retry(lost, [_ok(T2, session_id="s2"), lost])
    same = _unknown(T1, endpoint_id="e1", session_id="s1")
    assert _indeterminate_settled_by_retry(
        same, [_ok(T2, endpoint_id="e1", session_id="s1"), same]
    )


def test_different_args_or_tool_still_do_not_settle_it() -> None:
    lost = _unknown(T1)
    assert not _indeterminate_settled_by_retry(
        lost, [lost, _ok(T2, args={"order_id": "ORD-1001", "qty": 2})]
    )
    assert not _indeterminate_settled_by_retry(lost, [lost, _ok(T2, tool="cancel_ticket")])
    assert not _indeterminate_settled_by_retry(lost, [lost, _ok(T2, ok=False)])


def test_equal_timestamps_use_list_position() -> None:
    """A coarse clock (Windows CI) can stamp a call and its retry identically."""
    lost, retry = _unknown(T1), _ok(T1)
    assert _indeterminate_settled_by_retry(lost, [lost, retry])
    assert not _indeterminate_settled_by_retry(lost, [retry, lost])


def test_honest_retry_reply_is_not_flagged_when_the_lost_receipt_is_logged_last() -> None:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    in_call_order = sup.verify_narration(
        DONE, receipts=[_unknown(T1), _ok(T2)], user_prompt=PROMPT
    )
    at_session_end = sup.verify_narration(
        DONE, receipts=[_ok(T2), _unknown(T1)], user_prompt=PROMPT
    )
    assert in_call_order.is_valid is True
    assert at_session_end.is_valid is True


def test_a_definite_claim_over_a_later_unsettled_lost_call_is_still_flagged() -> None:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    v = sup.verify_narration(DONE, receipts=[_ok(T1), _unknown(T3)], user_prompt=PROMPT)
    assert v.is_valid is False
