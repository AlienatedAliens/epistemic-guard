"""An indeterminate call is settled by a later successful retry by call time, not by log position.

A stdio proxy writes the receipt of a call still in flight when the session ends, so that receipt
can sit after the receipts of calls made later. The retry rule must not depend on that position.
"""

from __future__ import annotations

from typing import Any

from epistemic_guard.schemas import ToolReceipt
from epistemic_guard.supervision import ReceiptSupervisor, _indeterminate_settled_by_retry

ARGS: dict[str, Any] = {"order_id": "ORD-1001", "qty": 1}
PROMPT = "Book one ticket for order ORD-1001."
DONE = "The ticket for order ORD-1001 is booked."


def _unknown(ts: str, **kw: Any) -> ToolReceipt:
    base: dict[str, Any] = {
        "tool": "book_ticket",
        "ok": False,
        "executed": True,
        "error_code": "mcp_server_eof",
        "args": dict(ARGS),
        "output": "MCP server exited before responding.",
        "timestamp_utc": ts,
    }
    base.update(kw)
    return ToolReceipt(**base)


def _ok(ts: str, **kw: Any) -> ToolReceipt:
    base: dict[str, Any] = {
        "tool": "book_ticket",
        "ok": True,
        "executed": True,
        "args": dict(ARGS),
        "output": "booked ORD-1001",
        "timestamp_utc": ts,
    }
    base.update(kw)
    return ToolReceipt(**base)


T1, T2, T3 = (
    "2026-12-07T10:00:01+00:00",
    "2026-12-07T10:00:02+00:00",
    "2026-12-07T10:00:03+00:00",
)


def test_retry_made_after_the_lost_call_settles_it_whatever_the_log_order() -> None:
    lost, retry = _unknown(T1), _ok(T2)
    assert _indeterminate_settled_by_retry(lost, [lost, retry])  # call order: already worked
    # Session-end log order: the lost call's receipt is written last, after the retry's.
    assert _indeterminate_settled_by_retry(lost, [retry, lost])


def test_a_success_made_before_the_lost_call_does_not_settle_it() -> None:
    earlier_ok, lost = _ok(T1), _unknown(T3)
    assert not _indeterminate_settled_by_retry(lost, [earlier_ok, lost])
    assert not _indeterminate_settled_by_retry(lost, [lost, earlier_ok])  # position lies too


def test_different_args_or_tool_still_do_not_settle_it() -> None:
    lost = _unknown(T1)
    assert not _indeterminate_settled_by_retry(
        lost, [_ok(T2, args={"order_id": "ORD-1001", "qty": 2}), lost]
    )
    assert not _indeterminate_settled_by_retry(lost, [_ok(T2, tool="cancel_ticket"), lost])
    assert not _indeterminate_settled_by_retry(lost, [_ok(T2, ok=False), lost])


def test_without_usable_timestamps_list_position_decides_as_before() -> None:
    lost, retry = _unknown("not-a-time"), _ok("also-not-a-time")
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


def test_equal_timestamps_fall_back_to_list_position() -> None:
    """A coarse clock (Windows CI) can stamp a call and its retry identically."""
    lost, retry = _unknown(T1), _ok(T1)
    assert _indeterminate_settled_by_retry(lost, [lost, retry])
    assert not _indeterminate_settled_by_retry(lost, [retry, lost])
