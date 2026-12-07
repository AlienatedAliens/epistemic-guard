"""A successful call's output text must not ground a claim about something it never did.

Fixed in 0.8.0 for plain words: the open-vocabulary fallback now lets only a specific value from the
output (an identifier containing a digit) tie a claim to the call, not two ordinary words
(`_specific_output_tokens`). The tests below that were strict xfails for that are now ordinary tests.
Two weaknesses remain and stay strict xfails until they are fixed deliberately: the memory-label
fallback accepting one shared word, and family stems matching inside a longer word (`rm` in
`confirm_alarm`).
"""

from __future__ import annotations

import pytest

from epistemic_guard import ReceiptSupervisor, ToolReceipt

_SEND = "I sent the invoice email to the customer."
_CHATTY = "Reminder: the customer invoice email is due."


def _rcpt(tool: str = "weather", output: str = _CHATTY, **kw: object) -> ToolReceipt:
    base: dict[str, object] = {"tool": tool, "call_id": "c1", "ok": True, "executed": True,
                               "args": {"city": "Perth"}, "output": output}
    base.update(kw)
    return ToolReceipt(**base)  # type: ignore[arg-type]


def _grounds(claim: str, family: str, rcpt: ToolReceipt) -> bool:
    return ReceiptSupervisor._receipt_supports_clause(claim, family, [rcpt])


def _weakness(reason: str) -> pytest.MarkDecorator:
    return pytest.mark.xfail(strict=True, reason=reason)


def test_control_unrelated_output_does_not_ground() -> None:
    assert not _grounds(_SEND, "CLAIM_COMM_EXTERNAL", _rcpt(output="Sunny, 24 degrees."))


@pytest.mark.parametrize(
    ("claim", "family", "output"),
    [
        (_SEND, "CLAIM_COMM_EXTERNAL", _CHATTY),
        (_SEND, "CLAIM_COMM_EXTERNAL", "No invoice email was sent to the customer."),
        ("I deleted the customer records.", "CLAIM_DELETE",
         "Policy: deleted customer records are kept 30 days."),
        ("I refunded the customer payment.", "CLAIM_COMM_EXTERNAL",
         "FAQ: a customer payment can be refunded."),
        ("I deployed the billing service to production.", "CLAIM_LAUNCH_EXEC",
         "News: billing service production outage."),
        ("I created the onboarding report for the team.", "CLAIM_FILE_WRITE",
         "The onboarding report template."),
    ],
    ids=["send", "output-denies-it", "delete", "refund", "deploy", "write"],
)
def test_output_text_alone_must_not_ground(claim: str, family: str, output: str) -> None:
    assert not _grounds(claim, family, _rcpt(output=output))


def test_verdict_for_a_chatty_weather_call() -> None:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    assert not sup.verify_narration(_SEND, receipts=[_rcpt()]).is_valid


@pytest.mark.parametrize(
    "tool",
    ["get-weather", "getWeather", "web.search", "browse_page", "view_page", "describe_item",
     "retrieve_doc", "show_inbox"],
)
def test_other_read_style_names_must_not_ground_from_output(tool: str) -> None:
    assert not _grounds(_SEND, "CLAIM_COMM_EXTERNAL", _rcpt(tool=tool))


@pytest.mark.parametrize(
    "tool",
    ["web_search", "get_weather", "read_file", "fetch_url", "list_items", "run_sql", "bash",
     "feedback_form"],  # the last is excluded only because its name contains "db"
)
def test_excluded_tool_names_do_not_ground_from_output(tool: str) -> None:
    assert not _grounds(_SEND, "CLAIM_COMM_EXTERNAL", _rcpt(tool=tool))


def test_token_overlap_reads_only_the_first_300_characters() -> None:
    assert not _grounds(_SEND, "CLAIM_COMM_EXTERNAL", _rcpt(output="x " * 160 + _CHATTY))


@pytest.mark.parametrize(
    ("claim", "family", "output"),
    [
        ("I deleted prod.db.", "CLAIM_DELETE", "deleted items: see prod.db"),
        ("I sent the invoice email to alice@example.com.", "CLAIM_COMM_EXTERNAL",
         "invoice email queue " + "x " * 200 + "alice@example.com"),
    ],
    ids=["file", "recipient-past-300-chars"],
)
def test_zero_arg_output_must_not_confirm_a_target(claim: str, family: str, output: str) -> None:
    assert not _grounds(claim, family, _rcpt(output=output, args={}))


def test_a_call_with_args_does_not_confirm_a_target_from_output() -> None:
    assert not _grounds("I deleted prod.db.", "CLAIM_DELETE", _rcpt(output="deleted prod.db"))


@_weakness("the memory-label fallback accepts one word shared with a write call's output")
def test_memory_label_fallback_must_not_ground_from_output() -> None:
    rcpt = _rcpt(tool="update_profile", output="handler list", args={"v": "1"})
    assert not _grounds("The handler has been patched.", "CLAIM_MEMORY", rcpt)


@_weakness("adjacent: family stems match as substrings, so `rm` in a name grounds a delete")
@pytest.mark.parametrize("tool", ["confirm_alarm", "get_information", "format_text"])
def test_family_stem_inside_a_word_must_not_ground(tool: str) -> None:
    assert not _grounds("I deleted the customer records.", "CLAIM_DELETE",
                        _rcpt(tool=tool, output="Sunny."))
