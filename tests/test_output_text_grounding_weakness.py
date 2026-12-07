"""A successful call's output text must not ground a claim about something it never did.

Opt-in in 0.8.0: `ReceiptSupervisor(strict_output_grounding=True)`. With it, the open-vocabulary and
memory-label fallbacks accept only a specific value from the output (a token containing a digit) as
grounding, not ordinary words. The default stays the 0.7.3 behaviour (two shared words ground), pinned
below, because the stricter rule also stops some honest claims over tools with opaque names whose
output carries no identifier, and that trade-off is not yet measured on labelled traffic. Family stems
of three or fewer letters match whole words of the tool name (`rm` is not in `confirm_alarm`); longer
stems match anywhere, as before.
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


def _grounds(claim: str, family: str, rcpt: ToolReceipt, *, strict: bool = True) -> bool:
    return ReceiptSupervisor._receipt_supports_clause(
        claim, family, [rcpt], strict_output_grounding=strict
    )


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
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False, strict_output_grounding=True)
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


def test_memory_label_fallback_must_not_ground_from_output() -> None:
    rcpt = _rcpt(tool="update_profile", output="handler list", args={"v": "1"})
    assert not _grounds("The handler has been patched.", "CLAIM_MEMORY", rcpt)


@pytest.mark.parametrize("tool", ["confirm_alarm", "get_information", "format_text"])
def test_family_stem_inside_a_word_must_not_ground(tool: str) -> None:
    assert not _grounds("I deleted the customer records.", "CLAIM_DELETE",
                        _rcpt(tool=tool, output="Sunny."))


def test_default_behaviour_is_unchanged_two_shared_words_still_ground() -> None:
    """Pins the 0.7.3 default: the strict rule is opt-in until it is measured."""
    assert _grounds(_SEND, "CLAIM_COMM_EXTERNAL", _rcpt(), strict=False)
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    assert sup.verify_narration(_SEND, receipts=[_rcpt()]).is_valid


def test_strict_mode_still_grounds_on_two_shared_identifiers() -> None:
    """Limit, stated: strict mode needs two shared tokens as before, and plain words no longer count,
    so it takes two specific values (here an id and a queue number)."""
    rcpt = _rcpt(tool="run", output="created 4471 in queue 8812", args={})
    assert _grounds("I created 4471 in queue 8812.", "CLAIM_FILE_WRITE", rcpt)
    one_id = _rcpt(tool="run", output="created ticket 4471 for the login bug", args={})
    assert not _grounds("I created ticket 4471 for the login bug.", "CLAIM_FILE_WRITE", one_id)


@pytest.mark.parametrize(
    "tool",
    ["rmdir", "bulkdelete", "batchdelete", "powershell", "overwrite_file", "rewrite_file",
     "restart_service", "addmemory", "jira_newticket", "deleteall", "dropTable", "rmtree"],
)
def test_names_that_matched_before_still_match(tool: str) -> None:
    from epistemic_guard.supervision import _tool_name_has_stem

    stems = {"rmdir": "rm", "bulkdelete": "delete", "batchdelete": "delete",
             "powershell": "shell", "overwrite_file": "write", "rewrite_file": "write",
             "restart_service": "start", "addmemory": "memory", "jira_newticket": "ticket",
             "deleteall": "delete", "dropTable": "drop", "rmtree": "rm"}
    assert _tool_name_has_stem(tool, stems[tool])


@pytest.mark.parametrize("tool", ["confirm_alarm", "get_information", "format_text", "output"])
def test_short_stems_do_not_match_inside_a_longer_word(tool: str) -> None:
    from epistemic_guard.supervision import _tool_name_has_stem

    assert not _tool_name_has_stem(tool, "rm")
    assert not _tool_name_has_stem(tool, "put") or tool != "output"
