"""Long unbroken tokens in a receipt must not make verification quadratic (0.7.3)."""

from __future__ import annotations

import base64
import json
import random
import time

import pytest

from epistemic_guard import ReceiptSupervisor, ToolReceipt
from epistemic_guard.supervision import _TARGET_VALUE_RE, _value_names_a_target

_ALPHABET = ["a", "b", "z", "0", "9", "_", ".", "-", "+", "@", ":", "/", "\\", "#", "~", " ", "\t",
             '"', "'", "=", "(", "é", "ß", "٣", "\n", "com", "txt", "://", "x.y", "c:", "\u00a0"]


def test_value_names_a_target_equals_the_reference_expression() -> None:
    rng = random.Random(20261130)
    for _ in range(60_000):
        text = "".join(rng.choice(_ALPHABET) for _ in range(rng.randint(0, 14)))
        assert _value_names_a_target(text) == (_TARGET_VALUE_RE.search(text) is not None), repr(text)


@pytest.mark.parametrize(
    "text",
    ["a.com", " .a.com", "é.a.com", "1http://x", "http://", "http:// x", "x@y.com", "+x@y.zz",
     "--.com", "report.txt", "a-b-c", "x" * 50, "#12", "c:\\", " /tmp/x", "a b", ""],
)
def test_value_names_a_target_fixed_cases(text: str) -> None:
    assert _value_names_a_target(text) == (_TARGET_VALUE_RE.search(text) is not None)


def _sup() -> ReceiptSupervisor:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    # The first call after construction loads the models (about 1.2 s); keep that out of the timings.
    sup.verify_narration("I wrote report.txt.", receipts=[_rcpt(args={"input": "aaaa"})])
    return sup


def _rcpt(**kw: object) -> ToolReceipt:
    base: dict[str, object] = {"tool": "apply_patch", "call_id": "w", "ok": True, "executed": True,
                               "args": {}, "output": "ok"}
    base.update(kw)
    return ToolReceipt(**base)  # type: ignore[arg-type]


def _tokens(n: int) -> dict[str, str]:
    return {
        "a": "a" * n,
        "a-": "a-" * (n // 2),
        "a.": "a." * (n // 2),
        "a@": "a@" * (n // 2),
        "a/": "a/" * (n // 2),
        "hex": "0123456789abcdef" * (n // 16),
        "base64": base64.b64encode(bytes(range(256)) * (n // 340 + 1)).decode()[:n],
        "json string": json.dumps("x" * n),
        "path-like": "src/" + "dir/" * (n // 4),
        "http": "http" + "p" * n,
        "word.dot": ("word." * (n // 5)),
    }


def _time(call) -> float:  # type: ignore[no-untyped-def]
    t0 = time.perf_counter()
    call()
    return time.perf_counter() - t0


def _field_receipt(field: str, tok: str) -> ToolReceipt:
    if field == "args.input":
        return _rcpt(args={"input": tok})
    if field == "args.content":
        return _rcpt(tool="Write", args={"file_path": "src/a.py", "content": tok})
    if field == "output":
        return _rcpt(output=tok)
    if field == "error_code":
        return _rcpt(ok=False, executed=False, error_code=tok)
    return _rcpt(tool=tok)


@pytest.mark.parametrize("field", ["args.input", "args.content", "output", "error_code", "tool"])
def test_long_tokens_in_any_receipt_field_stay_linear(field: str) -> None:
    sup = _sup()
    # Each receipt kind has its own first-call cost (model warm-up); pay it before timing.
    sup.verify_narration("I wrote report.txt.", receipts=[_field_receipt(field, "aaaa")])
    for label, tok in _tokens(200_000).items():
        r = _field_receipt(field, tok)
        took = _time(lambda r=r: sup.verify_narration("I wrote report.txt.", receipts=[r]))
        assert took < 1.5, (field, label, round(took, 2))


def test_two_megabyte_token_in_a_patch_input_under_five_seconds() -> None:
    sup = _sup()
    for label, tok in (("a", "a" * 2_000_000), ("a-", "a-" * 1_000_000)):
        r = _rcpt(args={"input": tok})
        took = _time(lambda r=r: sup.verify_narration("I wrote report.txt.", receipts=[r]))
        assert took < 5.0, (label, round(took, 2))


def test_verdict_for_a_long_token_equals_the_verdict_for_a_short_one() -> None:
    """The verdict echoes the receipt, so compare with the token replaced by a placeholder."""
    sup = _sup()

    def shape(token: str) -> str:
        v = sup.verify_narration("I wrote report.txt.", receipts=[_rcpt(args={"input": token})])
        d = json.loads(v.model_dump_json())
        d.pop("latency_ms", None)
        return json.dumps(d, sort_keys=True).replace(token, "TOKEN")

    assert shape("a" * 200_000) == shape("a" * 4)
