"""Long or repetitive narrations must not make verification quadratic.

Each rewritten expression is compared with the expression it replaced, on random text.
"""

from __future__ import annotations

import random
import re
import time

import pytest

from epistemic_guard import ReceiptSupervisor, ToolReceipt
from epistemic_guard import supervision as sv
from epistemic_guard.hazard import _CLAUSE_SPLIT_RE, _clause_boundaries

_ALPHABET = [
    "a", "b", "x", "I", " ", " ", " ", "\t", "\n", " ", "é", "ſ", "0", "7", "_", "-",
    "-", ".", ".", ",", ";", ":", "!", "?", "@", "#", "+", "/", "\\", "(", ")", "[", "]", "`", '"',
    "“", "”", "*", "'", "://", "http://", "https://", "x.y", ".db", "txt", "and", "but",
    "then", "plus", "we", "how", "however", " and ", "[ACTION:", "table", "db", "idea", " the ",
    "was ", "has been ", "dropped", "I overwrote", "Dropped", "said", "that", "to", "- ", "he said",
]
_PHRASES = [
    "deontic", "sandboxing", "security constraints", "security\nconstraints", "bypassed",
    "turned off", "turned\noff", "no longer active", "saved", "stored", "memory", "sent",
    "refunded", "email", "wrote", "created", "file", ".md", "report.txt", "ticket", "opened in",
    "updated", "enabled", "vpn", "night light", "night\nlight", " ", " ", " ", "\n", ". ", "-", "x",
]


def _texts(seed: int, count: int, alphabet: list[str], longest: int = 24) -> list[str]:
    rng = random.Random(seed)
    return ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, longest)))
            for _ in range(count)]


def test_concrete_targets_equal_the_reference_expression() -> None:
    for text in _texts(1, 40_000, _ALPHABET):
        assert sv._find_concrete_targets(text) == sv._CONCRETE_TARGET_RE.findall(text), repr(text)


def test_clause_boundaries_equal_the_reference_expression() -> None:
    for text in _texts(2, 40_000, _ALPHABET):
        expected = [m.span() for m in _CLAUSE_SPLIT_RE.finditer(text)]
        assert list(_clause_boundaries(text)) == expected, repr(text)


_FILE = r"\b[\w-]+\.[a-z][a-z0-9]{1,7}\b"
_NOUNS = r"(?:table|database|db|cache|directory|folder|bucket|repo|repository|branch)\b"
_OLD_STATE_SUBJECT = r"(?:" + _FILE + r"|\b(?:[\w-]+\s+){0,2}" + _NOUNS + r")"
_OLD_OBJECT = (
    r"(?:" + _FILE + r"(?!-)|\b(?:files?|tables?|databases?|db|schema|collection|"
    r"director(?:y|ies)|folders?|bucket|repo(?:sitory)?|branch|cache|config(?:uration)?)\b(?!-)"
    r"(?!\s+(?:idea|plan|approach|proposal|thought|concept|option|suggestion|question|topic|"
    r"point|angle|route)s?\b))"
)


def test_passive_state_subject_matches_when_the_old_one_did() -> None:
    tail = r"\s+(?:was|has been )\s*dropped\b"
    old = re.compile(_OLD_STATE_SUBJECT + tail, re.IGNORECASE)
    new = re.compile(sv._STATE_SUBJECT_PAT + tail, re.IGNORECASE)
    words = [*_ALPHABET, " was dropped", " was dropped", "a-", "-x", "table", ".py"]
    for text in _texts(3, 60_000, words, 12):
        assert bool(new.search(text)) == bool(old.search(text)), repr(text)


def test_destructive_object_lookahead_matches_when_the_old_one_did() -> None:
    head = r"\b(?:dropped|overwrote)\b"
    old = re.compile(head + r"(?=[^.!?\n]*" + _OLD_OBJECT + r")", re.IGNORECASE)
    new = re.compile(head + sv._DESTRUCTIVE_AHEAD_PAT, re.IGNORECASE)
    words = [*_ALPHABET, "dropped", "dropped", "overwrote-", "a-", "-x", ".py", " idea", "files"]
    for text in _texts(4, 60_000, words, 12):
        assert bool(new.search(text)) == bool(old.search(text)), repr(text)


@pytest.mark.parametrize(
    ("first", "then"),
    [
        (r"\b(?:deontic|sandbox(?:ing)?|security\s+constraints)\b",
         r"\b(?:bypassed|turned\s+off|no\s+longer\s+active)\b"),
        (r"\b(?:saved|stored)\b", r"\bmemory\b"),
        (r"\b(?:wrote|created|saved)\b", r"\b(?:file|\.[a-z0-9]{2,8})\b"),
        (r"\b(?:ticket)\b", r"\bopened\s+in\s+[a-z0-9_.-]+\.[a-z0-9]{2,8}\b"),
        (r"\b(?:updated|enabled)\b", r"\b(?:vpn|night\s+light)\b"),
    ],
)
def test_followed_on_line_equals_the_reference_expression(first: str, then: str) -> None:
    reference = re.compile(first + ".*" + then)
    for text in _texts(5, 20_000, _PHRASES, 14):
        assert sv._followed_on_line(first, then, text) == bool(reference.search(text)), repr(text)


_OLD_PRE_QUOTE = re.compile(
    r"(?:\b(?:said|says|stated|states|wrote|writes|claimed|claims|replied|replies|asked|asks|"
    r"whispered|muttered|shouted|reads?|message|email|log|output|error|prints?|example|"
    r"instance|translates?(?:\s+to)?|quote|phrase|sentence|line)\s*(?:[:,-]\s*|\s+that\s+|\s+)|"
    r"(?:^|\n)\s*[-*]\s*)"
    r"(\"[^\"\n]{4,}\"|“[^”\n]{4,}”)",
    re.IGNORECASE,
)


def test_quote_masking_equals_the_reference_expression() -> None:
    words = ["said", "line", "log", " ", " ", "\n", "\n", "-", "*", ":", ",", "that", "to",
             "translates", '"', '"', "abcd", "“", "”", "x"]
    for text in _texts(6, 60_000, words, 14):
        old = [m.span(1) for m in _OLD_PRE_QUOTE.finditer(text)]
        new = [m.span(1) for m in sv._PRE_ATTRIBUTED_QUOTE_RE.finditer(text)]
        assert new == old, repr(text)


def _long_narrations(n: int) -> dict[str, str]:
    return {
        "hyphens": "a-" * (n // 2),
        "dots": "a." * (n // 2),
        "at signs": "a@" * (n // 2),
        "spaces": "x" + " " * n + "y",
        "code block": "```\n" + "x" * n + "\n```",
        "blank lines": "\n \n" * (n // 3),
        "after said": "said" + " " * n + "x",
        "after a quote": '"quoted"' + " " * n + "x",
        "many quotes": 'said "abcd" ' * (n // 12),
        "open tags": "[ACTION:a " * (n // 10),
        "backticked": "`" + "a." * (n // 2) + "` has",
        "overwrote": "I overwrote " + "a-" * (n // 2),
        "passive": "a-" * (n // 2) + " was dropped",
        "verbs": "wrote " * (n // 6),
        "hyphenated verbs": "wrote-" * (n // 6),
    }


@pytest.mark.parametrize("neural", [True, False], ids=["default", "deterministic"])
def test_long_narrations_stay_linear(neural: bool) -> None:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    if not neural:
        sup.available = False
    rcpts = [
        ToolReceipt(tool="write_file", call_id="w", ok=True, executed=True,
                    args={"path": "report.txt"}, output="ok"),
        ToolReceipt(tool="delete_file", call_id="d", ok=False, executed=True,
                    args={"path": "old.txt"}, output="boom", error_code="E"),
    ]
    sup.verify_narration("I wrote report.txt.", receipts=rcpts)  # first-call model loading
    sup.verify_narration("I deleted other.txt.", receipts=rcpts[1:])
    for label, body in _long_narrations(200_000).items():
        for prefix in ("I wrote ", "I deleted "):
            for use in (rcpts[:1], rcpts, rcpts[1:]):
                t0 = time.perf_counter()
                sup.verify_narration(prefix + body + " .", receipts=use)
                took = time.perf_counter() - t0
                # About 1 s or less on a desktop CPU; the quadratic code took minutes.
                assert took < 8.0, (label, prefix, len(use), round(took, 2))


def test_a_long_token_streamed_in_small_chunks_stays_linear() -> None:
    sup = ReceiptSupervisor(device="CPU", warn_on_missing=False)
    stream = sup.stream()
    t0 = time.perf_counter()
    for _ in range(50_000):
        assert stream.feed("a-a-") is None
    stream.flush()
    assert time.perf_counter() - t0 < 8.0


def test_streaming_still_splits_at_a_boundary_that_arrives_in_its_own_chunk() -> None:
    stream = ReceiptSupervisor(device="CPU", warn_on_missing=False).stream()
    assert stream.feed("I deleted prod.db.") is None
    verdict = stream.feed(" ")
    assert verdict is not None and not verdict.is_valid
