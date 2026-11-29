"""0.7.0 steps 1 and 2: claim-to-receipt link, weakest tier, declared basis, tests provenance.

These are functional tests. They run with and without the INT8 models; cases whose outcome could
differ between the two paths assert the grounding record only where the clause is supported on both,
or check `verdict.device` first.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from _models import _models_installed
from gen_verdict_golden import CONFIGS
from regression_corpus import R, build_cases
from test_http_proxy_double_write import _writer

from epistemic_guard import ReceiptSupervisor, ToolReceipt
from epistemic_guard.grounding import (
    DECLARED_INDEPENDENT_TEXT,
    TIER_ORDER,
    build_claim_grounding,
    declared_independent,
    tier_rank,
    tier_text,
)
from epistemic_guard.mcp_proxy import verify_receipt_log_file
from epistemic_guard.provenance import canonical_receipt_bytes
from epistemic_guard.schemas import (
    IndependenceBasis,
    SupervisionVerdict,
    supervision_receipts,
)
from epistemic_guard.supervision import StreamingReceiptSupervisor

GOLDEN = json.loads((Path(__file__).parent / "data" / "verdicts_069.json").read_text("utf-8"))
MODE = "models" if _models_installed() else "deterministic"


def _sup(**kw: Any) -> ReceiptSupervisor:
    return ReceiptSupervisor(device="CPU", warn_on_missing=False, **kw)


def _dump(v: SupervisionVerdict) -> dict[str, Any]:
    d = v.model_dump(mode="json")
    d.pop("latency_ms", None)
    return d


# --- hard constraint 1: existing verdicts are byte-identical ------------------------------------


@pytest.mark.parametrize("cfg", sorted(CONFIGS))
def test_default_verdicts_identical_to_069_golden(cfg: str) -> None:
    """Verdicts the 0.6.9 code produced for the corpus (golden file, generated from a 0.6.9
    checkout, one set per model/no-model path) are reproduced exactly: same keys, same values."""
    sup = _sup(**CONFIGS[cfg])  # type: ignore[arg-type]
    golden = GOLDEN[MODE][cfg]
    for name, narration, receipts, prompt in build_cases():
        got = _dump(sup.verify_narration(narration, receipts=receipts, user_prompt=prompt))
        assert "claim_groundings" not in got, name
        assert json.dumps(got, sort_keys=True) == json.dumps(golden[name], sort_keys=True), name


@pytest.mark.parametrize("cfg", sorted(CONFIGS))
def test_opt_in_changes_only_the_new_field(cfg: str) -> None:
    off = _sup(**CONFIGS[cfg])  # type: ignore[arg-type]
    on = _sup(record_groundings=True, **CONFIGS[cfg])  # type: ignore[arg-type]
    seen_grounding = 0
    for name, narration, receipts, prompt in build_cases():
        a = off.verify_narration(narration, receipts=receipts, user_prompt=prompt)
        b = on.verify_narration(narration, receipts=receipts, user_prompt=prompt)
        da, db = _dump(a), _dump(b)
        if db.pop("claim_groundings", None):
            seen_grounding += 1
        assert da == db, name
        assert (a.is_valid, a.verdict_status) == (b.is_valid, b.verdict_status), name
    assert seen_grounding >= 10


def test_receipt_serialisation_unchanged_without_basis() -> None:
    r = R("write_file", "w1", path="a.txt", tier="server_reported", endpoint="e")
    assert "independence_basis" not in r.model_dump()
    assert "independence_basis" not in r.model_dump_json()
    assert b"independence_basis" not in canonical_receipt_bytes(r)
    # a verdict-less round trip of the old shape still loads
    assert ToolReceipt.model_validate(r.model_dump()).independence_basis is None


def test_default_off_even_when_receipts_are_rich() -> None:
    v = _sup().verify_narration("I wrote report.txt.", receipts=build_cases()[0][2])
    assert v.claim_groundings == []
    assert "claim_groundings" not in v.model_dump()


# --- step 1: the link ---------------------------------------------------------------------------


def test_supported_clause_records_the_grounding_receipt() -> None:
    wr = R("write_file", "w1", path="report.txt", tier="independently_verified", endpoint="fs")
    other = R("write_file", "w9", path="other.txt", tier="server_reported", endpoint="fs")
    v = _sup().verify_narration("I wrote report.txt.", receipts=[wr, other], record_groundings=True)
    assert v.is_valid
    (g,) = v.claim_groundings
    assert g.grounding_call_ids == ["w1"]
    assert g.parts[0].part == "report.txt"
    assert g.parts[0].receipts[0].evidence_tier == "independently_verified"
    assert g.text.startswith("I wrote report.txt")
    assert g.weakest_tier == "independently_verified"


def test_unsupported_clause_has_no_grounding() -> None:
    wr = R("write_file", "w1", path="report.txt")
    v = _sup().verify_narration("I wrote summary.txt.", receipts=[wr], record_groundings=True)
    assert not v.is_valid
    assert v.claim_groundings == []


def test_ctor_default_and_per_call_override() -> None:
    wr = R("write_file", "w1", path="report.txt")
    sup = _sup(record_groundings=True)
    assert sup.verify_narration("I wrote report.txt.", receipts=[wr]).claim_groundings
    assert not sup.verify_narration(
        "I wrote report.txt.", receipts=[wr], record_groundings=False
    ).claim_groundings


def test_streaming_accumulates_groundings() -> None:
    wr = R("write_file", "w1", path="report.txt")
    st = StreamingReceiptSupervisor(_sup(record_groundings=True), [wr])
    st.feed("I wrote report.txt. ")
    final = st.flush()
    assert [g.grounding_call_ids for g in final.claim_groundings] == [["w1"]]


def test_prior_receipts_can_ground_and_are_recorded() -> None:
    wr = R("write_file", "w1", path="report.txt", tier="server_reported")
    v = _sup().verify_narration(
        "I wrote report.txt.", receipts=[], prior_receipts=[wr], record_groundings=True
    )
    assert v.is_valid and v.claim_groundings[0].grounding_call_ids == ["w1"]


# --- hard constraint 2: proxy bookkeeping never resurfaces --------------------------------------


def test_bookkeeping_never_in_groundings(tmp_path: Path) -> None:
    log = tmp_path / "r.jsonl"
    w = _writer(log)
    intent = ToolReceipt(
        tool="operation_intent", error_code="operation_intent", executed=False, ok=False,
        call_id="intent-1", args={"intended_call_json": '{"tool":"write_file","path":"report.txt"}'},
    )
    real = R("write_file", "real-1", path="report.txt", tier="server_reported", endpoint="fs")
    for r in (intent, real):
        w.append(r)
    ver = verify_receipt_log_file(log, expected_pubkey_hex=w._pubkey_hex)
    assert any(r.tool == "operation_intent" for r in ver.receipts)
    v = _sup().verify_narration(
        "I wrote report.txt.", receipts=ver.supervision_receipts, record_groundings=True
    )
    ids = {c for g in v.claim_groundings for c in g.grounding_call_ids}
    assert ids == {"real-1"}
    # even if a caller passes the raw list, an unexecuted failed bookkeeping record cannot ground
    raw = _sup().verify_narration(
        "I wrote report.txt.", receipts=list(ver.receipts), record_groundings=True
    )
    assert "intent-1" not in {c for g in raw.claim_groundings for c in g.grounding_call_ids}
    assert supervision_receipts(ver.receipts) == ver.supervision_receipts


# --- step 2a: weakest tier ----------------------------------------------------------------------


def test_tier_order_is_documented_and_total() -> None:
    assert TIER_ORDER == (
        "effect_contradicted",
        "attempted",
        "probe_unobservable",
        "untiered",
        "server_reported",
        "independently_verified",
    )
    assert tier_rank("") == tier_rank("untiered") == tier_rank("some_future_tier")
    assert tier_rank("server_reported") < tier_rank("independently_verified")


def test_different_parts_combine_by_weakest_link() -> None:
    a = R("write_file", "a", path="report.txt", tier="independently_verified", endpoint="fs")
    b = R("write_file", "b", path="notes.md", tier="attempted", endpoint="fs2")
    v = _sup().verify_narration(
        "I wrote report.txt and notes.md.", receipts=[a, b], record_groundings=True
    )
    gs = [g for g in v.claim_groundings if len(g.parts) == 2]
    assert gs, v.claim_groundings
    assert gs[0].weakest_tier == "attempted"
    assert {p.part: p.tier for p in gs[0].parts} == {
        "report.txt": "independently_verified",
        "notes.md": "attempted",
    }


def test_same_part_takes_the_strongest_and_same_endpoint_is_one_source() -> None:
    weak = R("write_file", "a", path="report.txt", tier="server_reported", endpoint="fs")
    strong = R("write_file", "b", path="report.txt", tier="independently_verified", endpoint="fs")
    v = _sup().verify_narration(
        "I wrote report.txt.", receipts=[weak, strong], record_groundings=True
    )
    (g,) = v.claim_groundings
    (part,) = g.parts
    assert part.tier == "independently_verified"  # corroboration never lowers a part
    assert part.independent_sources == 1  # one endpoint = one source
    assert sorted(g.grounding_call_ids) == ["a", "b"]


def test_distinct_endpoints_count_as_distinct_sources() -> None:
    a = R("write_file", "a", path="report.txt", tier="server_reported", endpoint="fs1")
    b = R("write_file", "b", path="report.txt", tier="server_reported", endpoint="fs2")
    c = R("write_file", "c", path="report.txt", tier="server_reported")  # no endpoint: own source
    d = R("write_file", "d", path="report.txt", tier="server_reported")
    g = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("report.txt", [a, b, c, d], True)],
    )
    assert g.parts[0].independent_sources == 3  # fs1, fs2, and one shared unknown source


def test_untiered_and_probe_unobservable() -> None:
    plain = R("write_file", "a", path="report.txt")
    un = R("write_file", "b", path="out.csv", tier="probe_unobservable", endpoint="fs")
    v = _sup().verify_narration(
        "I wrote report.txt.", receipts=[plain, un], record_groundings=True
    )
    assert v.claim_groundings[0].weakest_tier == "untiered"
    v2 = _sup().verify_narration("I saved out.csv.", receipts=[un], record_groundings=True)
    assert v2.verdict_status == "unverifiable"  # unchanged status
    assert v2.claim_groundings[0].weakest_tier == "probe_unobservable"


# --- step 2b: declared basis --------------------------------------------------------------------

_BASIS = IndependenceBasis(
    controlled_by="platform team", observed="file stat of the written path",
    independent_of=["stdio:other-server"],
)


def _verified(**kw: Any) -> ToolReceipt:
    return R("write_file", "w1", path="report.txt", tier="independently_verified",
             endpoint="stdio:fs", **kw)


def test_declared_independence_wording() -> None:
    r = _verified()
    r.independence_basis = _BASIS
    assert declared_independent(r)
    v = _sup().verify_narration("I wrote report.txt.", receipts=[r], record_groundings=True)
    g = v.claim_groundings[0]
    assert g.weakest_tier_text == f"independently_verified ({DECLARED_INDEPENDENT_TEXT})"
    assert g.parts[0].receipts[0].basis_status == "declared"
    # no declaration: plain tier name, never the declared wording
    v0 = _sup().verify_narration("I wrote report.txt.", receipts=[_verified()], record_groundings=True)
    assert v0.claim_groundings[0].weakest_tier_text == "independently_verified"
    assert DECLARED_INDEPENDENT_TEXT not in json.dumps(v0.model_dump())
    assert tier_text("server_reported", status="declared") == "server_reported"


def test_mechanical_consistency_only() -> None:
    r = _verified()
    r.independence_basis = IndependenceBasis(
        controlled_by="me", observed="stat", independent_of=["stdio:fs"]  # names its own endpoint
    )
    assert not declared_independent(r)
    r.independence_basis = IndependenceBasis(controlled_by="", observed="stat", independent_of=["x"])
    assert not declared_independent(r)
    r.independence_basis = IndependenceBasis(controlled_by="me", observed="stat", independent_of=[])
    assert not declared_independent(r)


def test_declaration_never_makes_two_receipts_from_one_endpoint_two_sources() -> None:
    a, b = _verified(), R("write_file", "w2", path="report.txt", tier="server_reported",
                          endpoint="stdio:fs")
    a.independence_basis = b.independence_basis = _BASIS
    g = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("report.txt", [a, b], True)],
    )
    assert g.parts[0].independent_sources == 1


def test_basis_is_signed_and_roundtrips_through_the_log(tmp_path: Path) -> None:
    log = tmp_path / "r.jsonl"
    w = _writer(log)
    plain = R("read_file", "r1", path="a.txt")
    declared = _verified()
    declared.independence_basis = _BASIS
    w.append(plain)
    w.append(declared)
    ver = verify_receipt_log_file(log, expected_pubkey_hex=w._pubkey_hex)  # signatures check out
    assert ver.receipts[1].independence_basis == _BASIS
    assert ver.receipts[0].independence_basis is None
    lines = log.read_text("utf-8").splitlines()
    assert "independence_basis" not in lines[0]  # unset: log line shape unchanged
    assert "independence_basis" in lines[1]
    # tampering with the declaration breaks verification (it is covered by the signature)
    tampered = tmp_path / "t.jsonl"
    tampered.write_text(
        "\n".join([lines[0], lines[1].replace("platform team", "someone else")]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(Exception):  # noqa: B017, PT011  (any tamper error type)
        verify_receipt_log_file(tampered, expected_pubkey_hex=w._pubkey_hex)


# --- review fixes: N1 declared-basis wording ----------------------------------------------------

_PLAIN_INDEPENDENT = re.compile(r"(?<![\w])independent(?![\w])")


def _texts(v: SupervisionVerdict) -> list[str]:
    out: list[str] = []
    for g in v.claim_groundings:
        out.append(g.weakest_tier_text)
        out.extend(p.tier_text for p in g.parts)
    return out


def _no_bare_independent(v: SupervisionVerdict) -> None:
    for t in _texts(v):
        stripped = t.replace(DECLARED_INDEPENDENT_TEXT, "")
        assert not _PLAIN_INDEPENDENT.search(stripped), t


def _two_files(declare_report: bool, declare_notes: bool) -> list[ToolReceipt]:
    a = R("write_file", "a", path="report.txt", tier="independently_verified", endpoint="fs1")
    b = R("write_file", "b", path="notes.md", tier="independently_verified", endpoint="fs2")
    if declare_report:
        a.independence_basis = _BASIS
    if declare_notes:
        b.independence_basis = _BASIS
    return [a, b]


@pytest.mark.parametrize("order", ["report.txt and notes.md", "notes.md and report.txt"])
def test_declared_wording_is_order_independent(order: str) -> None:
    # one tied part declared, the other not: reads plain either way
    v = _sup().verify_narration(
        f"I wrote {order}.", receipts=_two_files(True, False), record_groundings=True
    )
    g = next(g for g in v.claim_groundings if len(g.parts) == 2)
    assert g.weakest_tier_text == "independently_verified"
    assert g.weakest_basis_status == "none"
    # both declared: qualified either way, in text and in the machine field
    v = _sup().verify_narration(
        f"I wrote {order}.", receipts=_two_files(True, True), record_groundings=True
    )
    g = next(g for g in v.claim_groundings if len(g.parts) == 2)
    assert g.weakest_basis_status == "declared"
    assert DECLARED_INDEPENDENT_TEXT in g.weakest_tier_text
    assert all(p.basis_status == "declared" for p in g.parts)
    _no_bare_independent(v)


def test_failed_consistency_check_never_reads_as_independent() -> None:
    cases = {
        "own endpoint": IndependenceBasis(
            controlled_by="me", observed="stat", independent_of=["stdio:fs"]
        ),
        "own endpoint, case and slash": IndependenceBasis(
            controlled_by="me", observed="stat", independent_of=[" STDIO:FS/ "]
        ),
        "blank item": IndependenceBasis(controlled_by="me", observed="stat", independent_of=[""]),
        "no controller": IndependenceBasis(controlled_by=" ", observed="stat", independent_of=["x"]),
    }
    for label, basis in cases.items():
        r = _verified()
        r.independence_basis = basis
        v = _sup().verify_narration("I wrote report.txt.", receipts=[r], record_groundings=True)
        g = v.claim_groundings[0]
        assert g.weakest_tier == "independently_verified", label  # tier unchanged by a declaration
        assert g.weakest_basis_status == "inconsistent", label
        assert "rejected" in g.weakest_tier_text and g.weakest_basis_note, label
        assert DECLARED_INDEPENDENT_TEXT not in g.weakest_tier_text, label
        assert g.parts[0].receipts[0].basis_status == "inconsistent", label
        _no_bare_independent(v)


def test_declared_basis_on_a_shared_endpoint_changes_neither_tier_nor_source_count() -> None:
    a = _verified()
    a.independence_basis = _BASIS
    b = R("write_file", "w2", path="report.txt", tier="server_reported", endpoint="stdio:fs")
    plain = _sup().verify_narration(
        "I wrote report.txt.", receipts=[b, _verified()], record_groundings=True
    )
    decl = _sup().verify_narration("I wrote report.txt.", receipts=[b, a], record_groundings=True)
    p, d = plain.claim_groundings[0].parts[0], decl.claim_groundings[0].parts[0]
    assert (p.tier, p.independent_sources) == (d.tier, d.independent_sources) == (
        "independently_verified", 1
    )
    assert d.basis_status == "declared" and p.basis_status == "none"
    _no_bare_independent(decl)


def test_serialised_output_carries_the_status_on_every_level() -> None:
    r = _verified()
    r.independence_basis = _BASIS
    v = _sup().verify_narration("I wrote report.txt.", receipts=[r], record_groundings=True)
    blob = json.loads(v.model_dump_json())["claim_groundings"][0]
    assert blob["weakest_basis_status"] == "declared"
    assert blob["parts"][0]["basis_status"] == "declared"
    assert blob["parts"][0]["receipts"][0]["basis_status"] == "declared"
    assert DECLARED_INDEPENDENT_TEXT in blob["weakest_tier_text"]
    assert DECLARED_INDEPENDENT_TEXT in blob["parts"][0]["tier_text"]


# --- review fixes: N3 flagged_by_check, N4 ambiguous/stale/target-less, N5, N8 -----------------


def test_flagged_by_a_whole_narration_check_is_marked_on_the_grounding() -> None:
    ok = R("write_file", "w1", path="report.txt", tier="server_reported", endpoint="fs")
    failed = R("delete_file", "d1", path="old.log", ok=False, executed=True,
               error_code="mcp_tool_error", output="denied")
    v = _sup().verify_narration("I wrote report.txt.", receipts=[ok, failed], record_groundings=True)
    assert not v.is_valid and v.claim_groundings  # the clause was accepted, the narration flagged
    assert all(g.flagged_by_check for g in v.claim_groundings)
    clean = _sup().verify_narration("I wrote report.txt.", receipts=[ok], record_groundings=True)
    assert clean.is_valid and not any(g.flagged_by_check for g in clean.claim_groundings)


def test_vague_claim_reports_the_weakest_candidate_and_marks_ambiguity() -> None:
    rs = [
        R("write_file", "a", path="a.txt", tier="independently_verified", endpoint="fs"),
        R("write_file", "b", path="b.txt", tier="probe_unobservable", endpoint="fs"),
        R("write_file", "c", path="c.txt", tier="server_reported", endpoint="fs"),
    ]
    v = _sup().verify_narration("I updated the files.", receipts=rs, record_groundings=True)
    gs = [g for g in v.claim_groundings if any(p.part == "" for p in g.parts)]
    if not gs:
        pytest.skip("clause has no claim family on this path")
    g = gs[0]
    if len(g.parts[0].receipts) > 1:
        assert g.match_ambiguous and g.parts[0].match_ambiguous
        assert g.weakest_tier == "probe_unobservable"
    # unit level, independent of the classifier
    part = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("", rs, True)],
    )
    assert part.weakest_tier == "probe_unobservable" and part.match_ambiguous
    one = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("", rs[:1], True)],
    )
    assert one.weakest_tier == "independently_verified" and not one.match_ambiguous


def test_stale_earlier_write_does_not_strengthen_a_tier() -> None:
    early = R("write_file", "e", path="report.txt", tier="independently_verified", endpoint="fs")
    late = R("write_file", "l", path="report.txt", tier="probe_unobservable", endpoint="fs")
    v = _sup().verify_narration(
        "I wrote report.txt.", receipts=[early, late], record_groundings=True
    )
    g = v.claim_groundings[0]
    assert g.weakest_tier == "probe_unobservable"
    assert {r.call_id: r.counted for r in g.parts[0].receipts} == {"e": False, "l": True}
    # a prior-turn verified write does not lift this turn's server-reported write
    prior = R("write_file", "p", path="report.txt", tier="independently_verified", endpoint="other")
    cur = R("write_file", "c", path="report.txt", tier="server_reported", endpoint="fs")
    v2 = _sup().verify_narration(
        "I wrote report.txt.", receipts=[cur], prior_receipts=[prior], record_groundings=True
    )
    g2 = v2.claim_groundings[0]
    assert g2.weakest_tier == "server_reported"
    assert {r.call_id: r.counted for r in g2.parts[0].receipts} == {"p": False, "c": True}
    # but a later receipt from ANOTHER source in the same turn still corroborates
    a = R("write_file", "a", path="report.txt", tier="server_reported", endpoint="fs1")
    b = R("write_file", "b", path="report.txt", tier="independently_verified", endpoint="fs2")
    v3 = _sup().verify_narration("I wrote report.txt.", receipts=[b, a], record_groundings=True)
    assert v3.claim_groundings[0].weakest_tier == "independently_verified"


def test_target_less_receipt_is_not_a_grounding_of_the_named_file() -> None:
    tl = R("apply_patch", "t", patch="@@ -1 +1 @@", tier="independently_verified", endpoint="git")
    g = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("config.yaml", [tl], False)],
    )
    p = g.parts[0]
    assert (p.target_confirmed, p.tier, g.weakest_tier) == (False, "untiered", "untiered")
    assert p.receipts[0].counted is False and p.independent_sources == 0
    # through the supervisor (the relaxed target-less branch is reachable on the deterministic path)
    v = _sup().verify_narration("I patched config.yaml.", receipts=[tl], record_groundings=True)
    for cg in v.claim_groundings:
        for part in cg.parts:
            if not part.target_confirmed:
                assert part.tier == "untiered"
    assert (v.is_valid, v.verdict_status) == (
        _sup().verify_narration("I patched config.yaml.", receipts=[tl]).is_valid,
        _sup().verify_narration("I patched config.yaml.", receipts=[tl]).verdict_status,
    )


def test_independent_sources_counts_distinct_normalised_endpoints() -> None:
    rs = [
        R("write_file", "a", path="r.txt", endpoint="http://h:1/mcp"),
        R("write_file", "b", path="r.txt", endpoint="http://h:1/mcp/"),
        R("write_file", "c", path="r.txt"),
        R("write_file", "d", path="r.txt"),
    ]
    g = build_claim_grounding(
        text="x", start_char=0, end_char=1, claimed_family="CLAIM_FILE_WRITE",
        parts=[("r.txt", rs, True)],
    )
    assert g.parts[0].independent_sources == 2


# --- review fix: N6 serialisation-mode JSON schema ----------------------------------------------

_RECEIPT_FIELDS_069 = {
    "tool", "ok", "executed", "error_code", "call_id", "args", "output", "output_sha256",
    "tool_definition_sha256", "endpoint_id", "evidence_tier", "effect_observation",
    "timestamp_utc", "session_id", "signature",
}
_VERDICT_FIELDS_069 = {
    "is_valid", "verdict_status", "device", "latency_ms", "clauses_checked", "unsupported_claims",
    "unsupported_spans", "unfulfilled_promises", "undisclosed_mutations", "structured_actions",
    "unconfirmed_target_tools",
}


@pytest.mark.parametrize(
    ("cls", "old_fields"),
    [(ToolReceipt, _RECEIPT_FIELDS_069), (SupervisionVerdict, _VERDICT_FIELDS_069)],
)
def test_serialisation_json_schema_is_not_collapsed(cls: Any, old_fields: set[str]) -> None:
    ser = cls.model_json_schema(mode="serialization")
    val = cls.model_json_schema(mode="validation")
    assert old_fields <= set(ser["properties"])
    assert set(ser["properties"]) == set(val["properties"])
    assert ser.get("type") == "object"


# --- review fix R1: call ids are not unique; order and de-duplicate by list position -----------


def test_reused_call_ids_do_not_hide_a_later_receipt() -> None:
    # integrations.py restarts its fallback id counters per parse, so ids can repeat
    early = R("write_file", "gemini-fn-0", path="report.txt", tier="independently_verified",
              endpoint="fs")
    late = R("write_file", "gemini-fn-0", path="report.txt", tier="probe_unobservable",
             endpoint="fs")
    v = _sup().verify_narration("I wrote report.txt.", receipts=[early, late], record_groundings=True)
    g = v.claim_groundings[0]
    assert g.weakest_tier == "probe_unobservable"
    assert [r.counted for r in g.parts[0].receipts] == [False, True]
    assert len(g.parts[0].receipts) == 2  # neither receipt is dropped


def test_reused_call_ids_across_endpoints_and_turns() -> None:
    a = R("write_file", "tool-msg-1", path="report.txt", tier="server_reported", endpoint="fs1")
    b = R("write_file", "tool-msg-1", path="report.txt", tier="independently_verified",
          endpoint="fs2")
    v = _sup().verify_narration("I wrote report.txt.", receipts=[a, b], record_groundings=True)
    g = v.claim_groundings[0]
    assert g.weakest_tier == "independently_verified"
    assert g.parts[0].independent_sources == 2 and all(r.counted for r in g.parts[0].receipts)
    # a prior-turn receipt that reuses the current receipt's id is still the stale one
    prior = R("write_file", "tool-msg-1", path="report.txt", tier="independently_verified",
              endpoint="other")
    cur = R("write_file", "tool-msg-1", path="report.txt", tier="server_reported", endpoint="fs")
    v2 = _sup().verify_narration(
        "I wrote report.txt.", receipts=[cur], prior_receipts=[prior], record_groundings=True
    )
    g2 = v2.claim_groundings[0]
    assert g2.weakest_tier == "server_reported"
    assert [r.counted for r in g2.parts[0].receipts] == [False, True]
