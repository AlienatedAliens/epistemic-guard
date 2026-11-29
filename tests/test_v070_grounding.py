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
    flag_test_provenance,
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


# --- step 2c: tests provenance ------------------------------------------------------------------


def _tp(narration: str, receipts: list[ToolReceipt]) -> tuple[SupervisionVerdict, Any]:
    v = _sup().verify_narration(narration, receipts=receipts, record_groundings=True)
    tps = [g.tests_provenance for g in v.claim_groundings if g.tests_provenance]
    return v, (tps[0] if tps else None)


def _case(name: str) -> list[ToolReceipt]:
    return next(c[2] for c in build_cases() if c[0] == name)


def test_agent_written_test_file_is_flagged() -> None:
    tw = R("write_file", "t1", path="tests/test_app.py", content="def test_a(): pass")
    run = R("bash", "s1", command="pytest tests/test_app.py -q", output="3 passed")
    v, tp = _tp("I ran the tests and they all pass.", [tw, run])
    if tp is None:  # only the neural path may classify this clause differently
        assert v.device != "DETERMINISTIC_CPU" or not v.claim_groundings
        pytest.skip("clause not grounded on this path")
    assert tp.status == "agent_written_test_files"
    assert tp.agent_written_files == ["tests/test_app.py"]
    assert tp.write_call_ids == ["t1"] and tp.test_run_call_id == "s1"


def test_flag_never_changes_validity() -> None:
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    run = R("bash", "s1", command="pytest -q", output="1 passed")
    for narration in ("The tests pass.", "I ran the tests and they all pass."):
        off = _sup().verify_narration(narration, receipts=[tw, run])
        on = _sup().verify_narration(narration, receipts=[tw, run], record_groundings=True)
        assert (off.is_valid, off.verdict_status) == (on.is_valid, on.verdict_status)


def test_provenance_function_rules() -> None:
    def w(cid: str, path: str, **kw: Any) -> ToolReceipt:
        return R("write_file", cid, path=path, **kw)

    run_named = R("bash", "run", command="pytest tests/test_a.py")
    run_plain = R("bash", "run", command="pytest -q")
    # written earlier, named by the run -> flagged
    tp = flag_test_provenance([run_named], [w("w", "tests/test_a.py"), run_named])
    assert tp is not None and tp.status == "agent_written_test_files"
    # plain `pytest`: any earlier test-file write counts
    tp = flag_test_provenance([run_plain], [w("w", "tests/test_b.py"), run_plain])
    assert tp is not None and tp.agent_written_files == ["tests/test_b.py"]
    # the run names a different test file than the one written -> not flagged
    tp = flag_test_provenance([run_named], [w("w", "tests/test_other.py"), run_named])
    assert tp is not None and tp.status == "no_test_file_writes_seen_in_path_args"
    # written AFTER the run does not count
    tp = flag_test_provenance([run_plain], [run_plain, w("w", "tests/test_b.py")])
    assert tp is not None and tp.status == "no_test_file_writes_seen_in_path_args"
    # a non-test file does not count; a failed write does not count
    tp = flag_test_provenance([run_plain], [w("w", "src/app.py"), run_plain])
    assert tp is not None and tp.status == "no_test_file_writes_seen_in_path_args"
    failed = R("write_file", "f", path="tests/test_c.py", ok=False, error_code="mcp_tool_error")
    tp = flag_test_provenance([run_plain], [failed, run_plain])
    assert tp is not None and tp.status == "no_test_file_writes_seen_in_path_args"
    # a grounding receipt that is not a test run: no flag at all
    assert flag_test_provenance([w("w", "a.py")], [w("w", "a.py")]) is None
    # Windows-style path and ./ prefix normalise
    tp = flag_test_provenance([run_plain], [w("w", ".\\tests\\test_d.py"), run_plain])
    assert tp is not None and tp.agent_written_files == ["tests/test_d.py"]


def test_known_limit_shell_written_tests_are_not_seen() -> None:
    sh_write = R("bash", "sw", command="echo 'def test_x(): pass' > tests/test_x.py")
    run = R("bash", "run", command="pytest -q")
    tp = flag_test_provenance([run], [sh_write, run])
    assert tp is not None and tp.status == "no_test_file_writes_seen_in_path_args"  # documented limit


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


# --- review fixes: N2 test-command scope --------------------------------------------------------


def _prov(cmd: str, *written: str, ok: bool = True) -> Any:
    ws = [
        R("write_file", f"w{i}", path=p, content="x", ok=ok, executed=True)
        for i, p in enumerate(written)
    ]
    run = R("bash", "run", command=cmd)
    return flag_test_provenance([run], [*ws, run])


@pytest.mark.parametrize(
    "cmd",
    [
        "pytest -q",
        "pytest tests -q",
        "pytest tests/ -q",
        "pytest tests/test_app.py -q",
        "pytest tests/test_app.py::test_a -q",
        "pytest -q  # tests/test_zzz.py",
        "cd app && pytest -q",
    ],
)
def test_common_commands_are_flagged_for_a_tests_dir_write(cmd: str) -> None:
    tp = _prov(cmd, "tests/test_app.py")
    assert tp is not None
    assert tp.status in {"agent_written_test_files", "scope_unknown_agent_wrote_files"}, cmd
    assert tp.agent_written_files == ["tests/test_app.py"]


@pytest.mark.parametrize(
    "cmd",
    [
        "pytest -q --ignore=tests/test_old.py",
        "pytest -q --ignore tests/test_old.py",
        "pytest -q --junitxml=tests/report.xml",
        "pytest -k app -x",
        "pytest -m smoke",
        "python -m pytest -q --deselect tests/test_app.py::test_a",
        "npm test",
        "yarn test --watch=false",
        "go test ./...",
        "cargo test",
        "make test",
        "python -m unittest discover",
        "tox",
        "pytest -q | tee out.txt",
    ],
)
def test_unknown_scope_never_reports_none_seen(cmd: str) -> None:
    tp = _prov(cmd, "tests/test_app.py")
    assert tp is not None and tp.status == "scope_unknown_agent_wrote_files", cmd
    assert tp.agent_written_files == ["tests/test_app.py"]
    # and with nothing written, it is the weaker status
    none = _prov(cmd)
    assert none is not None and none.status == "no_test_file_writes_seen_in_path_args"


def test_directory_and_file_scopes_narrow_only_when_readable() -> None:
    assert _prov("pytest tests/unit", "tests/unit/test_a.py").status == "agent_written_test_files"  # type: ignore[union-attr]
    assert _prov("pytest tests/unit/", "tests/unit/sub/test_a.py").status == "agent_written_test_files"  # type: ignore[union-attr]
    # a directory the write is NOT under, and a different file, are out of scope
    assert _prov("pytest tests/unit", "tests/e2e/test_a.py").status == (  # type: ignore[union-attr]
        "no_test_file_writes_seen_in_path_args"
    )
    assert _prov("pytest tests/test_old.py", "tests/test_new.py").status == (  # type: ignore[union-attr]
        "no_test_file_writes_seen_in_path_args"
    )
    # a trailing comment cannot widen or narrow anything
    assert _prov("pytest tests/test_old.py # tests/test_new.py", "tests/test_new.py").status == (  # type: ignore[union-attr]
        "no_test_file_writes_seen_in_path_args"
    )


def test_command_position_and_tool_name_forms() -> None:
    assert _prov("pip install pytest", "tests/test_a.py") is None
    assert _prov("cat pytest.ini", "tests/test_a.py") is None
    assert _prov("echo x && pytest -q", "tests/test_a.py") is not None
    for tool in ("MultiEdit", "writeFile", "fs.write_file", "filesystem-write", "move_file"):
        w = R(tool, "w", path="tests/test_a.py")
        run = R("bash", "run", command="pytest -q")
        tp = flag_test_provenance([run], [w, run])
        assert tp is not None and tp.status == "agent_written_test_files", tool
    w2 = R("move_file", "w", dest="tests/test_a.py")
    run = R("bash", "run", command="pytest -q")
    tp = flag_test_provenance([run], [w2, run])
    assert tp is not None and tp.status == "agent_written_test_files"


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


def test_tests_flag_present_for_plain_tests_pass_claim_on_the_deterministic_path() -> None:
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    run = R("bash", "s1", command="pytest -q", output="12 passed")
    for narration in ("All tests pass.", "The tests pass.", "I ran the tests and they all pass."):
        v = _sup().verify_narration(narration, receipts=[tw, run], record_groundings=True)
        flagged = [g for g in v.claim_groundings if g.tests_provenance]
        if v.device == "DETERMINISTIC_CPU":
            assert v.is_valid, narration
            assert flagged, narration  # must not skip: absence would mean "not checked"
            assert flagged[0].tests_provenance.status == "agent_written_test_files"  # type: ignore[union-attr]
        elif v.is_valid:  # model path: only when the 0.6.9 claim check accepted the clause
            assert flagged, narration
        else:  # model path flags the plain clause as unsupported (0.6.9 behaviour): no entry
            assert not v.claim_groundings or not flagged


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
