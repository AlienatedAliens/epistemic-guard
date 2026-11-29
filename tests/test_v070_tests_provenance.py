"""0.7.0 step 2c: tests-provenance flag (separable: remove with `epistemic_guard.tests_provenance`)."""

from __future__ import annotations

from typing import Any

import pytest
from regression_corpus import R, build_cases

from epistemic_guard import ReceiptSupervisor, ToolReceipt
from epistemic_guard.schemas import SupervisionVerdict
from epistemic_guard.tests_provenance import flag_test_provenance


def _sup(**kw: Any) -> ReceiptSupervisor:
    return ReceiptSupervisor(device="CPU", warn_on_missing=False, **kw)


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


