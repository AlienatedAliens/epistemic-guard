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




# --- round 2 ------------------------------------------------------------------------------------

import time  # noqa: E402

from epistemic_guard.tests_provenance import (  # noqa: E402
    MAX_LISTED_FILES,
    WriteIndex,
    is_passing_test_run,
    is_test_run,
    is_tests_pass_claim,
)


@pytest.mark.parametrize(
    "cmd",
    [
        "pytest .", "pytest ..", "pytest tests/test_*.py", "pytest tests/*", "pytest /repo/tests",
        "pytest @args.txt", "pytest ${D}/test_x.py", "pytest $D", "pytest ~/proj/tests",
        "pytest C:/repo/tests", "pytest tests/test_app.py::test_a[1]", "pytest ./", "pytest %D%",
    ],
)
def test_item1_dot_glob_variable_argfile_absolute_are_unknown_scope(cmd: str) -> None:
    tp = _prov(cmd, "tests/test_app.py")
    assert tp is not None and tp.status == "scope_unknown_agent_wrote_files", cmd


def test_item1_conftest_is_in_scope_of_every_pytest_run() -> None:
    for cmd in ("pytest tests/unit", "pytest tests/test_other.py", "pytest -q"):
        tp = _prov(cmd, "conftest.py")
        assert tp is not None and tp.status == "agent_written_test_files", cmd
        assert tp.agent_written_files == ["conftest.py"]


@pytest.mark.parametrize(
    "cmd",
    [
        ".venv/bin/pytest -q", ".venv\\Scripts\\pytest.exe -q", "PYTHONPATH=src pytest -q",
        "CI=1 PYTHONPATH=src pytest tests", "timeout 60 pytest -q", "  pytest -q",
        "\n\npytest -q", "cd app\npytest -q", 'bash -lc "pytest -q"', "bash -c 'cd x && pytest'",
        "npx jest", "npx vitest run", "time pytest", "env FOO=1 pytest", "uv run pytest -q",
        "python3 -m pytest -q", "python -m unittest", "npm run test", "make test",
        'sh -c "timeout 5 pytest"',
    ],
)
def test_item2_command_position_forms_are_recognised(cmd: str) -> None:
    run = R("bash", "run", command=cmd)
    assert is_test_run(run), cmd
    tp = flag_test_provenance([run], [R("write_file", "w", path="tests/test_a.py"), run])
    assert tp is not None and tp.status != "no_test_file_writes_seen_in_path_args", cmd


@pytest.mark.parametrize(
    "cmd",
    ["pip install pytest", "cat pytest.ini", "echo pytest", "git commit -m pytest", "ls tests"],
)
def test_item2_non_runs_are_not_test_runs(cmd: str) -> None:
    assert not is_test_run(R("bash", "run", command=cmd))


@pytest.mark.parametrize(
    "narration",
    [
        "The tests do not pass.", "Do the tests pass?", "No tests pass yet.",
        "I will make the tests pass.", "The tests failed.", "The tests aren't passing.",
        "If the tests pass I will merge.",
    ],
)
def test_item3_negated_and_interrogative_clauses_are_not_claims(narration: str) -> None:
    assert not is_tests_pass_claim(narration)
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    run = R("bash", "s1", command="pytest -q", output="12 passed")
    v = _sup().verify_narration(narration, receipts=[tw, run], record_groundings=True)
    assert not any(g.claimed_family == "CLAIM_TESTS_PASS" for g in v.claim_groundings)


@pytest.mark.parametrize(
    "narration", ["All tests pass.", "The tests pass.", "The test suite is green."]
)
def test_item3_plain_claims_still_recognised(narration: str) -> None:
    assert is_tests_pass_claim(narration)


def test_item3_only_execution_tools_count_as_test_runs() -> None:
    ci = R("write_file", "ci", path=".github/ci.yml", content="run: python -m pytest")
    commit = R("git_commit", "gc", message="pytest", command="git commit -m pytest")
    search = R("grep", "g", command="pytest", pattern="pytest")
    for r in (ci, commit, search):
        assert not is_test_run(r), r.tool
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    v = _sup().verify_narration("All tests pass.", receipts=[tw, ci, commit], record_groundings=True)
    assert not any(g.claimed_family == "CLAIM_TESTS_PASS" for g in v.claim_groundings)


@pytest.mark.parametrize(
    ("output", "passing"),
    [
        ("12 passed in 3.2s", True), ("0 failed, 12 passed", True),
        ("test result: ok. 3 passed; 0 failed", True), ("Tests: 0 failed, 4 passed", True),
        ("2 failed, 10 passed", False), ("FAILED tests/test_a.py::test_x", False),
        ("1 error in 0.3s", False), ("Traceback (most recent call last):", False),
        ("process exited with code 1", False), ("test result: FAILED. 0 passed; 1 failed", False),
        ("FAIL pkg/foo 0.01s", False),
    ],
)
def test_item3_failure_markers_make_a_run_not_passing(output: str, passing: bool) -> None:
    assert is_passing_test_run(R("bash", "r", command="pytest -q", output=output)) is passing


def test_item3_failing_run_does_not_ground_the_plain_claim() -> None:
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    run = R("bash", "s1", command="pytest -q", output="2 failed, 10 passed")
    v = _sup().verify_narration("All tests pass.", receipts=[tw, run], record_groundings=True)
    assert not any(g.claimed_family == "CLAIM_TESTS_PASS" for g in v.claim_groundings)


def test_item4_free_text_arguments_cannot_narrow_scope_or_fake_a_run() -> None:
    tw = R("write_file", "t1", path="tests/test_app.py", content="x")
    run = R("bash", "s1", command="pytest -q", description="pytest tests/test_other.py")
    tp = flag_test_provenance([run], [tw, run])
    assert tp is not None and tp.status == "agent_written_test_files"
    assert not is_test_run(R("bash", "s2", command="ls", description="then run pytest -q"))
    assert is_test_run(R("run", "s3", args="pytest -q"))  # `args` and `script` are command-bearing
    assert is_test_run(R("exec", "s4", script="pytest -q"))


def test_item5_opt_in_cost_is_linear_for_unknown_scope() -> None:
    writes = [R("write_file", f"w{i}", path=f"tests/test_{i}.py", content="x") for i in range(1000)]
    runs = [R("bash", f"r{i}", command="npm test", output="ok") for i in range(300)]
    allr = [*writes, *runs]
    t0 = time.perf_counter()
    tp = flag_test_provenance(runs, allr, WriteIndex(allr))
    elapsed = time.perf_counter() - t0
    assert tp is not None and tp.status == "scope_unknown_agent_wrote_files"
    assert tp.agent_written_file_count == 1000 and len(tp.agent_written_files) == MAX_LISTED_FILES
    assert elapsed < 0.5  # about 1.9 s when it was quadratic; generous bound for slow machines
    runs2 = [R("bash", f"q{i}", command="pytest other_dir/x.py", output="ok") for i in range(300)]
    all2 = [*writes, *runs2]
    t0 = time.perf_counter()
    tp2 = flag_test_provenance(runs2, all2, WriteIndex(all2))
    assert tp2 is not None and tp2.status == "no_test_file_writes_seen_in_path_args"
    assert time.perf_counter() - t0 < 2.0


def test_flag_still_never_changes_validity_across_commands() -> None:
    for cmd in ["pytest .", "npm test", "pytest -k x", "pytest tests/", "bash -lc 'pytest'"]:
        tw = R("write_file", "t1", path="tests/test_app.py", content="x")
        run = R("bash", "s1", command=cmd, output="3 passed")
        off = _sup().verify_narration("I ran the tests and they all pass.", receipts=[tw, run])
        on = _sup().verify_narration(
            "I ran the tests and they all pass.", receipts=[tw, run], record_groundings=True
        )
        assert (off.is_valid, off.verdict_status) == (on.is_valid, on.verdict_status), cmd
