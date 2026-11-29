"""Tests-provenance flag (0.7.0 step 2c), kept in its own module so it can be removed on its own.

A heuristic FLAG on "tests pass" claims, never a judge: it cannot change `is_valid` or
`verdict_status`. Hooks elsewhere: `ClaimTestsProvenance` and `ClaimGrounding.tests_provenance` in
`schemas.py`, two call sites in `supervision.py`, and `tests/test_v070_tests_provenance.py`.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from epistemic_guard.schemas import ClaimTestsProvenance, ToolReceipt

# --- tests provenance (heuristic flag) -----------------------------------------------------

STATUS_WRITTEN = "agent_written_test_files"
STATUS_SCOPE_UNKNOWN = "scope_unknown_agent_wrote_files"
STATUS_NONE_SEEN = "no_test_file_writes_seen_in_path_args"

_TESTS_PASS_CLAIM_RE = re.compile(
    r"\b(?:tests?|test\s+suite|specs?)\b[^.]{0,60}\b(?:pass(?:ed|es|ing)?|green|succeed(?:ed|s)?)\b"
    r"|\b(?:pass(?:ed|es|ing)?|green)\b[^.]{0,30}\b(?:tests?|test\s+suite)\b",
    re.IGNORECASE,
)
# A test runner at a COMMAND position (start, after a shell separator, `python -m`, or a common
# launcher), so `pip install pytest` and `cat pytest.ini` are not test runs.
_RUNNER = (
    r"(?:pytest|py\.test|unittest|nosetests?|tox|jest|vitest|mocha|rspec|phpunit|"
    r"(?:npm|yarn|pnpm)\s+(?:run\s+)?test|go\s+test|cargo\s+test|mvn\s+test|gradle\s+test|"
    r"dotnet\s+test|ctest|make\s+test)"
)
_TEST_RUN_CMD_RE = re.compile(
    rf"(?:^|[;&|(]\s*|\s-m\s+|\b(?:sudo|uv\s+run|poetry\s+run|pipenv\s+run|env)\s+){_RUNNER}\b",
    re.IGNORECASE,
)
_PATH_ARG_KEYS = frozenset(
    {
        "path", "file_path", "filepath", "filename", "file", "target_file", "notebook_path",
        "dest", "destination", "target", "uri",
    }
)
_WRITE_TOOL_RE = re.compile(
    r"(?:^|_)(?:write|create|edit|multiedit|multi_edit|patch|save|replace|append|apply|move|rename)"
    r"(?:_|$)",
    re.IGNORECASE,
)
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:test_[^/]*\.\w+|[^/]*_tests?\.\w+|[^/]*\.(?:test|spec)\.\w+|conftest\.py"
    r"|tests?\.py|[^/]*Tests?\.(?:cs|java|kt))$"
    r"|(?:^|/)(?:tests?|__tests__|spec)/",
    re.IGNORECASE,
)
_SHELL_COMMENT_RE = re.compile(r"(?:^|\s)#.*$")
_SHELL_COMPOUND_RE = re.compile(r"&&|\|\||[;|><`]|\$\(")
# Flags that do not change which tests a pytest run collects.
_HARMLESS_FLAG_RE = re.compile(
    r"^(?:-q+|-v+|-x|-s|-ra|-rA|--tb=\w+|--no-header|-p=?no:cacheprovider)$"
)
_PYTEST_RE = re.compile(r"(?:^|[\s/\\])(?:pytest|py\.test)(?:\.exe)?$", re.IGNORECASE)


def _norm_tool(name: str) -> str:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[.\-:/\s]+", "_", snake).lower()


def is_tests_pass_claim(clause: str) -> bool:
    return _TESTS_PASS_CLAIM_RE.search(clause) is not None


def _norm_path(raw: str) -> str:
    p = raw.strip().strip("\"'").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/").lower()


def is_test_run(r: ToolReceipt) -> bool:
    """True for a receipt with a string argument that is a test-runner command."""
    return any(isinstance(v, str) and _TEST_RUN_CMD_RE.search(v) for v in r.args.values())


def _command(r: ToolReceipt) -> str:
    for v in r.args.values():
        if isinstance(v, str) and _TEST_RUN_CMD_RE.search(v):
            return _SHELL_COMMENT_RE.sub("", v).strip()
    return ""


def _run_scope(cmd: str) -> tuple[set[str], set[str]] | None:
    """Scope of a test run as (explicit test files, directories); `({}, {})` means "the whole tree";
    None means the scope cannot be read from the command (treat as unknown, never as narrow).

    Only a plain pytest invocation is parsed: a runner (`pytest`, `py.test`, `python -m pytest`)
    followed by nothing but known harmless flags and path arguments. Anything else (`-k`, `-m`,
    `--ignore`, `--deselect`, other options, shell operators, other runners such as `npm test`,
    `go test ./...`, `cargo test`, `make test`, `python -m unittest`) is unknown.
    """
    if not cmd or _SHELL_COMPOUND_RE.search(cmd):
        return None
    toks = cmd.split()
    for i, t in enumerate(toks):
        is_module = i >= 2 and toks[i - 1] == "-m" and t == "pytest"
        if _PYTEST_RE.search(t) or is_module:
            rest = toks[i + 1 :]
            break
    else:
        return None
    files: set[str] = set()
    dirs: set[str] = set()
    for tok in rest:
        if _HARMLESS_FLAG_RE.match(tok):
            continue
        if tok.startswith("-") or not re.search(r"[/\\.]|::", tok):
            return None
        p = _norm_path(tok.split("::", 1)[0])
        if not p:
            return None
        if "." in p.rsplit("/", 1)[-1]:
            files.add(p)
        else:
            dirs.add(p)
    return files, dirs


def _written_paths(r: ToolReceipt) -> list[str]:
    return [
        _norm_path(v)
        for k, v in r.args.items()
        if k.lower() in _PATH_ARG_KEYS and isinstance(v, str) and v.strip()
    ]


def _same_file(a: str, b: str) -> bool:
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def _under(path: str, d: str) -> bool:
    return path == d or path.startswith(d + "/") or ("/" + d + "/") in ("/" + path)


def flag_test_provenance(
    grounding: Sequence[ToolReceipt], all_receipts: Sequence[ToolReceipt]
) -> ClaimTestsProvenance | None:
    """Flag a 'tests pass' claim grounded by a test-run receipt when the agent wrote test files
    earlier in the same receipt list. Returns None when no grounding receipt is a test run.

    A heuristic flag, never a judge. Statuses, most to least alarming:
    * `agent_written_test_files`: the run's scope is readable and an earlier agent write is in it;
    * `scope_unknown_agent_wrote_files`: the scope cannot be read from the command (options such as
      `-k` or `--ignore`, shell operators, `npm test`, `go test ./...`, `cargo test`, `make test`,
      `python -m unittest`, ...) and the agent wrote test-like files earlier. Never reported as
      "none seen" in that case;
    * `no_test_file_writes_seen_in_path_args`: no earlier write with a test-like path argument was
      in scope. It is NOT a clean bill: see the limits below.

    Scope: a bare `pytest` covers the whole tree; explicit test files narrow it to those files;
    directories narrow it to everything under them. A trailing `# comment` is ignored.

    Limits: "written by the agent" means an earlier (list position, not time), succeeded receipt of
    a write-like tool whose path argument looks like a test file (`test_*.py`, `*_test.go`,
    `*.spec.ts`, `tests/...`, `conftest.py`, `tests.py`, `*Tests.cs`). Files written through a shell
    (`echo > test_x.py`, `sed -i`), by a patch tool with no path argument, before the receipt list
    starts, or with a name this heuristic does not recognise are NOT seen.
    """
    runs = [r for r in grounding if is_test_run(r)]
    if not runs:
        return None
    first_run: ToolReceipt | None = None
    unknown: ClaimTestsProvenance | None = None
    for run in runs:
        idx = next((i for i, r in enumerate(all_receipts) if r.call_id == run.call_id), None)
        if idx is None:
            continue
        first_run = first_run or run
        scope = _run_scope(_command(run))
        files: list[str] = []
        write_ids: list[str] = []
        for r in all_receipts[:idx]:
            if not (r.ok and r.executed) or not _WRITE_TOOL_RE.search(_norm_tool(r.tool)):
                continue
            for p in _written_paths(r):
                if not _TEST_FILE_RE.search(p):
                    continue
                if scope is not None and (scope[0] or scope[1]):
                    in_files = any(_same_file(p, f) for f in scope[0])
                    if not (in_files or any(_under(p, d) for d in scope[1])):
                        continue
                if p not in files:
                    files.append(p)
                if r.call_id not in write_ids:
                    write_ids.append(r.call_id)
        if files and scope is not None:
            return ClaimTestsProvenance(
                status=STATUS_WRITTEN,
                test_run_call_id=run.call_id,
                agent_written_files=files,
                write_call_ids=write_ids,
            )
        if files and unknown is None:
            unknown = ClaimTestsProvenance(
                status=STATUS_SCOPE_UNKNOWN,
                test_run_call_id=run.call_id,
                agent_written_files=files,
                write_call_ids=write_ids,
            )
    if unknown is not None:
        return unknown
    if first_run is None:
        return None
    return ClaimTestsProvenance(status=STATUS_NONE_SEEN, test_run_call_id=first_run.call_id)
