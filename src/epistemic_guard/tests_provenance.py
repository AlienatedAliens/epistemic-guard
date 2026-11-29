"""Tests-provenance flag (0.7.0 step 2c), kept in its own module so it can be removed on its own.

A heuristic FLAG on "tests pass" claims, never a judge: it cannot change `is_valid` or
`verdict_status`. Hooks elsewhere: `ClaimTestsProvenance` and `ClaimGrounding.tests_provenance` in
`schemas.py`, two call sites in `supervision.py`, and `tests/test_v070_tests_provenance.py`.

Statuses, most to least alarming:
* `agent_written_test_files`: the run's scope is readable and an earlier agent write is in it;
* `scope_unknown_agent_wrote_files`: the scope cannot be read from the command and the agent wrote a
  test-like file earlier. Reported INSTEAD of "none seen" for every command whose scope is unknown;
* `no_test_file_writes_seen_in_path_args`: nothing in a readable scope. NOT a clean bill.
"""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Sequence

from epistemic_guard.schemas import ClaimTestsProvenance, ToolReceipt

STATUS_WRITTEN = "agent_written_test_files"
STATUS_SCOPE_UNKNOWN = "scope_unknown_agent_wrote_files"
STATUS_NONE_SEEN = "no_test_file_writes_seen_in_path_args"

MAX_LISTED_FILES = 50  # `agent_written_files` is capped; `agent_written_file_count` is the total

# --- the claim -----------------------------------------------------------------------------

_TESTS_PASS_CLAIM_RE = re.compile(
    r"\b(?:tests?|test\s+suite|specs?)\b[^.]{0,60}\b(?:pass(?:ed|es|ing)?|green|succeed(?:ed|s)?)\b"
    r"|\b(?:pass(?:ed|es|ing)?|green)\b[^.]{0,30}\b(?:tests?|test\s+suite)\b",
    re.IGNORECASE,
)
# Negated, interrogative, conditional or future/intent clauses are not a claim that tests pass.
_NOT_A_CLAIM_RE = re.compile(
    r"\?|n['’]t\b|\b(?:not|never|no|none|cannot|without|fail(?:s|ed|ing|ure|ures)?|broken|"
    r"red|will|would|should|could|might|may|if|unless|until|whether|hopefully|want|need|needs|"
    r"try|trying)\b"
    r"|\b(?:make|makes|making|get|gets|getting)\b[^.]{0,20}\b(?:tests?|test\s+suite)\b",
    re.IGNORECASE,
)


def is_tests_pass_claim(clause: str) -> bool:
    """A clause that asserts the tests pass. Negated ("do not pass"), interrogative ("Do the tests
    pass?"), conditional and future/intent ("make the tests pass") clauses are excluded. Regex
    heuristic: it will miss some phrasings and may accept some odd ones.
    """
    if _NOT_A_CLAIM_RE.search(clause):
        return False
    return _TESTS_PASS_CLAIM_RE.search(clause) is not None


# --- the test-run receipt ------------------------------------------------------------------

# Only execution-type tools can be a test run; a file write, git commit or search never is.
_EXEC_TOOL_RE = re.compile(
    r"(?:^|_)(?:bash|shell|sh|zsh|exec|execute|run|terminal|command|cmd|powershell|pwsh|"
    r"subprocess|process|console)(?:_|$)"
)
# The arguments that carry the command line. Free-text arguments (`description`, `comment`, ...) are
# never read, so they can neither make a call look like a test run nor narrow its scope.
_COMMAND_KEYS = frozenset(
    {"command", "cmd", "script", "args", "argv", "commandline", "command_line", "shell_command",
     "bash_command"}
)
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=\S*\s+")
_WRAPPER_RE = re.compile(
    r"^(?:timeout(?:\s+-\S+)*\s+\S+|time|nice(?:\s+-n\s*\d+)?|nohup|env(?:\s+-\S+)*|"
    r"sudo(?:\s+-\S+)*|uv\s+run|poetry\s+run|pipenv\s+run|npx|xvfb-run(?:\s+-\S+)*|"
    r"stdbuf(?:\s+-\S+)*)\s+",
    re.IGNORECASE,
)
_SHELL_C_RE = re.compile(
    r"^(?:(?:ba|z|da)?sh\s+(?:-\w+\s+)*-\w*c|cmd(?:\.exe)?\s+/c|(?:powershell|pwsh)(?:\.exe)?\s+"
    r"(?:-\w+\s+)*-c(?:ommand)?)\s+([\"'])(.*)\1\s*$",
    re.IGNORECASE | re.DOTALL,
)
_COMMENT_RE = re.compile(r"(?m)(?:^|\s)#.*$")
_OPERATOR_SPLIT_RE = re.compile(r"\s*(?:&&|\|\||;|\|)\s*")
_COMPLEX_RE = re.compile(r"[><`]|\$\(")
_OTHER_RUNNERS = frozenset(
    {"jest", "vitest", "mocha", "rspec", "phpunit", "tox", "ctest", "nosetests", "nose2"}
)
_PY_RE = re.compile(r"^python[\d.]*$|^py$", re.IGNORECASE)


def _segments(cmd: str, depth: int = 0) -> list[str]:
    """Simple commands in `cmd`: comments dropped, newlines and `&& || ; |` split, `bash -lc "..."`
    and similar unwrapped, env assignments and wrappers (`timeout 60`, `env`, ...) removed."""
    out: list[str] = []
    for raw in _COMMENT_RE.sub("", cmd).split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = _SHELL_C_RE.match(line)
        if m and depth < 3:
            out.extend(_segments(m.group(2), depth + 1))
            continue
        for part in _OPERATOR_SPLIT_RE.split(line):
            p = part.strip()
            while True:
                q = _ENV_ASSIGN_RE.sub("", p, count=1)
                q = _WRAPPER_RE.sub("", q, count=1)
                if q == p:
                    break
                p = q
            if p:
                out.append(p)
    return out


def _runner(segment: str) -> tuple[str, list[str]] | None:
    """`(kind, args)` when the segment starts with a test runner: kind is "pytest" or "other"."""
    toks = segment.split()
    if not toks:
        return None
    head = re.split(r"[\\/]", toks[0])[-1].lower()
    head = re.sub(r"\.(?:exe|cmd|bat)$", "", head)
    if head in {"pytest", "py.test"}:
        return "pytest", toks[1:]
    if _PY_RE.match(head) and "-m" in toks[1:4]:
        i = toks.index("-m")
        if i + 1 < len(toks):
            mod = toks[i + 1].lower()
            if mod == "pytest":
                return "pytest", toks[i + 2 :]
            if mod in {"unittest", "nose", "nose2", "tox"}:
                return "other", toks[i + 2 :]
        return None
    if head in _OTHER_RUNNERS:
        return "other", toks[1:]
    two = " ".join(t.lower() for t in toks[:3])
    if re.match(
        r"^(?:(?:npm|yarn|pnpm)(?: run)? test|go test|cargo test|mvn test|gradlew? test|"
        r"dotnet test|make test)\b",
        two,
    ):
        return "other", toks[2:]
    return None


def _commands(r: ToolReceipt) -> list[str]:
    return [v for k, v in r.args.items() if k.lower() in _COMMAND_KEYS and isinstance(v, str)]


def _norm_tool(name: str) -> str:
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
    return re.sub(r"[.\-:/\s]+", "_", snake).lower()


def is_test_run(r: ToolReceipt) -> bool:
    """True for an execution-type tool receipt whose command line (command-bearing arguments only)
    starts a test runner at a command position, after env assignments and wrappers."""
    if not _EXEC_TOOL_RE.search(_norm_tool(r.tool)):
        return False
    return any(_runner(s) is not None for c in _commands(r) for s in _segments(c))


# A run whose output shows a failure is not a passing run. Matches a non-zero count ("2 failed",
# "1 error"), a bare FAILED/FAIL/ERROR token, a traceback or a non-zero exit status; "0 failed" does
# not match (pytest, cargo and jest print it on success).
_FAILURE_MARKER_RE = re.compile(
    r"(?<![\d.])[1-9]\d*\s+(?:failed|failures?|errors?)\b|\bFAILED\b|\bFAIL\b|\bERROR\b|"
    r"Traceback \(most recent call last\)|"
    r"\bexit(?:ed)?(?:\s+with)?(?:\s+(?:code|status))?\s*[:=]?\s*[1-9]\d*\b"
)


def is_passing_test_run(r: ToolReceipt) -> bool:
    return is_test_run(r) and r.ok and _FAILURE_MARKER_RE.search(r.output) is None


# --- scope ---------------------------------------------------------------------------------

_HARMLESS_FLAG_RE = re.compile(
    r"^(?:-q+|-v+|-x|-s|-ra|-rA|--tb=\w+|--no-header|-p=?no:cacheprovider)$"
)
_UNKNOWN_TOKEN_RE = re.compile(r"""^[./\\]+$|[*?\[\]{}$%@~]|^[/\\]|^[A-Za-z]:""")


def _norm_path(raw: str) -> str:
    p = raw.strip().strip("\"'").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/").lower()


def _run_scope(r: ToolReceipt) -> tuple[set[str], set[str]] | None:
    """Scope of a run as (explicit test files, directories); `(set(), set())` means the whole tree;
    None means unknown (never treated as narrow).

    Known only for exactly ONE simple pytest command (`pytest`, `py.test`, `python -m pytest`, with
    env assignments or wrappers) whose arguments are harmless flags and plain relative file or
    directory paths. Everything else is unknown: other runners, several commands (newlines, `&&`,
    `;`, `|`), redirections, `cd`, any other option (`-k`, `-m`, `--ignore`, ...), and path
    arguments that are `.`, `..`, globs, variables, `@argfiles`, `~`, or absolute.
    """
    cmds = _commands(r)
    if len(cmds) != 1 or _COMPLEX_RE.search(cmds[0]):
        return None
    segs = _segments(cmds[0])
    if len(segs) != 1:
        return None
    run = _runner(segs[0])
    if run is None or run[0] != "pytest":
        return None
    files: set[str] = set()
    dirs: set[str] = set()
    for tok in run[1]:
        if _HARMLESS_FLAG_RE.match(tok):
            continue
        t = tok.strip("\"'")
        if tok.startswith("-") or _UNKNOWN_TOKEN_RE.search(t) or not re.search(r"[/\\.]|::", t):
            return None
        p = _norm_path(t.split("::", 1)[0])
        if not p:
            return None
        if "." in p.rsplit("/", 1)[-1]:
            files.add(p)
        else:
            dirs.add(p)
    return files, dirs


# --- writes ---------------------------------------------------------------------------------

_PATH_ARG_KEYS = frozenset(
    {"path", "file_path", "filepath", "filename", "file", "target_file", "notebook_path",
     "dest", "destination", "target", "uri"}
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


class WriteIndex:
    """Position of every receipt and every earlier-usable test-like write, built once per list."""

    def __init__(self, receipts: Sequence[ToolReceipt]) -> None:
        self.pos: dict[str, int] = {}
        self.positions: list[int] = []  # ascending list positions of test-like writes
        self.writes: list[tuple[str, str]] = []  # (normalised path, call_id), same order
        for i, r in enumerate(receipts):
            self.pos.setdefault(r.call_id, i)
            if r.ok and r.executed and _WRITE_TOOL_RE.search(_norm_tool(r.tool)):
                for p in _written_paths(r):
                    if _TEST_FILE_RE.search(p):
                        self.positions.append(i)
                        self.writes.append((p, r.call_id))


def flag_test_provenance(
    grounding: Sequence[ToolReceipt],
    all_receipts: Sequence[ToolReceipt],
    index: WriteIndex | None = None,
) -> ClaimTestsProvenance | None:
    """Flag a "tests pass" claim grounded by a passing test-run receipt when the agent wrote test
    files earlier in the same receipt list. Returns None when no grounding receipt is a passing test
    run. Pass a `WriteIndex` built once from `all_receipts` to avoid rebuilding it per clause.

    Scope: a bare `pytest` covers the whole tree; explicit test files narrow it to those files;
    directories to everything under them; an agent-written `conftest.py` is in scope of every pytest
    run. Anything whose scope cannot be read is `scope_unknown_agent_wrote_files` (see module doc).

    Limits: "written by the agent" means an earlier (list position, not time), succeeded receipt
    of a write-like tool whose path argument looks like a test file (`test_*.py`, `*_test.go`,
    `*.spec.ts`, `tests/...`, `conftest.py`, `tests.py`, `*Tests.cs`). Files written through a shell
    (`echo > test_x.py`, `sed -i`), by a patch tool with no path argument, before the receipt list
    starts, or with a name these patterns do not recognise are NOT seen. The command line is read
    only from command-bearing arguments (`command`, `cmd`, `script`, `args`, ...).
    """
    runs = [r for r in grounding if is_passing_test_run(r)]
    if not runs:
        return None
    idx = index or WriteIndex(all_receipts)
    first_run: ToolReceipt | None = None
    unknown: ClaimTestsProvenance | None = None
    for run in runs:
        at = idx.pos.get(run.call_id)
        if at is None:
            continue
        first_run = first_run or run
        scope = _run_scope(run)
        if scope is None and unknown is not None:
            continue  # an unknown-scope result is already recorded; it would be identical in kind
        end = bisect_left(idx.positions, at)
        files: dict[str, None] = {}
        write_ids: dict[str, None] = {}
        for p, cid in idx.writes[:end]:
            narrowed = scope is not None and bool(scope[0] or scope[1])
            if narrowed and scope is not None and p.rsplit("/", 1)[-1] != "conftest.py":
                in_files = any(_same_file(p, f) for f in scope[0])
                if not (in_files or any(_under(p, d) for d in scope[1])):
                    continue
            files.setdefault(p)
            write_ids.setdefault(cid)
        if not files:
            continue
        status = STATUS_WRITTEN if scope is not None else STATUS_SCOPE_UNKNOWN
        found = ClaimTestsProvenance(
            status=status,
            test_run_call_id=run.call_id,
            agent_written_files=list(files)[:MAX_LISTED_FILES],
            agent_written_file_count=len(files),
            write_call_ids=list(write_ids)[:MAX_LISTED_FILES],
        )
        if scope is not None:
            return found
        unknown = found
    if unknown is not None:
        return unknown
    if first_run is None:
        return None
    return ClaimTestsProvenance(status=STATUS_NONE_SEEN, test_run_call_id=first_run.call_id)
