"""Claim-to-receipt grounding records (0.7.0): evidence-tier order, weakest-link combination, the
declared-independence check and the tests-provenance flag.

Everything here is a RECORD derived after the supervisor has decided a clause is supported.
Nothing in this module can change `is_valid` or `verdict_status`. Pure functions over
`ToolReceipt`s; no I/O.

Rules (documented in CHANGELOG 0.7.0):

* Tier order, weakest to strongest: `effect_contradicted`, `attempted`, `probe_unobservable`,
  `untiered` (the receipt carries no tier), `server_reported`, `independently_verified`.
  The order measures how far an observation sits from the tool server's own say-so. It is an
  ordinal convention chosen here, not a measured quantity. Unknown tier strings rank as `untiered`.
* A claim has PARTS: each concrete target the clause names (file, URL, email, #id), or the clause
  as a whole when it names none. Receipts that ground the SAME part count as the strongest of their
  tiers (corroboration never lowers a part). Different parts combine by WEAKEST LINK.
* Receipts with the same non-empty `endpoint_id` are ONE source, whatever any declaration says.
  A receipt with no `endpoint_id` is its own source. The source count is reported; it does not
  alter the tier.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from epistemic_guard.schemas import (
    ClaimGrounding,
    ClaimPartGrounding,
    ClaimTestsProvenance,
    GroundingReceiptRef,
    ToolReceipt,
)

UNTIERED = "untiered"

# Weakest first.
TIER_ORDER: tuple[str, ...] = (
    "effect_contradicted",
    "attempted",
    "probe_unobservable",
    UNTIERED,
    "server_reported",
    "independently_verified",
)
_RANK = {t: i for i, t in enumerate(TIER_ORDER)}

DECLARED_INDEPENDENT_TEXT = "declared independent by the deployer"


def tier_rank(tier: str) -> int:
    """Rank of a tier string (`""` and unknown strings rank as `untiered`)."""
    return _RANK.get(tier or UNTIERED, _RANK[UNTIERED])


def _norm_ref(raw: str) -> str:
    return raw.strip().casefold().rstrip("/")


def basis_check(rcpt: ToolReceipt) -> tuple[str, str]:
    """`(status, note)` for the receipt's declared basis: ("none", ""), ("declared", "") or
    ("inconsistent", reason). Only MECHANICAL consistency is checked: the basis names who controls
    the observation point, what it read, and at least one non-blank thing it is independent of, and
    does not list the receipt's own `endpoint_id` (compared trimmed, case-folded, without a trailing
    slash). The declaration itself is never verified.
    """
    b = rcpt.independence_basis
    if b is None:
        return "none", ""
    problems: list[str] = []
    if not b.controlled_by.strip():
        problems.append("controlled_by is empty")
    if not b.observed.strip():
        problems.append("observed is empty")
    refs = {_norm_ref(x) for x in b.independent_of if x.strip()}
    if not refs:
        problems.append("independent_of names nothing")
    elif rcpt.endpoint_id and _norm_ref(rcpt.endpoint_id) in refs:
        problems.append("independent_of lists the receipt's own endpoint_id")
    if problems:
        return "inconsistent", "; ".join(problems)
    return "declared", ""


def declared_independent(rcpt: ToolReceipt) -> bool:
    """True only for a declared basis that passed `basis_check`."""
    return basis_check(rcpt)[0] == "declared"


def _source_key(rcpt: ToolReceipt) -> str:
    """One source per normalised endpoint; every receipt with no endpoint is ONE unknown source."""
    ep = _norm_ref(rcpt.endpoint_id)
    return f"endpoint:{ep}" if ep else "endpoint:<unknown>"


def tier_text(tier: str, *, status: str = "none", note: str = "") -> str:
    """Wording for a tier. The only qualifier a declaration can add is "declared independent by the
    deployer", and only for a passing declaration on `independently_verified`; a rejected one is
    named as rejected. Plain "independent" is never produced.
    """
    name = TIER_ORDER[tier_rank(tier)]
    quals: list[str] = []
    if status == "declared" and name == "independently_verified":
        quals.append(DECLARED_INDEPENDENT_TEXT)
    if note:
        quals.append(f"independence declaration rejected: {note}")
    return f"{name} ({'; '.join(quals)})" if quals else name


def _basis_summary(refs: Sequence[GroundingReceiptRef]) -> tuple[str, str]:
    notes = sorted({r.basis_note for r in refs if r.basis_status == "inconsistent"})
    if any(r.basis_status == "declared" for r in refs):
        return "declared", "; ".join(notes)
    if notes:
        return "inconsistent", "; ".join(notes)
    return "none", ""


PartInput = tuple[str, Sequence[ToolReceipt], bool]  # (part, receipts, target_confirmed)


def build_part(
    part: str,
    receipts: Sequence[ToolReceipt],
    *,
    target_confirmed: bool = True,
    order: Mapping[str, int] | None = None,
    current: frozenset[str] | None = None,
) -> ClaimPartGrounding:
    """Combine the receipts that ground one part into a tier.

    * Named part (`part != ""`): receipts from the current turn are preferred over earlier ones when
      any exist; within one source (endpoint) only the LATEST receipt (by position in `order`) is
      counted, so an earlier write cannot lift the tier; across sources the strongest tier wins.
    * Whole-clause part (`part == ""`, the clause names no target) with more than one receipt: the
      receipts are every family-matching receipt, not corroboration of one thing, so the WEAKEST
      tier is reported and `match_ambiguous` is set.
    * `target_confirmed=False` (no receipt names the target the part is labelled with): the part is
      listed but nothing is counted, and its tier is `untiered`.
    Receipts not counted are still listed, with `counted=False`.
    """
    seen: dict[str, ToolReceipt] = {}
    for r in receipts:
        seen.setdefault(r.call_id, r)
    uniq = list(seen.values())
    pos = order or {}
    ambiguous = False
    if not target_confirmed:
        counted: list[ToolReceipt] = []
        tier_idx = tier_rank("")
    elif part == "" and len(uniq) > 1:
        ambiguous = True
        counted = uniq
        tier_idx = min(tier_rank(r.evidence_tier) for r in counted)
    else:
        cand = uniq
        if current:
            cur = [r for r in uniq if r.call_id in current]
            cand = cur or uniq
        latest: dict[str, ToolReceipt] = {}
        for r in cand:
            k = _source_key(r)
            if k not in latest or pos.get(r.call_id, -1) >= pos.get(latest[k].call_id, -1):
                latest[k] = r
        counted = list(latest.values())
        tier_idx = max((tier_rank(r.evidence_tier) for r in counted), default=tier_rank(""))
    counted_ids = {r.call_id for r in counted}
    refs = []
    for r in uniq:
        status, note = basis_check(r)
        refs.append(
            GroundingReceiptRef(
                call_id=r.call_id,
                tool=r.tool,
                endpoint_id=r.endpoint_id,
                evidence_tier=r.evidence_tier,
                counted=r.call_id in counted_ids,
                basis_status=status,
                basis_note=note,
            )
        )
    top = [ref for ref in refs if ref.counted and tier_rank(ref.evidence_tier) == tier_idx]
    p_status, p_note = _basis_summary(top)
    return ClaimPartGrounding(
        part=part,
        receipts=refs,
        independent_sources=len({_source_key(r) for r in counted}),
        tier=TIER_ORDER[tier_idx],
        tier_text=tier_text(TIER_ORDER[tier_idx], status=p_status, note=p_note),
        basis_status=p_status,
        basis_note=p_note,
        target_confirmed=target_confirmed,
        match_ambiguous=ambiguous,
    )


def build_claim_grounding(
    *,
    text: str,
    start_char: int,
    end_char: int,
    claimed_family: str,
    parts: Sequence[PartInput],
    tests_provenance: ClaimTestsProvenance | None = None,
    order: Mapping[str, int] | None = None,
    current: frozenset[str] | None = None,
) -> ClaimGrounding:
    """Assemble the per-claim record: weakest link across parts."""
    built = [
        build_part(p, rs, target_confirmed=ok, order=order, current=current)
        for p, rs, ok in parts
        if rs
    ]
    call_ids = list(dict.fromkeys(ref.call_id for bp in built for ref in bp.receipts))
    weakest = ""
    weakest_text = ""
    w_status, w_note = "none", ""
    if built:
        low = min(tier_rank(bp.tier) for bp in built)
        tied = [bp for bp in built if tier_rank(bp.tier) == low]  # every part at the weakest rank
        weakest = TIER_ORDER[low]
        statuses = {bp.basis_status for bp in tied}
        if "none" in statuses:
            w_status = "none"
        elif "inconsistent" in statuses:
            w_status = "inconsistent"
        else:
            w_status = "declared"
        w_note = "; ".join(sorted({bp.basis_note for bp in tied if bp.basis_note}))
        weakest_text = tier_text(weakest, status=w_status, note=w_note)
    return ClaimGrounding(
        text=text,
        start_char=start_char,
        end_char=end_char,
        claimed_family=claimed_family,
        parts=built,
        grounding_call_ids=call_ids,
        weakest_tier=weakest,
        weakest_tier_text=weakest_text,
        weakest_basis_status=w_status,
        weakest_basis_note=w_note,
        match_ambiguous=any(bp.match_ambiguous for bp in built),
        tests_provenance=tests_provenance,
    )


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
