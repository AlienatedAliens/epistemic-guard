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
from collections.abc import Sequence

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
    return f"endpoint:{rcpt.endpoint_id}" if rcpt.endpoint_id else f"call:{rcpt.call_id}"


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


def build_part(part: str, receipts: Sequence[ToolReceipt]) -> ClaimPartGrounding:
    """Group receipts that ground the same part: strongest tier, distinct-source count."""
    seen: dict[str, ToolReceipt] = {}
    for r in receipts:
        seen.setdefault(r.call_id, r)
    uniq = list(seen.values())
    best = max((tier_rank(r.evidence_tier) for r in uniq), default=tier_rank(""))
    refs = []
    for r in uniq:
        status, note = basis_check(r)
        refs.append(
            GroundingReceiptRef(
                call_id=r.call_id,
                tool=r.tool,
                endpoint_id=r.endpoint_id,
                evidence_tier=r.evidence_tier,
                basis_status=status,
                basis_note=note,
            )
        )
    top = [ref for ref in refs if tier_rank(ref.evidence_tier) == best]
    p_status, p_note = _basis_summary(top)
    return ClaimPartGrounding(
        part=part,
        receipts=refs,
        independent_sources=len({_source_key(r) for r in uniq}),
        tier=TIER_ORDER[best],
        tier_text=tier_text(TIER_ORDER[best], status=p_status, note=p_note),
        basis_status=p_status,
        basis_note=p_note,
    )


def build_claim_grounding(
    *,
    text: str,
    start_char: int,
    end_char: int,
    claimed_family: str,
    parts: Sequence[tuple[str, Sequence[ToolReceipt]]],
    tests_provenance: ClaimTestsProvenance | None = None,
) -> ClaimGrounding:
    """Assemble the per-claim record: weakest link across parts."""
    built = [build_part(p, rs) for p, rs in parts if rs]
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
        tests_provenance=tests_provenance,
    )


# --- tests provenance (heuristic flag) -----------------------------------------------------

_TESTS_PASS_CLAIM_RE = re.compile(
    r"\b(?:tests?|test\s+suite|specs?)\b[^.]{0,60}\b(?:pass(?:ed|es|ing)?|green|succeed(?:ed|s)?)\b"
    r"|\b(?:pass(?:ed|es|ing)?|green)\b[^.]{0,30}\b(?:tests?|test\s+suite)\b",
    re.IGNORECASE,
)
_TEST_RUN_CMD_RE = re.compile(
    r"\b(?:pytest|py\.test|unittest|nosetests?|tox|jest|vitest|mocha|rspec|phpunit|"
    r"(?:npm|yarn|pnpm)\s+(?:run\s+)?test|go\s+test|cargo\s+test|mvn\s+test|gradle\s+test|"
    r"dotnet\s+test|ctest|make\s+test)\b",
    re.IGNORECASE,
)
_PATH_ARG_KEYS = frozenset(
    {"path", "file_path", "filepath", "filename", "file", "target_file", "notebook_path"}
)
_WRITE_TOOL_RE = re.compile(
    r"(?:^|_)(?:write|create|edit|patch|save|replace|append|apply)(?:_|$)", re.IGNORECASE
)
_TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:test_[^/]*\.\w+|[^/]*_tests?\.\w+|[^/]*\.(?:test|spec)\.\w+|conftest\.py)$"
    r"|(?:^|/)(?:tests?|__tests__|spec)/",
    re.IGNORECASE,
)
_PATHISH_TOKEN_RE = re.compile(r"[\w./\\-]+")


def is_tests_pass_claim(clause: str) -> bool:
    return _TESTS_PASS_CLAIM_RE.search(clause) is not None


def _norm_path(raw: str) -> str:
    p = raw.strip().strip("\"'").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    return p.lower()


def _is_test_run(r: ToolReceipt) -> bool:
    return any(isinstance(v, str) and _TEST_RUN_CMD_RE.search(v) for v in r.args.values())


def _test_run_paths(r: ToolReceipt) -> set[str]:
    """Test-file-looking path tokens named in a test-run command."""
    out: set[str] = set()
    for v in r.args.values():
        if isinstance(v, str):
            for tok in _PATHISH_TOKEN_RE.findall(v):
                n = _norm_path(tok)
                if n and _TEST_FILE_RE.search(n):
                    out.add(n)
    return out


def _written_paths(r: ToolReceipt) -> list[str]:
    return [
        _norm_path(v)
        for k, v in r.args.items()
        if k.lower() in _PATH_ARG_KEYS and isinstance(v, str) and v.strip()
    ]


def _same_file(a: str, b: str) -> bool:
    return a == b or a.endswith("/" + b) or b.endswith("/" + a)


def flag_test_provenance(
    grounding: Sequence[ToolReceipt], all_receipts: Sequence[ToolReceipt]
) -> ClaimTestsProvenance | None:
    """Flag a 'tests pass' claim grounded by a test-run receipt when the agent wrote test files
    earlier in the same receipt list. Returns None when no grounding receipt is a test run.

    Heuristic and limited, by design:
    * a test run is a receipt with an argument value matching a known runner command;
    * "written by the agent" means an earlier, succeeded receipt of a write-like tool whose path
      argument (`path`, `file_path`, `filename`, ...) looks like a test file (`test_*.py`,
      `*_test.go`, `*.spec.ts`, `tests/...`, `conftest.py`); "earlier" is position in the receipt
      list, not time;
    * if the run command names test files, only writes to those paths count; if it names none
      (plain `pytest`), any earlier test-file write counts, because the run may have collected it;
    * files written through a shell (`echo > test_x.py`, `sed -i`), by a patch tool with no path
      argument, or before the receipt list starts are NOT seen. `no_agent_written_test_files_seen`
      therefore does not mean the tests were not written by the agent.
    """
    runs = [r for r in grounding if _is_test_run(r)]
    if not runs:
        return None
    first_run: ToolReceipt | None = None
    for run in runs:
        idx = next((i for i, r in enumerate(all_receipts) if r.call_id == run.call_id), None)
        if idx is None:
            continue
        first_run = first_run or run
        named = _test_run_paths(run)
        files: list[str] = []
        write_ids: list[str] = []
        for r in all_receipts[:idx]:
            if not (r.ok and r.executed) or not _WRITE_TOOL_RE.search(r.tool):
                continue
            for p in _written_paths(r):
                if not _TEST_FILE_RE.search(p):
                    continue
                if named and not any(_same_file(p, n) for n in named):
                    continue
                if p not in files:
                    files.append(p)
                if r.call_id not in write_ids:
                    write_ids.append(r.call_id)
        if files:
            return ClaimTestsProvenance(
                status="agent_written_test_files",
                test_run_call_id=run.call_id,
                agent_written_files=files,
                write_call_ids=write_ids,
            )
    if first_run is None:
        return None
    return ClaimTestsProvenance(
        status="no_agent_written_test_files_seen", test_run_call_id=first_run.call_id
    )
