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
