"""Opt-in volatile arguments for the retry comparison of keyed `tools/call` requests (0.7.2).

By default the proxy binds an operation key to the SHA-256 of the full canonical arguments. A client
that regenerates a timestamp or nonce on a genuine retry then gets a mismatch refusal. An operator
can declare such fields; they are left out of the RETRY COMPARISON only. Nothing else changes: the
arguments forwarded to the upstream, the arguments written to receipts and the hashing of every
other field are as before.

The proxy does not decide which fields are safe to ignore. A declared field that carries the target
of the operation (an id, a path, an amount, a recipient) lets a changed target replay the original
result, so the operator owns that choice. Patterns are exact: `field`, `a.b.c` (nested objects) or
`tool:field` / `tool:a.b.c`. There are no wildcards, so no pattern can match everything. A pattern
names a whole subtree: declaring an object hides every field under it. A tool name containing ':'
and a field name containing '.' or ':' cannot be declared.
A path only descends into JSON objects, never into lists. A declared path that is absent from a
request removes nothing, so a declared field that appears or disappears on a retry is also ignored.

Stored hash (only when a declaration is active; otherwise the plain 64-hex hash of 0.7.1):
`vol1:<fingerprint>:<reduced sha256>:<full sha256>`. The full hash is kept so a byte-identical
retry is recognised under any declaration, including none. The fingerprint names the declaration
the reduced hash was made under; a different one is never compared (see `compare_operation_hash`).
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

STORED_PREFIX: Final[str] = "vol1:"
_FORBIDDEN_CHARS: Final[frozenset[str]] = frozenset("*?[]{}|;,")
_ID_TOKENS: Final[frozenset[str]] = frozenset({"id", "uuid", "guid"})
# `<prefix>_id` for these prefixes is a per-request correlation id, not a target: no warning.
_BENIGN_ID_PREFIXES: Final[frozenset[str]] = frozenset(
    {"request", "req", "trace", "span", "correlation", "idempotency"}
)
_TARGET_TOKENS: Final[frozenset[str]] = frozenset(
    {
        "path", "file", "filename", "filepath", "pathname", "dir", "url", "uri", "target", "to",
        "from", "recipient", "recipients", "account", "dest", "destination", "address", "email",
        "amount", "cents", "sum", "total", "iban", "payee", "value", "quantity", "price", "body",
        "content", "payload", "command", "query", "sql",
    }
)  # fmt: skip
_TARGET_NAMES: Final[frozenset[str]] = frozenset({"account_number"})


def _looks_like_target(segment: str) -> bool:
    """Name heuristic for a field that probably carries the target of a call. Not a check."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", segment).lower()
    tokens = [t for t in re.split(r"[_\-]+", snake) if t]
    if not tokens:
        return False
    if tokens[-1] in _ID_TOKENS:
        return len(tokens) == 1 or tokens[0] not in _BENIGN_ID_PREFIXES
    return snake in _TARGET_NAMES or tokens[-1] in _TARGET_TOKENS


class VolatileArgWarning(UserWarning):
    """A declared volatile field looks like it names the target of the operation."""


@dataclass(frozen=True)
class VolatileDeclaration:
    """Parsed `--volatile-arg` patterns: `(tool or None, path segments)` pairs."""

    patterns: tuple[tuple[str | None, tuple[str, ...]], ...]
    _warned: set[tuple[str | None, tuple[str, ...]]] = field(
        default_factory=set, compare=False, repr=False
    )

    @classmethod
    def parse(cls, specs: Sequence[str] | None) -> VolatileDeclaration | None:
        """Parse patterns. No patterns -> None (the default behaviour). A bad pattern raises."""
        if not specs:
            return None
        found: set[tuple[str | None, tuple[str, ...]]] = set()
        for raw in specs:
            spec = raw
            if not spec.strip():
                raise ValueError("--volatile-arg needs a field name; got an empty pattern")
            if any(ch in _FORBIDDEN_CHARS or ch.isspace() for ch in spec):
                raise ValueError(
                    f"--volatile-arg {raw!r}: wildcards, brackets, whitespace and the separators "
                    "',', '|' and ';' are not supported. Name each field exactly and pass one "
                    "--volatile-arg per field; a pattern that matches everything would hide a "
                    "changed target."
                )
            tool: str | None = None
            path_text = spec
            if ":" in spec:
                tool_part, _, path_text = spec.partition(":")
                tool = tool_part
                if not tool or not path_text:
                    raise ValueError(f"--volatile-arg {raw!r}: expected 'tool:field' or 'field'")
            segments = tuple(path_text.split("."))
            if any(not seg for seg in segments):
                raise ValueError(
                    f"--volatile-arg {raw!r}: empty path segment (use 'a.b.c')"
                )
            if _looks_like_target(segments[-1]):
                warnings.warn(
                    f"--volatile-arg {raw!r} looks like it could name the target of the operation "
                    "(an id, path, address or amount). A retry that changes it would replay the "
                    "original result instead of being refused. Declare it only if it never "
                    "changes what the call does; the proxy does not check this.",
                    VolatileArgWarning,
                    stacklevel=3,
                )
            found.add((tool, segments))
        ordered = tuple(sorted(found, key=lambda p: (p[0] or "", p[1])))
        return cls(ordered)

    @property
    def fingerprint(self) -> str:
        blob = json.dumps(
            [[t, list(p)] for t, p in self.patterns], separators=(",", ":"), sort_keys=True
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]

    def reduce(self, tool_name: str, arguments: Mapping[str, object]) -> dict[str, object]:
        """A copy of `arguments` with every declared path for this tool removed."""
        out: dict[str, object] = _copy(arguments)
        for tool, path in self.patterns:
            if tool is None or tool == tool_name:
                removed = _remove(out, path)
                if isinstance(removed, (dict, list)) and (tool, path) not in self._warned:
                    self._warned.add((tool, path))
                    warnings.warn(
                        f"--volatile-arg {'.'.join(path)!r} matched an object or list in a "
                        f"request for {tool_name!r}: everything under it is now ignored in the "
                        "retry comparison, including any target of the operation inside it.",
                        VolatileArgWarning,
                        stacklevel=2,
                    )
        return out

    def stored_hash(self, full_sha: str, reduced_sha: str) -> str:
        return f"{STORED_PREFIX}{self.fingerprint}:{reduced_sha}:{full_sha}"


def _copy(value: Mapping[str, object]) -> dict[str, object]:
    return {
        k: (_copy(v) if isinstance(v, Mapping) else v) for k, v in value.items()
    }


def _remove(node: dict[str, object], path: tuple[str, ...]) -> object:
    """Remove the path; return the removed value (None if absent or not reached)."""
    head, rest = path[0], path[1:]
    if not rest:
        return node.pop(head, None)
    child = node.get(head)
    if isinstance(child, dict):
        return _remove(child, rest)
    return None


def _parse_stored(stored: str) -> tuple[str, str, str] | None:
    if not stored.startswith(STORED_PREFIX):
        return None
    parts = stored[len(STORED_PREFIX) :].split(":")
    if len(parts) != 3 or not all(parts):
        return None
    return (parts[0], parts[1], parts[2])


def compare_operation_hash(
    stored: str | None,
    full_sha: str,
    *,
    fingerprint: str | None = None,
    reduced_sha: str | None = None,
) -> str:
    """Compare the stored hash of a key with a retry.

    Returns one of:
    * `same`: identical arguments (the retry's full hash equals the stored value, or the full hash
      kept inside a `vol1:` value). Replay or in-doubt handling, exactly as in 0.7.1.
    * `same_volatile`: differs only in declared fields (declaration active, same fingerprint,
      reduced hashes equal).
    * `declaration_changed`: the original was recorded under a declaration that is not the active
      one (a different one, or none) and the arguments are not byte-identical. Not comparable, so
      the retry is refused and never forwarded.
    * `mismatch`: anything else, including a value recorded with no declaration (plain hash) and a
      retry that is not byte-identical: it cannot be reduced after the fact.
    """
    if stored is None:
        return "mismatch"
    if stored == full_sha:
        return "same"
    parsed = _parse_stored(stored)
    if parsed is None:
        return "mismatch"
    st_fp, st_reduced, st_full = parsed
    if st_full == full_sha:
        return "same"
    if fingerprint is None or st_fp != fingerprint:
        return "declaration_changed"
    return "same_volatile" if st_reduced == reduced_sha else "mismatch"
