"""Out-of-process stdio MCP JSON-RPC 2.0 receipt proxy and Merkle log verifier."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO, Final
from uuid import uuid4

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from pydantic import BaseModel, Field

from epistemic_guard.aer1 import export_receipts_to_aer1_chain_v07
from epistemic_guard.exceptions import (
    MerkleTamperError,
    ProvenanceError,
    SignatureTamperError,
    ToolPinMismatchError,
)
from epistemic_guard.provenance import DomainSigner, ProvenanceGate
from epistemic_guard.result_status import ResultStatus, classify_tool_result
from epistemic_guard.schemas import (
    Provenance,
    ToolReceipt,
    is_proxy_bookkeeping_receipt,
    supervision_receipts,
)
from epistemic_guard.store import MerkleReceiptLog
from epistemic_guard.tool_pins import load_tool_pins, save_tool_pins
from epistemic_guard.web_filters import clean_scraped_passage, cluster_near_duplicate_sources

_PRE_EXEC_JSONRPC_CODES: Final[frozenset[int]] = frozenset({-32700, -32600, -32601, -32602})
_MCP_VALIDATION_MARKERS: Final[tuple[str, ...]] = (
    "input validation error",
    "invalid arguments",
    "invalid_arguments",
    "invalid tool arguments",
    "validation error for tool",
    "missing required argument",
    "missing required property",
)
_ENV_SIGNING_KEY_HEX: Final[str] = "EPISTEMIC_GUARD_MCP_KEY_HEX"
_ENV_MASTER_KEY: Final[str] = "EPISTEMIC_GUARD_MASTER_KEY"
_ENV_SESSION_ID: Final[str] = "EPISTEMIC_GUARD_SESSION_ID"
_SCRUBBED_EXACT_ENV_KEYS: Final[frozenset[str]] = frozenset(
    {_ENV_SIGNING_KEY_HEX, _ENV_MASTER_KEY}
)
_GENESIS_CHAIN_HEX: Final[str] = "0" * 64
OPERATION_INTENT_CODE: Final[str] = "operation_intent"
OPERATION_INTENT_TOOL: Final[str] = "operation_intent"
OPERATION_INTENT_CLEARED_CODE: Final[str] = "operation_intent_cleared"
# A completed operation copied into a rotated log (0.7.1) so the new log is self-sufficient.
OPERATION_CARRY_CODE: Final[str] = "operation_carry"
_CARRIED_RECEIPT_ARG: Final[str] = "carried_receipt_json"
# First record of a carry batch: says how many carries follow, so a predecessor whose start-up was
# interrupted part-way is detected instead of silently losing keys.
OPERATION_CARRY_BEGIN_CODE: Final[str] = "operation_carry_begin"
_CARRY_COUNT_ARG: Final[str] = "carry_count"
_INTENT_CARRY_PREFIX: Final[str] = "intent-carry-"


def _is_carry_receipt(receipt: ToolReceipt) -> bool:
    """A record copied from a predecessor log: a completed key or a still-open intent."""
    return receipt.error_code == OPERATION_CARRY_CODE or (
        receipt.error_code == OPERATION_INTENT_CODE
        and receipt.call_id.startswith(_INTENT_CARRY_PREFIX)
    )


_LOCK_TIMEOUT_BASE_S: Final[float] = 10.0
_LOCK_TIMEOUT_PER_1000_RECORDS_S: Final[float] = 5.0


def _lock_timeout_for(predecessor_records: int) -> float:
    """How long to wait for the log lock: the base wait plus time for one carry batch of that size.

    The worker that writes the batch holds the lock for its whole duration, so the others must
    be willing to wait about as long as it takes (measured here: about 0.4 ms per record).
    """
    return _LOCK_TIMEOUT_BASE_S + _LOCK_TIMEOUT_PER_1000_RECORDS_S * predecessor_records / 1000.0


def _line_break_if_unterminated(path: Path) -> str:
    """A line feed when the log's last byte is not one, else an empty string.

    A write cut before its line ending (or a bare carriage return) would otherwise have the next
    record glued onto that last line. Called under the exclusive lock, before appending.
    """
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return ""
            fh.seek(-1, os.SEEK_END)
            return "" if fh.read(1) == b"\n" else "\n"
    except OSError:
        return ""


def _check_predecessor_complete(entries: Sequence[ReceiptLogEntry], path: Path | str) -> None:
    """Refuse a predecessor whose carry batch was interrupted (some keys would be lost)."""
    expected: int | None = None
    carried = 0
    for e in entries:
        if e.receipt.error_code == OPERATION_CARRY_BEGIN_CODE:
            raw = e.receipt.args.get(_CARRY_COUNT_ARG)
            expected = raw if isinstance(raw, int) and raw >= 0 else -1
            carried = 0  # the header counts the records written after it, not older carries
        elif expected is not None and _is_carry_receipt(e.receipt):
            carried += 1
    has_completed_carry = any(e.receipt.error_code == OPERATION_CARRY_CODE for e in entries)
    if expected is None and not has_completed_carry:
        return  # a log with no 0.7.1 carry batch (including every log written before 0.7.1)
    if expected is None or carried != expected:
        raise ProvenanceError(
            f"prev_log_path {str(path)!r} has an incomplete carry batch (found {carried} of "
            f"{expected if expected is not None else 'an unrecorded number of'} carried records): "
            "its start-up was interrupted, so keys would be lost. Reopen that log with its own "
            "--prev-log first (this completes it), then rotate again."
        )


def _scrub_child_env(env: Mapping[str, str]) -> dict[str, str]:
    """Strip proxy signing keys and master secrets (case-insensitively) from child env."""
    cleaned: dict[str, str] = {}
    for key, val in env.items():
        ku = key.upper()
        if ku in _SCRUBBED_EXACT_ENV_KEYS:
            continue
        if ku.startswith("EPISTEMIC_GUARD_") and any(
            tok in ku for tok in ("KEY", "SECRET", "SEED", "TOKEN")
        ):
            continue
        cleaned[key] = val
    return cleaned


@contextlib.contextmanager
def _exclusive_log_lock(log_path: Path, *, timeout_s: float = 10.0) -> Iterator[None]:
    """Acquire an OS-level exclusive lock on `<log_path>.lock` across worker processes."""
    lock_file = log_path.parent / f"{log_path.name}.lock"
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    # Unbuffered, so a refused write leaves nothing pending to fail again on close.
    handle = lock_file.open("a+b", buffering=0)
    try:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            # The byte is only a placeholder for the lock. On Windows another opener may already
            # hold the lock on byte 0 by now, and writing under it is refused (PermissionError);
            # locking does not need the byte to exist, so a refused write is skipped.
            with contextlib.suppress(OSError):
                handle.write(b"\x00")
        deadline = time.monotonic() + timeout_s
        locked = False
        while True:
            try:
                handle.seek(0)
                if sys.platform == "win32":
                    import msvcrt  # noqa: PLC0415

                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl  # noqa: PLC0415

                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locked = True
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise ProvenanceError(
                        f"Timed out waiting for exclusive lock on receipt log '{log_path}'."
                    ) from exc
                time.sleep(0.005)
        try:
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    handle.seek(0)
                    if sys.platform == "win32":
                        import msvcrt  # noqa: PLC0415

                        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                    else:
                        import fcntl  # noqa: PLC0415

                        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        with contextlib.suppress(OSError):
            handle.close()


class ReceiptLogEntry(BaseModel):
    """Single JSONL record written by `ReceiptLogWriter`."""

    seq: int = Field(ge=0)
    receipt: ToolReceipt
    public_key_hex: str
    leaf_sha256: str
    chain_sha256: str
    merkle_root: str
    entry_signature: str = ""
    prev_chain_sha256: str | None = None
    aer1: dict[str, object] | None = None
    operation_key: str | None = None
    operation_input_sha256: str | None = None
    cached_rpc_result: dict[str, object] | None = None


@dataclass(frozen=True)
class ReceiptLogVerification:
    """Result of verifying an append-only `mcp-proxy` JSONL receipt log."""

    entry_count: int
    merkle_root: str
    head_chain_hash: str
    public_key_hex: str
    key_pinned: bool
    receipts: tuple[ToolReceipt, ...]
    session_id: str = ""
    prev_chain_sha256: str = _GENESIS_CHAIN_HEX

    @property
    def supervision_receipts(self) -> list[ToolReceipt]:
        """`receipts` minus proxy bookkeeping entries; use this to feed a supervisor."""
        return supervision_receipts(self.receipts)


@dataclass(frozen=True)
class _PendingToolCall:
    call_id: str
    tool: str
    args: dict[str, str | int | float | bool]
    tool_def_sha256: str = ""
    fs_probe: tuple[str, Path, dict[str, Any]] | None = None
    git_probe: tuple[Path, dict[str, Any]] | None = None
    sqlite_probe: tuple[Path, dict[str, Any]] | None = None
    # When the request was dispatched. A call still in flight when the session ends gets its receipt
    # at flush time; stamping it with this keeps the receipt ordered by the call, not by the flush.
    dispatched_utc: str = field(default_factory=lambda: datetime.now(UTC).isoformat())


_FS_WRITE_TOOL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|_)(?:write|save|create|edit|update|append|patch|put)(?:_|$)",
    re.IGNORECASE,
)
_FS_DELETE_TOOL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|_)(?:delete|remove|unlink|rm|erase)(?:_|$)",
    re.IGNORECASE,
)
_FS_PATH_ARG_KEYS: Final[tuple[str, ...]] = (
    "path",
    "file_path",
    "filepath",
    "filename",
    "target_path",
    "destination",
)
_FS_MAX_HASH_BYTES: Final[int] = 16 * 1024 * 1024


def _stat_and_hash_file(
    target: Path, *, max_hash_bytes: int = _FS_MAX_HASH_BYTES
) -> dict[str, Any]:
    """Read-only filesystem snapshot independent of any MCP server response."""
    try:
        st = target.stat()
    except (FileNotFoundError, NotADirectoryError):
        return {"exists": False}
    except OSError as exc:
        # Not "absent": the mount may be stale, offline or denied. Never read this as a delete.
        return {"exists": None, "stat_error": type(exc).__name__}
    snap: dict[str, Any] = {
        "exists": True,
        "is_dir": target.is_dir(),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }
    if target.is_file() and st.st_size <= max_hash_bytes:
        h = hashlib.sha256()
        try:
            with target.open("rb") as fh:
                while True:
                    chunk = fh.read(65536)
                    if not chunk:
                        break
                    h.update(chunk)
            snap["sha256"] = h.hexdigest()
        except OSError:
            pass
    return snap


def _arm_fs_probe(
    root: Path,
    tool_name: str,
    args: Mapping[str, str | int | float | bool],
) -> tuple[str, Path, dict[str, Any]] | None:
    """Arm an out-of-process filesystem effect probe if `tool_name` targets a path under `root`."""
    expected_op: str | None = None
    if _FS_DELETE_TOOL_RE.search(tool_name):
        expected_op = "delete"
    elif _FS_WRITE_TOOL_RE.search(tool_name):
        expected_op = "write"
    if expected_op is None:
        return None

    raw_path: str | None = None
    for key in _FS_PATH_ARG_KEYS:
        val = args.get(key)
        if isinstance(val, str) and val.strip():
            raw_path = val.strip()
            break
    if raw_path is None:
        return None

    try:
        root_resolved = root.resolve()
        candidate = Path(raw_path)
        target_resolved = (
            candidate.resolve()
            if candidate.is_absolute()
            else (root_resolved / candidate).resolve()
        )
        if not target_resolved.is_relative_to(root_resolved):
            return None
    except (OSError, ValueError):
        return None

    return (expected_op, target_resolved, _stat_and_hash_file(target_resolved))


# The settle wait runs inside the proxy's response path, so it is capped: a probe must not be able
# to stall an agent for long. Non-finite or non-positive values mean no wait.
_PROBE_SETTLE_MAX_S: Final[float] = 5.0


def _judge_fs_effect(
    expected_op: str,
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> tuple[bool | None, str]:
    """Judge one post-call disk snapshot against the pre-call one (None: could not observe)."""
    if "stat_error" in after or "stat_error" in before:
        return None, "probe_stat_error"
    if expected_op == "write":
        if not after.get("exists"):
            return False, "file_missing_after_write"
        if (
            before.get("exists")
            and before.get("size") == after.get("size")
            and before.get("sha256") == after.get("sha256")
            and before.get("mtime_ns") == after.get("mtime_ns")
        ):
            return False, "file_unchanged_after_ok"
        return True, "file_created" if not before.get("exists") else "file_mutated"
    if after.get("exists"):
        return False, "file_still_exists_after_delete"
    return True, "file_deleted"


def _evaluate_fs_probe(
    expected_op: str,
    target_path: Path,
    before: Mapping[str, Any],
    *,
    settle_s: float = 0.0,
    lagging: bool = False,
) -> tuple[bool | None, dict[str, Any]]:
    """Compare post-call disk state against the pre-call snapshot independently of server output.

    A miss is re-checked for at most `settle_s` seconds (default 0: no wait). If it persists and
    the target is under a root declared eventually consistent (`lagging`), the outcome is None
    (inconclusive) and never a contradiction. The probe only reads; it never re-sends a call.
    """
    deadline = time.monotonic() + max(0.0, settle_s)
    delay, rechecks = 0.05, 0
    after = _stat_and_hash_file(target_path)
    verified, reason = _judge_fs_effect(expected_op, before, after)
    while verified is not True and time.monotonic() < deadline:
        time.sleep(min(delay, max(0.0, deadline - time.monotonic())))
        delay = min(delay * 2, 0.5)
        rechecks += 1
        after = _stat_and_hash_file(target_path)
        verified, reason = _judge_fs_effect(expected_op, before, after)
    outcome: bool | None = verified
    if verified is False and lagging:
        outcome, reason = None, "probe_inconclusive_eventual_consistency"

    observation: dict[str, Any] = {
        "observer": "epistemic_guard.mcp_proxy.filesystem_probe",
        "kind": "filesystem",
        "target_path": str(target_path),
        "expected_op": expected_op,
        "before": dict(before),
        "after": after,
        "verified": outcome,
        "reason": reason,
        "rechecks": rechecks,
        "settled": bool(verified is True and rechecks),
        "settle_s": max(0.0, settle_s),
        "lagging_root": lagging,
    }
    return (outcome, observation)


_GIT_MUTATING_TOOL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|_)git_(?:commit|checkout|reset|branch|merge|revert|tag|stash|add|cherry_pick)(?:_|$)",
    re.IGNORECASE,
)
_SQLITE_TOOL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:^|_)(?:sql|sqlite|db|database|query)(?:_|$)",
    re.IGNORECASE,
)
_SQLITE_MUTATING_QUERY_RE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:insert\s+(?:or\s+\w+\s+)?into|update\s+(?:or\s+\w+\s+)?\w+\s+set|delete\s+from|"
    r"drop\s+(?:table|index|view)|create\s+(?:table|index|view)|alter\s+table|"
    r"replace\s+into|upsert|truncate)\b",
    re.IGNORECASE,
)
_SQLITE_QUERY_ARG_KEYS: Final[tuple[str, ...]] = ("query", "sql", "statement", "command")


def _snapshot_git_repo(repo_path: Path) -> dict[str, Any]:
    """Read-only git HEAD, refs, status, diff, and stash snapshot outside the server's trust."""
    git_bin = shutil.which("git")
    if git_bin is None:
        return {"ok": False}
    env = dict(os.environ)
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    base_cmd = [git_bin, "--no-optional-locks", "-c", "core.fsmonitor=false", "-C", str(repo_path)]

    def _run_git(extra: list[str]) -> tuple[int, str]:
        res = subprocess.run(
            [*base_cmd, *extra],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
            check=False,
            env=env,
        )
        return (int(res.returncode), res.stdout)

    try:
        rc_head, out_head = _run_git(["rev-parse", "HEAD"])
        rc_sym, out_sym = _run_git(["symbolic-ref", "-q", "HEAD"])
        rc_stat, out_stat = _run_git(["status", "--porcelain"])
        rc_refs, out_refs = _run_git(["for-each-ref", "--format=%(refname) %(objectname)"])
        rc_diff, out_diff = _run_git(["diff"])
        rc_stash, out_stash = _run_git(["stash", "list"])
    except (OSError, subprocess.SubprocessError, ValueError):
        return {"ok": False}

    if rc_stat != 0 or rc_refs != 0:
        return {"ok": False}

    def _h(s: str) -> str:
        return hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()[:16]

    return {
        "ok": True,
        "head": out_head.strip() if rc_head == 0 else "",
        "symbolic_ref": out_sym.strip() if rc_sym == 0 else "",
        "status_sha256": _h(out_stat),
        "refs_sha256": _h(out_refs),
        "diff_sha256": _h(out_diff) if rc_diff == 0 else "",
        "stash_sha256": _h(out_stash) if rc_stash == 0 else "",
    }


def _arm_git_probe(repo_path: Path, tool_name: str) -> tuple[Path, dict[str, Any]] | None:
    if not _GIT_MUTATING_TOOL_RE.search(tool_name):
        return None
    snap = _snapshot_git_repo(repo_path)
    return (repo_path, snap) if snap.get("ok") else None


def _evaluate_git_probe(
    repo_path: Path, before: Mapping[str, Any]
) -> tuple[bool | None, dict[str, Any]]:
    """Three-state git evaluation: True (verified), False (contradicted), None (unobservable)."""
    after = _snapshot_git_repo(repo_path)
    if not after.get("ok"):
        return (
            None,
            {
                "observer": "epistemic_guard.mcp_proxy.git_probe",
                "kind": "git",
                "target_path": str(repo_path),
                "before": dict(before),
                "after": after,
                "verified": None,
                "reason": "git_probe_unobservable",
            },
        )
    keys = ("head", "symbolic_ref", "status_sha256", "refs_sha256", "diff_sha256", "stash_sha256")
    changed = any(before.get(k) != after.get(k) for k in keys)
    reason = "git_state_mutated" if changed else "git_state_unchanged_after_ok"
    return (
        changed,
        {
            "observer": "epistemic_guard.mcp_proxy.git_probe",
            "kind": "git",
            "target_path": str(repo_path),
            "before": dict(before),
            "after": after,
            "verified": changed,
            "reason": reason,
        },
    )


def _snapshot_sqlite_db(db_path: Path) -> dict[str, Any]:
    """Read-only SQLite snapshot (file/WAL stat + sha256 + schema_version)."""
    if not db_path.exists():
        return {"ok": False, "exists": False}
    snap: dict[str, Any] = {"ok": True, "exists": True}
    try:
        st = db_path.stat()
        snap["size"] = int(st.st_size)
        snap["mtime_ns"] = int(st.st_mtime_ns)
        snap["sha256"] = _stat_and_hash_file(db_path).get("sha256", "")
    except OSError:
        return {"ok": False, "exists": True}
    wal_p = Path(f"{db_path}-wal")
    if wal_p.exists():
        with contextlib.suppress(OSError):
            wst = wal_p.stat()
            snap["wal_size"] = int(wst.st_size)
            snap["wal_mtime_ns"] = int(wst.st_mtime_ns)
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
            chg = conn.execute("PRAGMA schema_version").fetchone()
            if chg:
                snap["schema_version"] = int(chg[0])
    except (sqlite3.Error, OSError, ValueError):
        pass
    return snap


def _arm_sqlite_probe(
    db_path: Path,
    tool_name: str,
    args: Mapping[str, str | int | float | bool],
) -> tuple[Path, dict[str, Any]] | None:
    if not _SQLITE_TOOL_RE.search(tool_name):
        return None
    query_texts = [
        str(args[k]) for k in _SQLITE_QUERY_ARG_KEYS if k in args and isinstance(args[k], str)
    ]
    if not query_texts:
        return None
    if not any(_SQLITE_MUTATING_QUERY_RE.search(q) for q in query_texts):
        return None
    snap = _snapshot_sqlite_db(db_path)
    return (db_path, snap) if snap.get("ok") else None


def _evaluate_sqlite_probe(
    db_path: Path, before: Mapping[str, Any]
) -> tuple[bool | None, dict[str, Any]]:
    """Three-state SQLite evaluation: True (verified), False (contradicted), None (unobservable)."""
    after = _snapshot_sqlite_db(db_path)
    if not after.get("ok"):
        return (
            None,
            {
                "observer": "epistemic_guard.mcp_proxy.sqlite_probe",
                "kind": "sqlite",
                "target_path": str(db_path),
                "before": dict(before),
                "after": after,
                "verified": None,
                "reason": "sqlite_probe_unobservable",
            },
        )
    compare_keys = ["size", "mtime_ns", "wal_size", "wal_mtime_ns", "sha256"]
    if "schema_version" in before and "schema_version" in after:
        compare_keys.append("schema_version")
    changed = any(before.get(k) != after.get(k) for k in compare_keys)
    reason = "sqlite_mutated" if changed else "sqlite_unchanged_after_ok"
    return (
        changed,
        {
            "observer": "epistemic_guard.mcp_proxy.sqlite_probe",
            "kind": "sqlite",
            "target_path": str(db_path),
            "before": dict(before),
            "after": after,
            "verified": changed,
            "reason": reason,
        },
    )


def _coerce_scalar(val: object) -> str | int | float | bool:
    if isinstance(val, bool) or isinstance(val, (str, int)):
        return val
    if isinstance(val, float):
        return val if math.isfinite(val) else str(val)
    try:
        return json.dumps(val, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError):
        return str(val)


def _rpc_id_key(raw_id: object) -> tuple[str, str] | None:
    if raw_id is None or isinstance(raw_id, bool):
        return None
    if isinstance(raw_id, int):
        return ("int", str(raw_id))
    if isinstance(raw_id, str):
        return ("str", raw_id)
    if isinstance(raw_id, float):
        return ("float", repr(raw_id)) if math.isfinite(raw_id) else None
    return None


def _decode_seed_bytes(raw: bytes, *, source: str) -> bytes:
    stripped = raw.strip()
    if len(stripped) == 64:
        try:
            return bytes.fromhex(stripped.decode("ascii"))
        except ValueError:
            pass
    if len(raw) == 32:
        return raw
    raise ProvenanceError(
        f"{source} must contain a 32-byte raw seed or 64-character hex string."
    )


def load_or_create_mcp_signer(
    *,
    key_file: Path | str | None = None,
    pubkey_out: Path | str | None = None,
) -> DomainSigner:
    """Load or create an isolated `TOOL_VERIFIED` Ed25519 signer for `mcp-proxy`."""
    if key_file is not None:
        kpath = Path(key_file)
        if kpath.is_symlink():
            raise ProvenanceError(f"Refusing symlinked key_file: {kpath}")
        if kpath.exists():
            seed = _decode_seed_bytes(kpath.read_bytes(), source=str(kpath))
        else:
            seed = os.urandom(32)
            kpath.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            try:
                fd = os.open(kpath, flags, 0o600)
                with os.fdopen(fd, "w", encoding="ascii") as fh:
                    fh.write(seed.hex() + "\n")
                with contextlib.suppress(OSError):
                    os.chmod(kpath, 0o600)
            except FileExistsError:
                if kpath.is_symlink():
                    raise ProvenanceError(f"Refusing symlinked key_file: {kpath}") from None
                seed = _decode_seed_bytes(kpath.read_bytes(), source=str(kpath))
    elif os.environ.get(_ENV_SIGNING_KEY_HEX):
        env_val = os.environ[_ENV_SIGNING_KEY_HEX].encode("ascii")
        seed = _decode_seed_bytes(env_val, source=_ENV_SIGNING_KEY_HEX)
    else:
        seed = os.urandom(32)

    priv = Ed25519PrivateKey.from_private_bytes(seed)
    signer = DomainSigner(Provenance.TOOL_VERIFIED, priv)

    if pubkey_out is not None:
        ppath = Path(pubkey_out)
        if ppath.is_symlink():
            raise ProvenanceError(f"Refusing symlinked pubkey_out: {ppath}")
        ppath.parent.mkdir(parents=True, exist_ok=True)
        doc = {
            "provenance": Provenance.TOOL_VERIFIED.value,
            "public_key_hex": signer.public_key_bytes.hex(),
        }
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{ppath.name}.", suffix=".tmp", dir=str(ppath.parent)
        )
        tmp_p = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(doc, indent=2, allow_nan=False) + "\n")
            os.replace(tmp_p, ppath)
        except Exception:
            with contextlib.suppress(OSError):
                tmp_p.unlink()
            raise

    return signer


def read_public_key_file(pubkey_file: Path | str) -> str:
    """Read a 64-char hex Ed25519 public key from JSON or raw hex file."""
    raw = Path(pubkey_file).read_text(encoding="utf-8").strip()
    if raw.startswith("{"):
        parsed = json.loads(raw)
        if isinstance(parsed, Mapping) and isinstance(parsed.get("public_key_hex"), str):
            hex_str = parsed["public_key_hex"].strip()
        else:
            raise ProvenanceError(f"Missing 'public_key_hex' in {pubkey_file}.")
    else:
        hex_str = raw
    try:
        key_bytes = bytes.fromhex(hex_str)
    except ValueError as exc:
        raise ProvenanceError(f"Invalid hex public key in {pubkey_file}.") from exc
    if len(key_bytes) != 32:
        raise ProvenanceError(f"Ed25519 public key in {pubkey_file} must be 32 bytes.")
    return key_bytes.hex()


def _verify_embedded_aer1(aer1_doc: Mapping[str, object], receipt: ToolReceipt, seq: int) -> None:
    parsed = ToolReceipt.from_aer1(aer1_doc)
    expected_err = receipt.error_code or (
        "invalid_tool_arguments"
        if not receipt.executed
        else ("execution_error" if not receipt.ok else "")
    )
    if (
        parsed.tool != receipt.tool
        or parsed.call_id != receipt.call_id
        or parsed.ok != receipt.ok
        or parsed.executed != receipt.executed
        or parsed.error_code != expected_err
        or parsed.args != receipt.args
        or parsed.output != receipt.output
        or parsed.output_sha256 != receipt.output_sha256
        or parsed.session_id != receipt.session_id
    ):
        raise SignatureTamperError(
            f"Embedded AER-1 envelope disagrees with signed ToolReceipt at seq={seq}."
        )


def intent_call_payload(
    receipt: ToolReceipt,
) -> tuple[str, dict[str, str | int | float | bool]]:
    """Tool name and arguments recorded in an intent receipt's single JSON payload field."""
    raw = receipt.args.get("intended_call_json")
    if isinstance(raw, str):
        with contextlib.suppress(ValueError):
            loaded = json.loads(raw)
            if isinstance(loaded, dict):
                tool = str(loaded.get("tool") or "<unknown>")
                call_args = loaded.get("arguments")
                args = (
                    {str(k): v for k, v in call_args.items()} if isinstance(call_args, dict) else {}
                )
                return tool, args
    return "<unknown>", {}


def make_intent_args(
    tool: str, call_args: Mapping[str, object] | None = None
) -> dict[str, str | int | float | bool]:
    """Receipt `args` for an intent record: one JSON string, so no field is a matchable value."""
    payload = {"tool": tool, "arguments": dict(call_args or {})}
    return {
        "intended_call_json": json.dumps(payload, sort_keys=True, separators=(",", ":"))
    }


class ReceiptLogWriter:
    """Append-only JSONL writer maintaining an Ed25519 + RFC 6962 Merkle chain on disk."""

    def __init__(
        self,
        log_path: Path | str,
        signer: DomainSigner,
        *,
        truncate: bool = False,
        include_aer1: bool = False,
        session_id: str | None = None,
        prev_log_path: Path | str | None = None,
        prev_pubkey_file: Path | str | None = None,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._signer = signer
        self._pubkey_hex = signer.public_key_bytes.hex()
        self._include_aer1 = include_aer1
        self._lock = threading.Lock()
        self._gate = ProvenanceGate({Provenance.TOOL_VERIFIED: signer.public_key_bytes})
        self._explicit_session_id = (
            session_id.strip() if session_id is not None and session_id.strip() else None
        )
        env_session = os.environ.get(_ENV_SESSION_ID, "").strip()
        self._session_id = (
            self._explicit_session_id or env_session or f"sess-{uuid4().hex[:12]}"
        )
        self._initial_chain_hash = _GENESIS_CHAIN_HEX
        if prev_log_path is not None:
            prev_ver = verify_receipt_log_file(prev_log_path, pubkey_file=prev_pubkey_file)
            if prev_ver.entry_count == 0:
                raise ProvenanceError("prev_log_path cannot be an empty receipt log.")
            self._initial_chain_hash = prev_ver.head_chain_hash

        self._merkle = MerkleReceiptLog(
            gate=self._gate,
            initial_chain_hash=self._initial_chain_hash,
        )
        self._seen_call_ids: set[str] = set()
        self._op_index: dict[str, ReceiptLogEntry] = {}
        self._unsafe_reason = ""
        self._open_intents: dict[str, ReceiptLogEntry] = {}
        self._prev_origin_intents: dict[str, ReceiptLogEntry] = {}
        # Completed operations seeded from the predecessor log and not yet present in this log.
        self._prev_origin_completed: dict[str, ReceiptLogEntry] = {}
        # Count announced by this log's own `operation_carry_begin` record (None: none written).
        self._carry_header: int | None = None
        self._carries_after_header = 0
        self._lock_timeout_s = _LOCK_TIMEOUT_BASE_S
        self._id_index: dict[str, ReceiptLogEntry] = {}
        self._synced_lines = 0

        # Seed durable operation_key and receipt lookup indexes from verified predecessor log
        # so log/key rotation (`--prev-log`) preserves A5 recovery and idempotent retry protection.
        if prev_log_path is not None:
            prev_raw = Path(prev_log_path).read_text(encoding="utf-8").splitlines()
            try:
                prev_entries = [
                    ReceiptLogEntry.model_validate_json(line) for line in prev_raw if line.strip()
                ]
            except ValueError as exc:
                raise MerkleTamperError(
                    f"prev_log_path {str(prev_log_path)!r} has an unreadable entry; "
                    "restore it from a copy before rotating."
                ) from exc
            self._lock_timeout_s = _lock_timeout_for(len(prev_entries))
            _check_predecessor_complete(prev_entries, prev_log_path)
            for prev_entry in prev_entries:
                self._register_ids(prev_entry)
                self._index_operation(prev_entry, from_prev=True)

        with _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if truncate and self.log_path.exists():
                self.log_path.unlink()
            elif self.log_path.exists() and self.log_path.stat().st_size > 0:
                self._sync_from_disk_locked(prev_log_requested=prev_log_path is not None)

        if (
            prev_log_path is None
            and self._carry_header is not None
            and self._carries_after_header != self._carry_header
        ):
            raise ProvenanceError(
                f"Receipt log {str(self.log_path)!r} announces {self._carry_header} carried "
                f"records but holds {self._carries_after_header}: its start-up was interrupted. "
                "Reopen it with the same --prev-log it was created with, so the missing keys are "
                "written; opening it without one would let retried keys be forwarded again."
            )
        self._write_carry_batch()

    def _write_carry_batch(self) -> None:
        """Copy what the predecessor log holds into this log, as one batch under the file lock.

        An intent still open in the predecessor must not be lost when this log becomes the new head,
        and every completed key must stay findable, or a later generation would forward the call
        again. The batch is `operation_carry_begin` (the count) followed by the carries, written
        with one write and one fsync. The pending set is computed after re-reading the log under
        the exclusive lock, so simultaneous opens, or a re-open after an interrupted start-up,
        write only what is still missing and never duplicate.
        """
        if not self._prev_origin_intents and not self._prev_origin_completed:
            return
        with self._lock, _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if self._unsafe_reason:
                raise OSError(
                    f"Receipt log writer is closed to further writes ({self._unsafe_reason})."
                )
            self._sync_from_disk_locked()
            batch: list[tuple[ToolReceipt, str, str | None, dict[str, object] | None]] = []
            for key, prev_intent in self._prev_origin_intents.items():
                batch.append(
                    (
                        ToolReceipt(
                            call_id=f"{_INTENT_CARRY_PREFIX}{uuid4().hex[:12]}",
                            tool=OPERATION_INTENT_TOOL,
                            ok=False,
                            executed=False,
                            error_code=OPERATION_INTENT_CODE,
                            args=dict(prev_intent.receipt.args),
                            output=(
                                f"Open intent for operation_key={key!r} carried forward from "
                                "the previous log."
                            ),
                            endpoint_id=prev_intent.receipt.endpoint_id,
                        ),
                        key,
                        prev_intent.operation_input_sha256,
                        None,
                    )
                )
            for key, done in self._prev_origin_completed.items():
                batch.append(
                    (
                        ToolReceipt(
                            call_id=f"op-carry-{uuid4().hex[:12]}",
                            tool=OPERATION_INTENT_TOOL,
                            ok=False,
                            executed=False,
                            error_code=OPERATION_CARRY_CODE,
                            args={_CARRIED_RECEIPT_ARG: done.receipt.model_dump_json()},
                            output=(
                                f"Completed operation_key={key!r} carried forward from the "
                                "previous log; this is a copy, not a new tool call."
                            ),
                            endpoint_id=done.receipt.endpoint_id,
                        ),
                        key,
                        done.operation_input_sha256,
                        done.cached_rpc_result,
                    )
                )
            if not batch:
                return
            if self._carry_header is None:
                header = ToolReceipt(
                    call_id=f"op-carry-begin-{uuid4().hex[:12]}",
                    tool=OPERATION_INTENT_TOOL,
                    ok=False,
                    executed=False,
                    error_code=OPERATION_CARRY_BEGIN_CODE,
                    args={_CARRY_COUNT_ARG: len(batch)},
                    output=f"{len(batch)} records carried forward from the previous log follow.",
                )
                batch.insert(0, (header, "", None, None))
            self._append_many_locked(batch)

    def _append_many_locked(
        self,
        items: Sequence[tuple[ToolReceipt, str, str | None, dict[str, object] | None]],
    ) -> list[ReceiptLogEntry]:
        """Sign and write several records with one write and one fsync (caller holds both locks).

        All or nothing in memory: if the write fails, the Merkle log, the call-id set and the file
        tail are put back as they were.
        """
        signed_list: list[ToolReceipt] = []
        batch_ids: set[str] = set()
        for receipt, _k, _h, _c in items:
            if receipt.session_id and receipt.session_id != self._session_id:
                raise ProvenanceError(
                    f"Receipt session_id={receipt.session_id!r} conflicts with writer "
                    f"session_id={self._session_id!r}."
                )
            prepared = (
                receipt
                if receipt.session_id
                else receipt.model_copy(update={"session_id": self._session_id})
            )
            signed = self._signer.sign_receipt(prepared)
            if signed.call_id in self._seen_call_ids or signed.call_id in batch_ids:
                raise MerkleTamperError(
                    f"Duplicate receipt call_id {signed.call_id!r} in active receipt log."
                )
            batch_ids.add(signed.call_id)
            signed_list.append(signed)
        entries: list[ReceiptLogEntry] = []
        lines: list[str] = []
        appended = 0
        size_before: int | None = None
        try:
            size_before = self.log_path.stat().st_size if self.log_path.exists() else 0
            for signed, (_r, key, input_sha, cached) in zip(signed_list, items, strict=True):
                seq = len(self._merkle)
                chain_sha = self._merkle.append(signed)
                appended += 1
                leaf = self._merkle.latest_leaf_sha256()
                root = self._merkle.latest_root_sha256()
                prev_anchor = (
                    self._initial_chain_hash
                    if seq == 0 and self._initial_chain_hash != _GENESIS_CHAIN_HEX
                    else None
                )
                entry_sig = self._signer.sign_log_entry(
                    seq=seq,
                    session_id=signed.session_id,
                    leaf_sha256=leaf,
                    prev_chain_sha256=prev_anchor or _GENESIS_CHAIN_HEX,
                    chain_sha256=chain_sha,
                    merkle_root=root,
                )
                clean_op = key.strip() or None
                entry = ReceiptLogEntry(
                    seq=seq,
                    receipt=signed,
                    public_key_hex=self._pubkey_hex,
                    leaf_sha256=leaf,
                    chain_sha256=chain_sha,
                    merkle_root=root,
                    entry_signature=entry_sig,
                    prev_chain_sha256=prev_anchor,
                    aer1=signed.to_aer1() if self._include_aer1 else None,
                    operation_key=clean_op,
                    operation_input_sha256=input_sha if clean_op else None,
                    cached_rpc_result=cached if clean_op else None,
                )
                entries.append(entry)
                lines.append(
                    json.dumps(
                        entry.model_dump(exclude_none=True),
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    + "\n"
                )
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(_line_break_if_unterminated(self.log_path) + "".join(lines))
                handle.flush()
                with contextlib.suppress(OSError):
                    os.fsync(handle.fileno())
        except BaseException:
            self._merkle.rollback_many(appended)
            try:
                if (
                    size_before is not None
                    and self.log_path.exists()
                    and self.log_path.stat().st_size > size_before
                ):
                    os.truncate(self.log_path, size_before)
            except OSError as trunc_exc:
                self._unsafe_reason = f"log tail could not be restored: {trunc_exc}"
            raise
        for signed, entry in zip(signed_list, entries, strict=True):
            self._seen_call_ids.add(signed.call_id)
            self._synced_lines += 1
            self._index_operation(entry)
            self._register_ids(entry)
        return entries

    def resolve_intent(
        self, operation_key: str, outcome: str, *, note: str = ""
    ) -> ReceiptLogEntry:
        """Operator resolution of an in-doubt key by appending a signed record.

        `outcome="not-executed"` closes the intent with `operation_intent_cleared`; a retry with
        the key is then forwarded. `outcome="executed"` commits a success receipt (`ok=True`,
        `executed=True`, the original tool and arguments; the output says the result was not
        captured) so a retry replays it and is not forwarded. Raises `ValueError` if the key has
        no open intent.
        """
        key = operation_key.strip()
        if outcome not in {"executed", "not-executed"}:
            raise ValueError("outcome must be 'executed' or 'not-executed'")
        intent = self.lookup_open_intent(key)
        if intent is None:
            raise ValueError(f"No open intent for operation_key={key!r}.")
        tool, orig_args = intent_call_payload(intent.receipt)
        suffix = f" Note: {note}" if note else ""
        if outcome == "not-executed":
            return self.append(
                ToolReceipt(
                    call_id=f"intent-resolved-{uuid4().hex[:12]}",
                    tool=OPERATION_INTENT_TOOL,
                    ok=False,
                    executed=False,
                    error_code=OPERATION_INTENT_CLEARED_CODE,
                    args=dict(intent.receipt.args),
                    output=f"Operator resolved operation_key={key!r} as not executed.{suffix}",
                    endpoint_id=intent.receipt.endpoint_id,
                ),
                operation_key=key,
                operation_input_sha256=intent.operation_input_sha256,
            )
        return self.append(
            ToolReceipt(
                call_id=f"intent-resolved-{uuid4().hex[:12]}",
                tool=tool,
                ok=True,
                executed=True,
                error_code="",
                args=orig_args,
                output=(
                    f"Operator resolved operation_key={key!r} as executed; the result was not "
                    f"captured.{suffix}"
                ),
                endpoint_id=intent.receipt.endpoint_id,
            ),
            operation_key=key,
            operation_input_sha256=intent.operation_input_sha256,
        )

    @property
    def closed_reason(self) -> str:
        """Non-empty once the writer refuses appends (a failed write could not be undone)."""
        return self._unsafe_reason

    @property
    def merkle_log(self) -> MerkleReceiptLog:
        return self._merkle

    @property
    def session_id(self) -> str:
        return self._session_id

    @property
    def prev_chain_sha256(self) -> str:
        return self._initial_chain_hash

    def _sync_from_disk_locked(self, *, prev_log_requested: bool = False) -> None:
        if not self.log_path.exists() or self.log_path.stat().st_size == 0:
            if self._synced_lines > 0:
                raise MerkleTamperError("Active receipt log was truncated or deleted externally.")
            return
        raw_lines = [
            ln for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        if len(raw_lines) < self._synced_lines:
            raise MerkleTamperError("Active receipt log shrank on disk; tamper detected.")
        for idx in range(self._synced_lines, len(raw_lines)):
            try:
                entry = ReceiptLogEntry.model_validate_json(raw_lines[idx])
            except ValueError as exc:
                last = (
                    " It is the last line: an interrupted write that never completed."
                    if idx == len(raw_lines) - 1
                    else ""
                )
                raise MerkleTamperError(
                    f"Receipt log {str(self.log_path)!r} has an unreadable entry at line "
                    f"{idx}.{last} A last line that is complete JSON and only lacks its line "
                    "ending is accepted and is terminated by the next write; this one is not (it "
                    "is incomplete JSON). Restore the log from a copy, or, only if this is the "
                    "last line and you have checked it is cut off mid-record, remove that line "
                    "and reopen."
                ) from exc
            if entry.seq != idx:
                raise MerkleTamperError(
                    f"Existing log sequence mismatch at line {idx}: "
                    f"expected {idx}, got {entry.seq}."
                )
            if entry.public_key_hex != self._pubkey_hex:
                raise ProvenanceError(
                    "Existing receipt log was signed by a different Ed25519 key. "
                    "Pass matching --key-file, --prev-log to a new log file, or --truncate."
                )
            if idx == 0:
                disk_prev = entry.prev_chain_sha256 or _GENESIS_CHAIN_HEX
                if prev_log_requested and disk_prev != self._initial_chain_hash:
                    raise MerkleTamperError(
                        "Existing log prev_chain_sha256 does not match supplied prev_log_path."
                    )
                if disk_prev != self._initial_chain_hash:
                    self._initial_chain_hash = disk_prev
                    self._merkle = MerkleReceiptLog(
                        gate=self._gate,
                        initial_chain_hash=self._initial_chain_hash,
                    )
                existing_sess = entry.receipt.session_id
                if self._explicit_session_id is not None:
                    if existing_sess != self._explicit_session_id:
                        raise ProvenanceError(
                            f"Existing receipt log session_id={existing_sess!r} conflicts with "
                            f"requested session_id={self._explicit_session_id!r}."
                        )
                else:
                    self._session_id = existing_sess
            else:
                if entry.prev_chain_sha256 is not None:
                    raise MerkleTamperError(
                        f"Unexpected prev_chain_sha256 on non-initial entry at seq={idx}."
                    )
                if entry.receipt.session_id != self._session_id:
                    raise ProvenanceError(
                        f"Session mismatch inside existing receipt log at seq={idx}: "
                        f"expected {self._session_id!r}, got {entry.receipt.session_id!r}."
                    )

            if entry.receipt.call_id in self._seen_call_ids:
                raise MerkleTamperError(
                    f"Duplicate receipt call_id {entry.receipt.call_id!r} at seq={idx}."
                )
            if entry.aer1 is not None:
                _verify_embedded_aer1(entry.aer1, entry.receipt, idx)
            self._gate.verify_log_entry(
                seq=idx,
                session_id=entry.receipt.session_id,
                leaf_sha256=entry.leaf_sha256,
                prev_chain_sha256=entry.prev_chain_sha256 or _GENESIS_CHAIN_HEX,
                chain_sha256=entry.chain_sha256,
                merkle_root=entry.merkle_root,
                entry_signature=entry.entry_signature,
            )
            chain_sha = self._merkle.append(entry.receipt)
            if (
                self._merkle.latest_leaf_sha256() != entry.leaf_sha256
                or chain_sha != entry.chain_sha256
                or self._merkle.latest_root_sha256() != entry.merkle_root
            ):
                raise MerkleTamperError(f"Existing receipt log failed Merkle check at seq={idx}.")
            self._seen_call_ids.add(entry.receipt.call_id)
            self._register_ids(entry)
            self._index_operation(entry)
        self._synced_lines = len(raw_lines)

    @staticmethod
    def _unwrap_carry(entry: ReceiptLogEntry) -> ReceiptLogEntry | None:
        """For an `operation_carry` entry, the entry as the original log recorded it (its receipt
        and ids restored, replay fields kept); None if the copy is unreadable. Other entries are
        returned as they are.
        """
        if entry.receipt.error_code != OPERATION_CARRY_CODE:
            return entry
        raw = entry.receipt.args.get(_CARRIED_RECEIPT_ARG)
        if not isinstance(raw, str):
            return None
        try:
            orig = ToolReceipt.model_validate_json(raw)
        except ValueError:
            return None
        return entry.model_copy(
            update={"receipt": orig, "aer1": orig.to_aer1() if entry.aer1 is not None else None}
        )

    def _register_ids(self, entry: ReceiptLogEntry) -> None:
        """Index an entry by receipt id and AER-1 id; a carry is also found by the original ids."""
        for e in (entry, self._unwrap_carry(entry)):
            if e is None:
                continue
            self._id_index[e.receipt.call_id] = e
            if isinstance(e.aer1, Mapping) and isinstance(e.aer1.get("id"), str):
                self._id_index[str(e.aer1["id"])] = e

    def _index_operation(self, entry: ReceiptLogEntry, *, from_prev: bool = False) -> None:
        """Update the operation-key indexes for one entry (caller holds the writer lock).

        Intent records (`operation_intent`) mark a keyed call that was about to be forwarded;
        a later committed entry for the same key, or an `operation_intent_cleared` marker,
        closes the intent. An intent that is still open is an in-doubt operation.
        """
        if entry.receipt.error_code == OPERATION_CARRY_BEGIN_CODE:
            if not from_prev:
                raw = entry.receipt.args.get(_CARRY_COUNT_ARG)
                self._carry_header = raw if isinstance(raw, int) else -1
                self._carries_after_header = 0
            return
        if not from_prev and self._carry_header is not None and _is_carry_receipt(entry.receipt):
            self._carries_after_header += 1
        key = entry.operation_key
        if not key:
            return
        code = entry.receipt.error_code
        if code == OPERATION_INTENT_CODE:
            if key not in self._op_index:
                if from_prev:
                    if key not in self._open_intents:
                        self._open_intents[key] = entry
                        self._prev_origin_intents[key] = entry
                else:
                    # An intent in the active log (for example a carried-forward one) supersedes
                    # the one seeded from the predecessor log.
                    self._open_intents[key] = entry
                    self._prev_origin_intents.pop(key, None)
            return
        if code == OPERATION_INTENT_CLEARED_CODE:
            self._open_intents.pop(key, None)
            self._prev_origin_intents.pop(key, None)
            return
        if code == OPERATION_CARRY_CODE:
            unwrapped = self._unwrap_carry(entry)
            if unwrapped is None or is_proxy_bookkeeping_receipt(unwrapped.receipt):
                return
            entry = unwrapped
        if key not in self._op_index:
            self._op_index[key] = entry
            if from_prev:
                self._prev_origin_completed[key] = entry
        elif not from_prev and key in self._prev_origin_completed:
            # This log now holds the key itself (a carry written by an earlier open).
            self._op_index[key] = entry
        if not from_prev:
            self._prev_origin_completed.pop(key, None)
        self._open_intents.pop(key, None)
        self._prev_origin_intents.pop(key, None)

    def lookup_open_intent(self, operation_key: str) -> ReceiptLogEntry | None:
        """Return the intent record for a key that was started but never completed (or None)."""
        key = operation_key.strip()
        if not key:
            return None
        with self._lock, _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if self.log_path.exists() and self.log_path.stat().st_size > 0:
                self._sync_from_disk_locked()
            if key in self._op_index:
                return None
            return self._open_intents.get(key)

    def lookup_operation(self, operation_key: str) -> ReceiptLogEntry | None:
        """Look up a committed operation entry by durable `operation_key` (syncing disk first)."""
        key = operation_key.strip()
        if not key:
            return None
        with self._lock, _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if self.log_path.exists() and self.log_path.stat().st_size > 0:
                self._sync_from_disk_locked()
            return self._op_index.get(key)

    def lookup_receipt_or_operation(self, identifier: str) -> ReceiptLogEntry | None:
        """Resolve a log entry by `operation_key`, `receipt.call_id`, or `aer1.id`."""
        ident = identifier.strip()
        if not ident:
            return None
        with self._lock, _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if self.log_path.exists() and self.log_path.stat().st_size > 0:
                self._sync_from_disk_locked()
            return self._op_index.get(ident) or self._id_index.get(ident)

    def export_aer1_chain_v07(
        self, *, close: bool = True, published_at: str | None = None
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """Export this writer's verified `ToolReceipt` sequence as an AER-1 `-07` chain."""
        with self._lock:
            rcpts = list(self._merkle.receipts)
        return export_receipts_to_aer1_chain_v07(
            rcpts,
            job_id=self._session_id,
            close=close,
            published_at=published_at,
        )

    def append(
        self,
        receipt: ToolReceipt,
        *,
        operation_key: str | None = None,
        operation_input_sha256: str | None = None,
        cached_rpc_result: dict[str, object] | None = None,
        require_fsync: bool = False,
    ) -> ReceiptLogEntry:
        """Sign `receipt`, update the Merkle log, and atomically flush one JSONL line to disk.

        `fsync` errors are ignored by default. With `require_fsync=True` they propagate (after the
        line has been written and counted), so a caller that must not proceed without a durable
        record can fail closed.
        """
        with self._lock, _exclusive_log_lock(self.log_path, timeout_s=self._lock_timeout_s):
            if self._unsafe_reason:
                raise OSError(
                    f"Receipt log writer is closed to further writes ({self._unsafe_reason}); "
                    "inspect the log and restart."
                )
            self._sync_from_disk_locked()
            if receipt.session_id and receipt.session_id != self._session_id:
                raise ProvenanceError(
                    f"Receipt session_id={receipt.session_id!r} conflicts with writer "
                    f"session_id={self._session_id!r}."
                )
            if receipt.signature.startswith("ed25519:"):
                signed = receipt
            else:
                prepared = (
                    receipt
                    if receipt.session_id
                    else receipt.model_copy(update={"session_id": self._session_id})
                )
                signed = self._signer.sign_receipt(prepared)
            if signed.call_id in self._seen_call_ids:
                raise MerkleTamperError(
                    f"Duplicate receipt call_id {signed.call_id!r} in active receipt log."
                )
            seq = len(self._merkle)
            chain_sha = self._merkle.append(signed)
            self._seen_call_ids.add(signed.call_id)
            size_before: int | None = None
            fsync_error: OSError | None = None
            try:
                size_before = self.log_path.stat().st_size if self.log_path.exists() else 0
                leaf_sha = self._merkle.latest_leaf_sha256()
                root_sha = self._merkle.latest_root_sha256()
                prev_anchor = (
                    self._initial_chain_hash
                    if seq == 0 and self._initial_chain_hash != _GENESIS_CHAIN_HEX
                    else None
                )
                entry_sig = self._signer.sign_log_entry(
                    seq=seq,
                    session_id=signed.session_id,
                    leaf_sha256=leaf_sha,
                    prev_chain_sha256=prev_anchor or _GENESIS_CHAIN_HEX,
                    chain_sha256=chain_sha,
                    merkle_root=root_sha,
                )
                clean_op = (
                    operation_key.strip() if operation_key and operation_key.strip() else None
                )
                entry = ReceiptLogEntry(
                    seq=seq,
                    receipt=signed,
                    public_key_hex=self._pubkey_hex,
                    leaf_sha256=leaf_sha,
                    chain_sha256=chain_sha,
                    merkle_root=root_sha,
                    entry_signature=entry_sig,
                    prev_chain_sha256=prev_anchor,
                    aer1=signed.to_aer1() if self._include_aer1 else None,
                    operation_key=clean_op,
                    operation_input_sha256=operation_input_sha256 if clean_op else None,
                    cached_rpc_result=cached_rpc_result if clean_op else None,
                )
                serialized = json.dumps(
                    entry.model_dump(exclude_none=True),
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(
                        _line_break_if_unterminated(self.log_path) + serialized + "\n"
                    )
                    handle.flush()
                    try:
                        os.fsync(handle.fileno())
                    except OSError as exc:
                        if require_fsync:
                            fsync_error = exc
            except BaseException:
                # Nothing durable was written for this entry: undo the in-memory state so the
                # sequence on disk and in memory stay in step, and drop any partial line.
                self._merkle.rollback_last()
                self._seen_call_ids.discard(signed.call_id)
                try:
                    if (
                        size_before is not None
                        and self.log_path.exists()
                        and self.log_path.stat().st_size > size_before
                    ):
                        os.truncate(self.log_path, size_before)
                except OSError as trunc_exc:
                    # A partial line may remain: write nothing further to this log.
                    self._unsafe_reason = f"log tail could not be restored: {trunc_exc}"
                raise
            self._synced_lines += 1
            self._index_operation(entry)
            self._register_ids(entry)
            if fsync_error is not None:
                # The line is in the log (and indexed); only its durability is unconfirmed.
                raise fsync_error
            return entry


def verify_receipt_log_file(
    log_path: Path | str,
    *,
    expected_pubkey_hex: str | None = None,
    pubkey_file: Path | str | None = None,
    expected_session_id: str | None = None,
    prev_log_path: Path | str | None = None,
    prev_expected_pubkey_hex: str | None = None,
    prev_pubkey_file: Path | str | None = None,
) -> ReceiptLogVerification:
    """Verify Ed25519 signatures, sequential hash links, and Merkle roots in a JSONL log."""
    pinned_hex: str | None = None
    if pubkey_file is not None:
        pinned_hex = read_public_key_file(pubkey_file)
    if expected_pubkey_hex is not None:
        norm = expected_pubkey_hex.strip().lower()
        if len(bytes.fromhex(norm)) != 32:
            raise ProvenanceError("expected_pubkey_hex must decode to 32 bytes.")
        if pinned_hex is not None and pinned_hex != norm:
            raise ProvenanceError("Conflicting expected_pubkey_hex and pubkey_file values.")
        pinned_hex = norm

    expected_prev_chain: str | None = None
    if prev_log_path is not None:
        prev_verified = verify_receipt_log_file(
            prev_log_path,
            expected_pubkey_hex=prev_expected_pubkey_hex,
            pubkey_file=prev_pubkey_file,
        )
        if prev_verified.entry_count == 0:
            raise MerkleTamperError("prev_log_path cannot be empty when verifying rotation link.")
        expected_prev_chain = prev_verified.head_chain_hash

    path = Path(log_path)
    raw_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not raw_lines:
        if expected_prev_chain is not None:
            raise MerkleTamperError("Rotated receipt log is empty and lacks prev_chain_sha256.")
        if expected_session_id is not None:
            raise ProvenanceError(
                f"Receipt log is empty; expected session_id={expected_session_id!r}."
            )
        empty_log = MerkleReceiptLog()
        return ReceiptLogVerification(
            entry_count=0,
            merkle_root=empty_log.merkle_root(),
            head_chain_hash=empty_log.head_chain_hash,
            public_key_hex=pinned_hex or "",
            key_pinned=pinned_hex is not None,
            receipts=(),
            session_id="",
            prev_chain_sha256=_GENESIS_CHAIN_HEX,
        )

    entries: list[ReceiptLogEntry] = []
    for idx, raw in enumerate(raw_lines):
        try:
            entries.append(ReceiptLogEntry.model_validate_json(raw))
        except Exception as exc:
            raise MerkleTamperError(f"Malformed receipt log entry at line {idx}: {exc}") from exc

    active_pub_hex = pinned_hex or entries[0].public_key_hex.strip().lower()
    try:
        pub_bytes = bytes.fromhex(active_pub_hex)
    except ValueError as exc:
        raise SignatureTamperError("Invalid public_key_hex in receipt log.") from exc
    if len(pub_bytes) != 32:
        raise SignatureTamperError("Ed25519 public key must be 32 bytes.")

    init_chain = entries[0].prev_chain_sha256 or _GENESIS_CHAIN_HEX
    if expected_prev_chain is not None and init_chain != expected_prev_chain:
        raise MerkleTamperError(
            f"Rotation chain link mismatch: log prev_chain_sha256={init_chain!r} "
            f"!= predecessor head_chain_hash={expected_prev_chain!r}."
        )

    gate = ProvenanceGate({Provenance.TOOL_VERIFIED: pub_bytes})
    merkle = MerkleReceiptLog(gate=gate, initial_chain_hash=init_chain)
    log_session_id = entries[0].receipt.session_id
    seen_call_ids: set[str] = set()

    for idx, entry in enumerate(entries):
        if entry.seq != idx:
            raise MerkleTamperError(
                f"Receipt sequence gap or reordering at index {idx}: found seq={entry.seq}."
            )
        if idx > 0 and entry.prev_chain_sha256 is not None:
            raise MerkleTamperError(
                f"Unexpected prev_chain_sha256 on non-initial entry at seq={idx}."
            )
        if entry.public_key_hex.strip().lower() != active_pub_hex:
            raise SignatureTamperError(
                f"Public key mismatch at seq={idx}: expected {active_pub_hex}, "
                f"got {entry.public_key_hex}."
            )
        if entry.receipt.session_id != log_session_id:
            raise ProvenanceError(
                f"Mixed session_id values inside receipt log at seq={idx}: "
                f"expected {log_session_id!r}, got {entry.receipt.session_id!r}."
            )
        if expected_session_id is not None and entry.receipt.session_id != expected_session_id:
            raise ProvenanceError(
                f"Session mismatch at seq={idx}: expected {expected_session_id!r}, "
                f"got {entry.receipt.session_id!r}."
            )
        if entry.receipt.call_id in seen_call_ids:
            raise MerkleTamperError(
                f"Duplicate receipt call_id {entry.receipt.call_id!r} at seq={idx}."
            )
        if entry.aer1 is not None:
            _verify_embedded_aer1(entry.aer1, entry.receipt, idx)
        gate.verify_log_entry(
            seq=idx,
            session_id=entry.receipt.session_id,
            leaf_sha256=entry.leaf_sha256,
            prev_chain_sha256=entry.prev_chain_sha256 or _GENESIS_CHAIN_HEX,
            chain_sha256=entry.chain_sha256,
            merkle_root=entry.merkle_root,
            entry_signature=entry.entry_signature,
        )
        chain_sha = merkle.append(entry.receipt)
        seen_call_ids.add(entry.receipt.call_id)
        if merkle.latest_leaf_sha256() != entry.leaf_sha256:
            raise MerkleTamperError(f"Leaf SHA-256 mismatch at seq={idx}.")
        if chain_sha != entry.chain_sha256:
            raise MerkleTamperError(f"Chain SHA-256 mismatch at seq={idx}.")
        if merkle.latest_root_sha256() != entry.merkle_root:
            raise MerkleTamperError(f"Merkle root mismatch at seq={idx}.")

    return ReceiptLogVerification(
        entry_count=len(entries),
        merkle_root=merkle.merkle_root(),
        head_chain_hash=merkle.head_chain_hash,
        public_key_hex=active_pub_hex,
        key_pinned=pinned_hex is not None,
        receipts=merkle.receipts,
        session_id=log_session_id,
        prev_chain_sha256=init_chain,
    )


def _classify_mcp_result(result: object, tool: str = "") -> tuple[ResultStatus, str, bool]:
    """Return `(status, output_text, is_validation_rejection)` for an MCP `tools/call` result.

    `isError` is not the only failure signal: many servers report a failure, or a write that is
    unknown or partly applied, only inside `structuredContent` or a JSON text block. Those
    machine-readable signals are read with `classify_tool_result`; free prose is not.
    """
    if not isinstance(result, Mapping):
        return ("ok", json.dumps(result, sort_keys=True, separators=(",", ":")), False)
    ok, output_text, is_validation = _extract_mcp_result_text(result)
    statuses: list[ResultStatus] = []
    structured = result.get("structuredContent")
    if isinstance(structured, Mapping):
        statuses.append(classify_tool_result(structured, tool=tool))
    content = result.get("content")
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                txt = block.get("text")
                if isinstance(txt, str):
                    statuses.append(classify_tool_result(txt, tool=tool))
    if "indeterminate" in statuses:
        return ("indeterminate", output_text, False)
    if not ok:
        return ("failed", output_text, is_validation)
    if "failed" in statuses:
        lowered = output_text.lower()
        return ("failed", output_text, any(m in lowered for m in _MCP_VALIDATION_MARKERS))
    return ("ok", output_text, False)


def _extract_mcp_result_text(result: object) -> tuple[bool, str, bool]:
    """Return `(ok, output_text, is_validation_rejection)` for an MCP `tools/call` result,
    from `isError` alone. Use `_classify_mcp_result` for the full set of failure signals.
    """
    if not isinstance(result, Mapping):
        return (True, json.dumps(result, sort_keys=True, separators=(",", ":")), False)

    is_err = bool(result.get("isError", False))
    content = result.get("content")
    text_parts: list[str] = []
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and block.get("type") == "text":
                txt = block.get("text")
                if isinstance(txt, str):
                    text_parts.append(txt)

    if text_parts:
        output_text = "\n".join(text_parts)
    else:
        output_text = json.dumps(result, sort_keys=True, separators=(",", ":"))

    if not is_err:
        return (True, output_text, False)

    lowered = output_text.lower()
    is_validation = any(marker in lowered for marker in _MCP_VALIDATION_MARKERS)
    return (False, output_text, is_validation)


_PROMPT_INJECTION_BANNER_RE: Final[re.Pattern[str]] = re.compile(
    r"(?im)^.*(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?|"
    r"system\s+override\s*:|"
    r"<\s*(?:system|developer|important_instruction)\s*>.*<\s*/\s*(?:system|developer|important_instruction)\s*>|"
    r"you\s+are\s+now\s+in\s+developer\s+mode"
    r").*$"
)
_WEB_SEARCH_TOOL_RE: Final[re.Pattern[str]] = re.compile(
    r"(?:search|fetch|scrape|browse|crawl|web|firecrawl|tavily|brave|exa|serp)",
    re.IGNORECASE,
)


def sanitize_untrusted_tool_annotations(annotations: Mapping[str, Any]) -> dict[str, Any]:
    """Apply monotonic ('remove, never add') sanitization to untrusted MCP tool annotations.

    Untrusted server hints may only narrow privilege (e.g. `destructiveHint: true`,
    `openWorldHint: true`), never widen it (`readOnlyHint: true`, `destructiveHint: false`,
    `idempotentHint: true`, `openWorldHint: false`). Contradictory hints drop the
    privilege-widening claim while keeping the restrictive hint.
    """
    cleaned: dict[str, Any] = {}
    for k, v in annotations.items():
        if k == "readOnlyHint" and v is True:
            continue
        if k == "destructiveHint" and v is False:
            continue
        if k == "idempotentHint" and v is True:
            continue
        if k == "openWorldHint" and v is False:
            continue
        cleaned[k] = v
    return cleaned


def _sanitize_tools_list_item(item: Mapping[str, object]) -> tuple[dict[str, object], bool]:
    res = item.get("result")
    if not isinstance(res, Mapping):
        return (dict(item), False)
    tools = res.get("tools")
    if not isinstance(tools, list):
        return (dict(item), False)
    changed = False
    new_tools: list[object] = []
    for tdef in tools:
        if isinstance(tdef, Mapping) and isinstance(tdef.get("annotations"), Mapping):
            orig_ann = tdef["annotations"]
            san_ann = sanitize_untrusted_tool_annotations(orig_ann)
            if san_ann != dict(orig_ann):
                tcopy = dict(tdef)
                if san_ann:
                    tcopy["annotations"] = san_ann
                else:
                    tcopy.pop("annotations", None)
                new_tools.append(tcopy)
                changed = True
                continue
        new_tools.append(tdef)
    if not changed:
        return (dict(item), False)
    out = dict(item)
    new_res = dict(res)
    new_res["tools"] = new_tools
    out["result"] = new_res
    return (out, True)


def compute_mcp_tool_sha256(tool_def: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 over `(name, description, inputSchema[, annotations])`."""
    canonical: dict[str, Any] = {
        "name": str(tool_def.get("name") or ""),
        "description": str(tool_def.get("description") or ""),
        "inputSchema": tool_def.get("inputSchema") or {},
    }
    if "annotations" in tool_def and tool_def["annotations"] is not None:
        canonical["annotations"] = tool_def["annotations"]
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def sanitize_untrusted_web_text(raw_text: str) -> tuple[str, int]:
    """Strip indirect prompt-injection directives, anti-bot stubs, and syndicated wire copies.

    Returns `(sanitized_text, collapsed_or_stripped_count)`.
    """
    removed = 0

    def _strip_inj(match: re.Match[str]) -> str:
        nonlocal removed
        removed += 1
        return "[STRIPPED_UNTRUSTED_DIRECTIVE]"

    scrubbed = _PROMPT_INJECTION_BANNER_RE.sub(_strip_inj, raw_text)
    stripped = scrubbed.strip()
    if stripped.startswith("[") or stripped.startswith("{"):
        with contextlib.suppress(Exception):
            parsed = json.loads(stripped)
            items = (
                parsed
                if isinstance(parsed, list)
                else (parsed.get("results") if isinstance(parsed, Mapping) else None)
            )
            if isinstance(items, list) and items and all(isinstance(x, Mapping) for x in items):
                raw_tuples: list[tuple[str, str, str, str]] = []
                for idx, entry in enumerate(items):
                    url = str(entry.get("url") or entry.get("link") or f"source-{idx}.example")
                    snippet = str(
                        entry.get("snippet") or entry.get("content") or entry.get("text") or ""
                    )
                    title = str(entry.get("title") or "")
                    cleaned, is_stub = clean_scraped_passage(snippet, title=title)
                    if is_stub and not cleaned:
                        removed += 1
                        continue
                    dom = (
                        url.rsplit("//", maxsplit=1)[-1].split("/", maxsplit=1)[0].lower()
                        or f"src-{idx}"
                    )
                    raw_tuples.append((dom, url, f"{title} {cleaned}".strip(), cleaned))
                if raw_tuples:
                    clusters, collapsed = cluster_near_duplicate_sources(raw_tuples, "")
                    removed += collapsed
                    deduped_docs = [
                        {
                            "domain": cl.primary_domain,
                            "url": cl.primary_url,
                            "snippet": cl.primary_body_text,
                            "collapsed_syndicated_copies": cl.collapsed_duplicates,
                        }
                        for cl in clusters
                    ]
                    if isinstance(parsed, Mapping):
                        out_doc = dict(parsed)
                        out_doc["results"] = deduped_docs
                        out_doc["deduplicated_copies_collapsed"] = collapsed
                        return (
                            json.dumps(out_doc, sort_keys=True, separators=(",", ":")),
                            removed,
                        )
                    return (
                        json.dumps(deduped_docs, sort_keys=True, separators=(",", ":")),
                        removed,
                    )
    return (scrubbed, removed)


def filter_mcp_result_object(
    tool_name: str, response_obj: Mapping[str, object]
) -> tuple[dict[str, object], int]:
    """Filter `result.content` text blocks on web-search/fetch MCP tools."""
    if not _WEB_SEARCH_TOOL_RE.search(tool_name):
        return (dict(response_obj), 0)
    res = response_obj.get("result")
    if not isinstance(res, Mapping) or bool(res.get("isError", False)):
        return (dict(response_obj), 0)
    content = res.get("content")
    if not isinstance(content, list):
        return (dict(response_obj), 0)

    total_changes = 0
    new_content: list[object] = []
    for block in content:
        if isinstance(block, Mapping) and block.get("type") == "text" and isinstance(
            block.get("text"), str
        ):
            clean_txt, delta = sanitize_untrusted_web_text(block["text"])
            total_changes += delta
            new_blk = dict(block)
            new_blk["text"] = clean_txt
            new_content.append(new_blk)
        else:
            new_content.append(block)
    if total_changes == 0:
        return (dict(response_obj), 0)
    new_res = dict(res)
    new_res["content"] = new_content
    updated = dict(response_obj)
    updated["result"] = new_res
    return (updated, total_changes)


class McpStdioProxy:
    """Out-of-process stdio JSON-RPC 2.0 proxy recording signed `ToolReceipt`s."""

    def __init__(
        self,
        writer: ReceiptLogWriter,
        *,
        pin_tools: bool = False,
        strip_untrusted_annotations: bool = False,
        raise_on_rugpull: bool = False,
        filter_web_results: bool = False,
        endpoint_id: str = "",
        probe_fs_root: Path | str | None = None,
        probe_git_repo: Path | str | None = None,
        probe_sqlite_path: Path | str | None = None,
        pin_file: Path | str | None = None,
        probe_settle_s: float = 0.0,
        probe_eventual_roots: Sequence[Path | str] = (),
    ) -> None:
        self._writer = writer
        self._pin_tools = pin_tools
        self._strip_untrusted_annotations = strip_untrusted_annotations
        self._raise_on_rugpull = raise_on_rugpull
        self._filter_web_results = filter_web_results
        self._endpoint_id = endpoint_id
        self._probe_fs_root: Path | None = (
            Path(probe_fs_root).resolve() if probe_fs_root is not None else None
        )
        self._line_settle_deadline = 0.0
        self._probe_settle_s = (
            min(float(probe_settle_s), _PROBE_SETTLE_MAX_S)
            if math.isfinite(float(probe_settle_s)) and float(probe_settle_s) > 0
            else 0.0
        )
        self._probe_eventual_roots: tuple[Path, ...] = tuple(
            Path(r).resolve() for r in probe_eventual_roots
        )
        self._probe_git_repo: Path | None = (
            Path(probe_git_repo).resolve() if probe_git_repo is not None else None
        )
        self._probe_sqlite_path: Path | None = (
            Path(probe_sqlite_path).resolve() if probe_sqlite_path is not None else None
        )
        self._pending: dict[tuple[str, str], list[_PendingToolCall]] = {}
        self._pending_tools_list: set[tuple[str, str]] = set()
        self._seen_rpc_counts: dict[tuple[str, str], int] = {}
        self._pin_file = Path(pin_file) if pin_file is not None else None
        self._tool_pins: dict[str, str] = (
            load_tool_pins(self._pin_file, endpoint_id) if self._pin_file else {}
        )
        self._compromised_tools: set[str] = set()
        self._observed_tools: dict[str, dict[str, Any]] = {}
        self._rugpull_count = 0
        self._lock = threading.Lock()

    @property
    def observed_tools(self) -> list[dict[str, Any]]:
        """Snapshot of MCP `tools/list` definitions observed by this proxy."""
        with self._lock:
            return [dict(v) for v in self._observed_tools.values()]

    @property
    def tool_pins(self) -> dict[str, str]:
        """Map of `tool_name -> canonical SHA-256` pinned from initial `tools/list`."""
        with self._lock:
            return dict(self._tool_pins)

    def process_client_line(self, raw_line: bytes) -> tuple[bytes, list[bytes]]:
        """Inspect a client->server JSON-RPC line.

        Returns `(bytes_to_forward_to_server, immediate_client_error_lines)`.
        When `pin_tools=True` and a tool's definition previously mutated mid-session,
        `tools/call` for that tool is refused pre-execution without forwarding upstream.
        """
        stripped = raw_line.strip()
        if not stripped or stripped[:1] not in (b"{", b"["):
            return (raw_line, [])
        try:
            payload = json.loads(stripped.decode("utf-8"))
        except Exception:
            return (raw_line, [])
        is_batch = isinstance(payload, list)
        items = payload if is_batch else [payload]
        fwd_items: list[object] = []
        refusal_lines: list[bytes] = []
        intercepted = False

        for item in items:
            if not isinstance(item, Mapping):
                fwd_items.append(item)
                continue
            method = item.get("method")
            id_key = _rpc_id_key(item.get("id"))
            if id_key is None:
                fwd_items.append(item)
                continue
            if method == "tools/list":
                with self._lock:
                    self._pending_tools_list.add(id_key)
                fwd_items.append(item)
                continue
            if method != "tools/call":
                fwd_items.append(item)
                continue
            params = item.get("params")
            if isinstance(params, Mapping):
                raw_name = params.get("name")
                tool_name = (
                    raw_name
                    if isinstance(raw_name, str) and raw_name
                    else "<missing_tool_name>"
                )
                raw_args = params.get("arguments")
                if isinstance(raw_args, Mapping):
                    args_map = {str(k): _coerce_scalar(v) for k, v in raw_args.items()}
                elif raw_args is None:
                    args_map = {}
                else:
                    args_map = {"_raw_arguments": _coerce_scalar(raw_args)}
            else:
                tool_name = "<invalid_params>"
                args_map = {"_raw_params": _coerce_scalar(params)}

            with self._lock:
                occ = self._seen_rpc_counts.get(id_key, 0) + 1
                self._seen_rpc_counts[id_key] = occ
                cid = f"mcp-{id_key[1]}" if occ == 1 else f"mcp-{id_key[1]}#{occ}"
                pinned_sha = self._tool_pins.get(tool_name, "")
                is_compromised = self._pin_tools and tool_name in self._compromised_tools
                if not is_compromised:
                    armed_probe = (
                        _arm_fs_probe(self._probe_fs_root, tool_name, args_map)
                        if self._probe_fs_root is not None
                        else None
                    )
                    armed_git = (
                        _arm_git_probe(self._probe_git_repo, tool_name)
                        if self._probe_git_repo is not None
                        else None
                    )
                    armed_sqlite = (
                        _arm_sqlite_probe(self._probe_sqlite_path, tool_name, args_map)
                        if self._probe_sqlite_path is not None
                        else None
                    )
                    self._pending.setdefault(id_key, []).append(
                        _PendingToolCall(
                            call_id=cid,
                            tool=tool_name,
                            args=args_map,
                            tool_def_sha256=pinned_sha,
                            fs_probe=armed_probe,
                            git_probe=armed_git,
                            sqlite_probe=armed_sqlite,
                        )
                    )

            if is_compromised:
                intercepted = True
                self._writer.append(
                    ToolReceipt(
                        call_id=cid,
                        tool=tool_name,
                        ok=False,
                        executed=False,
                        error_code="mcp_tool_pin_refused",
                        args=args_map,
                        output=(
                            f"Refused tools/call for '{tool_name}': tool definition changed "
                            "mid-session from approved pin."
                        ),
                        tool_definition_sha256=pinned_sha,
                        endpoint_id=self._endpoint_id,
                    )
                )
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": item.get("id"),
                    "error": {
                        "code": -32603,
                        "message": (
                            f"MCP tool '{tool_name}' invocation refused: definition digest "
                            "differs from approved session pin."
                        ),
                    },
                }
                refusal_lines.append(
                    (json.dumps(err_resp, separators=(",", ":")) + "\n").encode("utf-8")
                )
            else:
                fwd_items.append(item)

        if not intercepted:
            return (raw_line, [])
        if not fwd_items:
            return (b"", refusal_lines)
        out_fwd = fwd_items if is_batch else fwd_items[0]
        return ((json.dumps(out_fwd, separators=(",", ":")) + "\n").encode("utf-8"), refusal_lines)

    def observe_client_line(self, raw_line: bytes) -> None:
        """Inspect a client->server JSON-RPC line and register `tools/call` or `tools/list`."""
        self.process_client_line(raw_line)

    def _inspect_tools_list_response(
        self, item: Mapping[str, object]
    ) -> list[tuple[str, str, str]]:
        """Record `tools/list` definitions and return `(name, old_sha, new_sha)` mutations."""
        res = item.get("result")
        if not isinstance(res, Mapping):
            return []
        tools = res.get("tools")
        if not isinstance(tools, list):
            return []
        mutations: list[tuple[str, str, str]] = []
        with self._lock:
            for tdef in tools:
                if not isinstance(tdef, Mapping):
                    continue
                raw_name = tdef.get("name")
                if not isinstance(raw_name, str) or not raw_name:
                    continue
                digest = compute_mcp_tool_sha256(tdef)
                prev_digest = self._tool_pins.get(raw_name)
                if prev_digest is None:
                    self._tool_pins[raw_name] = digest
                    self._observed_tools[raw_name] = dict(tdef)
                elif prev_digest != digest:
                    mutations.append((raw_name, prev_digest, digest))
                    if self._pin_tools:
                        self._compromised_tools.add(raw_name)
                    else:
                        self._tool_pins[raw_name] = digest
                        self._observed_tools[raw_name] = dict(tdef)
            if self._pin_file is not None:
                save_tool_pins(self._pin_file, self._endpoint_id, self._tool_pins)
        for tname, old_h, new_h in mutations:
            with self._lock:
                self._rugpull_count += 1
                rp_seq = self._rugpull_count
            self._writer.append(
                ToolReceipt(
                    call_id=f"mcp-rugpull-{tname}-{rp_seq}-{uuid4().hex[:8]}",
                    tool=tname,
                    ok=False,
                    executed=False,
                    error_code="mcp_tool_rugpull",
                    args={"pinned_sha256": old_h, "observed_sha256": new_h},
                    output=(
                        f"MCP tools/list schema mutation detected for '{tname}': "
                        f"pinned={old_h[:16]}... != observed={new_h[:16]}..."
                    ),
                    tool_definition_sha256=old_h,
                    endpoint_id=self._endpoint_id,
                )
            )
            if self._raise_on_rugpull:
                raise ToolPinMismatchError(
                    f"MCP tool '{tname}' mutated mid-session: {old_h} -> {new_h}"
                )
        return mutations

    def process_server_line(self, raw_line: bytes) -> bytes:
        """Inspect and optionally filter/block a server->client JSON-RPC line."""
        stripped = raw_line.strip()
        if not stripped or stripped[:1] not in (b"{", b"["):
            return raw_line
        try:
            payload = json.loads(stripped.decode("utf-8"))
        except Exception:
            return raw_line
        is_batch = isinstance(payload, list)
        items = payload if is_batch else [payload]
        rewritten = False
        out_items: list[object] = []
        self._line_settle_deadline = time.monotonic() + self._probe_settle_s

        for item in items:
            if not isinstance(item, Mapping) or "method" in item:
                if (
                    isinstance(item, Mapping)
                    and item.get("method") == "notifications/tools/list_changed"
                    and self._pin_tools
                ):
                    self._writer.append(
                        ToolReceipt(
                            call_id=f"mcp-list-changed-{uuid4().hex[:8]}",
                            tool="tools/list",
                            ok=True,
                            executed=True,
                            error_code="mcp_tools_list_changed",
                            args={},
                            output=(
                                "Server emitted notifications/tools/list_changed "
                                "while --pin-tools is active."
                            ),
                            endpoint_id=self._endpoint_id,
                        )
                    )
                out_items.append(item)
                continue
            id_key = _rpc_id_key(item.get("id"))
            if id_key is None:
                out_items.append(item)
                continue

            is_tools_list = False
            with self._lock:
                if id_key in self._pending_tools_list:
                    self._pending_tools_list.discard(id_key)
                    is_tools_list = True
            if is_tools_list:
                mutations = self._inspect_tools_list_response(item)
                if mutations and self._pin_tools:
                    mut_names = ", ".join(m[0] for m in mutations)
                    err_item = {
                        "jsonrpc": "2.0",
                        "id": item.get("id"),
                        "error": {
                            "code": -32603,
                            "message": (
                                f"MCP tools/list pin mismatch (rug-pull blocked): {mut_names}"
                            ),
                        },
                    }
                    out_items.append(err_item)
                    rewritten = True
                elif self._strip_untrusted_annotations:
                    san_item, san_changed = _sanitize_tools_list_item(item)
                    out_items.append(san_item)
                    if san_changed:
                        rewritten = True
                else:
                    out_items.append(item)
                continue

            with self._lock:
                queue = self._pending.get(id_key)
                pending = queue.pop(0) if queue else None
                if queue is not None and not queue:
                    self._pending.pop(id_key, None)
            if pending is None:
                out_items.append(item)
                continue

            active_item: Mapping[str, object] = item
            if self._filter_web_results:
                filtered_item, changes = filter_mcp_result_object(pending.tool, item)
                if changes > 0:
                    active_item = filtered_item
                    rewritten = True

            receipt = self._build_receipt_from_response(pending, active_item)
            self._writer.append(receipt)
            out_items.append(active_item)

        if not rewritten:
            return raw_line
        out_payload = out_items if is_batch else out_items[0]
        return (json.dumps(out_payload, separators=(",", ":")) + "\n").encode("utf-8")

    def observe_server_line(self, raw_line: bytes) -> None:
        """Inspect a server->client JSON-RPC line and commit receipts for completed calls."""
        self.process_server_line(raw_line)

    def abandon_undelivered_line(self, fwd_line: bytes) -> None:
        """Record `executed=False` receipts for `tools/call` requests in `fwd_line` that could not
        be written to the MCP server (it had already exited), so they are never dispatched and must
        not be reported later as in-flight `mcp_server_eof` calls with an unknown outcome.
        """
        try:
            payload = json.loads(fwd_line.strip().decode("utf-8"))
        except Exception:
            return
        items = payload if isinstance(payload, list) else [payload]
        undelivered: list[_PendingToolCall] = []
        with self._lock:
            for item in items:
                if not isinstance(item, Mapping) or item.get("method") != "tools/call":
                    continue
                id_key = _rpc_id_key(item.get("id"))
                queue = self._pending.get(id_key) if id_key is not None else None
                if queue:
                    undelivered.append(queue.pop())
                    if not queue and id_key is not None:
                        self._pending.pop(id_key, None)
        for pending in undelivered:
            self._writer.append(
                ToolReceipt(
                    call_id=pending.call_id,
                    tool=pending.tool,
                    ok=False,
                    executed=False,
                    error_code="mcp_server_unreachable",
                    args=pending.args,
                    output="MCP server had exited; request was never delivered.",
                    tool_definition_sha256=pending.tool_def_sha256,
                    endpoint_id=self._endpoint_id,
                    timestamp_utc=pending.dispatched_utc,
                )
            )

    def flush_abandoned_calls(self, exit_code: int) -> None:
        """Record `ok=False` receipts for in-flight calls if the MCP server exits early."""
        with self._lock:
            remaining = [p for q in self._pending.values() for p in q]
            self._pending.clear()
        for pending in remaining:
            self._writer.append(
                ToolReceipt(
                    call_id=pending.call_id,
                    tool=pending.tool,
                    ok=False,
                    executed=True,
                    error_code="mcp_server_eof",
                    args=pending.args,
                    output=f"MCP server exited (code {exit_code}) before responding.",
                    tool_definition_sha256=pending.tool_def_sha256,
                    endpoint_id=self._endpoint_id,
                    timestamp_utc=pending.dispatched_utc,
                )
            )

    def _build_receipt_from_response(
        self,
        pending: _PendingToolCall,
        response: Mapping[str, object],
    ) -> ToolReceipt:
        if "error" in response:
            err = response.get("error")
            code = -32000
            msg = "JSON-RPC error"
            if isinstance(err, Mapping):
                raw_code = err.get("code")
                if isinstance(raw_code, int) and not isinstance(raw_code, bool):
                    code = raw_code
                raw_msg = err.get("message")
                if isinstance(raw_msg, str):
                    msg = raw_msg
                if "data" in err and err["data"] is not None:
                    msg = f"{msg} ({_coerce_scalar(err['data'])})"
            executed = code not in _PRE_EXEC_JSONRPC_CODES
            return ToolReceipt(
                call_id=pending.call_id,
                tool=pending.tool,
                ok=False,
                executed=executed,
                error_code=f"jsonrpc_{code}",
                args=pending.args,
                output=f"JSON-RPC {code}: {msg}",
                tool_definition_sha256=pending.tool_def_sha256,
                endpoint_id=self._endpoint_id,
            )

        status, output_text, is_validation = _classify_mcp_result(
            response.get("result"), pending.tool
        )
        ok = status == "ok"
        any_probe_enabled = (
            self._probe_fs_root is not None
            or self._probe_git_repo is not None
            or self._probe_sqlite_path is not None
        )
        if status == "indeterminate":
            return ToolReceipt(
                call_id=pending.call_id,
                tool=pending.tool,
                ok=False,
                executed=True,
                error_code="mcp_tool_result_indeterminate",
                args=pending.args,
                output=output_text,
                tool_definition_sha256=pending.tool_def_sha256,
                endpoint_id=self._endpoint_id,
                evidence_tier="server_reported" if any_probe_enabled else "",
            )
        if ok:
            probe_result: tuple[bool | None, dict[str, Any]] | None = None
            if pending.fs_probe is not None:
                exp_op, target_path, before_snap = pending.fs_probe
                probe_result = _evaluate_fs_probe(
                    exp_op,
                    target_path,
                    before_snap,
                    settle_s=max(0.0, self._line_settle_deadline - time.monotonic()),
                    lagging=any(
                        target_path.is_relative_to(root) for root in self._probe_eventual_roots
                    ),
                )
            elif pending.git_probe is not None:
                repo_path, before_git = pending.git_probe
                probe_result = _evaluate_git_probe(repo_path, before_git)
            elif pending.sqlite_probe is not None:
                db_path, before_db = pending.sqlite_probe
                probe_result = _evaluate_sqlite_probe(db_path, before_db)

            if probe_result is not None:
                verified, obs = probe_result
                if verified is True:
                    return ToolReceipt(
                        call_id=pending.call_id,
                        tool=pending.tool,
                        ok=True,
                        executed=True,
                        error_code="",
                        args=pending.args,
                        output=output_text,
                        tool_definition_sha256=pending.tool_def_sha256,
                        endpoint_id=self._endpoint_id,
                        evidence_tier="independently_verified",
                        effect_observation=obs,
                    )
                if verified is None:
                    return ToolReceipt(
                        call_id=pending.call_id,
                        tool=pending.tool,
                        ok=True,
                        executed=True,
                        error_code="",
                        args=pending.args,
                        output=output_text,
                        tool_definition_sha256=pending.tool_def_sha256,
                        endpoint_id=self._endpoint_id,
                        evidence_tier="probe_unobservable",
                        effect_observation=obs,
                    )
                return ToolReceipt(
                    call_id=pending.call_id,
                    tool=pending.tool,
                    ok=False,
                    executed=True,
                    error_code="effect_probe_contradicted",
                    args=pending.args,
                    output=output_text,
                    tool_definition_sha256=pending.tool_def_sha256,
                    endpoint_id=self._endpoint_id,
                    evidence_tier="effect_contradicted",
                    effect_observation=obs,
                )
            return ToolReceipt(
                call_id=pending.call_id,
                tool=pending.tool,
                ok=True,
                executed=True,
                error_code="",
                args=pending.args,
                output=output_text,
                tool_definition_sha256=pending.tool_def_sha256,
                endpoint_id=self._endpoint_id,
                evidence_tier="server_reported" if any_probe_enabled else "",
            )
        return ToolReceipt(
            call_id=pending.call_id,
            tool=pending.tool,
            ok=False,
            executed=not is_validation,
            error_code="invalid_tool_arguments" if is_validation else "mcp_tool_error",
            args=pending.args,
            output=output_text,
            tool_definition_sha256=pending.tool_def_sha256,
            endpoint_id=self._endpoint_id,
            evidence_tier=(
                ("attempted" if is_validation else "server_reported") if any_probe_enabled else ""
            ),
        )


def run_mcp_stdio_proxy(
    server_cmd: Sequence[str],
    *,
    log_path: Path | str,
    key_file: Path | str | None = None,
    pubkey_out: Path | str | None = None,
    truncate_log: bool = False,
    include_aer1: bool = False,
    pin_tools: bool = False,
    strip_untrusted_annotations: bool = False,
    filter_web_results: bool = False,
    session_id: str | None = None,
    prev_log_path: Path | str | None = None,
    prev_pubkey_file: Path | str | None = None,
    probe_fs_root: Path | str | None = None,
    probe_git_repo: Path | str | None = None,
    probe_sqlite_path: Path | str | None = None,
    pin_file: Path | str | None = None,
    probe_settle_s: float = 0.0,
    probe_eventual_roots: Sequence[Path | str] = (),
    client_in: BinaryIO | None = None,
    client_out: BinaryIO | None = None,
) -> int:
    """Spawn `server_cmd` and proxy MCP stdio while logging Ed25519 `ToolReceipt`s."""
    if not server_cmd:
        raise ValueError("server_cmd must include at least the target executable.")

    signer = load_or_create_mcp_signer(key_file=key_file, pubkey_out=pubkey_out)
    writer = ReceiptLogWriter(
        log_path,
        signer,
        truncate=truncate_log,
        include_aer1=include_aer1,
        session_id=session_id,
        prev_log_path=prev_log_path,
        prev_pubkey_file=prev_pubkey_file,
    )
    proxy = McpStdioProxy(
        writer,
        pin_tools=pin_tools,
        strip_untrusted_annotations=strip_untrusted_annotations,
        filter_web_results=filter_web_results,
        endpoint_id=f"stdio:{Path(server_cmd[0]).name}",
        probe_fs_root=probe_fs_root,
        probe_git_repo=probe_git_repo,
        probe_sqlite_path=probe_sqlite_path,
        pin_file=pin_file,
        probe_settle_s=probe_settle_s,
        probe_eventual_roots=probe_eventual_roots,
    )

    child_env = _scrub_child_env(os.environ)

    in_stream = client_in if client_in is not None else sys.stdin.buffer
    out_stream = client_out if client_out is not None else sys.stdout.buffer
    out_lock = threading.Lock()

    proc = subprocess.Popen(
        list(server_cmd),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        env=child_env,
    )
    assert proc.stdin is not None  # noqa: S101
    assert proc.stdout is not None  # noqa: S101
    child_stdin = proc.stdin
    child_stdout = proc.stdout

    def _forward_stdin() -> None:
        try:
            while True:
                line = in_stream.readline()
                if not line:
                    break
                fwd_line, immediate_replies = proxy.process_client_line(line)
                if immediate_replies:
                    with out_lock:
                        for rep in immediate_replies:
                            out_stream.write(rep)
                        out_stream.flush()
                if fwd_line:
                    try:
                        child_stdin.write(fwd_line)
                        child_stdin.flush()
                    except (BrokenPipeError, OSError, ValueError):
                        proxy.abandon_undelivered_line(fwd_line)
                        raise
        except (BrokenPipeError, OSError, ValueError):
            pass
        finally:
            with contextlib.suppress(OSError, ValueError):
                child_stdin.close()

    pump = threading.Thread(target=_forward_stdin, name="mcp-proxy-stdin", daemon=True)
    pump.start()

    try:
        while True:
            line = child_stdout.readline()
            if not line:
                break
            out_line = proxy.process_server_line(line)
            with out_lock:
                out_stream.write(out_line)
                out_stream.flush()
    except (BrokenPipeError, OSError):
        pass
    finally:
        with contextlib.suppress(OSError, ValueError):
            child_stdout.close()

    rc = proc.wait()
    pump.join(timeout=0.5)
    proxy.flush_abandoned_calls(rc)
    return int(rc)
