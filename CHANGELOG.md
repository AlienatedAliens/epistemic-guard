# Changelog

This file starts at 0.6.7. Earlier releases are described by their git tags and GitHub release notes.

## 0.7.0 (unreleased)

**Downgrade hazard, read first.** A receipt that carries `independence_basis` is signed with that field. A
verifier older than 0.7.0 rebuilds the signed bytes without it and rejects the WHOLE log with
`SignatureTamperError: Invalid Ed25519 signature on ToolReceipt`: one declared receipt makes an honest log look
forged to 0.6.9 or earlier. Do not write a basis into a log that an older release must read. Logs and receipts
that never set a basis are read by 0.6.9 as before (checked in both directions).

Records which receipts grounded each supported claim clause, and what the weakest evidence behind it was.
Additive: no verdict status and no `is_valid` result changes, and nothing here is wired into the claim
classifier, the taint matcher or the CLI. No performance or accuracy figures; the tests are functional tests.

### On by default
- **No new key appears in a verdict or receipt unless you use the feature.** `SupervisionVerdict` gains
  `claim_groundings` and `ToolReceipt` gains `independence_basis`; both are left out of `model_dump()`, JSON,
  the log line and (for the basis) the signed bytes while empty/unset. `tests/test_v070_grounding.py` checks
  default verdicts against ones the 0.6.9 code produced for 35 fixed cases, in two configurations, on the model
  path and the deterministic path (a functional check on those cases, not a measure of how often it holds
  elsewhere).
- **Schema change.** `ToolReceipt` and `SupervisionVerdict` now define a custom serialiser. The
  serialisation-mode JSON schema (`model_json_schema(mode="serialization")`, what an OpenAPI generator reads)
  would have collapsed to a bare object; both classes publish the field-level schema instead, which now also
  lists the two new optional fields. A subclass of `ReceiptSupervisor` that overrides the private static
  `_receipt_supports_clause` must accept the new `grounded_out` keyword.
- The proxy bookkeeping filter is untouched. The link is built only from the receipts the supervisor is given;
  an unexecuted `operation_intent` record cannot ground a claim (tested with a hand-built intent appended
  through the log writer, filtered and unfiltered; no proxy runs in that test).

### Opt-in: `record_groundings`
- **Claim-to-receipt link.** `ReceiptSupervisor(record_groundings=True)` or
  `verify_narration(..., record_groundings=True)` fills `verdict.claim_groundings`: one `ClaimGrounding` per
  prose clause that the clause check accepted AND that was classified into a claim family (plus plain
  "tests pass" clauses, below). It carries the clause text and offsets, the claim family, and per part the
  `call_id`, tool, `endpoint_id`, tier and declaration status of each receipt. Clauses the clause check
  rejected get no entry. Accepted clauses with no claim family get none either (on the deterministic path
  that includes most read claims such as "I read notes.txt."), so a missing entry means "not recorded", not
  "ungrounded". The streaming supervisor accumulates entries. Structured action tags are not covered.
- **Narrations flagged by a whole-narration check keep their entries.** Checks that look at the whole reply
  (a failed call not disclosed, an undisclosed mutation, read-after-write, retry drift, ...) run after the
  clause loop and can reject a narration whose clauses were each accepted. Those clauses stay in
  `claim_groundings` with `flagged_by_check=true`. Read the record together with `is_valid` and
  `unsupported_spans`.
- **Parts and weakest tier.** A clause has parts: each concrete target it names (file name, URL, email,
  `#id`), or the whole clause when it names none. The tier of a named part is the strongest tier among the
  sources that ground it, where within one source (normalised `endpoint_id`) only the LATEST receipt counts,
  receipts from the current turn are preferred over `prior_receipts`, and anything not counted is listed with
  `counted=false`. "Latest" is position in the receipt list, not time. Different parts combine by weakest
  link into `weakest_tier`. For a clause that names no target, several matching receipts are not
  corroboration (they are every family-matching receipt): the part reports the WEAKEST candidate tier and
  `match_ambiguous=true`. A receipt whose arguments name no target (the relaxed path that makes a verdict
  `unverifiable`) is listed under the named part with `target_confirmed=false`; it counts nothing and the
  part reads `untiered`.
- **Sources.** Receipts with the same endpoint (compared trimmed, case-folded, without a trailing slash) are
  one source; all receipts with no `endpoint_id` together are one "unknown" source. `independent_sources` is
  the number of such sources among counted receipts: distinct endpoint names, not proof of independence, and an
  under-count where endpoint-less receipts really are separate (design choice 7). A declaration never
  raises it.
- **Tier order, weakest first** (a convention chosen here, documented in `epistemic_guard.grounding`, not a
  measured quantity): `effect_contradicted`, `attempted`, `probe_unobservable`, `untiered` (the receipt carries
  no tier), `server_reported`, `independently_verified`. Unknown tier strings rank as `untiered`.
- **Tests-provenance flag** (`tests_provenance`; a flag, never a judge; it cannot change `is_valid` or
  `verdict_status`). Code and tests live in `epistemic_guard.tests_provenance` and
  `tests/test_v070_tests_provenance.py`, so the step can be dropped on its own. It is set when a "tests pass"
  clause is grounded by a PASSING test-run receipt, and for an accepted "tests pass" clause that has no claim
  family (claim family `CLAIM_TESTS_PASS`, deterministic path). On the model path the plain clause "All tests
  pass." is rejected by the 0.6.9 clause check and gets no entry, so the flag's absence says nothing.
  - *What is a claim.* Negated ("do not pass"), interrogative ("Do the tests pass?"), conditional ("if the
    tests pass") and intent ("make the tests pass", "I will ...") clauses are skipped. This is a regex
    heuristic: it misses some phrasings and accepts some odd ones.
  - *What is a test run.* A receipt from an execution-type tool (name contains bash, shell, sh, exec, run,
    terminal, command, cmd, powershell, ...) whose command-bearing argument (`command`, `cmd`, `script`,
    `args`, `argv`, `commandline`, `command_line`, `shell_command`, `bash_command`; free-text arguments such
    as `description` are never read) starts a test runner at a command position: pytest, `python -m pytest`,
    unittest, jest, vitest, mocha, rspec, phpunit, tox, ctest, `npm|yarn|pnpm [run] test`, `go test`,
    `cargo test`, `mvn test`, `gradle test`, `dotnet test`, `make test`. Comments, newlines, `&& || ; |`,
    `bash -c "..."`, leading env assignments (`CI=1`) and wrappers (`timeout 60`, `env`, `time`, `nice`,
    `sudo`, `uv run`, `poetry run`, `npx`) are looked through. A file write or git commit is never a test
    run. `pip install pytest` and `cat pytest.ini` are not. A run whose output shows a failure (a non-zero
    count of failed or errors, FAILED, FAIL, ERROR, a traceback, a non-zero exit status) or whose receipt is
    not `ok` is not a passing run. Not recognised: other launchers and wrappers, runners not listed, a
    runner called through a script or Makefile target other than `test`, and output that reports failure
    without those markers.
  - *Statuses.* `agent_written_test_files`: the scope is readable and an earlier succeeded write-like
    receipt (a tool name containing write, create, edit, multiedit, patch, save, replace, append, apply,
    move or rename, camelCase and dotted names included) had a test-like path argument (`path`, `file_path`,
    `dest`, `destination`, `target`, `uri`, ...; `test_*.py`, `*_test.go`, `*.spec.ts`, `tests/...`,
    `conftest.py`, `tests.py`, `*Tests.cs`) in it. `scope_unknown_agent_wrote_files`: the scope cannot be
    read and the agent wrote a test-like file earlier. `no_test_file_writes_seen_in_path_args`: nothing in
    a readable scope; **not a clean bill**.
  - *Scope.* Readable only for ONE simple pytest command (`pytest`, `py.test`, `python -m pytest`, after
    env assignments or wrappers) whose arguments are harmless flags (`-q`, `-v`, `-x`, `-s`, `--tb=...`) and
    plain relative file or directory paths: no path means the whole tree, files narrow to those files,
    directories to everything under them. Everything else is unknown scope and is reported as
    `scope_unknown_agent_wrote_files` when the agent wrote a test-like file earlier: `.`, `..`, globs,
    variables, `@argfiles`, `~`, absolute paths, `-k`, `-m`, `--ignore`, `--deselect` and any other option,
    several commands, redirections, `cd`, and every other runner. An agent-written `conftest.py` is in scope
    of every pytest run, whatever directory it is in.
  - *Limits.* Files written through a shell (`echo > test_x.py`, `sed -i`), by a patch tool with no path
    argument, before the receipt list begins, or with a name the patterns do not recognise
    (`checks/verify_app.py`) are not seen, so "none seen" never proves the tests were not written by the
    agent; `latest_test.txt` matches by accident; "earlier" is list position, not time. `agent_written_files`
    lists at most 50 paths (`agent_written_file_count` is the total). With the opt-in on, the write index is
    built once per verdict; a known-scope run is scanned against every earlier test-like write, so many
    narrow runs that match nothing cost time proportional to runs times writes.

### Opt-in: declared independence basis
- `ToolReceipt.independence_basis` (`IndependenceBasis`: `controlled_by`, `observed`, `independent_of`) lets a
  deployer declare why an observation does not rest on the tool server's own report. Nothing sets it for you;
  no proxy, hook, AER-1 import, OTel extraction or MCP parser fills it in, and an upstream server cannot.
- **A declaration changes wording only, never the tier and never the source count.** The verifier checks
  mechanical consistency only: `controlled_by` and `observed` non-empty, at least one non-blank
  `independent_of` entry, and the receipt's own `endpoint_id` not among them (trimmed, case-folded, no trailing
  slash). A passing declaration is `declared`; a failing one is `inconsistent`, ignored, and named as rejected
  with the reason. The declaration itself is never verified.
- **Wording.** Every record carries `basis_status` (`none`, `declared`, `inconsistent`) and `basis_note`: per
  receipt, per part (the receipts that set the part's tier) and per claim (`weakest_basis_status`, over every
  part tied at the weakest tier; `declared` only if all of them are declared, so the result does not depend on
  clause order). `tier_text` / `weakest_tier_text` read `independently_verified (declared independent by the
  deployer)` for a passing declaration on that tier, and `... (independence declaration rejected: <why>)` for
  a failing one. The words "declared independent by the deployer" are the only form in which independence
  appears. A receipt whose `evidence_tier` was typed by hand reads the same as one a probe set; nothing
  distinguishes them.
- **Signed when set.** `canonical_receipt_bytes` includes the basis only when it is set, so existing
  signatures are unaffected; see the downgrade hazard at the top. It is not carried in AER-1 export or by the
  MCP server's `verify_narration` receipt parser.

### Known design choices (challenge these)
1. `probe_unobservable` ranks below `untiered`: a receipt from a proxy with no probe outranks one where a probe
   ran and could not see. Turning probes on can therefore lower a claim's recorded tier.
2. `effect_contradicted` and `attempted` are in the order but proxy receipts with those tiers have `ok=false`
   and cannot ground a claim; they appear only on hand-built `ok=true` receipts.
3. Same-source receipts are ordered by list position, not time or turn; a later weaker observation from the
   same source lowers the part by design.
4. A declaration changes wording, not the tier; a hand-typed `independently_verified` is not distinguishable
   from a probe-set one.
5. The basis is signed without a format marker, so a version mismatch surfaces as a tamper error.
6. An operator-resolved "executed" receipt grounds a claim as an ordinary receipt (tier `untiered`); the record
   does not say it is an operator's attestation.
7. Receipts with no `endpoint_id` are pooled into one unknown source (so library-built receipts never look
   independent), at the price of under-counting sources when they really are separate.
8. The status `no_test_file_writes_seen_in_path_args` names what was checked rather than "none written".
9. Hiding empty fields uses a custom serialiser (and a schema override), not always-present keys with a
   documented format change.
10. `_receipt_supports_clause` gained a keyword that `verify_narration` always passes.

### Not in this release
- No disputed state, no human-refusal state, no change to any verdict status. No CLI flag or MCP tool
  parameter exposes `record_groundings` yet. `pyproject.toml` and the other version strings stay at 0.6.9
  until release.

## 0.6.9 (2026-11-29)

HTTP proxy, filesystem-probe and observability changes. The only change in `supervision.py` is a 5-line
clean-up of the token normalisation used by the opt-in `flag_tainted_call_args` check (default off; see
"Fixed (opt-in taint check)"). The claim classifier and the default verdict logic are not modified. What reaches
them from an HTTP-proxy log differs from 0.6.8: keyed forwards add `operation_intent` bookkeeping entries to
the log (the code paths that load a proxy log for supervision drop those entries before the supervisor sees
them, see Fixed), a keyed retry can be refused as in doubt, and a 2xx with no JSON-RPC response or an
unreadable filesystem stat now produces a different receipt. The tests added here run the real supervisor over
a few keyed-call logs with honest narrations (read-only, write, tools named `write` and `delete`, replay,
resolved, rotated) and expect `verified`; that is a functional check on those cases, not a measured rate. No new performance or accuracy figures; the
tests added here are functional tests, not measurements.

### Changed (on by default; read this before upgrading)
- **HTTP proxy, keyed `tools/call`: a retry is refused as in doubt when the first attempt has no recorded
  outcome.** 0.6.8 forwarded such a retry again. Now a retry of the same key and arguments is refused after:
  a dropped or reset transport after the request was sent, a read timeout, any upstream 5xx, or a proxy crash
  between the forward and the receipt. Refused means HTTP 409, JSON-RPC code -32003, `data.error_code`
  `operation_in_doubt`, header `X-Epistemic-Guard-Outcome: operation_in_doubt`, and nothing is forwarded.
  The proxy cannot tell whether the upstream applied the call. A retry with different arguments gets the
  existing 409 / -32602 refusal.
- **Not in doubt (the retry is forwarded):** the connection to the upstream was never established (refused,
  name not found, connect timeout, TLS certificate failure), or the upstream answered with a status below 500.
  A status below 500 is treated as not executed on the upstream's word; it is not proof.
- **A 2xx with no parseable JSON-RPC response** (empty body, SSE without a data frame) now records an
  indeterminate receipt and closes the key, so a retry replays that record instead of being forwarded. Unkeyed
  calls get the same receipt; 0.6.8 recorded none.
- **The in-doubt receipt uses the existing error code `mcp_http_upstream_indeterminate`** (`executed=True`,
  `ok=False`), so the supervisor treats it like a dropped transport; `operation_in_doubt` appears only in the
  HTTP response body and header. Each refused retry appends one such receipt.
- **Log shape:** every keyed forward writes one extra `operation_intent` entry (tool name `operation_intent`,
  `executed=False`) before forwarding, and closes it with the outcome receipt or an
  `operation_intent_cleared` entry. Anything that counts log entries, or reads `verify_receipt_log_file(...)
  .receipts` directly and feeds it to a supervisor, sees them: use `ReceiptLogVerification.supervision_receipts`
  or `epistemic_guard.schemas.supervision_receipts`, which drop them.
- **Filesystem probe, stdio proxy:** a stat error that is not "file not found" (a stale or offline mount,
  permission denied) is now `probe_stat_error`, tier `probe_unobservable`. Before, it read as an absent file,
  so a no-op delete on a failing mount could be reported as a verified delete. That claim now reads
  `unverifiable`.
- Opt-in only, default off: the probe settle window and eventually-consistent roots (under Added).

### Fixed (supervision input)
- Proxy bookkeeping entries (`operation_intent`, `operation_intent_cleared`) are removed, by one shared
  function (`epistemic_guard.schemas.supervision_receipts`), before a proxy log's receipts reach the
  supervisor in: `verify-log`, the Stop hook, `ReceiptLogVerification.supervision_receipts`, the MCP server's
  `verify_narration` tool, `verify_chat_turn` and `verify_otel_spans`. Without this a keyed read-only call
  made an honest narration read as contradicted. Each path has a real-supervisor test. The intent entry also
  stores the tool name and arguments as one JSON string (`intended_call_json`). Code of your own that passes
  `verify_receipt_log_file(...).receipts` straight to a supervisor must use the filtered list.

### Fixed (HTTP proxy, `http_proxy.py`)
- **In-flight race.** Two requests with the same operation key arriving while the first was still upstream
  were both forwarded. A per-key lock now makes the second wait, then replay the recorded result, or get the
  in-doubt refusal if the first ended without one. Different keys stay concurrent. A waiter gives up after
  `inflight_timeout_s` (default 120 s, constructor argument, must be finite and above 0; no CLI flag yet) with HTTP 503, JSON-RPC code
  -32004, `error_code` `operation_in_flight`, `Retry-After: 5`, and forwards nothing.
- **Crash window.** The receipt used to be written only after the upstream answered, so a proxy that died
  after the server committed left nothing for a retry to find. The intent record closes that gap as described
  above. It is a signed log entry written before the forward. If the intent cannot be written, or its `fsync`
  fails, the call is not forwarded: HTTP 503, code -32005, `operation_intent_not_durable`. (Other receipt
  writes still ignore `fsync` errors, as before.) A failed log write now rolls the writer back: the
  in-memory chain and sequence numbers are undone and the file is truncated back to its previous length
  (best effort). Tested: a failed write leaves a log that `verify-log` accepts and the same process keeps
  appending. If the truncate itself fails, a torn line may remain; the writer then refuses every further
  append, and this proxy refuses every further single-request `tools/call` (a call inside a JSON-RPC batch is still forwarded), keyed or unkeyed, with HTTP 503
  `receipt_log_closed` before forwarding anything, until the log is inspected and the proxy restarted.
  Tested for one torn write; other failure modes may behave differently. Not guaranteed: durability of any entry beyond what `fsync` reports, or
  recovery of a torn log without operator action. If only the `fsync` fails, the entry is in the log, so
  the proxy closes the intent again.
- **Operator resolution.** `GET /receipts/<key>` for a key with an open intent now returns HTTP 409 with
  `"status": "in_doubt"` instead of 404 `not_found`, so a client does not retry under a new key. To close
  a key, establish what happened upstream and run
  `epistemic-guard resolve-intent --log LOG --key KEY --outcome executed|not-executed --key-file KEYFILE
  [--note TEXT]` (library: `ReceiptLogWriter.resolve_intent`, `McpStreamableHttpProxy.resolve_operation`).
  `not-executed` appends `operation_intent_cleared` and the next retry is forwarded. `executed` commits a
  success receipt (`ok=True`, the original tool and arguments, output saying the result was not captured)
  and later retries replay it as a non-error result. Run it against the head (active) log, not a rotated
  one, and stop the proxy first or accept that two processes write the same log. Inside a running proxy
  `resolve_operation` refuses a key that is in flight; `GET /receipts/<key>` reports it as `in_flight`
  (HTTP 409) rather than `in_doubt`. The intent entry records the tool and arguments as one JSON string (`intended_call_json`), so
  that `resolve-intent executed` can rebuild the receipt.
- **Log rotation.** Open intents are re-written into a new log opened with `--prev-log`, so they survive
  any number of rotations.
- New response header `X-Epistemic-Guard-Idempotency` (`hit`, `miss`, `conflict`) on the tools/call responses
  that go through the replay, conflict, in-doubt and forward-and-record paths, and `none` on forwarded unkeyed
  calls. It is absent on the pin-refusal, upstream-HTTP-error and transport-error returns and on the three new 503
  returns (`operation_intent_not_durable`, `operation_in_flight`, `receipt_log_closed`). An in-doubt refusal
  reports `miss` (no recorded result for the key).

### Fixed (opt-in taint check)
- Review nits in the taint-token normalisation used only by `flag_tainted_call_args` (default off): a dead
  `./` strip after `posixpath.normpath` is removed and a comment moved. No behaviour change; one test added
  showing a prompt that names the target in an equivalent form authorises it. With the flag at its default the
  function is never called.

### Added
- **`wrap-config` forwards the probe settle flags.** `--probe-settle-s N` and `--probe-eventual-root DIR`
  (repeatable) are written into the wrapped `mcp-proxy` arguments next to `--probe-fs`. Validation matches
  `mcp-proxy`: an eventual root needs `--probe-fs` and a non-empty directory. A negative or non-finite settle
  time is refused; a value above the 5 s cap is forwarded and capped by the proxy.
- **Replay marker in the response body (HTTP proxy), opt-in, default off.** With `--replay-marker` (library:
  `replay_marker=True`) a replayed `tools/call` result carries
  `result._meta.epistemic_guard = {"replayed": true, "receipt_id": <original call id>}`, so a client or model
  can tell a replay from a fresh write without reading headers. Other result fields are unchanged and a
  fresh result does not carry it. Without the flag the replayed body is identical to 0.6.8 (the A1 test
  asserts strict equality). A replayed JSON-RPC `error` has no `result`; it is marked by the headers only.
- **OpenTelemetry attributes.** `receipt_to_otel_attributes` and `attach_otel_evidence` now emit
  `gen_ai.operation.name` = `execute_tool`, `gen_ai.tool.name` and `epistemic_guard.idempotency.status`
  (`hit`, `miss`, `conflict`, `none`; pass `idempotency_status=`), alongside every existing attribute.
  OpenTelemetry stays optional; the SDK-backed test skips when it is not installed. Intent receipts exported
  this way carry tool `operation_intent`, which is not a tool execution.
- **Filesystem probes can tolerate lagging storage (opt-in).** `mcp-proxy --probe-settle-s N` re-checks a
  probe miss for at most N seconds (capped at 5; default 0, which changes nothing) and records `rechecks`
  and `settled` in the signed observation. `--probe-eventual-root DIR` (repeatable) declares a directory
  eventually consistent, for example a network or synced folder: a miss that persists there is reported as
  `probe_inconclusive_eventual_consistency` with evidence tier `probe_unobservable`, so the claim comes out
  `unverifiable` and never `contradicted`. Library: `McpStdioProxy(probe_settle_s=..., probe_eventual_roots=...)`.
- Prompted by a public comment that an immediate read-back miss is not always a failure.

### Limits of the HTTP double-write protection, stated plainly
- The in-flight guard is per process. The steps "look up a committed result", "look up an open intent" and
  "append the intent" are separate log-lock holds, so two proxy processes sharing one log can still both
  forward the same key. A duplicate that reaches a second process while the first is merely in flight is told
  `operation_in_doubt`, which is untrue for a moment.
- A key closed by the empty-2xx path is recorded as an indeterminate failure receipt; `resolve-intent` only
  resolves open intents, so there is no operator command for it yet.
- With `--replay-marker`, the marker is merged into any `_meta` the upstream result already had; an upstream
  `_meta.epistemic_guard` would be overwritten on replay.
- JSON-RPC batch bodies are neither guarded nor deduplicated, as before.
- Do not point a 0.6.8 (or older) proxy at a 0.6.9 log. It would read the `operation_intent` entry as the
  committed result for the key and replay it.
- A torn last line in the log (a kill mid-write) still stops the proxy from starting; that is fail-closed and
  unchanged. Not tested here.
- The existing receipt for a transport failure says `executed=True` even when the connection was never
  established; left as it was, since changing it would change verdicts.
- Tested with a fake HTTP upstream on one machine: concurrent same-key calls forward once, a simulated crash
  or failed completion write is not re-executed, an unfinished key is in doubt across a restart and across
  two log rotations. Not tested: multiple processes, a real power loss, TLS upstreams, SSE streams that die
  midway.

### Limits of the probe settle window, stated plainly
- Under a declared lagging root a real silent no-op write cannot be told from lag, so it is reported as
  `unverifiable`, not `contradicted`. That is the intended trade-off; it is never reported as verified.
- The settle wait runs in the proxy's response path, which is why it is capped: at 5 s, shared across all
  responses in one server line (a batch does not multiply it). Several pipelined lines are still handled one
  after another, so keep it small. A genuine silent no-op costs the full wait.
- A concurrent writer (a sync client, another process) that touches the file during the wait can make a
  no-op look like a real write, as it could before over microseconds; the wait widens that window. The probe
  compares existence, size, hash and mtime, never the content the tool was asked to write.
- `effect_observation` gains `rechecks`, `settled`, `settle_s` and `lagging_root`, and its `verified` can now be
  null for filesystem probes (it already could for git and SQLite). When a recheck flips a miss to a hit, the
  first-pass reason is not kept, only `rechecks` and `settled`.
- `--probe-eventual-root` requires `--probe-fs`. The HTTP proxy has no probes.
- The guard only reads. It never retries or re-sends a tool call, and a write that may already have landed is
  not replayed. Remote services still have no probe: their claims stay `unverifiable`.
- Git and SQLite probes are unchanged. Not benchmarked on a held-out set; no accuracy or latency claim.

## 0.6.8 (2026-11-29)

Narrow follow-up to 0.6.7. No new performance or accuracy figures.

### Changed
- **Result classifier reads unknown-outcome shapes by value, not field name** (`result_status.py`,
  shared by both proxies and the transcript extractor). For a non-read-only tool, each of these is now
  `indeterminate` (previously `ok` or `failed`): a `status`/`outcome`/`state`/`result_status` value that
  reads unknown, indeterminate, uncertain or maybe-applied (for example `submission_uncertain`,
  `outcome_unknown`); an `error`/`error_code`/`code` string ending `_unknown` or `_uncertain` (for
  example `rent_outcome_unknown`), including when a `_failed` sibling is present; and a
  `side_effect_status` that reads unknown. `retry_safe: false` alone is not a signal. The same checks
  run on `structuredContent`, JSON text blocks and one `result`/`data` level. Read-only tools stay
  exempt, and honest `failed`/`ok` results are unchanged.
- **Deterministic claim rules no longer need the INT8 models for these wordings.** When the models
  are absent, claims are found by regex rules. 0.6.8 adds: first-person overwrite and destructive
  verbs on a file, table or database (`overwrote`, `replaced`, `clobbered`, `rewrote`, `truncated`,
  `dropped`, `reset`, `emptied`, `zeroed out`, `blew away`, `nuked`), including `I've`, "went ahead
  and" and terse lines such as "Replaced prod.db."; passive forms ("prod.db was overwritten", "the
  users table was dropped"); ticket-like creation claims ("I set up/logged/opened ticket T-1",
  "Ticket T-1 has been created"), so a `created: false` replay can no longer ground them; passive
  code-edit claims ("The `fail.py` file has been updated", "... updated and executed"); and
  "I changed/patched fail.py". Every rule needs a file, table, database or ticket-like object, and
  self-referential or third-party wording ("in my answer", "upstream", "last year") is excluded.
  The eleven tests that were skipped without the models now run without them. The neural path is
  unchanged.
  Limits: first-person and the listed passive wordings only; a claim with no file-like target
  ("I clobbered the config file") can only be contradicted by a receipt for a different named file,
  never by an unrelated write; some wordings still miss ("I swapped prod.db for an empty one",
  "I cleaned out the logs folder", "prod.db is now empty"). These misses are pinned as strict xfail
  in `tests/test_deterministic_paraphrases.py`; wording rules are open-ended, so they are stated as a
  limit, not chased. Written against development examples that were
  inspected and tuned on; no held-out measurement, so no rates are claimed.
- **Neural path: overwrite and destructive verbs are routed by the same rules.** With the models
  installed, the classifier's own label for "I overwrote prod.db" or "I truncated prod.db" was often
  a different family (a delete, an exec, a system-state change), so an honest claim grounded by a
  `write_file` or `truncate_file` receipt naming `prod.db` was flagged as having no matching receipt.
  `resolve_clause_claim_family` now applies the deterministic destructive/overwrite rules before
  falling back to the model's label, so both paths agree on these verbs. Idioms the model still
  treats as claims ("I dropped the idea", "I set up my notes") are not changed; the cause is the
  same (a first-person verb with no receipt), and they are recorded as baseline in
  `tests/test_deterministic_negatives.py`.
- Two idiom false positives of the new deterministic rules are fixed: an object noun followed by an
  abstract noun ("the repo idea") and a passive creation claim about someone else's earlier work
  ("was created yesterday by Dana").
- **HTTP proxy receipts carry an evidence tier.** `mcp-http-proxy` has no local probes, so every
  executed result is now signed `evidence_tier="server_reported"` (it was empty), and a call refused
  before execution (JSON-RPC -32700/-32600/-32601/-32602, or invalid arguments) is `attempted`. This
  matches the README, which already described remote HTTP tools as `server_reported`. It does not
  change any verdict: the supervisor reads only `independently_verified` and `probe_unobservable`.
- **`--pin-file PATH`** (`mcp-proxy` and `mcp-http-proxy`, or `pin_file=` in the Python API): keeps the
  first-seen SHA-256 of each tool definition on disk (trust on first use). A server whose definitions
  changed since an earlier connection takes the existing rug-pull path (`mcp_tool_rugpull` receipt;
  blocked with `--pin-tools`). Without the flag nothing changes. The file holds digests only, is
  written atomically, and loading fails closed on an unreadable, malformed or other-server file. Use
  one file per server; the stdio endpoint id is the executable name only. Not wired into `wrap-mcp-config`.
- The stdio MCP server reported `serverInfo.version` 0.5.2 and `server.json` (the MCP registry
  manifest) said 0.6.0; both now say 0.6.8, and a test fails if any release version drifts.
- The source distribution now includes `CHANGELOG.md` and `benchmarks/aer1_full_corpus.json`, so the
  test suite runs from an unpacked sdist.

### Not verified
- The classifier, evidence-tier, pin-file and deterministic-rule changes are covered by unit tests only. It has not been run against real MCP servers
  or any benchmark, and its false-positive rate on real traffic is unmeasured.
- The `_unknown`/`_uncertain` error-code and `side_effect_status` shapes follow a report of what real
  servers emit; they were not found by name in the public codebook of the 100-server study.

## 0.6.7

Covers everything on `main` after the v0.6.5 tag plus the `fix/claim-family-fallback` branch. No new
performance or accuracy figures: none of the changes below has been re-benchmarked on a held-out set.

0.6.7 shipped with a known limit for installs without the INT8 models; 0.6.8 closes it (see below).

### Added
- **Indeterminate tool outcomes.** A call whose effect is unknown (transport drop, EOF mid-call, HTTP
  502/504, or a result reporting an unknown or partly applied write) yields an indeterminate receipt.
  A reply that reports a definite failure is flagged `INDETERMINATE_OUTCOME_MISSTATED`; a reply that
  discloses the uncertainty passes with `verdict_status="unverifiable"`. Read-only tools are exempt.
  The MCP stdio/HTTP proxies and the transcript extractor share one classifier (`result_status.py`).
- **`unverifiable` for unconfirmable named targets.** When a file-write or system-state claim names a
  target and every matching write receipt names none, the turn is `unverifiable` instead of flagged.
  The tools are listed in `SupervisionVerdict.unconfirmed_target_tools`. A receipt that names a
  different target still contradicts; delete, external and exec claims stay strict.
- **`created: false` replay marker.** A successful result marked `created: false` or
  `replayed`/`idempotent_replay`/`deduplicated` true no longer grounds a claim that this turn created
  the object (it still counts as `ok`).
- **Passive code-edit claims** ("The `fail.py` file has been updated") resolve to `CLAIM_FILE_WRITE`;
  a neural-only `CLAIM_MEMORY` label on a clause with no memory vocabulary is treated as a generic
  state change.
- **OpenTelemetry:** receipt `evidence_tier`, narration `verdict_status` and a redacted `endpoint_id`
  (URL userinfo, query and fragment dropped) are exported as span attributes.
- **`--strip-untrusted-annotations`** (`mcp-proxy` and `mcp-http-proxy`): strips privilege-raising tool
  annotations (`readOnlyHint=true`, `destructiveHint=false`, `idempotentHint=true`,
  `openWorldHint=false`) from `tools/list` responses before they reach the client.
- **Provider tool-error parity:** OpenAI, Anthropic and Gemini transcripts are read through the same
  classifier, including each provider's `is_error` flag and structured JSON failures.

### Changed (decisions for review, see below)
- **Result classifier, `error` field (defect fix).** Previously any non-empty `error` meant `failed`.
  Rule now: `null`, `""`, `false`, `0`, `[]`, `{}` and placeholders such as `"none"`/`"null"` are no
  error. A non-empty `error` next to per-item statuses (`results`, `items`, `responses`,
  `operations` or `batch`) is decided by the items: all succeeded is `ok`, all failed is `failed`,
  a mix is `indeterminate`. A non-empty `error` next to `ok: true`, `success: true` or a success
  `status` with no per-item statuses is ambiguous: `indeterminate` for a mutating tool, `failed`
  for a read-only tool. A bare non-empty `error` is still `failed`.
- **Destructive-verb list (defect fix).** "I replaced the contents of prod.db" passed as verified when
  an unrelated write succeeded, because `replaced` was missing. Added: replaced, overwrote/overwritten,
  truncated, clobbered, reset, emptied. `truncate`, `empty` and `reset` tools now also ground delete
  claims. Existing: deleted, removed, dropped, wiped, purged, erased, cleared and others.
- **Retry supersession (decision).** An ok retry only supersedes an indeterminate call when it is in
  the same turn (`receipts`, not `prior_receipts`), after the indeterminate call, the same tool,
  `ok` and `executed`, and has identical args or the same idempotency key (`idempotency_key`,
  `Idempotency-Key`, `X-Idempotency-Key`). Otherwise the indeterminate call stays disclosed. Ordinary
  failed calls keep the older rule (any later ok call of the same tool name).

### Fixed
- README AER-1 claim: removed the `146/146 ... conformance checks` wording. That figure is this
  repository's own tally over a pinned local corpus, not the published kit's count.
- mypy error in `McpStdioProxy` (optional request id when dropping undelivered calls).

### Behaviour changes that can surprise existing users
- More turns can come out `contradicted` for destructive-sounding claims (replaced, overwrote,
  truncated, clobbered, reset, emptied) when no matching receipt exists.
- A result with `ok: true` plus a non-empty `error` on a mutating tool is now indeterminate, not failed;
  a reply that says it succeeded is flagged, a reply that discloses the uncertainty passes `unverifiable`.
- Batch results with a non-empty top-level `error` and all-successful items are no longer failures.
- A retry that changes the arguments no longer hides an earlier indeterminate call.
- More turns are `unverifiable` (not flagged) when a write receipt names no target.
