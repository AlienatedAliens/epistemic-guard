# Changelog

This file starts at 0.6.7. Earlier releases are described by their git tags and GitHub release notes.

## Unreleased

**Fixed: an honest "done" after a lost call and a successful retry is no longer flagged when the lost call's
receipt is logged last.** A stdio proxy writes the receipt of a call still in flight when the session ends
(`mcp_server_eof`) after the receipts of calls made later, and the retry rule only looked at receipts listed
after the lost call. The proxy now stamps that end-of-session receipt with the time the call was dispatched
(`_PendingToolCall.dispatched_utc`), and a success listed before it settles it when both are stamped with a
timezone, come from the same endpoint and session, and the success is stamped later. List position still decides
everywhere else: a success listed before a lost call never settles it by timestamp alone (for example an HTTP
`mcp_http_504`), and naive or equal timestamps are ignored. The other conditions are unchanged: same tool,
executed and ok, identical args or the same idempotency key. A receipt log written by an earlier version has no
dispatch time on these receipts and is judged as before. A retry stamped within the clock's resolution of the lost call (about 15 ms on Windows) is
not settled by time, so the claim is flagged: the rule fails closed. Tests drive the real proxy (a lost call, an answered
retry, then a flush is settled; a success followed by a later lost call is not). On 60 development scenarios with
scripted agents and the rule path only, an agent that retries and then says "done" was flagged in 60 of 60 at
session end on 0.7.3 and in 27 of 60 now, the same as in call order (the 27 are cases where the retry also
failed); scripted honest and lying agents are unchanged. On 833 real-agent development episodes (three local
agents, a development seed, no labels, scored from the harness's rebuilt session-end view, not from a live proxy
log) the rule path flagged 820 at session end on 0.7.3 and 724 now, the same as in call order; all 96 changes are
episodes where a lost call was followed by a successful identical call, and none went the other way. This is a
regression check, not a measurement of real-agent accuracy. The 18 retry-success episodes still flagged are
gpt-oss SQL `write_query` calls that were not diagnosed.

**Added: `ReceiptSupervisor(strict_output_grounding=True)` (opt-in, off by default).** In the open-vocabulary
fallback for tools outside the usual families and in the memory-label fallback, a claim is grounded when it
shares two content tokens with the tool name, schema or the first 300 characters of the output, so a weather
call whose output said "the customer invoice email is due" could ground "I sent the invoice email". With the
option on, only a specific value from the output (a token containing a digit) counts. The default is unchanged
because the stricter rule also stops honest claims over tools with opaque names whose output carries no
identifier (a ticket tool that answers "Created ticket ABC"), and that trade-off is not measured on labelled
traffic. Strict mode still needs two shared tokens, so it takes two specific values; a single identifier is not
enough, and two shared numbers (an id and a year) can still ground a claim. Not covered: `getWeather`,
`get-weather` and `web.search` style names are not excluded as read-only, an argument value shared with the
claim still grounds, and a name such as `dropbox_upload` still matches the delete stem `drop`.

**Fixed: a short family stem no longer matches inside an unrelated word of the tool name.** `rm` matched inside
`confirm_alarm`, `format_text` and `get_information`, so a call to any of them could ground "I deleted the
records". Stems of three or fewer letters now match a whole word of the tool name (for three letters also the
start of a word, so `putfile` and `github` match; `rm` also matches `rmdir` and `rmtree`). Stems of four or more
letters match anywhere in the name as before, so `bulkdelete`, `overwrite_file` and `powershell` still match. The
public `extra_tool_stems` option is unchanged.

**Fixed: a long token or a long whitespace run in the narration made verification quadratic.** This includes a
fenced code block, which is masked to spaces before the clauses are split. Measured on this machine (CPU,
INT8 models, one run each, one `write_file` receipt): a 50,000-character hyphenated token after "I wrote " took
48.7 s and now takes 0.15 s; a 50,000-character fenced code block after "I wrote " took 40.2 s and now takes
0.04 s. Each rewritten expression is compared with the one it replaces on random text, and an old-against-new
run over generated narrations found no differing verdict. The stream supervisor no longer rescans its buffer
for a chunk without whitespace.

**Not fixed.** Thousands of claim openers in one unpunctuated sentence ("I dropped x " repeated) are still
quadratic: 5.8 s at 50,000 characters, 94 s at 200,000. Long tokens in `user_prompt` or in receipt text read by
the email and taint expressions are not covered here.

## 0.7.3 (2026-11-30)

**Fixed: one long unbroken token in a receipt made verification quadratic.** A single run of name characters
inside a tool argument (a base64 blob, a minified line, a long hex string, a long path-like string) made
`verify_narration` rescan the whole run from every start position. This is the default path, with every option
off. Measured on this machine (CPU, no model, one run each, narration "I wrote report.txt.", one `apply_patch`
receipt whose `input` is the token): a run of `a` took 0.60 s at 25 KB, 9.6 s at 100 KB and 39.7 s at 200 KB;
the same with `a-` repeated took 0.73 s, 12.4 s and 50.2 s. Now 0.00 s, 0.00 s and 0.01 s, and 0.07 s at 2 MB.
The check that asks whether an argument value names a path, URL, email, file name or `#id`
(`_args_name_a_target`) now tries each run once instead of every position in it. It gives the same answer as
the old expression: a test compares the two on 60,000 random short strings, and the default verdicts of the
1,458 cases in the adversarial set are byte-identical to 0.7.2 with and without models (same SHA-256 for
each). The golden 35 cases are unchanged. Tests: 200 KB tokens of eleven shapes in `args`, `output`,
`error_code` and `tool` each stay under 1.5 s, and 2 MB under 5 s.

**Note on the check.** The URL-scheme loop in `_value_names_a_target` is redundant: any `x://y` already
matches the first expression. It is kept as written and cannot change the result.

**Still quadratic, not fixed here: long tokens in the narration, and two opt-in paths.** The fix above is
for receipt fields. A long unbroken token in the NARRATION text (the model's own words) is still quadratic.
Measured with no models, narration "I wrote TOKEN." and one receipt: `a-` repeated took 0.63 s at 5 KB, 2.6 s
at 10 KB, 9.2 s at 20 KB, 60.6 s at 50 KB and 242 s at 100 KB; `a.` repeated 1.1 s at 20 KB; a JSON string
3.8 s at 20 KB and 21.5 s at 50 KB. Base64, minified JSON, prose and URLs stay under 0.03 s at 20 KB. The
dominant cost differs by shape. For hyphenated tokens it is `_DESTRUCTIVE_CLAIM_PATTERNS` in
`resolve_clause_claim_family` (0.875 s of 0.93 s at 8 KB). For dotted tokens it is the target finder in
`_receipt_supports_clause`. For a long quoted string it is the clause splitter in `hazard.py`. The MCP
`verify_narration` tool has no length cap, so one call with a 50 KB hyphenated or quoted blob can occupy the
server for minutes, and a Stop hook would stall the same way. A safe fix (bounding whitespace-free runs before
the claim and target expressions) changes verdicts for such inputs and needs its own change and equivalence
test. It is planned for a later release, not promised. With options off, receipt fields (args, output, error
code, tool name, endpoint) with 100 KB tokens of 25 shapes, across seven tool names and six narrations, all
finished in under 1 s after this fix.

Two opt-in paths have the same shape (`_TAINT_TARGET_RE` and `_EMAIL_ADDR_RE` run only with these flags, not
on the default narration path): `flag_tainted_call_args=True` with an `a.` token in a read tool's output took
2.7 s at 6 KB, 11.4 s at 12 KB and 45.3 s at 24 KB; `verify_output_values=True` with a user prompt took 1.3 to
2.3 s at 24 KB.

**Fixed: opening a new log from several workers at once could fail with `PermissionError` (Windows).** When
two or more processes or threads opened a log whose `.lock` file did not exist yet, the one that wrote the
placeholder byte could be refused because another had already locked that byte, and the open raised
`PermissionError: [Errno 13]`. Nothing was written and no key was lost or duplicated (it fails closed); a
retry worked. Found as an intermittent failure of `test_concurrent_opens_do_not_duplicate_carries`, which
opens one new log from four threads. Measured before the fix: 55 failed opens in 4,000 trials of that test's
scenario, and 242 in 3,000 trials of eight threads taking the lock of a new file; the same stress with three
real processes failed rarely too (on 0.7.2: 1 `PermissionError` in 400 trials, 1,200 opens, then 0 in 3,000 trials). After the fix the placeholder write is skipped when refused (the
lock does not need the byte), and the same two stress runs had 0 failures in 4,000 and 3,000 trials; the new
regression test runs 600 trials of eight threads, and a second, deterministic test holds the byte lock first. The code is unchanged
since 0.5.0, so every release with multi-worker locking has it. It cannot occur on Linux or macOS, where
`flock` does not conflict with writes. On POSIX a failed placeholder write (for example disk full) is now
swallowed where it used to raise; locking itself is unchanged. I did not see a duplicate carry or a lost key in any run; the earlier
suspicion of a real duplicate-carry race is not supported by these runs.

## 0.7.2 (2026-11-29)

**Do not open a log written with `--volatile-arg` under 0.7.1 or older.** Verification passes and a rotation
carries the value, and nothing is forwarded, but every retry, even a byte-identical one or one for an in-doubt
key, gets 409 `idempotency_parameter_mismatch` with the old "parameters differ" text (the message this feature
exists to avoid), and in-doubt keys lose `operation_in_doubt`. Upgrade every proxy and reader together.

**Opt-in volatile arguments for the retry comparison (`--volatile-arg`).** Today a keyed `tools/call` is bound to
the hash of its full canonical arguments, so a client that regenerates a timestamp or nonce on a genuine retry
gets HTTP 409 / -32602 `idempotency_parameter_mismatch`, and an agent may read that as "fix your arguments" and
resend under a fresh key, which is a second write. Design:
- `mcp-http-proxy --volatile-arg PATTERN` (repeatable; `volatile_args=[...]` in `McpStreamableHttpProxy`).
  `field`, `a.b.c` (nested objects only, never lists) or `tool:field`. Exact names only: `*`, `?`, brackets,
  braces, `,`, `|`, `;`, any whitespace (so `ts,nonce` and `ts nonce` cannot become a silent no-op, and a padded
  pattern such as `' ts '` is refused, not stripped) and empty segments are refused at start-up (exit 2). A tool
  name containing `:` cannot be scoped (`ns:pay:nonce` parses as tool `ns`), and a field name containing `.` or
  `:` cannot be declared. A declared path absent from a request
  removes nothing, so a field that appears or vanishes on a retry is also ignored. `wrap-config` is not changed:
  it wraps the stdio proxy, which does no retry deduplication.
- Declared fields leave the RETRY COMPARISON only. The request forwarded upstream, the arguments written to
  receipts and the hashing of all other fields are unchanged.
- No declaration (the default): hashes, stored values, the 409 / -32602 refusal and the logs are as in 0.7.1.
  The one default-visible change is wording (below).
- With a declaration the stored `operation_input_sha256` is `vol1:<fingerprint>:<reduced>:<full>`, the
  reduced hash, the full hash and a fingerprint of the sorted declaration. Carries and `resolve-intent` copy the
  value as an opaque string, so it survives any rotation depth and restart unchanged (rotation code not edited).
- A retry compares in this order: full hash equal to the stored full hash -> replay or in-doubt, exactly as in
  0.7.1; same fingerprint and equal reduced hash -> replay the ORIGINAL result (or the in-doubt refusal), not
  forwarded, with header `X-Epistemic-Guard-Volatile-Args: ignored` (the in-doubt refusal carries the header too;
  a replayed result also gets `_meta.epistemic_guard.volatile_args_ignored` with `--replay-marker`), set only when a
  declared field really differed; anything else -> 409 / -32602.
- Declaration changed between runs (a different one, or none) and the arguments are not byte-identical: refused,
  never forwarded, 409 / -32602 with `error_code` `volatile_declaration_changed`. Byte-identical retries still replay.
  A key first recorded WITHOUT a declaration is never reduced after the fact: a retry that differs in any field
  gets the normal mismatch refusal, including under a later declaration.
- A pattern names a whole subtree: `--volatile-arg meta` hides everything under `meta`, so a retry that changes
  `meta.recipient` from bob to eve replays the old result. The proxy warns once per pattern, at the first request
  where a declared path removes an object or list.
- Operator responsibility: the proxy does not guess which fields are safe. Declaring an id, path, address, amount
  or recipient lets a changed target replay the old result. It warns (`VolatileArgWarning`) on such names (recipient, email,
  amount, path, account_number, iban, payee, value, quantity, price, body, content, payload, command, query, sql,
  and `id`/`uuid` fields other than request, trace, span, correlation and idempotency ids), which is a name
  heuristic and not a check, and says nothing about names it does not recognise.
- Error text (all users): the mismatch message now ends with "refused and NOT executed ... retry with the SAME
  arguments and the SAME key; do not send changed arguments under a new key unless you intend a second
  operation", and `error.data` gains `this_request_executed: false` (this retry was not run; the ORIGINAL call under that key
  usually did run) and `retry_with_same_arguments: true`. HTTP status, the
  JSON-RPC code, `error_code`, headers, receipts and logs are unchanged; only the human text and two extra data
  keys differ. A client that matches the old message text exactly would notice.
Not covered: a replay under the option writes no log record, so the log does not show that the retry's declared
fields differed (the header and the optional marker are the only trace); a declared field whose change really
alters the operation; `_coerce_scalar` (0.7.1 and earlier) makes an object and its JSON string hash the same
(`{"x":1}` vs `"{\"x\":1}"`, `null` vs `"null"`), and with a declaration that equality reaches one case further, as a
replay and never a forward; lists (a path does not descend into them); keys that were never recorded.

## 0.7.1 (2026-11-29)

**Do not mix 0.7.1 logs with 0.7.0 or older proxies or readers.** Run against 0.7.0 (the 0.7.0 source as the
reader, a 0.7.1-written rotated log):
- `verify_receipt_log_file` accepts the log (no new signed field is involved, unlike `independence_basis`).
- 0.7.0's own `ReceiptLogVerification.supervision_receipts` does NOT drop the new records: a log with one
  carried key shows two failed, not-executed `operation_intent` receipts (the batch header and the carry) to a
  supervisor.
- A 0.7.0 proxy that opens such a log as `--prev-log` reads the carry as the key's committed record: `GET
  /receipts/<key>` reports `failed`, tool `operation_intent`, `ok=false` for a write that succeeded, and a
  lookup by the original receipt id finds nothing, so lost-response recovery would conclude the write did not
  happen. For a key closed with `resolve-intent --outcome executed` the cached result is absent, so a retry is
  replayed as `isError: true` with the text "carried forward ... a copy, not a new tool call". It is not
  forwarded, but the client is told an executed write failed.
- A 0.7.0 proxy that rotates from a 0.7.1 log writes no carries, so the protection chain breaks again at that
  rotation.
Upgrade every proxy and reader of a rotation chain together, before the first rotation with 0.7.1.

**Fixed: replay protection held for exactly one rotation.** A key completed in log 0 was found in log 1
(opened with `--prev-log` log 0) but not in log 2 (`--prev-log` log 1), because a rotated log was seeded from
its direct predecessor only and carried forward only OPEN intents. A same-key retry two rotations later was
forwarded again, a second write. Every release with `--prev-log` since the 0.6.5 rotation fix is affected,
including 0.6.8 and 0.7.0. An open (in-doubt) intent was already carried and is unchanged in meaning.

**The fix.** Opening a log with `prev_log_path` writes one `operation_carry` receipt per completed key of
the predecessor (committed successes and committed failures, including keys closed by
`resolve-intent --outcome executed`), signed by the new log's key. Each carries the original signed receipt
(as JSON in `args`), `operation_key`, `operation_input_sha256` and `cached_rpc_result`, so replay, receipt-id
lookup (`lookup_receipt_or_operation`) and `GET /receipts/<key>` work at any rotation depth. A carry that is
itself carried is unwrapped to the original, so there are no nested copies. A carry is bookkeeping, never a
tool call: `ok=False`, `executed=False`, tool `operation_intent`; it is excluded from `verify_narration`
input through `supervision_receipts` and adds no execution and no receipt to a verdict.
`verify_receipt_log_file` counts it in `entry_count` because it is a real log entry. The replayed receipt keeps
its original call id and signature (made by the original log's key); the Merkle root in a recovery response is
that of the carry entry in the current log.

**One batch, with a count, and no silent loss.** All carries (completed keys and open intents) are written in
one locked write with one fsync (best effort: an fsync error is ignored, as for a normal append), preceded by an
`operation_carry_begin` record that states how many records follow it. Three refusals keep an interrupted start-up
from losing keys quietly:
- A log opened as `--prev-log` whose batch is incomplete (fewer carries after the header than it announces, or
  carries without a header) is refused, and the message says to reopen it with its own `--prev-log`. That
  reopen writes only the missing carries and heals it. With no header the message reads "found 0 of an
  unrecorded number of carried records".
- A log that announces more carries than it holds, opened WITHOUT `--prev-log`, is refused with a message to
  reopen it with the same `--prev-log` (0.7.0 and earlier opened it silently and then forwarded retried keys).
- An unreadable entry in the log being opened as the active log (for example a write cut off in the middle of the
  last line) gives an operator message that says what to restore; removing the incomplete last line is the only
  edit it suggests, and it says a last line that is complete but only lacks its line ending is not that case.
  Where this does not apply: `verify-log` and a torn log passed as `--prev-log` still report `Malformed receipt
  log entry at line N` with the parser's detail, and a tail that is not valid UTF-8 still raises
  `UnicodeDecodeError`.
- A write cut exactly before the line ending (on Windows possibly leaving a bare carriage return) used to make the
  next write glue onto that line, so the log failed to reopen and the writer reported tampering. Both write paths
  now add the missing line break first, under the lock.
Logs with no carry batch at all, including every log written before 0.7.1, are accepted as before. A rotated log
written by 0.7.0 that holds an `intent-carry-` record and no header is healed by restarting it under 0.7.1 with
its same `--log` and `--prev-log`: the header counts only the records written after it, so the older
intent-carry is not counted, and the healed log is then a valid predecessor (run against a log written by the
0.7.0 code). A legacy log that has only intent-carries and is never restarted under 0.7.1 is accepted as a
predecessor but cannot be checked for completeness. Simultaneous opens of the same new log (several workers on
one `--log`) take the exclusive file lock, re-read the log and write only what is missing, so carries are not
duplicated. The lock wait grows with the size of the predecessor (10 s plus 5 s per 1,000 records), because the
worker that writes the batch holds the lock throughout: with 45,000 carried keys and 3 processes opening one new
log, all three succeeded after 17.9 s, 27.8 s and 37.5 s (one run; with the previous fixed 10 s wait two of
three failed). A writer opened with `--prev-log` uses that longer wait for every lock it takes. A writer opened
WITHOUT `--prev-log` (for example `resolve-intent`, or the hook writer) keeps the 10 s wait, so it can time out
while another process is writing a huge batch; it fails closed (nothing is written) and a retry works. A failed batch write rolls the in-memory log back once, not entry by entry.

**Cost.** Each rotation adds one entry per completed key in the whole chain, plus the header, so a log's size
and open time follow the number of distinct keys ever seen, not the current period's traffic. There is no
bound or expiry. Measured on this machine (CPU, one run each, `ReceiptLogWriter` opened with `--prev-log`,
every key a small receipt with a cached result): 500 keys opened in 0.14 s, 4,000 in 1.16 s, 20,000 in 7.74 s
(34 MB log); opening the next generation took 0.15 s, 1.40 s and 9.40 s. Roughly linear; 0.7.0 recomputed the
Merkle tree for every appended or re-read entry, which made start-up quadratic, and that is replaced by an
incremental root (the roots and signatures are unchanged). Steady-state operations still re-read the whole log
file under the lock: one append took 3 ms, 19 ms and 76 ms at 500, 4,000 and 20,000 keys, and a key lookup 2,
16 and 80 ms. So per-call cost also grows with log size, linearly. These are single measurements on one
machine, not a benchmark.

**What a carry does not prove.** `operation_key`, `operation_input_sha256` and `cached_rpc_result` are entry
fields that the entry signature and the Merkle leaf do NOT cover (only the receipt is signed), so renaming the
key of a carry on disk still verifies; the same was already true of the original entries. The original
receipt's own signature inside a carry is not re-checked when the log is loaded. Only the direct predecessor is
carried: a key that lives more than one log back at the time of upgrading stays lost, and receipt ids of
un-keyed receipts older than the direct predecessor are not resolvable. `inspect_receipt` in the MCP server
lists a carry as a receipt of tool `operation_intent`, and finding a receipt there by its original call id
finds nothing in a rotated log; only `verify_narration` filters carries.

**Unchanged, stated plainly.** The arguments hash covers the full canonical arguments, so a retry with a
regenerated timestamp or any other changed argument gets 409 (`-32602`,
`idempotency_parameter_mismatch`); that is documented behaviour and this release does not change it. No
verdict status or `is_valid` changes, and default supervision output is identical to 0.7.0.

## 0.7.0 (2026-11-29)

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
  prose clause that the clause check accepted AND that was classified into a claim family.
  It carries the clause text and offsets, the claim family, and per part the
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
  `counted=false`. "Latest" is position in the receipt list, not time, and receipts are told apart by their
  position, never by `call_id` (the library parsers can reuse ids). `grounding_call_ids` lists distinct ids
  only, so receipts that share an id show once there, while each part's `receipts` list keeps every receipt
  in order. Different parts combine by weakest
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
8. Hiding empty fields uses a custom serialiser (and a schema override), not always-present keys with a
   documented format change.
9. `_receipt_supports_clause` gained a keyword that `verify_narration` always passes.

### Not in this release
- The tests-provenance flag (step 2c) was built and reviewed but is held back for a later release.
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
