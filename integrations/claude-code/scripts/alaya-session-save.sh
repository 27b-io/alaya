#!/usr/bin/env bash
# Stop hook: detached memory extraction from transcript → Alaya REST API.
# Fires after Claude stops. Reads transcript, calls an LLM for structured
# extraction, POSTs memories with dedup. Never blocks the UX.
#
# All values below are configuration, not hardcoded endpoints — see
# ../config/alaya-hook.env.example and the plugin README for the full list.
#
# Guards against duplicate saves:
#   1. ALAYA_MIN_NEW_MESSAGES — skip unless N+ new user messages since last save
#   2. ALAYA_COOLDOWN_SECS — skip if saved within N seconds
#   3. ALAYA_DEDUP_THRESHOLD on the Alaya POST — catches LLM rephrases of same facts
set -euo pipefail
umask 077 # every file this hook creates (cache, state, log) is owner-only

MIN_DURATION_SECS="${ALAYA_MIN_DURATION_SECS:-120}"
MIN_NEW_MESSAGES="${ALAYA_MIN_NEW_MESSAGES:-5}"
COOLDOWN_SECS="${ALAYA_COOLDOWN_SECS:-300}"
MEMORY_CAP="${ALAYA_MEMORY_CAP:-3}"
CLIENT_HOSTNAME="${ALAYA_CLIENT_HOSTNAME:-claude-code-hook}"
STATE_DIR="${ALAYA_HOOK_STATE_DIR:-$HOME/.cache/alaya-hook}"
SECRET_CACHE_MINUTES="${ALAYA_SECRET_CACHE_MINUTES:-720}"
LLM_MODEL="${ALAYA_LLM_MODEL:-claude-haiku-4-5}"

# Reject a non-numeric override instead of feeding it to jq --argjson later
# (a bad value there would silently drop every extracted memory).
_numeric_or_default() { # <value> <default>
    [[ "$1" =~ ^[0-9]+(\.[0-9]+)?$ ]] && printf '%s' "$1" || printf '%s' "$2"
}
DEDUP_THRESHOLD=$(_numeric_or_default "${ALAYA_DEDUP_THRESHOLD:-0.70}" 0.70)
IMPORTANCE=$(_numeric_or_default "${ALAYA_IMPORTANCE:-0.7}" 0.7)

# The gate vars feed integer [[ -lt ]] comparisons — a non-numeric override
# ("5m") would error the test falsy and silently disable the gate entirely.
# 10# strips leading zeros ("08" would otherwise be rejected as bad octal).
_int_or_default() { # <value> <default>
    [[ "$1" =~ ^[0-9]+$ ]] && printf '%s' "$((10#$1))" || printf '%s' "$2"
}
MIN_DURATION_SECS=$(_int_or_default "$MIN_DURATION_SECS" 120)
MIN_NEW_MESSAGES=$(_int_or_default "$MIN_NEW_MESSAGES" 5)
COOLDOWN_SECS=$(_int_or_default "$COOLDOWN_SECS" 300)
MEMORY_CAP=$(_int_or_default "$MEMORY_CAP" 3)
SECRET_CACHE_MINUTES=$(_int_or_default "$SECRET_CACHE_MINUTES" 720)

mkdir -p "$STATE_DIR" 2>/dev/null || true
LLM_KEY_CACHE="$STATE_DIR/llm-api-key"
ALAYA_KEY_CACHE="$STATE_DIR/alaya-api-key"
# SECRET_CACHE_MINUTES=0 keeps no plaintext key: purge both cache files (and
# their markers) left by an earlier setting before any gate can skip the save,
# so a Stop that never reaches _resolve_secret still clears them.
if (( SECRET_CACHE_MINUTES == 0 )); then
    rm -f "$LLM_KEY_CACHE" "$LLM_KEY_CACHE.attempt" "$ALAYA_KEY_CACHE" "$ALAYA_KEY_CACHE.attempt"
fi
_log_failure() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >> "$STATE_DIR/failures.log" 2>/dev/null || true; }
_skip() { _log_failure "$1"; exit 0; }

# GNU `date -d` doesn't exist on BSD/macOS date; python3 (already a documented
# prerequisite, used by the PreCompact hook) parses ISO-8601 portably.
_iso_to_epoch() {
    date -d "$1" +%s 2>/dev/null && return
    python3 -c "import sys,datetime; print(int(datetime.datetime.fromisoformat(sys.argv[1].replace('Z','+00:00')).timestamp()))" "$1" 2>/dev/null
}

# --- Gate: required endpoints must be configured ---
# Absent config is a logged no-op, never a hook error surfaced into the session.
[[ -z "${ALAYA_URL:-}" ]] && _skip "config: ALAYA_URL not set, skipping save"
[[ -z "${ALAYA_LLM_URL:-}" ]] && _skip "config: ALAYA_LLM_URL not set, skipping save"
command -v jq >/dev/null 2>&1 || _skip "config: jq not found on PATH, skipping save"

# Disable errexit for everything downstream: pipelines that use head would die
# to SIGPIPE under pipefail, and any parse failure past this point must reach
# a logged skip, not an unlogged errexit death (LAB-170).
set +e

# Hand the save to a detached copy of this script and return at once. Claude
# Code sends SIGTERM to a Stop hook that is still running when the CLI exits,
# and an SDK-driven CLI exits within seconds of its last result, while the
# extraction and store take longer: a run's final Stop was killed before it
# saved anything. The copy runs in its own session (or, on Windows, which has
# neither setsid(1) nor os.setsid, its own process group), so it outlives the
# CLI and any kill aimed at the hook's process group, and it holds none of the
# CLI's pipes. The new session is made in the foreground and only then is the
# copy backgrounded from inside it, so the copy has left the hook's group
# before the hook returns; a copy backgrounded first and moved later dies to a
# group kill sent the moment the hook returns. <&0 keeps the input on the
# copy's stdin (a background job in a non-interactive shell gets /dev/null).
# hooks.json registers the hook synchronously, so the CLI cannot exit before
# the copy is started; this part takes milliseconds. The copy's stderr goes to
# failures.log. _ALAYA_HOOK_FOREGROUND=1 runs the save in this process (the
# detached copy, and tests that read its result).
# The copy's work dir goes under /tmp, not the caller's TMPDIR: an agent
# runner can set TMPDIR to a per-task directory it deletes when the task ends,
# which is before the extractor answers, so the copy lost its work dir
# mid-save. Where /tmp is not writable (a read-only root, a sandbox), it goes
# under the state dir, which also outlives the task; the caller's TMPDIR is
# kept only when neither is writable. mktemp -d still makes the dir
# owner-only, and the copy removes it. _ALAYA_HOOK_TMP_ROOT replaces /tmp in
# tests.
if [[ -z "${_ALAYA_HOOK_FOREGROUND:-}" ]]; then
    for _root in "${_ALAYA_HOOK_TMP_ROOT:-/tmp}" "$STATE_DIR/tmp"; do
        mkdir -p "$_root" 2>/dev/null && [[ -w "$_root" ]] && { export TMPDIR="$_root"; break; }
    done
    INPUT=$(cat)
    # shellcheck disable=SC2016 # "$@" expands in the inner shell
    _start_copy='"$@" <&0 &'
    if command -v setsid >/dev/null 2>&1; then
        _new_session=(setsid)
    elif python3 -c 'import os; os.setsid' >/dev/null 2>&1; then # macOS/BSD ship no setsid(1)
        _new_session=(python3 -c 'import os, sys
try: os.setsid()
except OSError as e: sys.stderr.write("alaya-session-save: setsid failed: %s\n" % e)
os.execvp(sys.argv[1], sys.argv[1:])')
    else # Windows (Git Bash) has neither setsid(1) nor os.setsid: job control
        # (set -m) still starts the copy in a process group of its own
        _new_session=(env)
        _start_copy="set -m; $_start_copy"
    fi
    _ALAYA_HOOK_FOREGROUND=1 "${_new_session[@]}" bash -c "$_start_copy" _ bash "${BASH_SOURCE[0]}" \
        <<<"$INPUT" >/dev/null 2>>"$STATE_DIR/failures.log" \
        || _log_failure "detach failed (exit $?), the save did not run"
    exit 0
fi

INPUT=$(cat)
SESSION_ID=$(echo "$INPUT" | jq -r '.session_id // empty' 2>/dev/null)
TRANSCRIPT=$(echo "$INPUT" | jq -r '.transcript_path // empty' 2>/dev/null)

# --- Gate: need a transcript ---
[[ -z "$TRANSCRIPT" || ! -f "$TRANSCRIPT" ]] && exit 0

# --- Gate: cooldown ---
# Before anything opens the transcript, which can be gigabytes.
# State is per-session — different sessions save independently
STATE_FILE="$STATE_DIR/${SESSION_ID:-default}"

LAST_SAVE_EPOCH=0
LAST_SAVE_COUNT=0
PARTIAL_COUNT=0 # line 3: consecutive partial-store attempts (see checkpoint logic)
if [[ -f "$STATE_FILE" ]]; then
    LAST_SAVE_EPOCH=$(sed -n '1p' "$STATE_FILE" 2>/dev/null || echo 0)
    LAST_SAVE_COUNT=$(sed -n '2p' "$STATE_FILE" 2>/dev/null || echo 0)
    PARTIAL_COUNT=$(sed -n '3p' "$STATE_FILE" 2>/dev/null || echo 0)
    # A torn/garbage state file must degrade to "no previous save", not kill
    # the hook with an unlogged arithmetic error under set -u.
    [[ "$LAST_SAVE_EPOCH" =~ ^[0-9]+$ ]] || LAST_SAVE_EPOCH=0
    [[ "$LAST_SAVE_COUNT" =~ ^[0-9]+$ ]] || LAST_SAVE_COUNT=0
    [[ "$PARTIAL_COUNT" =~ ^[0-9]+$ ]] || PARTIAL_COUNT=0
fi

NOW_EPOCH=$(date +%s)
ELAPSED=$((NOW_EPOCH - LAST_SAVE_EPOCH))
[[ $ELAPSED -lt $COOLDOWN_SECS ]] && exit 0

# --- Gate: skip short sessions ---
# first() stops reading at the first timestamp, at the head of the transcript
START_ISO=$(jq -rn 'first(inputs | .timestamp? | select(. != null))' "$TRANSCRIPT" 2>/dev/null)
[[ -z "$START_ISO" ]] && exit 0
START_EPOCH=$(_iso_to_epoch "$START_ISO")
[[ -z "$START_EPOCH" ]] && _skip "cannot parse transcript timestamp '$START_ISO' (no working date/python3)"
DURATION=$((NOW_EPOCH - START_EPOCH))
[[ $DURATION -lt $MIN_DURATION_SECS ]] && exit 0

_HOOKDIR=$(mktemp -d) || _skip "cannot create a work dir under ${TMPDIR:-/tmp}, skipping save"
trap 'rm -rf "$_HOOKDIR"' EXIT
PROJECT=$(basename "$(pwd)")
BRANCH=$(git branch --show-current 2>/dev/null || echo "n/a")

# --- Find what was added since the last read ---
# $READ_FILE is apart from the save record: it moves on every read, the save
# record only on a save. Line 1 is the byte position read up to and the running
# count of prompt lines, line 2 the transcript those belong to. Then come the
# lines the context below still needs from before that position, U for user text
# and A for assistant text. Read from the start when there is no usable file, or
# it is for another transcript, or no line ends at the position any more: Claude
# Code can cut a transcript in place. The file is copied first, because an
# overlapping run can replace it at any moment.
READ_FILE="$STATE_DIR/${SESSION_ID:-default}.read"
END=$(($(wc -c < "$TRANSCRIPT" 2>/dev/null)))
_line_ends_at() { [[ $(tail -c +"$1" "$TRANSCRIPT" | head -c 1 | wc -l) -eq 1 ]]; }
if ! { cat "$READ_FILE" > "$_HOOKDIR/read" 2>/dev/null \
    && { read -r POS TOTAL && IFS= read -r READ_PATH; } < "$_HOOKDIR/read" \
    && [[ "$POS $TOTAL" =~ ^[0-9]+\ [0-9]+$ && "$READ_PATH" == "$TRANSCRIPT" && $POS -le $END ]] \
    && _line_ends_at "$POS" \
    && sed -n '3,$s/^U//p' "$_HOOKDIR/read" > "$_HOOKDIR/context_source.txt" \
    && sed -n '3,$s/^A//p' "$_HOOKDIR/read" > "$_HOOKDIR/assistant.txt"; }; then
    POS=0 TOTAL=0
    : > "$_HOOKDIR/context_source.txt"
    : > "$_HOOKDIR/assistant.txt"
fi
# Both extractions below read this same range, however much the transcript grows meanwhile.
_added() { [[ $END -gt $POS ]] && tail -c +"$((POS + 1))" "$TRANSCRIPT" | head -c "$((END - POS))"; }
# A range once recorded as read is never read again, so it must not be recorded
# when a tool was killed (out of memory) or its result was not written (disk
# full). 141 is SIGPIPE: head has its bytes. A failed write is told by the status
# of the cat that ends each pipeline: jq exits 2 on a malformed line as well.
_check_read() { # <pipeline exit status...>, the last one that of the final cat
    local rc
    for rc; do
        [[ $rc -lt 126 || $rc -eq 141 ]] || _skip "reading the session log failed (exit $rc), skipping save; the next Stop reads it again"
    done
    [[ $rc -eq 0 ]] || _skip "cannot write to the work dir $_HOOKDIR, skipping save; the next Stop reads the session log again"
}
# Stop at the last complete line: an entry still being written is read next time.
if [[ $END -gt $POS ]] && ! _line_ends_at "$END"; then
    PARTIAL=$(_added | tail -n 1 | wc -c)
    _check_read $? 0
    END=$((END - PARTIAL))
fi

# --- Extract user messages ---
# A prompt is a string in terminal sessions but a list of blocks in SDK/agent
# sessions — read the text of both; tool results carry no text blocks. Reading
# only strings made every SDK-driven run save nothing. The grep is only a fast
# prefilter: an assistant tool input can contain "type":"user" too, so jq checks
# the entry type. Not typed prompts either: isMeta entries (harness injections:
# skill bodies up to ~850 KB, image-size notes), isSidechain entries (a
# subagent's task, written by the parent agent) and the two interrupt markers.
# A message or block starting with < is a wrapper (<system-reminder>,
# <command-name>, <task-notification>): drop it whole, since a line filter
# leaks the body of a multi-line wrapper. A typed prompt that starts with < is
# lost too, on purpose: a list of known wrapper tags would leak every new one.
# One JSON string per prompt, so the count and the context below read the same set.
_added | grep '"type":"user"' \
    | jq -c 'select(.type == "user" and .isMeta != true and .isSidechain != true) | .message.content
        | if type == "string" then . else (.[]? | select(.type? == "text") | .text) end
        | strings | select(startswith("<") | not)
        | select(. != "[Request interrupted by user]" and . != "[Request interrupted by user for tool use]")' 2>/dev/null \
    | cat > "$_HOOKDIR/prompts.jsonl"
_check_read "${PIPESTATUS[@]}"
ADDED_LINES=$(jq -r '.' "$_HOOKDIR/prompts.jsonl" 2>/dev/null | wc -l)
_check_read $? 0
TOTAL=$((TOTAL + ADDED_LINES))

# Extractor context source. A Multica issue run's only prompts are the
# platform's per-turn template: its commands and boilerplate would fill the
# context and push out the human's request. Reduce each such prompt to the
# human comment it quotes and drop the rest, so the extractor sees what was
# asked and no template text. Comments quoted from agents or the platform, and
# wakeups, add nothing. A prompt whose shape is not recognised adds nothing
# either: the request is lost, the template never leaks. Every other prompt
# passes through unchanged. The save gate still counts every prompt line.
#
# Both boundaries are positional, because comment text can copy any template
# line. The trigger is line 4, under "Your assigned issue ID is:" (a trigger
# line quoted inside an agent comment or a wakeup is never at line 4). The
# comment opens at line 6 and ends at a blank-line-plus-resume paragraph. The
# FIRST such paragraph never leaks (everything before it is the comment) but a
# resume-like paragraph inside the comment would cut it short; the LAST keeps
# the comment whole but could lie inside text that follows the template. So:
# search only up to the first platform section header after a blank line, such
# as "[WAKEUP — joined this run]", that follows a template footer line (only
# the platform's own header names, so a comment line like "[TODO] ..." or a
# markdown link stays in the request; and only after a footer, so a header
# label pasted into the comment, which precedes every footer, is not a bound), take
# the LAST match, and fall back to the FIRST whenever the lines between them
# hold a template footer line. A missed or unknown header can then cost human
# text, never leak template text.
jq -r '
    def resumes: startswith("Start by running `multica issue get")
        or startswith("The issue is unchanged since your last run")
        or startswith("Since your last run the issue changed");
    def footer: startswith("Post your reply as a comment") or . == "## On Behalf Of"
        or startswith("You are acting on behalf of") or startswith("This task was initiated by")
        or startswith("    multica issue comment add");
    if startswith("You are running as a local coding agent for a Multica workspace.") | not then .
    else split("\n") as $l
        | select(($l[2] // "" | startswith("Your assigned issue ID is: ")) and $l[3] == ""
            and ($l[4] // "" | startswith("[NEW COMMENT] A user just left a new comment")) and $l[5] == "")
        | (([range(7; $l | length) | select($l[.] | footer)] | .[0]) // ($l | length)) as $f
        | (([range($f + 1; $l | length) | select($l[. - 1] == "" and ($l[.] | test("^\\[(WAKEUP|NEW COMMENT|ADDITIONAL GUIDANCE)(\\]| —)")))]
            | .[0]) // ($l | length)) as $w
        | [range(7; $w) | select($l[. - 1] == "" and ($l[.] | resumes))] as $m
        | select($m | length > 0)
        | (if any($l[$m[0]:$m[-1]][]; footer) then $m[0] else $m[-1] end) as $e
        | $l[6:$e - 1] | join("\n") | select(length > 0)
    end' "$_HOOKDIR/prompts.jsonl" 2>/dev/null | cat >> "$_HOOKDIR/context_source.txt"
_check_read "${PIPESTATUS[@]}"

# --- Last assistant response (richest source of decisions/conclusions) ---
_added | grep '"type":"assistant"' \
    | jq -r 'select(.message.content | type == "array") | .message.content[] | select(.type == "text") | .text' 2>/dev/null \
    | tail -60 | cat >> "$_HOOKDIR/assistant.txt"
_check_read "${PIPESTATUS[@]}"
LAST_ASSISTANT=$(tail -60 "$_HOOKDIR/assistant.txt")

# --- Record the read ---
# Keep only what the context below can still use: the first line and the last 15
# of user text (all of it, up to 16 lines), and the last 60 of assistant text.
# Position and text go in one file, renamed into place, so overlapping runs of
# one session each leave a consistent pair.
{ head -1 "$_HOOKDIR/context_source.txt"; tail -n +2 "$_HOOKDIR/context_source.txt" | tail -15; } \
    | cat > "$_HOOKDIR/context_kept.txt"
_check_read "${PIPESTATUS[@]}"
mv "$_HOOKDIR/context_kept.txt" "$_HOOKDIR/context_source.txt"
_check_read $?
if ! { printf '%s %s\n%s\n' "$END" "$TOTAL" "$TRANSCRIPT" \
        && sed 's/^/U/' "$_HOOKDIR/context_source.txt" \
        && tail -60 "$_HOOKDIR/assistant.txt" | sed 's/^/A/'; } > "$READ_FILE.$$" \
    || ! mv -f "$READ_FILE.$$" "$READ_FILE"; then
    rm -f "$READ_FILE.$$"
    _log_failure "cannot write $READ_FILE; the next Stop reads this part of the session log again"
fi

[[ $TOTAL -eq 0 ]] && exit 0

# --- Gate: exchange counting ---
# Skip if not enough new messages since last save
NEW_MESSAGES=$((TOTAL - LAST_SAVE_COUNT))
[[ $NEW_MESSAGES -lt $MIN_NEW_MESSAGES ]] && exit 0

# --- Build context window: first message + recent messages ---
CTX_LINES=$(wc -l < "$_HOOKDIR/context_source.txt" 2>/dev/null || echo 0)
if [[ $CTX_LINES -le 15 ]]; then
    head -c 32768 "$_HOOKDIR/context_source.txt" > "$_HOOKDIR/context.txt"
else
    {
        echo "=== SESSION TOPIC ==="
        head -1 "$_HOOKDIR/context_source.txt"
        echo ""
        echo "=== RECENT USER MESSAGES ==="
        tail -12 "$_HOOKDIR/context_source.txt"
    } > "$_HOOKDIR/context.txt"
fi

LAST_ASSISTANT="${LAST_ASSISTANT:0:3000}"

if [[ -n "$LAST_ASSISTANT" ]]; then
    {
        echo ""
        echo "=== CLAUDE'S LAST RESPONSE ==="
        echo "$LAST_ASSISTANT"
    } >> "$_HOOKDIR/context.txt"
fi

# --- Run a `_CMD` secret resolver, bounded, and print its output. ---
# Resolver's own stderr (e.g. "op: command not found", vault-not-found)
# goes to failures.log instead of /dev/null — it's the one piece of
# info that explains WHICH failure mode this is.
# Bound the resolver: a hung secret manager (locked 1Password app,
# vault network hang) would otherwise ride to the hook's 60s timeout
# and die by SIGKILL with no log line. With a bound, the failure
# falls through to the caller's logged "unresolved" skip. macOS/BSD
# ship no timeout(1), so fall back to a python3 watchdog (python3 is
# already a documented prerequisite) rather than an unbounded eval.
_run_secret_cmd() { # <command>
    if command -v timeout >/dev/null 2>&1; then
        timeout "${_RESOLVER_TIMEOUT_SECS:-15}" bash -c "$1" 2>>"$STATE_DIR/failures.log"
        return
    fi
    python3 -c '
import subprocess, sys
try:
    r = subprocess.run(["bash", "-c", sys.argv[1]], capture_output=True, text=True, timeout=int(sys.argv[2]))
    sys.stderr.write(r.stderr)
    sys.stdout.write(r.stdout)
    sys.exit(r.returncode)
except subprocess.TimeoutExpired:
    sys.stderr.write("secret resolver timed out after " + sys.argv[2] + "s\n")
    sys.exit(124)' "$1" "${_RESOLVER_TIMEOUT_SECS:-15}" 2>>"$STATE_DIR/failures.log"
}

# --- Resolve a secret from either a direct env var or a `_CMD` sourcing
# command, with a cached result so a slow secret manager (1Password, vault,
# etc.) isn't invoked on every Stop. On resolver failure, serve the last
# cached value rather than dropping the save (LAB-1663). ---
# A failing refresh is retried at most once per 15 min: "$cache.attempt" is
# touched before each attempt and removed when one succeeds. Without it, a
# failing command (e.g. a secret manager that is rate-limiting) re-runs on
# every Stop once the cache goes stale, piling more requests onto the limit.
# `rm` the matching cache file and its .attempt marker under STATE_DIR to
# force a refresh after a key rotation.
# SECRET_CACHE_MINUTES=0 persists nothing: the command runs on every call and
# a failure is a failure (no stale fallback, no backoff); a non-zero exit fails
# even with output, so a partial token is never used. Leftover cache files are
# purged at the top of the hook. For a resolver that caches by itself, where a
# plain-text copy here is a second, redundant one.
_resolve_secret() { # <env-var-name> <cache-file>
    local name="$1" cache="$2" direct cmd_var cmd val
    direct="${!name:-}"
    if [[ -n "$direct" ]]; then
        printf '%s' "$direct"
        return 0
    fi
    cmd_var="${name}_CMD"
    cmd="${!cmd_var:-}"
    [[ -z "$cmd" ]] && return 1
    if (( SECRET_CACHE_MINUTES == 0 )); then
        val=$(_run_secret_cmd "$cmd") || return 1
        [[ -z "$val" ]] && return 1
        printf '%s' "$val"
        return 0
    fi
    if [[ -z "$(find "$cache" -mmin -"$SECRET_CACHE_MINUTES" 2>/dev/null)" \
        && -z "$(find "$cache.attempt" -mmin -15 2>/dev/null)" ]]; then
        touch "$cache.attempt"
        val=$(_run_secret_cmd "$cmd")
        [[ -n "$val" ]] && printf '%s' "$val" > "$cache" && rm -f "$cache.attempt"
    fi
    [[ -r "$cache" ]] && cat "$cache"
}

LLM_API_KEY=$(_resolve_secret ALAYA_LLM_API_KEY "$LLM_KEY_CACHE") || true
[[ -z "$LLM_API_KEY" ]] && _skip "config: ALAYA_LLM_API_KEY unresolved, skipping save"

# Alaya bearer — server auth is fail-closed. Missing key means no save.
ALAYA_API_KEY=$(_resolve_secret ALAYA_API_KEY "$ALAYA_KEY_CACHE") || true
[[ -z "$ALAYA_API_KEY" ]] && _skip "config: ALAYA_API_KEY unresolved, skipping save"

# --- LLM call: memory-focused structured extraction ---
read -r -d '' SYSTEM_PROMPT <<'SYS' || true
You extract reusable knowledge from Claude Code sessions.
Output a JSON array of 0-3 memories worth recalling in 6 months.

Types: "decision" (a choice and its rationale) or "reference" (a lesson or gotcha: how something behaves, plus the fix). No other type.

Each object: {"content":"self-contained description","memory_type":"decision|reference","tags":["project","topic"],"summary":"one-line under 50 tokens"}

Rules:
- One lesson or decision per memory; content cites its evidence (a file:line, command or link)
- Content ends with a line of its own starting "Enforcer:" that names the check the session named for this lesson or decision (a test, hook, lint rule, CI gate or ticket), or exactly "Enforcer: none named" when the session named none; never invent one
- Never store run state: skip ticket status, PR state, progress, blockers and follow-up work — the issue tracker holds those
- Only extract NEW information — skip topics likely already saved from earlier in this session
- Skip routine work, greetings, process narration, code dumps
- Skip generic programming advice any senior dev would know
- Skip descriptions of tooling internals (how hooks/scripts/configs work) — that's in the code
- Skip bug reports or issues that have been filed — that's in the issue tracker
- Content must stand alone — no "in this session" or "we discussed" references
- Tags: always include project name, plus relevant technologies/topics
- Storing nothing is a normal outcome: if nothing qualifies, output []
- Reply with the JSON array only: no code fences, and no prose or examples before or after it
SYS

DURATION_MIN=$((DURATION / 60))

jq -n \
    --rawfile ctx "$_HOOKDIR/context.txt" \
    --arg model "$LLM_MODEL" \
    --arg sys "$SYSTEM_PROMPT" \
    --arg proj "$PROJECT" \
    --arg branch "$BRANCH" \
    --arg dur "${DURATION_MIN}m" \
    '{
        model: $model,
        messages: [
            {role: "system", content: $sys},
            {role: "user", content: ("Project: " + $proj + " (" + $branch + ", " + $dur + ")\n\n" + $ctx)}
        ],
        max_tokens: 800,
        temperature: 0.2
    }' > "$_HOOKDIR/llm_payload.json" 2>/dev/null

RAW=$(curl -s --max-time 30 "$ALAYA_LLM_URL" \
    -H "Content-Type: application/json" \
    -H "Authorization: Bearer $LLM_API_KEY" \
    -d @"$_HOOKDIR/llm_payload.json" 2>/dev/null) || true
RESPONSE=$(printf '%s' "$RAW" | jq -r '.choices[0].message.content // empty' 2>/dev/null) || true

# A dead LLM gate must never be silent again (LAB-170: 5 lost days taught us that)
[[ -z "$RESPONSE" ]] && _skip "LLM extraction failed model=$LLM_MODEL resp=${RAW:0:300}"

# --- Parse LLM output ---
# The extractor often fences the array and explains it in prose, most often a
# fenced [] followed by why nothing qualifies. Prose can hold anything: links,
# commands, an example array, the result written inline. No reading of prose
# can tell an example from the result, and storing an example is a false
# memory, which is worse than a skipped save. So memories are stored only when
# the reply, fence lines aside, is one JSON array and nothing else. Every JSON
# value in the reply is found, at any position, skipping what is nested inside
# one. A [ or { that does not decode is malformed JSON (a truncated or
# single-quoted reply), and a [] found inside it proves nothing, so the reply
# is logged and not stored. Otherwise, when every value is [] there is nothing
# to save, whatever surrounds it: a quiet exit. A lone value that is not an
# array is logged as not an array below. A non-empty result with prose or
# another value beside it is logged with the reply and not stored, and so is a
# reply with no JSON value.
command -v python3 >/dev/null 2>&1 || _skip "config: python3 not found on PATH, skipping save"
printf '%s\n' "$RESPONSE" > "$_HOOKDIR/reply.txt" \
    || _skip "cannot write $_HOOKDIR/reply.txt: the work dir is gone or unwritable, skipping save"
_PARSE_ERR=$(python3 -c '
import json, re, sys
with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
    text = re.sub(r"(?m)^[ \t]*```[\w+-]*[ \t]*\r?$", "", f.read())
decode = json.JSONDecoder().raw_decode
values, prose, i, broken = [], [], 0, False
while i < len(text):
    if text[i] in "[{":
        try:
            value, i = decode(text, i)
            values.append(value)
            continue
        except ValueError:
            broken = True
    prose.append(text[i])
    i += 1
if not values:
    sys.exit(10)
if broken:
    sys.exit(12)
if all(v == [] for v in values):
    print("[]")
elif len(values) == 1 and not "".join(prose).strip():
    print(json.dumps(values[0]))
else:
    sys.exit(11)' \
    "$_HOOKDIR/reply.txt" 2>&1 > "$_HOOKDIR/memories.json")
case $? in
    0) ;;
    10) _skip "LLM output not valid JSON: $(printf '%s' "$RESPONSE" | tr '\n' ' ' | head -c 300)" ;;
    11) _skip "LLM output not stored: a non-empty result with prose or another value beside it: $(printf '%s' "$RESPONSE" | tr '\n' ' ' | head -c 300)" ;;
    12) _skip "LLM output not stored: malformed JSON in the reply: $(printf '%s' "$RESPONSE" | tr '\n' ' ' | head -c 300)" ;;
    *) _skip "cannot parse $_HOOKDIR/reply.txt, skipping save: $(printf '%s' "$_PARSE_ERR" | tr '\n' ' ' | tail -c 300)" ;;
esac

# -1 = valid JSON but not an array (output-envelope drift, e.g. {"memories":[...]})
# — must be logged, or a model/gateway change silently stops all saves (LAB-170).
# An empty [] is a legitimate "nothing worth saving" and stays a quiet exit.
MEMORY_COUNT=$(jq 'if type == "array" then length else -1 end' "$_HOOKDIR/memories.json" 2>/dev/null) \
    || _skip "cannot read $_HOOKDIR/memories.json, skipping save"
[[ "$MEMORY_COUNT" -eq -1 ]] && _skip "LLM output valid JSON but not an array: $(head -c 200 "$_HOOKDIR/memories.json")"
[[ "$MEMORY_COUNT" -eq 0 ]] && exit 0

# Cap even if the LLM returned more
[[ "$MEMORY_COUNT" -gt "$MEMORY_CAP" ]] && MEMORY_COUNT=$MEMORY_CAP

# --- POST each memory to Alaya ---
SAVED=0
ATTEMPTED=0
for i in $(seq 0 $((MEMORY_COUNT - 1))); do
    MEMORY=$(jq --argjson idx "$i" '.[$idx]' "$_HOOKDIR/memories.json" 2>/dev/null)
    [[ -z "$MEMORY" || "$MEMORY" == "null" ]] && continue

    # Validate required field
    CONTENT=$(echo "$MEMORY" | jq -r '.content // empty' 2>/dev/null)
    [[ -z "$CONTENT" ]] && continue

    # Enrich with provenance, dedup threshold, importance
    PAYLOAD=$(echo "$MEMORY" | jq \
        --arg hostname "$CLIENT_HOSTNAME" \
        --argjson dedup "$DEDUP_THRESHOLD" \
        --argjson importance "$IMPORTANCE" \
        '{
            content: .content,
            memory_type: (.memory_type // "reference"),
            tags: ((.tags // []) + ["auto-save"] | unique),
            summary: (.summary // null),
            client_hostname: $hostname,
            dedup_threshold: $dedup,
            metadata: {importance: $importance}
        }' 2>/dev/null) || continue

    ATTEMPTED=$((ATTEMPTED + 1))
    HTTP_CODE=$(curl -s -o /dev/null --max-time 5 -w '%{http_code}' \
        -H "Content-Type: application/json" \
        -H "Authorization: Bearer $ALAYA_API_KEY" \
        -d "$PAYLOAD" \
        "$ALAYA_URL" 2>/dev/null) || HTTP_CODE="000"
    if [[ "$HTTP_CODE" == 2?? ]]; then
        SAVED=$((SAVED + 1))
    else
        _log_failure "alaya store http $HTTP_CODE for memory $i (url=$ALAYA_URL)"
    fi
done

# --- Update state: record this save ---
# Checkpoint only on full success: a partial store (1 of 3 saved) must NOT
# advance the message watermark, or the failed memories never get another
# extraction attempt and are compacted away. Re-extraction may re-store the
# ones that did succeed — safe by Alaya's dedup contract (content-hash keyed,
# plus dedup_threshold on every store call). Capped at 3 consecutive partials:
# a memory the server rejects deterministically (413, validation) must not
# buy an LLM extraction call on every qualifying Stop forever — after the cap
# we advance the watermark, log the drop, and move on (logged, per LAB-170).
if [[ $SAVED -gt 0 && $SAVED -eq $ATTEMPTED ]]; then
    printf '%s\n%s\n%s\n' "$NOW_EPOCH" "$TOTAL" "0" > "$STATE_FILE" 2>/dev/null || true
elif [[ $SAVED -gt 0 ]]; then
    PARTIAL_COUNT=$((PARTIAL_COUNT + 1))
    if [[ $PARTIAL_COUNT -ge 3 ]]; then
        printf '%s\n%s\n%s\n' "$NOW_EPOCH" "$TOTAL" "0" > "$STATE_FILE" 2>/dev/null || true
        _log_failure "alaya store partial x$PARTIAL_COUNT: $SAVED/$ATTEMPTED saved, giving up on the failing memories and advancing state (url=$ALAYA_URL)"
    else
        printf '%s\n%s\n%s\n' "$LAST_SAVE_EPOCH" "$LAST_SAVE_COUNT" "$PARTIAL_COUNT" > "$STATE_FILE" 2>/dev/null || true
        _log_failure "alaya store partial ($PARTIAL_COUNT/3): $SAVED/$ATTEMPTED saved, state not advanced, will retry next qualifying stop (url=$ALAYA_URL)"
    fi
else
    _log_failure "alaya store failed: $MEMORY_COUNT extracted, $ATTEMPTED attempted, 0 saved (url=$ALAYA_URL)"
fi
