#!/usr/bin/env bash
# The Stop hook reads each part of a session log once. Inside the cooldown it
# must not open the log; past it, it reads only what was added since its last
# read, and what it sends must equal what a read of the whole log would send.
#
# "Equal" is checked against a reference run over the same log as it grows: by
# default the same hook with its read state deleted before every run, so that it
# reads the whole log; with an argument, another version of the hook.
#
#   scripts/test-incremental-read.sh                          # reference: a full read
#   scripts/test-incremental-read.sh <other-session-save.sh>  # reference: another version
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOOK="$HERE/alaya-session-save.sh"
REF="${1:-$HOOK}"
[[ "$REF" == /* ]] || REF="$PWD/$REF" # the hook runs in $T, not the caller's dir
T=$(mktemp -d) || exit 1; trap 'rm -rf "$T"' EXIT
JQ_DIR=$(dirname "$(command -v jq)")
PY_DIR=$(dirname "$(command -v python3)")
LOG="$T/log.jsonl"
RC=0
check() { # <label> <command...>
  if "${@:2}"; then echo "ok    $1"; else echo "FAIL  $1"; RC=1; fi; }

# stub curl: keep every extraction request and every stored memory; the
# extractor's answer is the content of $REPLY_FILE
mkdir -p "$T/bin" "$T/work"
cat > "$T/bin/curl" <<'STUB'
#!/bin/sh
prev=; body=
for a; do [ "$prev" = "-d" ] && body=$a; prev=$a; done
case "$*" in
  *llm.test*) cat "${body#@}" >> "$CAP/llm.json"
    jq -n --rawfile r "$REPLY_FILE" '{choices:[{message:{content:$r}}]}' ;;
  *) printf '%s\n' "$body" >> "$CAP/store.json"; printf 200 ;;
esac
STUB
chmod +x "$T/bin/curl"

# stub_tool <name> <args containing> <command> — put a <name> first on the hook's PATH that
# runs <command> before the real tool when its arguments contain the given text
stub_tool() {
  printf '#!/bin/sh\ncase "$*" in *"%s"*) %s ;; esac\nexec "%s" "$@"\n' "$2" "$3" "$(PATH=/usr/bin:/bin command -v "$1")" > "$T/bin/$1"
  chmod +x "$T/bin/$1"
}
# shellcheck disable=SC2016 # expands in the stub
DIE='kill -9 $$'

# full_disk <on|off> — while on, whatever a tool writes to the hook's work dir fails as on a
# full disk; the state dir still takes writes
full_disk() {
  local t real work
  work=$(cd "$T/work" && pwd -P)
  for t in cat cut grep head jq sed tail; do
    if [[ "$1" == off ]]; then rm -f "$T/bin/$t"; continue; fi
    real=$(PATH="$JQ_DIR:/usr/bin:/bin" command -v "$t")
    # shellcheck disable=SC2016 # expands in the stub
    printf '#!/bin/sh\ncase "$(readlink "/proc/$$/fd/1")" in "%s"/*) exec "%s" "$@" >/dev/full ;; esac\nexec "%s" "$@"\n' \
      "$work" "$real" "$real" > "$T/bin/$t"
    chmod +x "$T/bin/$t"
  done
}

# hook <side> <script> [VAR=value...] — one Stop. <side> (ref or new) has its own
# state dir and its own capture dir, which holds this run's requests only.
hook() {
  local side="$T/$1"
  rm -rf "${side:?}/cap"; mkdir -p "$side/cap"
  printf '{"session_id":"s1","transcript_path":"%s"}' "$LOG" \
    | (cd "$T" && env -i HOME="$side" TMPDIR="$T/work" CAP="$side/cap" REPLY_FILE="$T/reply" \
        PATH="$T/bin:$JQ_DIR:$PY_DIR:/usr/bin:/bin" ALAYA_COOLDOWN_SECS=0 \
        ALAYA_URL=http://alaya.test/store ALAYA_LLM_URL=http://llm.test/v1/chat/completions \
        ALAYA_LLM_API_KEY=k ALAYA_API_KEY=k ALAYA_HOOK_STATE_DIR="$side/state" _ALAYA_HOOK_FOREGROUND=1 \
        "${@:3}" bash "$2") >"$side/cap/out" 2>&1
}
# what a run sent, and its save record, without the clock (the "(branch, Nm)" duration, line 1)
sent() { # <side>
  sed -E 's/, [0-9]+m\)\\n/, Nm)\\n/' "$T/$1/cap/llm.json" 2>/dev/null
  echo "-- stored"; cat "$T/$1/cap/store.json" 2>/dev/null
  echo "-- save record"; sed -n '2,$p' "$T/$1/state/s1" 2>/dev/null
}
same() { sent ref > "$T/ref.sent"; sent new > "$T/new.sent"; cmp -s "$T/ref.sent" "$T/new.sent"; }
# step <label> <extractor reply> — one Stop on each side, over the log as it stands
step() {
  printf '%s' "$2" > "$T/reply"
  [[ "$REF" == "$HOOK" ]] && rm -f "$T/ref/state/s1.read"
  hook ref "$REF"; hook new "$HOOK"
  if [[ ! -s "$T/ref/cap/llm.json" ]]; then echo "FAIL  $1: the reference sent nothing"; RC=1
  elif same; then echo "ok    $1: same as the reference"
  else echo "FAIL  $1: differs from the reference"; diff "$T/ref.sent" "$T/new.sent" | cut -c1-600 | head -20; RC=1; fi
}
reset() { rm -rf "${T:?}/ref" "${T:?}/new"; : > "$LOG"; }

user() { jq -cn --arg t "$1" '{type:"user", timestamp:"2020-01-01T00:00:00Z", message:{role:"user", content:$t}}' >> "$LOG"; }
users() { local i; for i in $(seq "$2" "$3"); do user "$1 $i"; done; }
assistant() { jq -cn --arg t "$1" '{type:"assistant", message:{content:[{type:"text", text:$t}]}}' >> "$LOG"; }
tool_use() { jq -cn '{type:"assistant", message:{content:[{type:"tool_use", id:"t", name:"x", input:{type:"user"}}]}}' >> "$LOG"; }
size() { echo $(($(wc -c < "$LOG"))); }
# shellcheck disable=SC2329 # the three below are run through check
position() { sed -n '1s/ .*//p' "$T/new/state/s1.read" 2>/dev/null; }
# shellcheck disable=SC2329
position_is() { [[ -n "$1" && "$(position)" == "$1" ]]; }
# shellcheck disable=SC2329
absent() { [[ ! -e "$1" ]]; }

ONE='[{"content":"memory one"}]'
TWO='[{"content":"memory one"},{"content":"memory two","memory_type":"decision","tags":["x"]}]'

echo "# same output as the log grows"
reset
user $'first line\n\nthird line, with "quotes", a \\ and ünïcode'; users early 1 4; assistant $'early answer\nsecond line'
step "short log, extractor returns []" '[]'
users early 5 8; tool_use
step "added prompts, no new assistant text" "$ONE"
users middle 1 14; assistant "$(seq -f 'answer line %g' 1 70)"
step "past 15 lines of user text" '[]'
users late 1 5
step "past 15 lines, no new assistant text, extractor returns []" '[]'
step "nothing added since the last read" "$TWO"
users later 1 6; assistant $'  indented answer\n\n\n'
step "after a save" "$TWO"
users last 1 5; assistant "closing words"
step "after a second save" "$ONE"

echo "# the first line of a session can be empty"
reset
user $'\nblank first line'; users a 1 4
step "blank first line, short log" '[]'
users b 1 20
step "blank first line, long log" '[]'
users c 1 2
step "blank first line, carried over twice" '[]'

echo "# a half-written entry is read once it is whole"
reset
users whole 1 5; END=$(size)
printf '%s' '{"type":"user","timestamp":"2020-01-01T00:00:00Z","message":{"content":"split ' >> "$LOG"
step "half-written last entry" '[]'
check "position stops at the last complete line" position_is "$END"
printf 'entry"}}\n' >> "$LOG"
step "the entry completed" '[]'
check "the completed entry was sent" grep -q "split entry" "$T/new/cap/llm.json"
check "position is the end of the log" position_is "$(size)"
END=$(size); printf '{"type":"us' >> "$LOG"
step "only a half-written entry added" '[]'
check "position does not move" position_is "$END"
printf 'er"}\n' >> "$LOG"

echo "# no position, a shorter log, another log"
rm -f "$T/new/state/s1.read"
step "no recorded position" '[]'
check "a new position is recorded" position_is "$(size)"
printf 'garbage\n' > "$T/new/state/s1.read"
step "unreadable position" '[]'
check "a garbage position is replaced" position_is "$(size)"
END=$(size); : > "$LOG"; users short 1 5
check "the log is now shorter than the position" test "$END" -gt "$(size)"
step "log shorter than the position" '[]'
check "the shorter log's position is recorded" position_is "$(size)"
LOG="$T/other.jsonl"; users "a longer prompt in another log" 1 9
step "same session id, another log" '[]'
LOG="$T/log.jsonl"

echo "# past the cooldown, the part already read is not read again"
reset
users old 1 20; assistant "old answer"
printf '[]' > "$T/reply"; hook new "$HOOK"
check "no save record: the session never stored anything" absent "$T/new/state/s1"
cp "$LOG" "$T/intact.jsonl"
# overwrite all but the first entry in place, with the same number of bytes and a last newline
python3 - "$LOG" <<'PY'
import sys
with open(sys.argv[1], "r+b") as f:
    f.readline()
    at = f.tell()
    n = f.seek(0, 2) - at
    f.seek(at)
    f.write(b"x" * (n - 1) + b"\n")
PY
users new 1 3; hook new "$HOOK"
# the reference reads the same entries from a log that was never overwritten
mv "$T/intact.jsonl" "$LOG"; users new 1 3; hook ref "$REF"
check "the added entries were sent" grep -q "new 3" "$T/new/cap/llm.json"
check "output is right with the read part overwritten" same

echo "# a read that was killed is not recorded"
reset
users kept 1 5
stub_tool grep type "$DIE"
hook new "$HOOK"; rm -f "$T/bin/grep"
check "no position recorded" absent "$T/new/state/s1.read"
check "the cause is logged" grep -q "session log" "$T/new/state/failures.log"
step "the next Stop reads it all" '[]'

echo "# the read state is used whole or not at all"
reset
users kept 1 20; assistant "kept answer"; hook new "$HOOK"; cp "$T/new/state/s1.read" "$T/older"
users added 1 3; hook new "$HOOK"; mv "$T/new/state/s1.read" "$T/newer"
cp "$T/older" "$T/new/state/s1.read"
stub_tool sed 's/^U//p' "cp '$T/newer' '$T/new/state/s1.read'"
step "another run replaces the state while it is loaded" '[]'
cp "$T/older" "$T/new/state/s1.read"
stub_tool sed 's/^U//p' "$DIE"
step "loading the state is killed" '[]'
rm -f "$T/bin/sed"
printf '%s' '{"type":"user","message":{"content":"split ' >> "$LOG"
stub_tool tail '-n 1' "$DIE"
hook new "$HOOK"; rm -f "$T/bin/tail"
printf 'entry"}}\n' >> "$LOG"; users after 1 3
step "the scan for a half-written entry was killed on the run before" '[]'
check "the completed entry was sent" grep -q "split entry" "$T/new/cap/llm.json"

echo "# a write that failed is not recorded as a read"
if [[ ! -e /dev/full ]]; then
  echo "skip  needs /dev/full"
else
  reset
  users kept 1 20; assistant "kept answer"
  step "before the disk fills up" "$ONE"
  cp "$T/new/state/s1.read" "$T/older"
  users full 1 6; assistant "answer on a full disk"
  full_disk on; hook new "$HOOK"; full_disk off
  check "the read state is unchanged" cmp -s "$T/older" "$T/new/state/s1.read"
  check "the cause is on record" grep -q "work dir" "$T/new/state/failures.log"
  users after 1 6
  step "space is back: the missed entries are sent" '[]'
  check "an entry from the full disk was sent" grep -q "full 6" "$T/new/cap/llm.json"
fi

echo "# a log cut in place that grew past the position is read from the start"
reset
users cut 1 20; hook new "$HOOK"; END=$(size)
sed -i.bak 16,20d "$LOG"; users "written after the cut, and longer than what was cut" 1 9
check "the position is now inside an entry" test "$(tail -c +"$END" "$LOG" | head -c 1 | wc -l)" -eq 0
rm -f "$T/new/state/s1"
step "log cut and regrown" '[]'

echo "# session text on disk is owner-only"
check "read state is mode 600" test "$(find "$T/new/state/s1.read" -perm 600 2>/dev/null)"
check "no temp file left behind" test "$(find "$T/new/state" -name 's1.*' | wc -l)" -eq 1
check "nothing on stdout or stderr" test ! -s "$T/new/cap/out"

echo "# inside the cooldown the log is not opened"
# opens <command...> — how many times $LOG was opened while the command ran, in $T/opens, and
# how many bytes it read from anywhere, in $T/opens.bytes
opens() {
  python3 - "$LOG" "$T/opens" "$@" <<'PY'
import ctypes, os, subprocess, sys
IN_OPEN = 0x20
PR_SET_CHILD_SUBREAPER = 36  # the hook's detached part is reaped here, so its reads are counted
libc = ctypes.CDLL(None, use_errno=True)
fd = libc.inotify_init1(os.O_NONBLOCK)
if fd < 0 or libc.inotify_add_watch(fd, os.fsencode(sys.argv[1]), IN_OPEN) < 0:
    sys.exit("inotify failed: errno %d" % ctypes.get_errno())
libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)
def rchar():
    with open("/proc/self/io") as f:
        return int(f.readline().split()[1])
before = rchar()
subprocess.run(sys.argv[3:])
while True:
    try:
        os.wait()
    except ChildProcessError:
        break
read = rchar() - before
try:
    n = len(os.read(fd, 1 << 20)) // 16  # events of a watched file carry no name: 16 bytes each
except BlockingIOError:
    n = 0
with open(sys.argv[2], "w") as f:
    f.write(str(n))
with open(sys.argv[2] + ".bytes", "w") as f:
    f.write(str(read))
PY
}
if [[ "$(uname)" != Linux ]]; then
  echo "skip  needs Linux inotify"
else
  reset; users cool 1 5; printf '%s' "$ONE" > "$T/reply"
  hook new "$HOOK"
  check "a save starts the cooldown" test -s "$T/new/state/s1"
  users cool 6 12
  export -f hook; export T LOG HOOK JQ_DIR PY_DIR
  opens bash -c "hook new \"\$HOOK\" ALAYA_COOLDOWN_SECS=300"
  check "log opened 0 times inside the cooldown (opened: $(cat "$T/opens"))" test "$(cat "$T/opens")" = 0
  check "nothing sent inside the cooldown" absent "$T/new/cap/llm.json"
  opens bash -c "hook new \"\$HOOK\""
  check "control: opened past the cooldown (opened: $(cat "$T/opens"))" test "$(cat "$T/opens")" -gt 0
  check "control: sent past the cooldown" test -s "$T/new/cap/llm.json"

  echo "# past the cooldown, only the added bytes are read"
  reset; printf '[]' > "$T/reply"
  user "a user prompt"; hook new "$HOOK"
  python3 -c 'import json
for i in range(24):
    print(json.dumps({"type": "user", "timestamp": "2020-01-01T00:00:00Z", "message": {"content": [{"type": "tool_result", "content": "x" * 1000000}]}}))' >> "$LOG"
  users big 1 5; opens bash -c "hook new \"\$HOOK\""
  check "control: 24 MB added are read ($(($(cat "$T/opens.bytes") / 1000000)) MB)" test "$(cat "$T/opens.bytes")" -gt 24000000
  users small 1 5; opens bash -c "hook new \"\$HOOK\""
  check "a Stop after 5 more prompts reads none of them again ($(($(cat "$T/opens.bytes") / 1000)) KB)" test "$(cat "$T/opens.bytes")" -lt 8000000
  check "and sends" test -s "$T/new/cap/llm.json"
fi

[[ $RC -eq 0 ]] && echo "ALL PASS: the Stop hook reads each part of the session log once"
exit $RC
