#!/bin/bash
# b4f_tier_reap.sh: stop every host-memory tier server that a B4F driver of this queue left running.
# Usage: b4f_tier_reap.sh <queue file>   (reads <queue>.work/<id>.tier.intent.json, which the driver writes before it
# starts a server). A tier whose <id>.tier.stop.json says "stopped": true is done. Any other is stopped on its host by the
# shared body (harness/baseline/hostmem/tier_stop_body.sh): by the recorded pid, start ticks and nonce when the server
# record exists, else by the one process of the user whose command line holds the draw nonce.
# Env: harness/site.env. Prints one line per tier and exits 0 only when no tier of the queue is left running.
set -u
Q=${1:?queue file}; W=$Q.work; rc=0
R=$(cd "$(dirname "$0")/../../.." && pwd -P)
source "$R/harness/site.env" || exit 2
PY=${B4_PY:-${MENDSET_PY}}
BODY=$(cat "$R/harness/baseline/hostmem/tier_stop_body.sh") || exit 97
shopt -s nullglob
for intent in "$W"/*.tier.intent.json; do
  id=$(basename "$intent" .tier.intent.json)
  if grep -q '"stopped": true' "$W/$id.tier.stop.json" 2>/dev/null; then echo "$id: stopped by its driver"; continue; fi
  read -r host nonce <<< "$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["host"], r["nonce"])' "$intent")"
  pid=- ticks=-
  if [ -s "$W/$id.tier.server.json" ]; then
    read -r pid ticks <<< "$("$PY" -c 'import json,sys; r=json.load(open(sys.argv[1])); print(r["pid"], r["proc_start_ticks"])' "$W/$id.tier.server.json")"
  fi
  [[ $host =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && $nonce =~ ^[0-9a-f]{32}$ && $pid =~ ^([0-9]+|-)$ && $ticks =~ ^([0-9]+|-)$ ]] || { echo "$id: unreadable record"; rc=1; continue; }
  out=$(timeout 60 ssh -o BatchMode=yes -o ConnectTimeout=10 -o LogLevel=ERROR "$host" bash -s -- "$pid" "$ticks" "$nonce" <<< "$BODY" | tail -n 1)
  echo "$id: $host pid $pid nonce $nonce: ${out:-no answer}"
  case "$out" in "TIERSTOP stopped"|"TIERSTOP gone"*) ;; *) rc=1 ;; esac
done
exit $rc
