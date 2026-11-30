#!/bin/bash
# The receipt of one no-fault pair: both arms must end SUCCESS, the pair check (each arm ran its cell's build, srt,
# case and config with its sha256, at the cell's warm-up and arrival window, and the two arrival windows overlap at
# least 0.90), then nf_pair_h11.py receipt (the no-fault rate M over C0, target at least 0.90) and the decode join.
# Usage: nf_receipt.sh <pair> [01|02|03|04|05]
# Writes: runs/nf/<pair> (try 01) or runs/nf/try<NN>/<pair>: M and C0 links to the arm folders, pair_check.out,
# receipt.json, receipt.txt, receipt.out, join_decode.out; the marker runs/nf/gates/nf.<pair>[.r<N>].receipt.
# rc 0 marker written, 3 not valid (a split pair, the pair check failed or receipt valid=False, no marker), 2 refused
# (an arm has no final verdict yet, marker or receipt exists, bad pair or cells), 1 tool failed.
set -uo pipefail
R=$(cd "$(dirname "$0")/../.." && pwd -P); source "$R/harness/site.env" || exit 2
PY=${MENDSET_PY}
JOIN=$R/harness/score/lib/join_decode.py
PAIR=${1:-} TRY=${2:-01} TD= UP=
[ $# -ge 1 ] && [ $# -le 2 ] && [[ $PAIR =~ ^[A-Za-z0-9.]+H1[345]$ && $TRY =~ ^0[1-5]$ ]] || {
  echo "usage: nf_receipt.sh <pair> [01|02|03|04|05]" >&2; exit 2; }
cd "$R" || exit 2
# every pair value from its two cells and their draw lines (shell-quoted assignments)
V=$(timeout 120 nice -n 19 "$PY" -I -B harness/nofault/nf_pair_cells15.py resolve "$R" "$PAIR" "$TRY") || {
  echo "REFUSED: the cells of $PAIR try $TRY do not resolve (lines above), no receipt" >&2; exit 2; }
eval "$V"
MARK=runs/nf/gates/nf.$PAIR.receipt; mkdir -p runs/nf/gates
[ "$TRY" = 01 ] || { TD=try$TRY/ UP=../ MARK=runs/nf/gates/nf.$PAIR.r${TRY#0}.receipt; }
echo "PAIR $PAIR try $TRY: M $M ($MCELL) C0 $C0 ($C0CELL) build $BUILD srt $SRT case $CASE level $LEVEL warm_s $WARM arrivals_s $ARR ranks $RANKS"
vs= split= none=0
for a in "$M" "$C0"; do
  f=runs/drills/drill_$a/final_verdict.txt
  if [ -e "$f" ]; then v=$(head -c 7 "$f"); vs="$vs drill_$a '$(head -n 1 "$f")'"; [ "$v" = SUCCESS ] || split=1
  elif [ -d "runs/drills/drill_$a" ]; then echo "REFUSED: drill_$a has no final verdict yet (the arm is still ending), run again once it ends" >&2; exit 2
  else none=$((none + 1)) split=1 vs="$vs drill_$a 'never started'"; fi
done
[ "$none" -lt 2 ] || { echo "REFUSED: neither arm has started (no drill_$M, no drill_$C0)" >&2; exit 2; }
[ -z "$split" ] || { echo "NOT VALID: a split pair, a failure outside the method: the final verdicts read$vs. No receipt, no marker, the try gets one retake with its cause printed."; exit 3; }
[ ! -e "$MARK" ] || { echo "REFUSED: $MARK exists ($(cat "$MARK"))" >&2; exit 2; }
P=runs/nf/$TD$PAIR
[ ! -e "$P/receipt.json" ] || { echo "REFUSED: $P/receipt.json exists, one receipt per pair folder" >&2; exit 2; }
mkdir -p "$P" && ln -sfn "$UP../../drills/drill_$M/arm" "$P/M" && ln -sfn "$UP../../drills/drill_$C0/arm" "$P/C0" || exit 1
timeout 900 nice -n 19 "$PY" -I -B - "$P" "$BUILD" "$SRT" "$CASE" "$MCFG" "$MSHA" "$CCFG" "$CSHA" "$WARM" "$ARR" > "$P/pair_check.out" 2>&1 <<'PAIRCHECK'
import json, sys
from pathlib import Path
P, build, srt, case, mcfg, msha, ccfg, csha, warm, arr = sys.argv[1:]
WARM, ARR, MIN = int(warm), int(arr), 0.90
why, win = [], {}
for arm, cfg, ch in (('M', mcfg, msha), ('C0', ccfg, csha)):
    d = Path(P) / arm
    try:
        kv = dict(l.split('=', 1) for l in (d / 'arm.txt').read_text().splitlines() if '=' in l)
        t0 = min(r['t_ns'] for r in map(json.loads, filter(str.strip, (d / 'load.jsonl').read_text().splitlines())) if r.get('ev') == 'start')
    except (OSError, ValueError, KeyError) as e:
        why.append('%s: arm.txt or load.jsonl unusable (%s)' % (arm, e))
        continue
    want = dict(arm=arm, build=build, srt=srt, case=case, config=cfg, config_sha256=ch, warm_s=str(WARM), arrivals_s=str(ARR))
    why += ['%s: %s=%s, want %s' % (arm, k, kv.get(k), v) for k, v in want.items() if kv.get(k) != v]
    win[arm] = (t0 + WARM * 10**9, t0 + (WARM + ARR) * 10**9)
    print('%s arrival window %d to %d ns, node %s' % (arm, win[arm][0], win[arm][1], kv.get('active')))
if len(win) == 2:
    ov = max(0, min(win['M'][1], win['C0'][1]) - max(win['M'][0], win['C0'][0])) / (ARR * 10**9)
    print('overlap=%.3f' % ov)
    if ov < MIN:
        why.append('the arrival windows overlap %.3f of %d s, the pair needs at least %.2f' % (ov, ARR, MIN))
for w in why:
    print('why:', w)
print('PAIR_CHECK', 'NOT VALID' if why else 'OK')
sys.exit(1 if why else 0)
PAIRCHECK
rc=$?; echo "pair_check rc=$rc"; cat "$P/pair_check.out"
case $rc in 0) ;; 1) case $(grep -c '^why: the arrival windows overlap' "$P/pair_check.out") in
    0) echo "NOT VALID: the pair check failed (no receipt, no marker)" ;;
    *) echo "NOT VALID: window overlap under 0.90, a failure outside the method. No receipt, no marker, the try gets one retake with its cause printed." ;; esac; exit 3 ;;
  *) echo "FAILED: the pair check rc=$rc, no marker" >&2; exit 1 ;; esac
timeout 900 nice -n 19 "$PY" -B harness/nofault/nf_pair_h11.py receipt "$P" --warm-s "$WARM" --arrivals-s "$ARR" --ranks "$RANKS" --kind m > "$P/receipt.out" 2>&1
rc=$?; echo "receipt rc=$rc"; cat "$P/receipt.out"
# nf_pair_h11.py returns 0 for a valid receipt and 1 for a written receipt that is not valid, anything else is a tool failure
{ [ "$rc" = 0 ] || [ "$rc" = 1 ]; } && [ -s "$P/receipt.txt" ] || { echo "FAILED: nf_pair_h11.py receipt rc=$rc, no marker" >&2; exit 1; }
timeout 900 nice -n 19 "$PY" -I -B "$JOIN" "$P" > "$P/join_decode.out" 2>&1; echo "join_decode rc=$?"; cat "$P/join_decode.out"
line=$(head -n 1 "$P/receipt.txt")
case "$rc $line " in "0 "*" valid=True "*) ;; *) echo "NOT VALID: $line (no marker)"; exit 3 ;; esac
(set -o noclobber; echo "$(date +%s) $(TZ=America/New_York date '+%F %T %Z') receipt $P: $line" > "$MARK") || { echo "REFUSED: $MARK exists" >&2; exit 2; }
echo "MARKER $MARK: $(cat "$MARK")"
case " $line " in *" target=MET "*) echo "TARGET MET: the no-fault rate M over C0 is at least 0.90" ;;
  *) echo "TARGET MISS: not low overhead, the no-fault rate M over C0 is below 0.90, report it as a cost" ;; esac
exit 0
