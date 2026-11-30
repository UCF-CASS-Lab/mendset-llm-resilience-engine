#!/bin/bash
# Mendset cell entry: TP4, worker stop during decoding, prefix-cache variant.
# Usage: bash harness/drill/cell/gptoss_decode_pc1.sh <draw id> <lane> <plan.json> <slot 1-5> <off|admit> [selector=value ...] [flip_live]
#   The arguments of each cell are in configs/cells/drill_full.tsv. The lane is a letter (F, G, Q, R or S).
# Needs: harness/site.env, NODE_A (active) and NODE_B (spare) of the allocation, SLURM_JOB_ID.
# Builds the server posture from the posture row of the build and runs harness/drill/gptoss_decode_pc1.sh in the foreground.
# Writes runs/drills/drill_<draw id>.out (console copy) and runs/drills/drill_<draw id>/ (the draw folder).
set -u
R0=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd -P) || exit 2
cd "$R0" || exit 2
SELF=$R0/harness/drill/cell/$(basename "${BASH_SOURCE[0]}")
source harness/site.env || exit 2
# the one closed table of both stages. An unknown, repeated or conflicting argument refuses, never a default
parse() {
  local seen=' ' a k
  MODE= SEL=()
  for a in "$@"; do
    case "$a" in
      build=v18rc1|build=v17h2|build=v18rc2|build=v18rc3|build=v18rc4|build=v18rc5|build=v18rc6e5a|shape=W1|shape=W2|shape=W3|shape=W4|shape=K32|shape=C8|shape=C32|shape=C32L|shape=C30|shape=C128|shape=C256|kind=CR-H18|posture=levers|arm=b3|h2=on) k=${a%%=*} ;;
      build=v18d|build=v19d2|build=v19d2b|build=v19d3|build=v19d8c|build=v19d8cgo1pc1|shape=T1|shape=T2) k=${a%%=*} ;;  # dense TP mode, with tp=<model>
      q30=S1M|q30=S512) k=q30 ;;  # the Q30 1048576 pool (YaRN factor 4)
      goss=S1M) k=goss ;;  # the 1048576 pool (YaRN to 1048576, timing only)
      gr=S256|gr=S128|gr=S320) k=gr ;;
      tp=l8b|tp=l70b|tp=q7b|tp=q14b|tp=q32b|tp=q3moe|tp=q235|tp=g45a|tp=goss) k=tp ;;
      parity=dram) k=parity ;;
      load=agentx) k=load ;;
      load=ax11:[1-9]|load=lb11:[1-9]) k=load ;;  # k sessions or streams per rank (h11_longload.py)
      load=sharegpt:*) r=${a#load=sharegpt:}
        [[ $r =~ ^(0|[1-9][0-9]?)(\.[0-9]{0,5}[1-9])?$ ]] \
          && awk -v r="$r" 'BEGIN {exit !(r > 0 && r <= 64)}' || { echo "bad rate $a"; exit 2; }; k=load ;;
      pin_tag=*) [[ ${a#*=} =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || exit 2; k=pin_tag ;;
      stop_from=*) [[ ${a#stop_from=} =~ ^GO\.(AX|LB)\.1M\.ONE$ ]] || { echo "bad $a"; exit 2; }; k=stop_from ;;  # a case of stop_tokens_goss.json
      stop_at=*) [[ ${a#stop_at=} =~ ^(prefill|mixed):[1-9][0-9]{3,6}$ ]] || { echo "bad $a"; exit 2; }; k=stop_at ;;
      lead=*) [[ "${a#lead=}" =~ ^([0-4](\.[0-9]{1,3})?|5(\.0{1,3})?)$ ]] || { echo "bad lead $a"; exit 2; }; k=lead ;;  # the driver's bound
      flip_live|omit_live:*|omit:*)
        [[ $a == flip_live || $a =~ ^omit(_live)?:[0-9]{1,9}$ ]] || exit 2
        k=mode
        ;;
      *) echo "bad argument $a"; exit 2 ;;
    esac
    [[ "$seen" != *" $k "* ]] || { echo "duplicate $k argument"; exit 2; }
    seen+="$k "
    if [[ $k == mode ]]; then MODE=$a; else SEL+=("$a"); fi
  done
}
if [ "${1:-}" != --pane ]; then
  ID=${1:-}; L=${2:-}; PLAN=${3:-}; SLOT=${4:-}; FLAGS=${5:-}
  parse "${@:6}"
  [[ "$ID" =~ ^V18_H15GO[A-Za-z0-9]{1,19}_[0-9]{2}$ ]] || { echo "bad draw id (V18_H15GO<case>_<nn>)"; exit 2; }
  case "$L" in F|G|Q|R|S) : ;; *) echo "lane must be F, G, Q, R or S"; exit 2 ;; esac
  [[ "$PLAN" =~ ^(harness/data/E39/(prep|h8)/plans|harness/data/E39/h10/g45a_plans)/[A-Za-z0-9_.-]+\.json$ && -f "$PLAN" ]] || { echo "the plan must be a file under harness/data/E39/h8/plans"; exit 2; }
  case "$SLOT" in 1|2|3|4|5) : ;; *) echo "slot must be 1 to 5 (five draws per case)"; exit 2 ;; esac
  case "$FLAGS" in off|admit) : ;; *) echo "flags must be off or admit"; exit 2 ;; esac
  case "$MODE" in ''|flip_live|omit_live:*|omit:*) : ;; *) echo "bad mode"; exit 2 ;; esac
  # dense TP mode: build= or, shape T1 or T2 and tp=<model> together or none of them, and flags off (no admission flag)
  tpsel=$(printf '%s\n' "${SEL[@]}" | grep -cE '^(build=(v18d|v19d2|v19d2b|v19d3|v19d8c|v19d8cgo1pc1)|shape=T[12]|tp=.*)$')
  if printf '%s\n' "${SEL[@]}" | grep -qE '^tp='; then
    tpsel=$(printf '%s\n' "${SEL[@]}" | grep -cE '^(build=(v18d|v19d2|v19d2b|v19d3|v19d8c|v19d8cgo1pc1)|shape=(T[12]|C8|C32|C30|C128|C256)|tp=.*)$')
  fi
  tpoff=$(printf '%s\n' "${SEL[@]}" | grep -cE '^h2=')
  [[ $tpsel == 0 || ( $tpsel == 3 && $FLAGS == off && $tpoff == 0 ) ]] || { echo "the TP mode needs build=v18d or v19d2, shape=T1/T2/C8/C32, tp=<model> and flags off, with no h2"; exit 2; }
  if [[ $tpsel != 0 ]] && printf '%s\n' "${SEL[@]}" | grep -qx 'arm=b3'; then
    printf '%s\n' "${SEL[@]}" | grep -qxE 'build=(v19d2b?|v19d3|v19d8c|v19d8cgo1pc1)' || { echo 'the TP mode needs a TP-B3 capable v19d2, v19d2b or v19d3 for arm=b3'; exit 2; }
  fi
  for w in build=v19d8cgo1pc1 tp=goss goss=S1M shape=C128 parity=dram; do
    printf '%s\n' "${SEL[@]}" | grep -qx "$w" || { echo "this launcher needs $w"; exit 2; }
  done
  [[ $FLAGS == off && $(printf '%s\n' "${SEL[@]}" | grep -cE '^(stop_at|q30|gr|arm|kind|posture|h2|pin_tag)=') == 0 ]] \
    || { echo "this launcher takes flags off and no stop_at, q30, gr, arm, kind, posture, h2 or pin_tag"; exit 2; }
  nload=$(printf '%s\n' "${SEL[@]}" | grep -cE '^load=(ax11|lb11):1$'); nstop=$(printf '%s\n' "${SEL[@]}" | grep -cE '^stop_from=')
  if [[ -z $MODE ]]; then
    [[ $nload == 1 && $nstop == 1 && $(printf '%s\n' "${SEL[@]}" | grep -c '^load=') == 1 ]] \
      || { echo "a goss load row needs load=ax11:1 or lb11:1 and stop_from=GO.<AX|LB>.1M.ONE"; exit 2; }
  else
    [[ $MODE == flip_live && $(printf '%s\n' "${SEL[@]}" | grep -cE '^(load|stop_from)=') == 0 ]] \
      || { echo "the goss control is flip_live with no load and no stop_from"; exit 2; }
  fi
  [ ! -e "runs/drills/drill_$ID" ] || { echo "draw id already used"; exit 2; }
  mkdir -p runs/drills || exit 2
  bash "$SELF" --pane $ID $L $PLAN $SLOT $FLAGS ${SEL[*]} $MODE < /dev/null 2>&1 | tee "runs/drills/drill_$ID.out"
  exit "${PIPESTATUS[0]}"
fi
shift
ID=$1; L=$2; PLAN=$3; SLOT=$4; FLAGS=$5
unset E39_DRAW_BUILD E39_DRAW_SHAPE E39_DRAW_KIND E39_DRAW_LEAD_S E39_DRAW_POSTURE E39_DRAW_LOAD E39_DRAW_ARM E39_DRAW_H2  # no selector inherited from the tmux server
unset E39_DRAW_MODE E39_DRAW_MODEL E39_DRAW_PIN_TAG
unset E39_DRAW_STOP_FROM E39_DRAW_STOP_AT
unset E39_DRAW_GR E39_DRAW_C128_TOKENS E39_DRAW_Q30 E39_DRAW_GOSS
unset E39_DRAW_PARITY
parse "${@:6}"
for a in "${SEL[@]}"; do
  case "${a%%=*}" in gr) export E39_DRAW_GR=${a#*=} ;; q30) export E39_DRAW_Q30=${a#*=} ;; goss) export E39_DRAW_GOSS=${a#*=} ;; parity) export E39_DRAW_PARITY=${a#*=} ;; build) export E39_DRAW_BUILD=${a#*=} ;; shape) export E39_DRAW_SHAPE=${a#*=} ;;
    kind) export E39_DRAW_KIND=${a#*=} ;; lead) export E39_DRAW_LEAD_S=${a#*=} ;; posture) export E39_DRAW_POSTURE=${a#*=} ;;
    load) export E39_DRAW_LOAD=${a#*=} ;; arm) export E39_DRAW_ARM=${a#*=} ;; h2) export E39_DRAW_H2=${a#*=} ;;
    pin_tag) export E39_DRAW_PIN_TAG=${a#*=} ;;
    stop_from) export E39_DRAW_STOP_FROM=${a#*=} ;;
    stop_at) export E39_DRAW_STOP_AT=${a#*=} ;;
    tp) export E39_DRAW_MODE=tp E39_DRAW_MODEL=${a#*=} ;; esac
done
[[ ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 && ${E39_DRAW_MODEL:-} == goss && ${E39_DRAW_GOSS:-} == S1M ]] || exit 2  # goss on only
[[ ${E39_DRAW_PIN_TAG:-fs1} == fs1 ]] || exit 2
RUNTIME_BUILD=${E39_DRAW_BUILD/v18rc6e5a/v18rc6}
PIN=${MENDSET_BUILDS}/v19d2/python
[[ ${E39_DRAW_BUILD:-} != v19d2b ]] || PIN=${MENDSET_BUILDS}/v19d2b/python
[[ ${E39_DRAW_BUILD:-} != v19d3 ]] || PIN=${MENDSET_BUILDS}/v19d3/python
if [[ ${E39_DRAW_LOAD:-} == agentx && ${E39_DRAW_SHAPE:-} == W4 ]]
then
  export E39_DRAW_SHAPE=W1 E39_DRAW_H2=on
fi
if [[ ${E39_DRAW_SHAPE:-} == C32L ]]
then
  export E39_DRAW_H2=on
fi
A=${NODE_A:-}
S=${NODE_B:-}
[[ "$A" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$S" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "$A" != "$S" ]] || { echo "set NODE_A and NODE_B to two compute nodes"; exit 2; }
PY=${MENDSET_ENV}/bin/python
CELLS=harness/data/E39/h4/g3b1_cells_S.txt
# the posture row of each build, the driver's CELLS (check posture): its dense row, each pin its own
case ${E39_DRAW_BUILD:-v18rc1} in v18d) CELLS=harness/data/E39/h7/dense_tp_cells.txt ;; v19d2) CELLS=harness/data/E39/h8/dense_tp_cells_v19d2.txt ;;
  v19d2b) CELLS=harness/data/E39/h8/dense_tp_cells_v19d2b.txt ;;
  v19d3) CELLS=harness/data/E39/h8/dense_tp_cells_v19d3.txt ;;
  v19d8c) CELLS=harness/data/E39/h8/dense_tp_cells_v19d8c.txt ;;
  v19d8cgo1pc1) CELLS=harness/data/E39/h8/dense_tp_cells_v19d8cgo1pc1.txt ;;
  v18rc4) CELLS=harness/data/E39/h8/flash_cells_v18rc4.txt ;;
  v18rc6e5a) CELLS=harness/data/E39/h8/flash_cells_v18rc6e5a.txt ;;
  v18rc5) CELLS=harness/data/E39/h8/flash_cells_v18rc5.txt ;; esac
if [[ ${E39_DRAW_BUILD:-} == v18rc10c || ( ${E39_DRAW_BUILD:-} == v19d8c || ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 ) ]]; then
  PIN=${MENDSET_BUILDS}/$RUNTIME_BUILD/python
  [[ ${E39_DRAW_PARITY:?explicit parity selector required} != gpu ]] || CELLS=${CELLS%.txt}_dram.txt
fi
if [[ ${E39_DRAW_MODEL:-} == g45a ]]; then
  [[ ( ${E39_DRAW_BUILD:-} == v19d8c || ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 ) && ${E39_DRAW_PARITY:-} == dram ]] || exit 2
  CELLS=harness/data/E39/h10/g45a_cells_v19d8c.txt
fi
export E39_DRILL_ENV="$(E39_CELLS=$CELLS E39_FLAGS=$FLAGS E39_PIN=$PIN E39_SHAPE=${E39_DRAW_SHAPE:-W1} E39_LOAD=${E39_DRAW_LOAD:-} E39_BUILD=${E39_DRAW_BUILD:-v18rc1} E39_ARM=${E39_DRAW_ARM:-} E39_H2=${E39_DRAW_H2:-} $PY - <<'PY'
import os
from pathlib import Path
row = Path(os.environ.get('E39_CELLS') or 'harness/data/E39/h4/g3b1_cells_S.txt').read_text().splitlines()[1]
cores = {'CUDA_ENABLE_COREDUMP_ON_EXCEPTION', 'CUDA_ENABLE_LIGHTWEIGHT_COREDUMP',
         'CUDA_COREDUMP_FILE', 'CUDA_COREDUMP_GENERATION_FLAGS'}
_SITE_KEYS = {'LD_LIBRARY_PATH': '${MENDSET_ENV}/lib/python3.11/site-packages/nvidia/nccl/lib:${MENDSET_LD_EXTRA}', 'NCCL_SOCKET_IFNAME': '${MENDSET_NET_IF}', 'GLOO_SOCKET_IFNAME': '${MENDSET_NET_IF}', 'FI_PROVIDER': '${MENDSET_FI_PROVIDER}', 'NCCL_NET_OFI_PROVIDER': '${MENDSET_FI_PROVIDER}', 'NCCL_NET_PLUGIN': '${MENDSET_NCCL_NET_PLUGIN}'}
env = {k: os.path.expandvars(_SITE_KEYS.get(k, v)) for k, v in (x.split('=', 1) for x in row.split('|')[3].split(';'))}
for key in cores:
    env.pop(key, None)
env['PYTHONPATH'] = os.environ['E39_PIN']  # the build's pin, the driver refuses any other (driver modes)
env['GHOSTSERVE_LOAD_BARRIER_TIMEOUT_S'] = '2400' if os.environ.get('E39_DRAW_MODEL') == 'g45a' else '3600' if os.environ.get('E39_DRAW_MODEL') == 'q235' else '900'
if os.environ['E39_FLAGS'] == 'admit':
    env['GHOSTSERVE_DSV4_ADMIT_AT_C'] = '1'
# W3 needs a graph of 16 after the resume (the default list is 1,2,4,8), this build reads the list alone. On a
# build W3 and a load take the strict graphs up to the launch peak of 64 per rank (the list must end there)
tp = os.environ.get('E39_DRAW_MODE') == 'tp'  # a TP load adds no V4 graph key (the dense builds refuse them)
if not tp and (os.environ['E39_LOAD'] or os.environ['E39_SHAPE'] in ('W3', 'K32') and os.environ['E39_BUILD'] != 'v17h2'):
    env.update(GHOSTSERVE_DSV4_GRAPHS_STRICT='1', GHOSTSERVE_DSV4_GRAPHS_PEAK_BS='64',
               GHOSTSERVE_DSV4_RECAPTURE_BS='1,8,16,32,64')
elif os.environ['E39_SHAPE'] == 'W3':
    env['GHOSTSERVE_DSV4_RECAPTURE_BS'] = '1,2,4,8,16'
if os.environ['E39_BUILD'] in ('v18rc2', 'v18rc3', 'v18rc4', 'v18rc5', 'v18rc6e5a'):  # its eligible-step counter and H1 (a survivor in prefill at the fault)
    env.update(GHOSTSERVE_GRAPH_SHARE_LOG='1', GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK='1')
if os.environ['E39_BUILD'] in ('v18rc3', 'v18rc4', 'v18rc5', 'v18rc6e5a', 'v19d8cgo1pc1'):  # the fix of its pin, every draw
    env['GHOSTSERVE_DSV4_ADOPT_LOGPROB_FIX'] = '1'
if os.environ['E39_BUILD'] in ('v18rc5', 'v18rc6e5a'):
    env['GHOSTSERVE_DSV4_DIGEST_STICKY'] = '1'
if os.environ['E39_H2'] == 'on':  # H2 and on the traffic rows, with the decode reserve (the driver checks)
    env.update(GHOSTSERVE_DSV4_INGRESS_REPLAY='1', GHOSTSERVE_DSV4_DEFER_FINISH='1', SGLANG_INIT_NEW_TOKEN_RATIO='4',
               SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR='1.0')
if os.environ['E39_ARM'] == 'b3':  # the re-prefill baseline B3 in place of the parity rebuild
    if tp:
        env.pop('GHOSTSERVE_DSV4_RECOVER_KV', None)
        env['GHOSTSERVE_DENSE_TP_RECOVER_KV'] = 'reprefill'
    else:
        env['GHOSTSERVE_DSV4_RECOVER_KV'] = 'reprefill'
import sys
sys.path.insert(0, str(Path('harness/lib').resolve()))
sys.path.insert(0, str(Path('harness/start').resolve()))
import goss_geometry_h15  # noqa: F401  registers the goss geometry into size_defaults in memory (harness part)
from h10_mc_sizing_env import apply as apply_sizing
apply_sizing(env, os.environ['E39_DRAW_MODEL'], os.environ['E39_DRAW_PARITY'])
print(';'.join(k + '=' + v for k, v in env.items()))
PY
)"
[ -n "$E39_DRILL_ENV" ] || { echo "empty E39_DRILL_ENV"; exit 2; }
unset E39_DRILL_CELL_FILE
echo "pane start $ID lane $L plan $PLAN slot $SLOT flags $FLAGS mode ${MODE:-normal} build ${E39_DRAW_BUILD:-v18rc1} shape ${E39_DRAW_SHAPE:-W1} kind ${E39_DRAW_KIND:-none} lead ${E39_DRAW_LEAD_S:-0}${E39_DRAW_POSTURE:+ posture $E39_DRAW_POSTURE}${E39_DRAW_LOAD:+ load $E39_DRAW_LOAD}${E39_DRAW_ARM:+ arm $E39_DRAW_ARM}${E39_DRAW_H2:+ h2 $E39_DRAW_H2}${E39_DRAW_MODE:+ tp $E39_DRAW_MODEL} at $(TZ=America/New_York date '+%F %T %Z')"
exec bash harness/drill/gptoss_decode_pc1.sh "$L" "$A,$S" "$ID" "$PLAN" "$SLOT" ${MODE:+"$MODE"}
