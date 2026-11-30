#!/bin/bash
if [[ ${1:-} == --check-build ]]; then
  [[ $# == 2 ]] || exit 2
  E39_DRAW_BUILD=$2
  refuse() { printf '%s\n' "$*" >&2; exit 2; }
[[ ${E39_DRAW_BUILD:-} == v18rc6e5a || ${E39_DRAW_BUILD:-} == v19d2 || ${E39_DRAW_BUILD:-} == v19d2b || ( ${E39_DRAW_BUILD:-} == v19d3 || ( ${E39_DRAW_BUILD:-} == v19d8c || ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 ) ) ]] || refuse 'E5 build required.'
  printf 'BUILD_ACCEPTED %s\n' "$E39_DRAW_BUILD"
  exit 0
fi
# Mendset draw: TP4, worker stop during decoding, prefix-cache variant.
# Usage: E39_DRILL_ENV="KEY=value;..." bash harness/drill/gptoss_decode_pc1.sh <lane> <node_a>,<node_b> <draw id> <plan.json> <slot 1-5> [flip_live]
#   harness/drill/cell/gptoss_decode_pc1.sh builds E39_DRILL_ENV (the server posture) and the E39_DRAW_* selectors, then runs this.
# Needs: harness/site.env, SLURM_JOB_ID of a running allocation that holds both nodes, ssh to both nodes,
#   runs/ under the clone equal to MENDSET_RUNS, a read-only build tree ${MENDSET_BUILDS}/<build>/python.
# Steps: servers through harness/start/lane.sh (active on node_a, weights-resident spare on node_b), background load,
#   pinned streams, one worker stop at the planned token, recovery wait, teacher and re-prefill checks, reader verdict,
#   lane stop and removal of this launch's parity files in /dev/shm.
# Writes runs/drills/drill_<draw id>/ (driver.log, server logs, h7_verdict.json, final_verdict.txt). Exit 0 on success.
set -Eeuo pipefail
[[ ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 && ${E39_DRAW_MODE:-} == tp && ${E39_DRAW_MODEL:-} == goss ]] \
  || { printf '%s\n' 'This driver runs only build v19d8cgo1pc1, the TP mode and model goss.' >&2; exit 2; }
MAIN=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$MAIN"
source harness/site.env || exit 2
[[ -d runs && "$(cd runs && pwd -P)" == "$(cd "$MENDSET_RUNS" && pwd -P)" ]] \
  || { echo 'runs/ under the clone must be MENDSET_RUNS or a link to it.' >&2; exit 2; }
V=${MENDSET_BUILDS}/v18rc1/python
TOPO=configs/h4_flash_dp4ep4_armed_graphs_recover_deploy_ovl_k128g.json
WANT=7459d1509a7db7dc
HASHREC=harness/data/E39/prep/pinned_v18rc1.hash
PY=${MENDSET_ENV}/bin/python
export PYTHONDONTWRITEBYTECODE=1
bounded() {
  local t=$1 left
  if [[ -n "${CAP_UNTIL:-}" ]]; then left=$((CAP_UNTIL - SECONDS)); (( left > 0 )) || return 124; (( t <= left )) || t=$left; fi
  shift; timeout --kill-after=10 "$t" "$@"
}
say() { printf '[drill %s] %s\n' "${ID:-preflight}" "$*"; }
refuse() { say "$*" >&2; exit 2; }
# stop_from=<case> gives the case's fixed stop token on the stopped rank, the rank, the anchor
# output length and the subset (harness/lib/h15_goss_stop_case.py)
unset E39_DRAW_MAX_NEW E39_DRAW_STOP_TOKEN
CASE_RANK= CASE_TOK= CASE_MAX= CASE_SUBSET= CASE_K=
if [[ -n ${E39_DRAW_STOP_FROM:-} ]]; then
  read -r CASE_RANK CASE_TOK CASE_MAX CASE_SUBSET CASE_K < <(bounded 30 "$PY" harness/lib/h15_goss_stop_case.py . "$E39_DRAW_STOP_FROM" line) || true
  [[ $CASE_RANK =~ ^[0-9]$ && $CASE_TOK =~ ^[1-9][0-9]*$ && $CASE_MAX =~ ^[1-9][0-9]*$ ]] || refuse 'The stop case is not a row of harness/data/E39/h15/stop_tokens_goss.json.'
  [[ $CASE_RANK == 2 && $E39_DRAW_STOP_FROM =~ ^GO\.(AX|LB)\.1M\.ONE$ ]] || refuse 'A goss stop case is GO.<AX|LB>.1M.ONE on rank 2.'
fi
[[ -z ${E39_DRAW_STOP_AT:-} ]] || refuse 'stop_at is not admitted on goss (decode stop only).'
PFMODE= PFC=
if [[ -n ${E39_DRAW_STOP_AT:-} ]]; then
  [[ $E39_DRAW_STOP_AT =~ ^(prefill|mixed):([1-9][0-9]{3,6})$ && -n $CASE_RANK ]] \
    || refuse 'stop_at needs prefill:<tokens> or mixed:<tokens> and a stop_from case.'
  PFMODE=${BASH_REMATCH[1]} PFC=${BASH_REMATCH[2]}
fi
[[ $# -ge 5 && $# -le 6 ]] || refuse 'Expected lane, active,spare, draw id, plan, slot, and optional control.'
LANE=$1 HOSTS=$2 ID=$3 PLAN=$4 SLOT=$5 CTRL=${6:-}
[[ "$SLOT" =~ ^[1-5]$ ]] || refuse 'The slot must be 1 to 5 (at most five draws per case).'
[[ ${E39_DRAW_PIN_TAG:-fs1} == fs1 ]] || refuse 'E5 requires fs1.'
[[ ${E39_DRAW_BUILD:-} == v18rc6e5a || ${E39_DRAW_BUILD:-} == v19d2 || ${E39_DRAW_BUILD:-} == v19d2b || ( ${E39_DRAW_BUILD:-} == v19d3 || ( ${E39_DRAW_BUILD:-} == v19d8c || ${E39_DRAW_BUILD:-} == v19d8cgo1pc1 ) ) ]] || refuse 'E5 build required.'
BUILD=${E39_DRAW_BUILD:-v18rc1} SHAPE=${E39_DRAW_SHAPE:-W1} KIND=${E39_DRAW_KIND:-}
case "$BUILD" in
  v18rc1) ;;
  v17h2) V=${MENDSET_BUILDS}/v17h2/python WANT=250f86fb373e141a HASHREC=harness/data/E39/h4/pinned_v17h2.hash ;;
  v18rc2) V=${MENDSET_BUILDS}/v18rc2/python WANT=a2b02b4aa6053fd5 HASHREC=harness/data/E39/prep/pinned_v18rc2.hash ;;
  v18d|v19d2|v19d2b|v19d3|v19d8c|v19d8cgo1pc1|v18rc4|v18rc5|v18rc6e5a) if [[ $BUILD == v18rc4 || $BUILD == v18rc5 || $BUILD == v18rc6e5a ]]; then [[ -z ${E39_DRAW_MODE:-} ]] || refuse 'A Flash build is never E39_DRAW_MODE=tp.'
    else [[ ${E39_DRAW_MODE:-} == tp ]] || refuse "The $BUILD build runs only with E39_DRAW_MODE=tp."; fi
    TAG=${E39_DRAW_PIN_TAG:-fs1}
    [[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || refuse 'Invalid pin tag.'
    RUNTIME_BUILD=${BUILD/v18rc6e5a/v18rc6}
    V=${MENDSET_BUILDS}/v19d2/python HASHREC=harness/data/E39/prep/pinned_$BUILD.hash
    [[ $BUILD != v19d2b ]] || V=${MENDSET_BUILDS}/v19d2b/python  # its own pin
    [[ $BUILD != v19d3 ]] || V=${MENDSET_BUILDS}/v19d3/python  # its own pin
    if [[ ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ]]; then V=${MENDSET_BUILDS}/$BUILD/python; fi
    [[ -f $HASHREC ]] || refuse "The $BUILD hash record is absent, a link or writable."
    WANT=$(bounded 20 cat "$HASHREC") || refuse "The $BUILD hash record is unreadable."
    # 16 bytes, or 17 with one newline (command substitution strips every trailing newline)
    RECSZ=$(bounded 20 stat -c %s "$HASHREC") || refuse "The $BUILD hash record is unreadable."
    [[ $WANT =~ ^[0-9a-f]{16}$ && ( $RECSZ == 16 || $RECSZ == 17 ) ]] || refuse "The $BUILD hash record is not one line of 16 hex digits."
    RPATCH=none ;;
  v18rc3) V=${MENDSET_BUILDS}/v18rc3/python WANT=96925a93b6d80bd1 HASHREC=harness/data/E39/prep/pinned_v18rc3.hash ;;
  *) refuse 'E39_DRAW_BUILD must be v18rc1, v18rc2, v18rc3, v18rc4, v18rc5, v17h2, v18d or v19d2.' ;;
esac
if [[ $BUILD == v18rc10c || ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ]]; then
  [[ ${E39_DRAW_PARITY:?explicit parity selector required} == dram ]] || refuse 'Unknown parity backend.'
  export E39_DRAW_PARITY=${E39_DRAW_PARITY:?explicit parity selector required}
fi
START_S=1200
CLIENT_S=450 HTTP_S=420 READY_S=300 TEACH_S=300 REPRE_S=300 LIFE_S=2700 SLOT_S=5400
case "$SHAPE" in
  W1) RANKS_CSV=0,1,2,3,3 ;;
  W2) RANKS_CSV=0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3 ;;
  W3) RANKS_CSV=0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3,3 TOPO=configs/h5_flash_dp4ep4_armed_graphs_recover_ctx256k.json TEACH_S=900 LIFE_S=4200 SLOT_S=6900 ;;
  C8|C32|C32L|C30|C128|C256) RANKS_CSV=0,1,2,3
      CLIENT_S=900 HTTP_S=600 READY_S=600 TEACH_S=900 REPRE_S=600 LIFE_S=5700 SLOT_S=8400
      if [[ $SHAPE == C32 || $SHAPE == C32L ]]; then TEACH_S=1800 LIFE_S=6600 SLOT_S=9300; fi
      if [[ ${E39_DRAW_MODE:-} == tp ]]; then RANKS_CSV=0;
      else [[ $SHAPE == C8 || $SHAPE == C32 || $SHAPE == C32L ]] || refuse 'C30 and C128 are TP context shapes.'; fi ;;
  K32) TOPO=configs/h5_flash_dp4ep4_armed_graphs_recover_ctx256k.json
      RANKS_CSV=$(printf '0,%.0s' {1..32})$(printf '1,%.0s' {1..32})$(printf '2,%.0s' {1..32})$(printf '3,%.0s' {1..31})3
      CLIENT_S=900 HTTP_S=600 READY_S=600 TEACH_S=3600 REPRE_S=900 LIFE_S=8700 SLOT_S=11400
      ;;
  W4) RANKS_CSV=0,1,2,3 TOPO=configs/h5_flash_dp4ep4_armed_graphs_recover_ctx256k.json
      CLIENT_S=900 HTTP_S=600 READY_S=600 TEACH_S=3600 REPRE_S=600 LIFE_S=8400 SLOT_S=11100 ;;
  # dense TP: T1 4 and T2 32 unpinned streams of 8192 prompt ids on one TP4 instance, every stream
  # interrupted. LIFE_S by the W4 formula: launch 1200, client 900, outcome 720, teacher 900, re-prefill 600, plus 1380 s
  T1|T2) [[ ${E39_DRAW_MODE:-} == tp ]] || refuse 'The T1 and T2 shapes run only with E39_DRAW_MODE=tp.'
      RANKS_CSV=0,0,0,0 CLIENT_S=900 HTTP_S=600 READY_S=600 TEACH_S=900 REPRE_S=600 LIFE_S=5700 SLOT_S=8400
      [[ $SHAPE == T1 ]] || RANKS_CSV=0$(printf ',0%.0s' {1..31}) ;;
  *) refuse 'E39_DRAW_SHAPE must be W1, W2, W3, W4, C8, C32, T1 or T2.' ;;
esac
LEAD_S=${E39_DRAW_LEAD_S:-0}
[[ "$LEAD_S" =~ ^([0-4](\.[0-9]{1,3})?|5(\.0{1,3})?)$ ]] || refuse 'E39_DRAW_LEAD_S must be 0 to 5 seconds.'
LOAD=${E39_DRAW_LOAD:-} BG_RATE= BG_S=1440 BG_WARMUP_S=300 BG_REQ_S=
H11_REG= H11_LEVEL=
BG_CLIENT=harness/lib/bg_load.py STOP_CLIENT=harness/lib/random_stop.py AGX_SUBSET=
case "$LOAD" in
  '') unset E39_DRAW_LOAD ;;
  sharegpt:*)
    BG_RATE=${LOAD#sharegpt:}
    [[ $BG_RATE =~ ^(0|[1-9][0-9]?)(\.[0-9]{0,5}[1-9])?$ ]] \
      && awk -v r="$BG_RATE" 'BEGIN {exit !(r > 0 && r <= 64)}' \
      || refuse 'ShareGPT rate must be a canonical decimal in (0, 64], at most six fractional digits.'
    if [[ ${E39_DRAW_MODE:-} == tp ]]; then
      [[ $SHAPE =~ ^(T[12]|C8|C32|C30|C128)$ && -z $KIND && -z $CTRL ]] || refuse 'load=sharegpt in the TP mode runs T1, T2, C8 or C32 with no kind and no control.'
    else
      [[ ( $SHAPE == W1 || $SHAPE == C32L ) && -z $KIND && -z $CTRL && $BUILD != v17h2 ]] || refuse 'load=sharegpt runs the W1 shape with no kind and no control, never on v17h2.'
    fi
    # The old lead was 60 s. Increase both lifetime bounds by the same 240 s as the arrival window.
    LIFE_S=$((LIFE_S + 600)) SLOT_S=$((SLOT_S + 600))
    export E39_DRAW_LOAD ;;
  agentx)
    if [[ $SHAPE == W4 ]]
    then
      SHAPE=W1
      export E39_DRAW_SHAPE=W1 E39_DRAW_H2=on
    fi
    [[ $SHAPE == W1 && -z $KIND && -z $CTRL && $BUILD =~ ^v18rc(3|4|5|6e5a)$ && ${E39_DRAW_H2:-} == on && $SLOT =~ ^[123]$ && $LEAD_S == 0 ]] \
      || refuse 'load=agentx requires W1, v18rc3, v18rc4 or v18rc5, h2=on, slots 1 to 3, lead=0, no kind and no control.'
    TOPO=configs/h5_flash_dp4ep4_armed_graphs_recover_ctx256k.json
    BG_CLIENT=harness/lib/agentx_load.py STOP_CLIENT=$BG_CLIENT
    AGX_SUBSET=harness/data/E39/prep/plans/agentx_subset.json
    CLIENT_S=900 HTTP_S=840 READY_S=600 BG_S=2400 LIFE_S=6600 SLOT_S=9300
    export E39_DRAW_LOAD ;;
  ax11:*|lb11:*)
    # k resident AgentX sessions (ax11) or LongBench v2 streams (lb11) on the one TP instance
    # (the dense subsets name DP rank 0 only), around the one pinned anchor of the context plan, on
    H11_LEVEL=${LOAD#*:}
    [[ $H11_LEVEL =~ ^[1-9]$ && ${E39_DRAW_MODE:-} == tp && -z $KIND && -z $CTRL && -z ${E39_DRAW_ARM:-} && ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) && $SLOT =~ ^[123]$ ]] \
      || refuse 'load=ax11:<k> or lb11:<k> requires k 1 to 9, the TP mode, v19d8c, slots 1 to 3, no kind, arm or control.'
    if [[ -n $CASE_RANK && $CASE_SUBSET != - ]]; then AGX_SUBSET=$CASE_SUBSET H11_LEVEL=$CASE_K  # the subset of the case
    else
    case "${LOAD%%:*}:${E39_DRAW_MODEL:-}:$SHAPE" in
      ax11:l70b:C128) AGX_SUBSET=harness/data/E39/h11/loads/ax_gr_p258k.json ;;
      lb11:l70b:C128) AGX_SUBSET=harness/data/E39/h11/loads/lb_gr_p258k.json ;;
      ax11:q235:C256) AGX_SUBSET=harness/data/E39/h11/loads/ax_q235_p258k.json ;;
      lb11:q235:C256) AGX_SUBSET=harness/data/E39/h11/loads/lb_q235_p258k.json ;;
      ax11:q3moe:C128) AGX_SUBSET=harness/data/E39/h11/loads/ax_q235_p258k.json ;;  # Q30 (q30=S1M, checked below)
      lb11:q3moe:C128) AGX_SUBSET=harness/data/E39/h11/loads/lb_q235_p258k.json ;;
      *) refuse 'The dense long loads run GR (l70b C128 with gr) or Q235 (C256) only.' ;;
    esac
    fi
    H11_REG=harness/data/E39/h11/loads/REGISTERED.sha256
    [[ -z $CASE_RANK ]] || H11_REG=harness/data/E39/h12/loads/REGISTERED.sha256
    if [[ ${E39_DRAW_MODEL:-} == goss ]]; then
      [[ -n $CASE_RANK && $AGX_SUBSET =~ ^harness/data/E39/h15/loads/(ax|lb)_goss_1m_r1\.json$ && $H11_LEVEL == 1 && ${LOAD#*:} == 1 ]] \
        || refuse 'A goss load needs stop_from=GO.<AX|LB>.1M.ONE, its h15 subset and one session (load ax11:1 or lb11:1).'
      H11_REG=harness/data/E39/h15/loads/REGISTERED_goss_r1.sha256
    fi
    BG_CLIENT=harness/lib/h11_longload.py BG_S=2400
    export E39_DRAW_LOAD E39_DRAW_H11_SUBSET=$AGX_SUBSET E39_DRAW_H11_REG=$H11_REG ;;
  *) refuse 'E39_DRAW_LOAD must be unset, sharegpt:<rate>, or a registered agentx kind.' ;;
esac
[[ $SHAPE != C32L || $LOAD == sharegpt:* ]] || refuse 'C32L requires the registered SGM ShareGPT background.'
# B3 arm: the re-prefill baseline on only, the W1, W2 and W4 shapes of the kill rows, closed loop
ARM=${E39_DRAW_ARM:-}
case "$ARM" in
  '') unset E39_DRAW_ARM ;;
  # B3 under the background traffic of ours (a load runs the W1 shape, checked above), the same clocks and reader
  b3) [[ -z $KIND && ( -z $CTRL || ( ${E39_DRAW_MODE:-} == tp && $CTRL =~ ^omit:[0-9]{1,9}$ ) ) && ( ( $BUILD =~ ^v18rc(2|3|4|5|6e5a)$ && $SHAPE =~ ^(W[124]|K32|C8|C32|C32L)$ ) ||
            ( ${E39_DRAW_MODE:-} == tp && $BUILD =~ ^(v19d2b?|v19d3|v19d8c|v19d8cgo1pc1)$ && $SHAPE =~ ^(T[12]|C8|C32|C30|C128)$ ) ) ]] \
        || refuse 'arm=b3 needs v18rc2/3/4 on W1/W2/W4/C8/C32, or a TP-B3 capable v19d2 on T1/T2/C8/C32, without kind or control.'
    export E39_DRAW_ARM ;;
  *) refuse 'E39_DRAW_ARM must be unset or b3.' ;;
esac
case "$KIND" in
  '') ;;
  CR-H18) [[ $BUILD == v17h2 && $SHAPE == W1 && -z "$CTRL" ]] || refuse 'CR-H18 runs the closed W1 shape on v17h2 only, with no control.'
    TOPO=configs/h18_flash_dp4ep4_armed_graphs_coredump_k128g.json RANKS_CSV=0,1,2,3
    # a stop not confirmed in 30 s or a full /tmp stops every later CR-H18 draw until its latch file is removed
    ! compgen -G 'runs/drills/h18_stop_unconfirmed.*' > /dev/null && [[ ! -e runs/drills/h18_campaign.STOP ]] \
      || refuse 'A CR-H18 latch is present (runs/drills/h18_stop_unconfirmed.* or h18_campaign.STOP).' ;;
  *) refuse 'E39_DRAW_KIND must be unset or CR-H18.' ;;
esac
# dense TP mode: its own build, shapes, labels and topologies, so a TP draw never pools with a V4 draw. RECORDS is the
# model's manifest size. Unset, the mode variables stay absent from the environment
DMODE=${E39_DRAW_MODE:-} MODEL=${E39_DRAW_MODEL:-} RECORDS= CLIENT_RANKS=0,1,2,3 TPTARGET=
case "$DMODE" in
  '') [[ -z $MODEL ]] || refuse 'E39_DRAW_MODEL is set without E39_DRAW_MODE=tp.'
    unset E39_DRAW_MODE E39_DRAW_MODEL ;;
  tp) [[ $BUILD =~ ^(v18d|v19d2|v19d2b|v19d3|v19d8c|v19d8cgo1pc1)$ && $SHAPE =~ ^(T[12]|C8|C32|C30|C128|C256)$ && -z $KIND && -z ${E39_DRAW_POSTURE:-} ]] \
        || refuse 'E39_DRAW_MODE=tp runs T1, T2, C8 or C32 on v18d or v19d2, with no kind or posture.'
    case "$MODEL" in
      l8b) RECORDS=64 ;; l70b) RECORDS=160 ;; q7b) RECORDS=56 ;; q14b) RECORDS=96 ;; q32b) RECORDS=128 ;; q3moe) RECORDS=96 ;; g45a) RECORDS=92 ;; q235) RECORDS=188 ;;
      goss) RECORDS=72 ;;  # one MHATokenToKVPool over 36 layers, mha_k and mha_v each
      *) refuse 'E39_DRAW_MODEL must be l8b, l70b, q7b, q14b, q32b, q3moe or q235.' ;;
    esac
    # L70B is a TP case again, its config tokens
    TOPO=configs/dense_tp4_${MODEL}_armed_graphs_recover.json CLIENT_RANKS=0 TPTARGET=0
    # The aligned base recipe retains the model's pool and context limit. Never inflate either for a point.
    [[ $SHAPE != C128 || $MODEL == l70b || $MODEL == q3moe || $MODEL == g45a || $MODEL == q235 || $MODEL == goss ]] || refuse 'C128 is registered for L70B, Q3MOE, G45A, Q235 and GOSS.'
    [[ $MODEL != goss || ( $SHAPE == C128 && $BUILD == v19d8cgo1pc1 && -z ${E39_DRAW_GR:-} && -z ${E39_DRAW_Q30:-} ) ]] || refuse 'The goss model runs only C128 on v19d8cgo1pc1, with no gr or q30 selector.'
    [[ $SHAPE != C256 || $MODEL == q235 ]] || refuse 'C256 is registered only for Q235.'
    [[ $SHAPE != C30 || $MODEL == q32b ]] || refuse 'C30 is registered only for Q32B.'
    [[ $MODEL != q32b || $SHAPE != C32 ]] || refuse 'Q32B uses C30 within its 32768-token context limit.'
    if [[ $SHAPE == C128 || $SHAPE == C256 ]]; then TEACH_S=3600 LIFE_S=$((LIFE_S + 2700)) SLOT_S=$((SLOT_S + 2700)); fi
    case ${E39_DRAW_GR:-} in
      '') unset E39_DRAW_GR E39_DRAW_C128_TOKENS ;;
      S256|S128|S320) [[ $MODEL == l70b && $SHAPE == C128 ]] || refuse 'E39_DRAW_GR runs only the l70b C128 recipe.'
        TOPO=configs/h11_gr_tp4_armed_graphs_recover.json E39_DRAW_C128_TOKENS=122880
        if [[ $E39_DRAW_GR == S256 ]]; then
          E39_DRAW_C128_TOKENS=245760 TEACH_S=$((TEACH_S + 1800)) LIFE_S=$((LIFE_S + 1800)) SLOT_S=$((SLOT_S + 1800))
        fi
        if [[ $E39_DRAW_GR == S320 ]]; then  # the 327680 pool, 307200 prompt tokens, 2700 s more
          TOPO=configs/h11_gr320_tp4_armed_graphs_recover.json
          E39_DRAW_C128_TOKENS=307200 TEACH_S=$((TEACH_S + 2700)) LIFE_S=$((LIFE_S + 2700)) SLOT_S=$((SLOT_S + 2700))
        fi
        export E39_DRAW_GR E39_DRAW_C128_TOKENS ;;
      *) refuse 'E39_DRAW_GR must be S256, S128 or S320.' ;;
    esac
    # E39_DRAW_Q30 runs Qwen3-30B-A3B-Instruct-2507 on the
    # q3moe C128 recipe (its h9_context plan, MAX_NEW 3584, 96 records) with the Q30 topology of 1048576 tokens (YaRN
    # factor 4 in its launch command). S1M sends 983040 prompt tokens. The 1M prefill (about 310 s estimated from GR.S256)
    # gets 1800 s client, HTTP and ready bounds and 1800 s more teacher, so LIFE_S and SLOT_S grow by 3600 s.
    case ${E39_DRAW_Q30:-} in
      '') unset E39_DRAW_Q30 ;;
      S1M|S512|S256) [[ $MODEL == q3moe && $SHAPE == C128 && -z ${E39_DRAW_GR:-} ]] || refuse 'E39_DRAW_Q30 runs only the q3moe C128 recipe.'
        TOPO=configs/h11_q30_tp4_armed_graphs_recover.json E39_DRAW_C128_TOKENS=983040
        # S512 is pool 524288 with the same YaRN overlay and 491520 tokens, S256 the native pool 262144 with
        # 237568 tokens (decode room for MAX_NEW 3584 inside 0.95 of the pool). Both keep the S1M bounds below.
        if [[ $E39_DRAW_Q30 == S512 ]]; then TOPO=configs/h11_q30s512_tp4_armed_graphs_recover.json E39_DRAW_C128_TOKENS=491520; fi
        if [[ $E39_DRAW_Q30 == S256 ]]; then TOPO=configs/h11_q30s256_tp4_armed_graphs_recover.json E39_DRAW_C128_TOKENS=237568; fi
        # under ax11 or lb11 the anchor is 41 tokens, so only the 1M pool's ready bound applies
        if [[ -n $H11_REG ]]; then READY_S=1800
        else CLIENT_S=2700 HTTP_S=1800 READY_S=1800 TEACH_S=$((TEACH_S + 1800)) LIFE_S=$((LIFE_S + 3600)) SLOT_S=$((SLOT_S + 3600)); fi
        export E39_DRAW_Q30 E39_DRAW_C128_TOKENS ;;
      *) refuse 'E39_DRAW_Q30 must be S1M, S512 or S256.' ;;
    esac
    case ${E39_DRAW_GOSS:-} in
      '') [[ $MODEL != goss ]] || refuse 'The goss model needs goss=S1M.'
        unset E39_DRAW_GOSS ;;
      S1M) [[ $MODEL == goss && $SHAPE == C128 && -z ${E39_DRAW_GR:-} && -z ${E39_DRAW_Q30:-} ]] || refuse 'E39_DRAW_GOSS runs only the goss C128 recipe.'
        TOPO=configs/h15_goss_tp4_armed_graphs_recover.json E39_DRAW_C128_TOKENS=983040
        if [[ -n $H11_REG ]]; then READY_S=1800
        else CLIENT_S=2700 HTTP_S=1800 READY_S=1800 TEACH_S=$((TEACH_S + 1800)) LIFE_S=$((LIFE_S + 3600)) SLOT_S=$((SLOT_S + 3600)); fi
        STOP_CLIENT=harness/lib/h15_goss_random_stop.py
        export E39_DRAW_GOSS E39_DRAW_C128_TOKENS ;;
      *) refuse 'E39_DRAW_GOSS must be S1M.' ;;
    esac
    [[ $MODEL != q7b && $MODEL != q14b ]] || refuse 'This model was dropped.'
    [[ $MODEL != q235 || ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ]] || refuse 'Q235 runs on v19d8c.'
    if [[ $MODEL == q235 ]]; then START_S=3600 LIFE_S=$((LIFE_S + 2400)) SLOT_S=$((SLOT_S + 2400)); fi
    export E39_DRAW_MODE E39_DRAW_MODEL E39_DRAW_RECORDS=$RECORDS ;;
  *) refuse 'E39_DRAW_MODE must be unset or tp.' ;;
esac
if [[ -n $H11_REG ]]; then  # one anchor of 41 prompt tokens (the B4 baselines' anchor), GR needs its gr topology
  [[ $MODEL == q235 || -n ${E39_DRAW_GR:-} || ${E39_DRAW_Q30:-} =~ ^S(1M|512)$ || ${E39_DRAW_GOSS:-} == S1M ]] || refuse 'The GR long-load row needs gr=S128 or gr=S256 (the 262144 pool), the Q30 one q30=S1M or q30=S512 (the 524288 pool of the reused 512K baselines).'
  [[ ${E39_DRAW_GR:-S128} =~ ^S(128|256)$ ]] || refuse 'The GR long loads run on the 262144 pool only.'
  E39_DRAW_C128_TOKENS=41 CLIENT_S=900 HTTP_S=840 LIFE_S=$((LIFE_S + 1200)) SLOT_S=$((SLOT_S + 1200))
  export E39_DRAW_C128_TOKENS
fi
select_recipe() {
  local base=$1 candidate
  if [[ $DMODE == tp && $ARM == b3 ]]
  then
    base=${base%.json}_b3.json
  fi
  candidate=${base%.json}_${BUILD}.json
  if [[ -n $CTRL && -f ${base%.json}_${BUILD}_ctl.json ]]; then
    candidate=${base%.json}_${BUILD}_ctl.json
  fi
  if [[ $MODEL == goss && -n $CTRL ]]; then candidate=${base%.json}_${BUILD}_ctl.json; fi
  if [[ ( $BUILD == v18rc10c || ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ) && ${E39_DRAW_PARITY:?explicit parity selector required} == dram ]]; then candidate=${candidate%.json}_dram.json; fi
  if [[ -f $candidate ]]; then TOPO=$candidate
  elif [[ $BUILD == v19d2 || $BUILD == v19d2b || ( $BUILD == v19d3 || ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ) || $BUILD == v18rc5 || $BUILD == v18rc6e5a ]]; then
    refuse "The $BUILD draw requires a build-suffixed recipe: $candidate"
  else TOPO=$base; fi
}
select_recipe "$TOPO"
bounded 30 "$PY" harness/lib/h15_gopc_contract.py pc1-config "$TOPO" >&2 \
  || refuse "The recipe $TOPO lacks the pool check flag, the PC1 pin or the PC1 wrapper in a launch_cmd."
if [[ $ARM != b3 && -v GHOSTSERVE_DENSE_TP_RECOVER_KV ]]
then
  refuse 'The inherited dense recovery key is forbidden outside B3.'
fi
if [[ $DMODE == tp && -v GHOSTSERVE_DSV4_RECOVER_KV ]]
then
  refuse 'The inherited Flash recovery key is forbidden on TP.'
fi
PLAN_REGISTRY=harness/data/E39/prep/plans/REGISTERED.sha256
if [[ $BUILD == v19d2 || $BUILD == v18rc5 || $BUILD == v18rc6e5a || ${PLAN:-} == harness/data/E39/h8/plans/* || ( $BUILD == v18d && -f harness/data/E39/h8/plans/REGISTERED.sha256 ) ]]
then
  PLAN_REGISTRY=harness/data/E39/h8/plans/REGISTERED.sha256
fi
if [[ $LOAD == agentx ]]
then
  AGX_SUBSET=${PLAN_REGISTRY%/*}/agentx_subset.json
fi
MAX_NEW=1024
[[ $MODEL != g45a ]] || MAX_NEW=4096
if [[ $DMODE == tp && $SHAPE =~ ^C(8|30|32|128|256)$ ]]; then MAX_NEW=512; fi
# the L70B and Q3MOE context cells on run their h9_context plan, MAX_NEW of random_stop.H9_CONTEXT
# (planmatch requires this value, the Python MAX_NEW and the plan's max_new to be equal)
if [[ $DMODE == tp && $BUILD =~ ^v19d(2b|3|8c|8ch13c1|8cgo1pc1)$ && $MODEL =~ ^(l70b|q3moe|q235|goss)$ && $SHAPE =~ ^C(8|32|128|256)$ ]]; then
  case $MODEL.$SHAPE in l70b.C128) MAX_NEW=1536 ;; l70b.*) MAX_NEW=2560 ;; q3moe.C128|goss.C128) MAX_NEW=3584 ;; q235.*) MAX_NEW=2560 ;; *) MAX_NEW=6144 ;; esac
fi
if [[ -n $CASE_RANK ]]; then  # the case's anchor output length, each bound grows by its decode at 30 tokens/s
  x=$(( CASE_MAX > MAX_NEW ? (CASE_MAX - MAX_NEW) / 30 : 0 ))
  MAX_NEW=$CASE_MAX CLIENT_S=$((CLIENT_S + x)) HTTP_S=$((HTTP_S + x)) READY_S=$((READY_S + x)) LIFE_S=$((LIFE_S + x)) SLOT_S=$((SLOT_S + x))
  # the B4K pool of 512K and 1M, through select_recipe so the build-suffixed parity recipe stays
  [[ $DMODE == tp || ${W4_TOKENS:-0} -lt 520192 ]] || select_recipe configs/h9_flash_dp4ep4_armed_graphs_recover_ctx1m.json
  export E39_DRAW_MAX_NEW=$MAX_NEW E39_DRAW_STOP_TOKEN=$CASE_TOK
fi
if [[ $PFMODE == mixed && ${E39_DRAW_STOP_FROM:-} =~ ^Q30\.(AX|LB)\.512K\.ONE$ ]]
then
  SLOT_S=$((2416 + 600))
fi
if [[ $MODEL == goss ]]
then
  if [[ -n $H11_REG ]]
  then
    CLIENT_S=1280 HTTP_S=1220 READY_S=540 BG_S=5660 BG_REQ_S=2920 LIFE_S=11420 SLOT_S=7710
  else
    SLOT_S=$((4500 + 600))
  fi
fi
LEGACY=0
if [[ $BUILD == v18rc1 && $SHAPE == W1 && -z $KIND && -z $LOAD ]]; then LEGACY=1; fi
export E39_DRAW_BUILD=$BUILD E39_DRAW_SHAPE=$SHAPE E39_DRAW_KIND=$KIND E39_DRAW_LEAD_S=$LEAD_S
# levers mode: posture=levers adds the seven lever flags at 1 (check posture), on only and never with CR-H18.
# Unset is the standard posture and the variable stays absent from the environment
if [[ $MODEL == g45a ]]; then
  [[ ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) && ${E39_DRAW_PARITY:-} == dram ]] || refuse 'GLM requires v19d8c GPU protection.'
  START_S=2400
  PLAN_REGISTRY=harness/data/E39/h10/g45a_plans/REGISTERED.sha256
  STOP_CLIENT=harness/lib/h15_goss_random_stop.py
  case $SHAPE in C128) MAX_NEW=6400 ;; C8|C32) MAX_NEW=8448 ;; esac
fi
POSTURE=${E39_DRAW_POSTURE:-}
case "$POSTURE" in
  '') unset E39_DRAW_POSTURE ;;
  levers) [[ $BUILD == v17h2 && -z $KIND ]] || refuse 'posture=levers runs on v17h2 only, never with CR-H18.'
    export E39_DRAW_POSTURE ;;
  *) refuse 'E39_DRAW_POSTURE must be unset or levers.' ;;
esac
PLANOUT=$(bounded 30 "$PY" - "$PLAN" "$SLOT" "$LEGACY" <<'PYPLAN'
import os, sys
sys.path.insert(0, 'harness/lib')
import h15_goss_random_stop as random_stop
from pathlib import Path
from h15_gopc_contract import plan_registry
registry = plan_registry(Path('.'), os.environ.get('E39_DRAW_BUILD', 'v18rc1'), sys.argv[1])
try:
    loader = random_stop.load
    if os.environ.get('E39_DRAW_LOAD') == 'agentx':
        import agentx_load
        loader = agentx_load.load_plan
        agentx_load.load_subset(registry.parent / 'agentx_subset.json',
                               registry, int(sys.argv[2]))
    if os.environ.get('E39_DRAW_LOAD', '').split(':')[0] in ('ax11', 'lb11'):  # the subset and level
        import h11_longload
        h11_longload.load(os.environ['E39_DRAW_H11_SUBSET'], os.environ['E39_DRAW_H11_REG'], int(sys.argv[2]),
                          int(os.environ['E39_DRAW_LOAD'].split(':')[1]))
    plan = loader(sys.argv[1], registry)
except (random_stop.Refused, ValueError, IndexError) as e:
    raise SystemExit(f'random_stop: REFUSED: {e}')
if plan['schema'] not in (random_stop.SCHEMA2, random_stop.SCHEMA_CONTEXT, random_stop.SCHEMA_CONTEXT_H9) and (sys.argv[3] != '1' or plan['tp'] != 4 or not 0 < plan['delay_max_s'] <= 6):
    raise SystemExit('The plan must be a v2 plan, or in the base v18rc1 W1 draw a v1 plan for 4 ranks with a delay window in (0, 6] s.')
print(plan['slots'][int(sys.argv[2]) - 1]['rank'], 'v2' if plan['schema'] in (random_stop.SCHEMA2, random_stop.SCHEMA_CONTEXT, random_stop.SCHEMA_CONTEXT_H9) else 'v1')
PYPLAN
) || refuse 'The plan does not verify, is not registered, or does not fit this driver.'
RANK=${PLANOUT% *} PLANV=${PLANOUT#* }
[[ "$HOSTS" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*,[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || refuse 'Expected two compute host names.'
H1=${HOSTS%,*} H2=${HOSTS#*,}
[[ "$H1" != "$H2" ]] || refuse 'Active and spare must differ.'
[[ "$ID" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ ]] || refuse 'Invalid draw id.'
[[ "$RANK" =~ ^[123]$ ]] || refuse 'The stopped rank must be 1, 2, or 3.'
[[ -z "$CTRL" || "$CTRL" == flip_live || "$CTRL" =~ ^omit_live:[0-9]{1,9}$ || ( $DMODE == tp && "$CTRL" =~ ^omit:[0-9]{1,9}$ ) ]] || refuse 'Unknown control.'
SCRIPT_SHA=$(bounded 20 sha256sum "${BASH_SOURCE[0]}")
REVIEW_SHA=${SCRIPT_SHA%% *}
# Keep the starter path in the owner's command line.
WRAPPER=${BASH_SOURCE[0]}
JOB=${SLURM_JOB_ID:-}
[[ "$JOB" =~ ^[0-9]+$ ]] || refuse 'SLURM_JOB_ID must hold one numeric job id.'
LANE_DIR=$(MENDSET_LANE=$LANE bash harness/start/lane.sh dir "$H1")
LOGS=$LANE_DIR/logs
[[ -z $PFMODE ]] || export E39_PF_LOGS=$LOGS  # the live server logs the prefill trigger reads
D=$MAIN/runs/drills/drill_$ID
bounded 20 mkdir "$D" || refuse 'The evidence directory already exists or cannot be created.'
exec > >(tee -a "$D/driver.log") 2>&1
# the ownership judge reads every script-like token of every process's
# arguments on this host and fails closed on one it cannot read. The probe bodies therefore travel on stdin.
cat > "$D/probe.body" <<'SHPROBE'
n=$(pgrep -u "$(id -u)" -fc "[s]glang|[g]hostserve_coordinator.py|[g]hostserve_node_watcher.py"); r=$?; a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); ar=$?; printf "PGREP %s %s APPS %s %s\n" "$r" "$n" "$ar" "$(printf "%s" "$a" | grep -c .)"
SHPROBE
cat > "$D/shm.body" <<'SHSHM'
pgrep -u "$(id -u)" -f "[s]glang|[g]hostserve_coordinator.py|[g]hostserve_node_watcher.py" >/dev/null
r=$?
[ "$r" = 1 ] || exit 2
a=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || exit 2
[ -z "$a" ] || exit 2
lid=$1
find /dev/shm -maxdepth 1 -type f -uid "$(id -u)" \( -name "ghostserve_e39_*_${lid}_rank*" -o -name "e39bar_${lid}*" \) -delete || exit 3
left=$(find /dev/shm -maxdepth 1 -type f -uid "$(id -u)" \( -name "ghostserve_e39_*_${lid}_rank*" -o -name "e39bar_${lid}*" \) -print -quit) || exit 4
[ -z "$left" ] || exit 5
if [[ ${2:-} != '' ]]; then
  bash "${2}/harness/start/cleanup_h10.sh" "${3:?python}" cleanup-launch --draw-dir "${2}/logs/dram" --launch-id "$1" || exit 2
fi
echo SHM_CLEAN
SHSHM
cat > "$D/hash.body" <<'SHHASH'
h=$(cd "$1/sglang/srt" && find . -name '*[.]py' -type f | LC_ALL=C sort | xargs sha256sum | sha256sum | cut -c1-16) || exit 1
awk -v h="$h" 'BEGIN {FS = "\011"} $2 == h {r = $3} END {print (r == "" ? h : r)}' "$MENDSET_ROOT/sglang/HASHES.tsv"
SHHASH
# a pin is a whole read-only tree (pin_tree.sh), so a writable file or directory anywhere in it refuses
cat > "$D/ro.body" <<'SHRO'
w=$(find "$1/.." ! -type l -perm /222 -print -quit) || exit 2
[ -z "$w" ] || { printf 'WRITABLE %s\n' "$w"; exit 3; }
echo READ_ONLY
SHRO

# This Python block is also exercised directly by the CPU regression tests.
check() {
  bounded "${CHECK_S:-30}" "$PY" - "$1" "$D" "$MAIN" "$RANK" "$CTRL" "$HOSTS" "$V" "$TOPO" "${@:2}" <<'PY'
import json, os, re, sys, time, shlex, math
from pathlib import Path
mode, out, root, rank, ctrl, hosts, pin, topo, *extra = sys.argv[1:]
d, root, rank = Path(out), Path(root), int(rank)
active, spare = hosts.split(',')
MAX_NEW = 1024  # a late random stop still leaves 256 resumed steps for the graph counter line
# the lane starter pattern lives here, never in a process argument (pgrep -f would put it there)
# driver modes: the build, the stream shape (W1 the drill cell, W2 8 streams per rank, W4 1 per rank) and the draw kind
BUILD, SHAPE, KIND = (os.environ.get('E39_DRAW_BUILD') or 'v18rc1', os.environ.get('E39_DRAW_SHAPE') or 'W1',
                      os.environ.get('E39_DRAW_KIND', ''))
RANKS = [0, 1, 2, 3] if KIND == 'CR-H18' else {'W1': [0, 1, 2, 3, 3], 'W2': [r for r in range(4) for _ in range(8)],
                                                'W3': [r for r in range(4) for _ in range(16)],
                                                'W4': [0, 1, 2, 3], 'C8': [0, 1, 2, 3], 'C32': [0, 1, 2, 3], 'C32L': [0, 1, 2, 3], 'K32': [r for r in range(4) for _ in range(32)], 'C30': [0], 'C128': [0], 'C256': [0], 'T1': [0] * 4, 'T2': [0] * 32}[SHAPE]  # CR-H18 is one stream per rank
LEAD_S = float(os.environ.get('E39_DRAW_LEAD_S') or 0)  # the stop lead, seconds
POSTURE = os.environ.get('E39_DRAW_POSTURE', '')  # levers mode: '' the standard posture, or 'levers'
CASE_INDEX = {'CORE0_W2': 1, 'CORE0_W4': 2, 'H18_W1': 0, 'CORE0_W2L': 1}
HEADROOM = 256  # every interrupted stream at most MAX_NEW - 256 at the stop
LOAD = os.environ.get('E39_DRAW_LOAD', '')  # '' or sharegpt:<rate>
H11 = ('ax11', 'lb11')  # the long-load kinds load=ax11:<k> and load=lb11:<k> (h11_longload.py)
RC2 = {'GHOSTSERVE_GRAPH_SHARE_LOG', 'GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK'}  # the keys this driver runs
V18RC2 = ('v18rc2', 'v18rc3', 'v18rc4', 'v18rc5', 'v18rc6e5a')  # plus the fix, every rule holds for it
FIX = 'GHOSTSERVE_DSV4_ADOPT_LOGPROB_FIX'  # required at 1 on it, refused on every other build
FIXB = ('v18rc3', 'v18rc4', 'v18rc5', 'v18rc6e5a', 'v19d8cgo1pc1')  # is built on, so it carries the fix flag too
CELLS = {'v18d': 'harness/data/E39/h7/dense_tp_cells.txt', 'v19d2': 'harness/data/E39/h8/dense_tp_cells_v19d2.txt',
         'v19d2b': 'harness/data/E39/h8/dense_tp_cells_v19d2b.txt',
         'v19d3': 'harness/data/E39/h8/dense_tp_cells_v19d3.txt',
         'v19d8c': 'harness/data/E39/h8/dense_tp_cells_v19d8c.txt', 'v19d8cgo1pc1': 'harness/data/E39/h8/dense_tp_cells_v19d8cgo1pc1.txt',
         'v18rc4': 'harness/data/E39/h8/flash_cells_v18rc4.txt',
         'v18rc5': 'harness/data/E39/h8/flash_cells_v18rc5.txt',
         'v18rc6e5a': 'harness/data/E39/h8/flash_cells_v18rc6e5a.txt'}
if BUILD in ('v18rc10c', 'v19d8c', 'v19d8cgo1pc1') and os.environ['E39_DRAW_PARITY'] == 'gpu':
    CELLS[BUILD] = CELLS[BUILD].removesuffix('.txt') + '_dram.txt'
LIBP = __import__('os').environ.get('MENDSET_CUDA_LIB', '')  # the dense link path, required in the mode
ARM = os.environ.get('E39_DRAW_ARM', '')  # B3 arm: '' ours, or b3
H2 = {'GHOSTSERVE_DSV4_INGRESS_REPLAY': '1', 'GHOSTSERVE_DSV4_DEFER_FINISH': '1', 'SGLANG_INIT_NEW_TOKEN_RATIO': '4',
      'SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR': '1.0'}  # H2 traffic rows: the four keys and their values, all or none
# the three flags, exactly 1 on every requested and observed environment
D3_FLAGS = ('GHOSTSERVE_DSV4_DEFER_FINISH', 'GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK', 'GHOSTSERVE_DSV4_RECAPTURE_PARALLEL_SHA')
CASE_INDEX.update({'OLK_W1_SG2_H2': 4, 'OLK_W1_SG4_H2': 5, 'OLK_W1_SG8_H2': 6})  # H2 traffic rows, the twins' indices
CASE_INDEX.update({'CORE0_W1': 3, 'CORE0_W1B3': 3, 'CORE0_W2B3': 1, 'CORE0_W4B3': 2})
CASE_INDEX.update({'AGX_FL': 34, 'AGX_FLB3': 34, 'CORE0_C32L': 35, 'CORE0_C32LB3': 35, 'CORE0_K32': 33, 'CORE0_K32B3': 33, 'DEV_RC5_W1': 3, 'DEV_RC5_W2': 1, 'DEV_RC5_W1B3': 3})


def pre_fault(ls):
    """v18rc2: why the eligible-step counter of one member's pre-fault lines (gen 0) shows a defect, or None."""
    if any('[E39_GSHARE] ERROR' in s for s in ls):
        return 'the eligible-step counter failed'
    gs = [fields(s.split('[E39_GSHARE] ', 1)[1]) for s in ls if '[E39_GSHARE] rank=' in s]
    bad = [x for x in gs if x['gen'] == '0' and (int(x['elig_eager']) or int(x['over']))]
    return f"eager steps before the fault: eligible {bad[-1]['elig_eager']}, oversized {bad[-1]['over']}" if bad else None


def eligible(ls, gen):
    """v18rc2: the eligible-step counter of one grown member, (why or None). Every eligible-eager and oversized
    step logs a line at once, so the last pre-fault line (gen 0) holds every such step before the fault, and a later
    generation's steps all count as after the first resume."""
    why = pre_fault(ls)
    if why:
        return why
    gs = [fields(s.split('[E39_GSHARE] ', 1)[1]) for s in ls if '[E39_GSHARE] rank=' in s]
    pre = [x for x in gs if x['gen'] == '0']
    post = [x for x in gs if int(x['gen']) == gen]
    # a member's first step ever logs why=first (the spare's first step is in the resumed generation)
    if not post or post[0].get('why') not in (('install',) if pre else ('install', 'first')):
        return f'no eligible-step counter line of generation {gen} from its install'
    p0 = pre[-1] if pre else {'elig_eager': '0', 'over': '0'}
    d = {k: int(post[-1][k]) - int(p0[k]) for k in ('elig_eager', 'over')}
    return None if not any(d.values()) else f"eager steps after the resume: eligible {d['elig_eager']}, oversized {d['over']}"
CASE_INDEX.update({'CORE0_W3': 3, 'OLK_W1_SG2': 4, 'OLK_W1_SG4': 5, 'OLK_W1_SG8': 6})  # cases
# the rates 1 and 3 (indexes 7 and 8) with their H2 twins, and B3 under load: each B3 label
# OLK_W1B3_SG<rate>[_H2] takes the index of its ours twin, so both arms stop the same rank sequence
CASE_INDEX.update({'OLK_W1_SG1': 7, 'OLK_W1_SG3': 8, 'OLK_W1_SG1_H2': 7, 'OLK_W1_SG3_H2': 8})
CASE_INDEX.update({k.replace('OLK_W1_', 'OLK_W1B3_'): v for k, v in list(CASE_INDEX.items()) if k.startswith('OLK_W1_SG')})
# dense TP mode: every stream is on rank 0's front and every rank holds a shard of its KV, so every stream is
# interrupted, the log prefix names the TP rank, and the manifest size is the model's. Its plans carry their own labels
# and indexes (one per model and shape, L70B T1 only), so a TP plan never serves a V4 case and a V4 plan never a TP one
TP = os.environ.get('E39_DRAW_MODE') == 'tp'
RECORDS = os.environ['E39_DRAW_RECORDS'] if TP else '167'
LESS = str(int(RECORDS) - 1)
MODEL = os.environ.get('E39_DRAW_MODEL', '') if TP else ''
if MODEL == 'g45a':
    MAX_NEW = 4096
ADOPT = 'dense ' if TP else ''
H9CTX = False  # set below for the L70B and Q3MOE context cells
if TP:
    if SHAPE in ('C8', 'C32', 'C30', 'C128', 'C256'):
        RANKS = [0]
        MAX_NEW = 512
        sys.path.insert(0, str(root / 'harness/lib'))
        from h15_goss_random_stop import H9_CONTEXT, H9_LEAD_S, SCHEMA_CONTEXT_H9  # the context cells
        H9CTX = BUILD in ('v19d2b', 'v19d3', 'v19d8c', 'v19d8cgo1pc1') and (MODEL.upper(), SHAPE) in H9_CONTEXT
        if H9CTX:
            MAX_NEW = H9_CONTEXT[(MODEL.upper(), SHAPE)][0]
    # L70B is a case again (13 and 14). A load label DTP_<MODEL>_<SHAPE>_SG<rate> takes its closed twin's index
    CASE_INDEX = {f'DTP_{m.upper()}_{s}': 11 + 2 * i + j for i, m in enumerate(('l8b', 'l70b', 'q7b', 'q14b', 'q32b', 'q3moe', 'q235', 'g45a'))
                  for j, s in enumerate(('T1', 'T2'))}
if TP:
    CASE_INDEX.update({f'DTP_{m.upper()}_{shape}': 100 + 2 * i + j
                       for i, m in enumerate(('l8b', 'l70b', 'q7b', 'q14b', 'q32b', 'q3moe', 'q235', 'g45a'))
                       for j, shape in enumerate(('C8', 'C32'))})
    CASE_INDEX.update({'DTP_L70B_C128': 122, 'DTP_Q3MOE_C128': 130, 'DTP_G45A_C128': 134, 'DTP_Q32B_C30': 128})
    CASE_INDEX.update({'DTP_Q235_C128': 136, 'DTP_Q235_C256': 138})
    CASE_INDEX.update({'DTP_GOSS_C128': 142})  # 142 % 3 == 1, so slot 1 stops rank 2 (as DTP_Q3MOE_C128, 130)
    CASE_INDEX.update({k + 'B3': v for k, v in list(CASE_INDEX.items())})
    CASE_INDEX.update({f'DEV_{m}_{shape}': index for m, index in (('L8B', 11), ('L70B', 13), ('Q3MOE', 21), ('G45A', 25)) for shape in ('T1', 'T1B3')})
else:
    CASE_INDEX.update({'CORE0_C8': 31, 'CORE0_C8B3': 31, 'CORE0_C32': 32, 'CORE0_C32B3': 32})
    if LOAD.startswith('sharegpt:'):
        tag = LOAD.split(':')[1].replace('.', 'p')
        for suffix in ('', '_H2'):
            for arm in ('', 'B3'):
                CASE_INDEX.setdefault(f'OLK_W1{arm}_SG{tag}{suffix}', 40)
PFX_RE = r'^\[[^\] ]+ [^\] ]+ TP(\d+)(?: EP\1)?\]' if TP else r'^\[[^\]]*\bDP(\d+)\b'
CORES = {'CUDA_ENABLE_COREDUMP_ON_EXCEPTION': '1', 'CUDA_ENABLE_LIGHTWEIGHT_COREDUMP': '1',
         'CUDA_COREDUMP_FILE': '/tmp/e39core_%h_%p',
         'CUDA_COREDUMP_GENERATION_FLAGS': 'skip_global_memory,skip_shared_memory,skip_local_memory,skip_constbank_memory'}
PLAN_MAX_NEW = MAX_NEW  # a plan keeps its own max_new
MAX_NEW = int(os.environ.get('E39_DRAW_MAX_NEW') or MAX_NEW)  # the stop case's anchor output length (stop_from)
PF_MODE, _, PF_C = (os.environ.get('E39_DRAW_STOP_AT') or '').partition(':')
PF_C = int(PF_C) if PF_MODE else 0
PF_MARGIN = 4 * 8192  # the named prompt holds c plus 4 chunks of the dense chunked_prefill_size, so c is mid-prefill


def pf_state():
    """The named long request and its chunk run in the live active log (h13_prefill_progress), with its newest line's age."""
    sys.path.insert(0, str(root / 'harness/lib'))
    import h13_prefill_progress as PP
    named = PP.named_long(d / 'background.jsonl', PF_C + PF_MARGIN)
    require(named is not None, f'stop missed the prefill: no in-flight request of {PF_C + PF_MARGIN} prompt tokens or more')
    r = PP.run(read(Path(os.environ['E39_PF_LOGS']) / 'sglang_active_X.log').splitlines(), named['prompt_len'], named['t_ns'] / 1e9)
    return PP, named, r, (time.time() - r['last_t'] if r['found'] else None)


def pf_ready(p):
    """The prefill-mode readiness (replaces 'past token 40' and 'fresh token arrival' in that mode only): every pinned
    stream in flight, with no token (prefill) or decoding past token 40 (mixed), and the named request in a consistent
    chunk run, not done, its newest TP0 Prefill batch line at most 6 s old (whole-second stamps)."""
    toks = p['tokens']
    require(len(toks) == len(RANKS) and len(p['ended']) == len(RANKS) and not any(p['ended']), 'Every pinned stream must be in flight.')
    if PF_MODE == 'prefill':
        require(all(x == 0 for x in toks), 'stop missed the prefill: a pinned stream has a token (prefill wants none).')
    else:
        require(all(40 <= x <= MAX_NEW - HEADROOM for x in toks), 'Mixed: every pinned stream must decode past token 40.')
    PP, named, r, age = pf_state()
    require(r['found'] and r['consistent'], f"No consistent chunk run of {named['id']} in the TP0 Prefill batch lines.")
    require(not r['done'], f"stop missed the prefill: {named['id']} computed its whole prompt ({named['prompt_len']}).")
    require(age is not None and age <= 6, f"The newest Prefill batch line of {named['id']} is {age} s old.")
    require(named['prompt_len'] - r['committed'] >= 2 * (r['chunk_tokens'] or 8192),
            f"stop missed the prefill: {named['id']} has less than 2 chunks left ({r['committed']} of {named['prompt_len']}).")
    return PP, named, r, age


def pf_record(p, PP, named, r):
    fl = PP.in_flight_chunk(r, named['prompt_len'])
    reqs = [dict(id=named['id'], kind='named long', phase='prefill', prompt_len=named['prompt_len'],
                 printed_tokens=r['committed'], printed_chunks=r['chunks'])]
    reqs += [dict(id=f'pinned stream {i}', kind='pinned', phase='decode' if n else 'queued, no token', tokens=n)
             for i, n in enumerate(p['tokens'])]
    return dict(stop_at=f'{PF_MODE}:{PF_C}', named=dict(id=named['id'], prompt_len=named['prompt_len'], start_ns=named['t_ns']),
                printed_tokens=r['committed'], printed_chunks=r['chunks'], cached_tokens=r['cached'], chunk_tokens=r['chunk_tokens'],
                chunk_in_flight=dict(index=fl[0], first_token=fl[1], tokens=fl[2]) if fl else None,
                newest_line_stamp=r['last_t'], requests=reqs,
                rule='printed = forward done on TP0 (h13_prefill_progress), the commit can lag one chunk; the landing of '
                     'record is the TP0 [E39_H1] line (pf_landed)')


def require(ok, why):
    if not ok:
        raise SystemExit(why)

def read(p):
    return p.read_text(errors='replace')

def ledger(name):
    return json.loads(read(d / name))

def write(name, value):
    (d / name).write_text(json.dumps(value, indent=2) + '\n')

def target_identity():
    # (pid, start) of the scheduler the identity observed at the stopped rank, or None
    try:
        ps = [x for x in ledger(f'identity_{active}.json')['processes'] if x.get('kind') == 'scheduler' and x.get('rank') == rank]
        return (ps[0]['pid'], ps[0]['start']) if len(ps) == 1 and type(ps[0].get('start')) is int else None
    except (OSError, ValueError, TypeError, KeyError):
        return None

def valid_stop():
    try:
        s = ledger('target_stop.json')
        ti = target_identity()
        return (ti is not None and (s.get('pid'), s.get('victim_starttime_ticks'), s.get('expected_starttime_ticks')) == (ti[0], ti[1], ti[1]) and s.get('tp_rank') == rank and s.get('host') == active and s.get('delivered') is True
                and s.get('state_observed') is True and not s.get('delivery_unknown') and not s.get('dry_run')
                and not s.get('synthetic_stamps') and s.get('record_written') is True
                and s.get('instance_resolved') == 'X' and s.get('signal') == 'KILL'
                and len(s.get('death_interval_ns') or []) == 2
                and 0 < s['death_interval_ns'][0] <= s['death_interval_ns'][1]
                and 0 < s['login_t_send_ns'] <= s['login_t_return_ns'])
    except (OSError, ValueError, TypeError, KeyError):
        return False

def lines():
    for p in sorted(d.glob('sglang_*.log')):
        role = 'spare' if 'spare_SX' in p.name else 'survivor'
        for i, line in enumerate(read(p).splitlines(), 1):
            m = re.match(PFX_RE, line)
            yield role, int(m[1]) if m else None, line, f'{p.name}:{i}'

def fields(line):
    pairs = re.findall(r'(\w+)=(\[[^\]]*\]|\S+)', line)
    require(len({k for k, _ in pairs}) == len(pairs), 'Repeated evidence field.')
    return dict(pairs)

def body(line, marker):
    return line.split(marker, 1)[1].strip()

def arm_evidence(ev):
    h3 = '1' if ledger('posture.json').get('GHOSTSERVE_DSV4_ADMIT_AT_C') == '1' else '0'
    for role in ('survivor', 'spare'):
        for r in range(4):
            ls = [s for ro, rr, s, _ in ev if (ro, rr) == (role, r)]
            require(sum('[E37_ARM_CONTRACT] satisfied' in s for s in ls) == 1, f'E2 arm {role} {r}')
            # every member logs its admission flag once at arm, the flag-off identity's one line
            # driver modes: has no admission flag, so none of its members logs the line
            require(not any('[E39_ADMIT_AT_C]' in s for s in ls) if BUILD in ('v17h2', 'v18d', 'v19d2', 'v19d2b', 'v19d3', 'v19d8c', 'v19d8cgo1pc1') else
                    sum(bool(re.search(rf'\[E39_ADMIT_AT_C\] armed={h3} role=\S+ rank={r}\b', s)) for s in ls) == 1
                    and not any(re.search(r'\[E39_ADMIT_AT_C\] armed=(?!' + h3 + r'\b)', s) for s in ls), f'E2 admission flag {role} {r}')
            if role == 'spare':
                continue
            pats = [rf'\[E39_PARITY\] armed rank={r} records={RECORDS} pool_bytes=\d+ .*chunk={32 if BUILD == "v18rc6e5a" else 128}\b',
                    r'faster plan .* equals the reference plan at arm on the pool and on random scratch records.*lanes=1\b',
                    rf'\[E39_DIGEST\] armed mode=strict rank={r} records={RECORDS} .*lanes=1 lane0_only=1\b']
            for pat in pats:
                require(sum(bool(re.search(pat, s)) for s in ls) == 1, f'E2 {role} {r}: {pat}')
            mem = [fields(s) for s in ls if '[E39_MEM] phase=armed ' in s]
            require(len(mem) == 1 and mem[0].get('reference_host_bytes') == '0'
                    and int(mem[0].get('shm_free_bytes', '-1')) >= 0, f'E2 reference off and memory {r}')

def live_xchecks(ev):
    for r in range(4):
        require(any(ro == 'survivor' and rr == r and re.search(r'\[E39_DIGEST\] xcheck epoch=\d+ fast equals reference\b', s)
                    for ro, rr, s, _ in ev), f'E3 live cross-check {r}')
    require(not scan_failures(), 'Failure evidence before fault dispatch.')

def effective_posture():
    requested = ledger('posture.json')
    require(requested.pop('draw_kind', '') == KIND, 'The posture record names another draw kind.')
    serialized = {}
    for s in read(d / 'singlestep_env.sh').splitlines():
        if s.startswith('export '):
            xs = shlex.split(s[7:])
            require(len(xs) == 1 and '=' in xs[0], 'Invalid serialized environment.')
            k, v = xs[0].split('=', 1)
            require(k not in serialized or serialized[k] == v, 'Conflicting serialized key.')
            serialized[k] = v
    lid = serialized.get('GHOSTSERVE_LAUNCH_ID')
    require(lid and re.fullmatch(r'\d{11,32}', lid), 'Missing serialized launch identity.')
    # The launcher serializes GHOSTSERVE and selected NCCL keys. The remaining
    # requested keys are carried by the serving environment and checked below.
    handed = {k:v for k,v in requested.items() if k.startswith('GHOSTSERVE_') or k in ('NCCL_DEBUG', 'NCCL_PROTO', 'NCCL_ALGO', 'NCCL_DEBUG_SUBSYS')}
    require(all(serialized.get(k) == v for k, v in handed.items()), 'Serialized posture differs.')
    pool = serialized.get('GHOSTSERVE_DSV4_GRAPHS_POOLCHECK', '1')
    require(pool == '1', 'Pool check must be enabled.')
    for node, label in [(0, 'active X'), (1, 'spare SX')]:
        require(f'E37_TREE_STAMP {label} sglang={pin}/sglang/__init__.py ' in read(d / f'singlestep_node_{node}.log'), 'E1 executing tree stamp.')
    cfg = json.loads(read(root / topo))
    forbidden = ['GHOSTSERVE_DSV4_' + k for k in ('PARITY_REF', 'PHASE_DELAY', 'PHASE_DELAY_RANK',
                 'FOLD_CHECK_EVENT', 'FOLD_MARK_EPOCH')]
    # CR-H18: the four core dump keys move from forbidden to required, every other key stays forbidden
    forbidden += ['GHOSTSERVE_DENSE_TP_ALLOW_INCR_NOAUDIT']
    if ARM != 'b3' or not TP:
        forbidden += ['GHOSTSERVE_DENSE_TP_RECOVER_KV']
    if TP:
        forbidden += ['GHOSTSERVE_DSV4_RECOVER_KV']
    if TP and ARM == 'b3':
        require(serialized.get('GHOSTSERVE_DENSE_TP_RECOVER_KV') == 'reprefill', 'TP B3 serialized recovery source.')
    forbidden += [] if KIND == 'CR-H18' else list(CORES)
    if not ctrl:
        forbidden += ['GHOSTSERVE_DSV4_PARITY_TARGET', 'GHOSTSERVE_DSV4_DIGEST_CTRL']
    require(not set(forbidden) & serialized.keys(), 'Forbidden serialized posture.')
    settings = {}
    for host, instance in [(active, cfg['instances'][0]), (spare, cfg['spares'][0])]:
        obs = ledger(f'identity_{host}.json')
        require(obs['host'] == host and obs['launch_id'] == lid and obs['end'] is True, 'Incomplete host identity.')
        require(obs['login_send_ns'] <= obs['login_return_ns'] and obs['remote_ns'] > 0, 'Invalid host clock bracket.')
        require(not (obs.get('clock') or {}).get('inconsistent'), 'Inconsistent host clock samples (a clock step).')
        procs = obs['processes']
        require(len(procs) == 5 and sum(x['kind'] == 'root' for x in procs) == 1
                and sorted(x['rank'] for x in procs if x['kind'] == 'scheduler') == list(range(4)), 'E1 process coverage.')
        # setproctitle overwrites a scheduler's /proc environ, so observe.py reports each scheduler with the
        # environment of its nearest root sglang serve ancestor. The checks below on a scheduler's env are
        # therefore checks on that root's environment. Every entry must name the one observed root as its source.
        top = [x.get('pid') for x in procs if x['kind'] == 'root'][0]
        require(type(top) is int and all(x.get('env_from') == top for x in procs), 'E1 process environment source.')
        expected = dict(x.split('=', 1) for x in shlex.split(instance['launch_cmd'].split(' sglang serve ', 1)[0])
                        if '=' in x)
        expected.update(requested)
        expected['NCCL_PROTO'] = '^LL128'
        step = serialized.get('GHOSTSERVE_STEP_NAME', '')
        require(re.fullmatch(r'gstopo_[A-Za-z0-9_-]{1,40}', step), 'Invalid serialized lane.')
        expected = {k: v for k, v in expected.items() if k.startswith(
            ('GHOSTSERVE_', 'SGLANG_', 'CUDA_', 'NCCL_', 'TVM_', 'DG_', 'FI_')) or k in ('LIBRARY_PATH', 'LD_LIBRARY_PATH')}
        for proc in procs:
            env = proc['env']
            if BUILD in ('v18rc10c', 'v19d8c', 'v19d8cgo1pc1') and expected.get('GHOSTSERVE_DSV4_PARITY_DRAM') == '1':
                sys.path.insert(0, str(root / 'harness/lib'))
                from h10_mc_dram_binding import resolved
                expected = resolved(expected, env, lid, obs['host'])
            require(pin in env.get('PYTHONPATH', '').split(os.pathsep),
                    'E1 the pin python directory is absent from PYTHONPATH.')
            if TP and ARM == 'b3':
                require(env.get('GHOSTSERVE_DENSE_TP_RECOVER_KV') == 'reprefill', 'TP B3 observed recovery source.')
            require(BUILD not in ('v18rc5', 'v18rc6e5a') or env.get('GHOSTSERVE_DSV4_DIGEST_STICKY') == '1',
                    'E1 v18rc5 requires DIGEST_STICKY=1 on every observed process.')
            if BUILD in ('v19d2', 'v19d2b', 'v19d3', 'v19d8c', 'v19d8cgo1pc1'):
                incr = env.get('GHOSTSERVE_DENSE_TP_DIGEST_INCR') == '1'
                audit = env.get('GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE') == '1'
                require(incr == audit, 'E1 v19d2 INCR and AUDIT_NONDECODE must be enabled together.')
                require(not incr or env.get('GHOSTSERVE_DENSE_TP_GATHER') != '1'
                        or env.get('GHOSTSERVE_DENSE_TP_DIGEST_FUSED') == '1',
                        'E1 v19d2 INCR plus GATHER requires FUSED.')
            for k in D3_FLAGS:  # every observed process
                require(BUILD not in ('v19d3', 'v19d8c', 'v19d8cgo1pc1') or env.get(k) == '1', f'E1 v19d3 requires {k}=1 on every observed process.')
            require(env.get('GHOSTSERVE_LAUNCH_ID') == lid and all(env.get(k) == v for k, v in expected.items()
                    if '{' not in v), 'E1 effective process environment differs.')
            require(not set(forbidden) & env.keys() and env.get('GHOSTSERVE_DSV4_GRAPHS_POOLCHECK', '1') == '1'
                    and '--cpu-offload-gb' not in proc['cmd'], 'E1 forbidden effective process posture.')
            require(KIND != 'CR-H18' or all(env.get(k) == v for k, v in CORES.items()),
                    'E1 a CR-H18 core dump key is absent or not its registered value.')
            require(env.get('NCCL_GRAPH_REGISTER') == '0',
                    f'E1 NCCL_GRAPH_REGISTER=0 is not effective on a {BUILD} process.')
        settings[host] = {'nccl_graph_register': {str(x['pid']): x['env'].get('NCCL_GRAPH_REGISTER') for x in procs},
                          'poolcheck': pool, 'serialized': serialized.get('GHOSTSERVE_DSV4_GRAPHS_POOLCHECK', 'ABSENT (default 1)'),
                          'processes_checked': len(procs)}
    write('effective_posture.json', settings)
    return settings

FAIL_WORDS = r'\b(?:FAILED|FAILURE|POISON|HANG|REFUSED)\b'
FAIL_PAT = re.compile(r'illegal memory|FAIL-STOP|Traceback|CUDA error|Cuda failure|unspecified launch failure|'
                      r'terminate called|Segmentation fault|Exception in thread|Fatal Python error|^Timeout \(|'
                      r'E39_DEDUP\].*GAP:|\[E39_DIGEST_GATE\] DISAGREE\b|XCHECK MISMATCH|E39_J2\] MISMATCH|'
                      r'E37_HYGIENE_FAIL|recapture not installed|graphs NOT resumed|'
                      r'still running after|backstop not armed|no size decision from rank 0|capture failure key seen|recorded although the pynccl revoke did not return cleanly|'
                      r'journal.*poisoned|\berror=(?!None\b|0\b)\S+|request endpoint was never published|'
                      r'Health check failed|Assertion `[^`]*` failed|device-side assert triggered|Received sigquit|'
                      r'(?-i:' + FAIL_WORDS + r')|'
                      r'(?:\[(?:E\d{2}[A-Z0-9_]*|sstep|node\d+|fast_death|coordinator|e28)\]|NCCL WARN|'
                      r'(?:ProcessGroupNCCL|ProcessGroupGloo|TCPStore)\.cpp:\d+\]|\bnccl[A-Za-z]*Error:|SIGQUIT received|Application startup)'
                      r'.*?' + FAIL_WORDS, re.I)
# Two benign shapes that every healthy launch prints. Only the exact matched span is blanked
# before the scan, so a failure marker elsewhere on the same (possibly interleaved) line still hits.
BENIGN = re.compile(
    # NCCL probes for its optional environment plugin at every communicator init.
    r'NCCL INFO ncclOsDlopen\(libnccl-env\.so\) failed: libnccl-env\.so: cannot open shared object file'
    # The Slurm epilogue of an ended step on a Slingshot node.
    r'|error: Failed to destroy CXI Service ID \d+ \(cxi\d+\): Device or resource busy'
    # H2 (pin dsv4_ingress.py:549): a late original and its replay meet on the spare, the duplicate is dropped
    r'|\[E39_INGRESS\] spare refused rid=\S+: it already holds this request')
_GLOO = (r"RuntimeError\('\[/pytorch/third_party/gloo/gloo/transport/tcp/(?:pair|unbound_buffer)\.cc:\d+\] "
         r"(?:Connection closed by peer \[[0-9a-f:.]+\]:\d+|Read error \[[0-9a-f:.]+\]:\d+: Connection reset by peer"
         r"|Timed out waiting \d+ms for (?:recv|send) operation to complete)'\)")
AFTER_STOP = re.compile(
    r"\[E37_COMMIT_TIMEOUT\] barrier_[12] epoch=\d+ failed: (?:" + _GLOO + r"|ValueError\('Process group "
    r"<torch\.distributed\.distributed_c10d\.ProcessGroup object at 0x[0-9a-f]+> is not initialized in the world group "
    r"map\. Please initialize the group first\.'\)"
    # the and fast quiesce (pin
    # mem_cache/dsv4_shm_barrier.py:59 and :101, raised through the abort of both commit barriers). The same fail-closed
    # reaction, raised on the dead-peer verdict instead of after the 5 s shm barrier timeout. The pin has no fast
    # quiesce, so the form never occurs there. Exactly the two raise texts of the pin, nothing else.
    r"|TimeoutError\('\[E39_QUIESCE_FAST\] peer verdict during shm (?:call \d+|attach)'\)) — quiescing fail-closed"
    r"|\[E39_PARITY\] encode epoch=\d+ failed: (?:" + _GLOO + r"|RuntimeError\('\[E39_PARITY\] a peer died during "
    r"the encode gather of epoch \d+'\)) — quiescing fail-closed"
    r"|\[E37_STEP\] forward raised with a dead peer \(E39Latched\('replay refused: latch \d+ newer than graphs \d+'\)\)"
    r" — rolling back(?: the uncommitted steps?)?")

def launch_logs():
    ids = re.findall(r"^export GHOSTSERVE_LAUNCH_ID='([0-9]{11,32})'$", read(d / 'singlestep_env.sh'), re.M) \
        if (d / 'singlestep_env.sh').exists() else []
    since = os.environ.get('E39_DRILL_LAUNCH_SINCE', '')
    lid = ids[0] if len(ids) == 1 and (not since or (since.isdigit() and int(since) <= int(ids[0][:10]))) else None
    names = ['sglang_active_X.log', 'sglang_spare_SX.log', 'coordinator.log']
    names += [p.name for p in d.glob('singlestep_node_*.log')] + [p.name for p in d.glob('node_watcher_*.log')]
    if lid:
        names.append(f'singlestep_step_{lid}.log')
    return lid, sorted(n for n in set(names) if (d / n).is_file())

ASYNC_HEAD = re.compile(r'^\[rank(\d+)\]:\[E(\d\d)(\d\d) (\d\d):(\d\d):(\d\d)\.(\d{9}) ProcessGroupNCCL\.cpp:\d+\] '
                        r'\[Rank \1\] Collective WorkNCCL\(SeqNum=\d+, OpType=(_ALLGATHER_BASE|ALLREDUCE), NumelIn=(\d+), NumelOut=(\d+), '
                        r'Timeout\(ms\)=\d+\) raised the following async exception: NCCL error: unhandled system error '
                        r'\(run with NCCL_DEBUG=INFO for details\), NCCL version [0-9.]+$')
ASYNC_TAIL = ['ncclSystemError: System call (e.g. socket, malloc) or external library call failed or device error. ',
              'Last error:', 'lib wrapper not initialized.']
ASYNC_FROM = re.compile(r'^Exception raised from checkForNCCLErrorsInternal at \S+/ProcessGroupNCCL\.cpp:\d+ '
                        r'\(most recent call first\):$')

def local_s(tt):
    # epoch seconds of a local wall time, None when the checker's zone makes it ambiguous (a DST fold) or absent (a gap)
    c = {int(time.mktime(tuple(tt) + (0, 0, f))) for f in (0, 1)}
    c = [t for t in c if tuple(time.localtime(t)[:6]) == tuple(tt)]
    return c[0] if len(c) == 1 else None

def pre_reform_async(ls):
    if not any(ASYNC_HEAD.match(s) for s in ls):
        return set()
    try:
        death = ledger('target_stop.json')['death_interval_ns'][0]
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return set()
    entry, gate, enc, fwd = {}, {}, {}, {}
    for i, s in enumerate(ls):
        m = re.match((r'^\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) TP(\d+)(?: EP\7)?\]' if TP else
                      r'^\[(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d):(\d\d) DP(\d+) TP\7 EP\7\]') + r' \[E39_PHASE\] '
                     rf'phase=reform_entry role=active tp_rank=\7 gen=1 t_ns=(\d+) dead_tp={rank}(?: |$)', s)
        if m:
            entry.setdefault(int(m[7]), []).append((i, tuple(map(int, m.groups()[:6])), int(m[8])))
        m = re.match((r'^\[[^\] ]+ [^\] ]+ TP(\d+)(?: EP\1)?\]' if TP else r'^\[[^\]]* DP(\d+) TP\1 EP\1\]')
                     + (r' \[E39_B3_GATE\] PASS role=survivor tag=\1 epoch=(\d+) survivors=3 votes_read=[0-3] '
                        if ARM == 'b3' and not TP else
                        r' \[E39_DIGEST_GATE\] PASS role=survivor tag=\1 .* epoch=(\d+) '), s)
        if m:
            gate.setdefault(int(m[1]), []).append((i, int(m[2])))
        m = re.match((r"^\[[^\] ]+ [^\] ]+ TP(\d+)(?: EP\1)?\]" if TP else r"^\[[^\]]* DP(\d+) TP\1 EP\1\]")
                     + r" \[E39_PARITY\] encode epoch=(\d+) failed: RuntimeError\('\[E39_PARITY\] "
                     r"a peer died during the encode gather of epoch \2'\) — quiescing fail-closed$", s)
        if m:
            enc.setdefault(int(m[1]), set()).add(int(m[2]))
        m = re.match(r'^\[[^\]]* DP(\d+) TP\1 EP\1\] (?:(\[E37_STEP\] forward raised with a dead peer \()|\[E39_VCB\] rolled back '
                     r'to epoch (\d+): |(\[E37_STEP\] uncommitted step rolled back after peer death \u2014 quiesced, awaiting the '
                     r'reform trigger)$)', s)
        if m:
            fwd.setdefault(int(m[1]), []).append((i, 'raise' if m[2] else 'quiesce' if m[4] else int(m[3])))
    out, seen = set(), set()
    for i, s in enumerate(ls):
        m = ASYNC_HEAD.match(s)
        if not m or ls[i + 1:i + 4] != ASYNC_TAIL or i + 4 >= len(ls) or not ASYNC_FROM.match(ls[i + 4]):
            continue
        r = int(m[1])
        if r == rank or r in seen or len(entry.get(r, [])) != 1:
            continue
        seen.add(r)
        at, wall, entry_ns = entry[r][0]
        if m[8] == '_ALLGATHER_BASE':  # the encode variant: the failed encode gather of one epoch, the four-rank size
            if len(enc.get(r, ())) != 1 or int(m[10]) != 4 * int(m[9]):
                continue
            epoch = next(iter(enc[r]))
        else:  # the forward variant: raise, rollback to E, quiesce, nothing else of the three, between block and entry
            f = [k for j, k in fwd.get(r, []) if i + 4 < j < at]  # a word in the middle never equals a gate epoch below
            if r in enc or int(m[10]) != int(m[9]) or len(f) != 3 or f[::2] != ['raise', 'quiesce']:
                continue
            epoch = f[1]
        # the digest gate PASS of that epoch, logged after the reform entry line
        if not any(j > at and e == epoch for j, e in gate.get(r, [])):
            continue
        # the log's local wall clock: the checker's zone must map the entry line's own wall prefix to its t_ns, no wall
        # time may fall in a DST fold or gap, the block must carry the entry's calendar day, all nine fraction digits
        # count, and it must precede the entry by less than 60 s
        at_s, head_s = local_s(wall), local_s((wall[0], int(m[2]), int(m[3]), int(m[4]), int(m[5]), int(m[6])))
        if at_s is None or head_s is None or not 0 <= entry_ns - at_s * 10**9 < 10**9 or (int(m[2]), int(m[3])) != wall[1:3]:
            continue
        head_ns = head_s * 10**9 + int(m[7])
        if death < head_ns < entry_ns and entry_ns - head_ns < 60 * 10**9:
            out.update(range(i, i + 5))
    return out

# the dense TP survivors' designed reaction to the stamped stop. The SGLang parent logs
# the stopped scheduler's crash, its SIGQUIT handler line and the NO_REAP line (pin managers/tokenizer_manager.py:3266-3279),
# and each survivor's node-local commit barrier times out on the dead peer and quiesces into the reform (pin
# mem_cache/dsv4_shm_barrier.py:98, managers/dsv4_failover.py:3056). TP mode only, survivor log only, final scan after a
# valid stamped stop only (never before dispatch). sglang_active_X.log merges several processes, so line order is not
# causal: the rule binds wall stamps and ranks. The SIGQUIT line is excused only when exactly one crash line names the
# stopped rank's scheduler at the stamped pid with exit code -9, exactly one NO_REAP line follows it, and the SIGQUIT is
# the only one after it, stamped 0 to 2 s after it. A barrier timeout is excused only for a rank other than the stopped
# one, as that rank's first such line, stamped at or after the crash line and at most 1 s after that rank's single
# reform entry with dead_tp of the stopped rank, and, when the survivors' gate epoch G is known (one value), only for
# barrier_1 epoch G+1 or barrier_2 epoch G (pin dsv4_failover.py:3016-3018: barrier_1(E) precedes the durable marker of E,
# barrier_2(E) follows it). Exact whole lines only. Anything else still fails.
STAMP = r'\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d'
TP_SIGQUIT = re.compile(r'^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] SIGQUIT received\. signum=None, frame=None\. It usually means one child failed\.$')
TP_NOREAP = re.compile(r'^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\] GHOSTSERVE_NO_REAP=1: NOT killing the process tree \(E22 real-fault mode\)$')
TP_SHM = re.compile(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d TP(\d+)(?: EP\1)?\] \[E37_COMMIT_TIMEOUT\] barrier_([12]) epoch=(\d+) failed: "
                    r"TimeoutError\('dsv4_shm_barrier: call \d+ not reached by every rank in 5\.0 s'\) \u2014 quiescing fail-closed "
                    r"\(tokens held, nothing released; a dead-peer verdict routes to the reform, R2\)$")

def tp_stop_reaction(ls):
    import calendar
    def wall(s):  # naive wall seconds of the line's stamp (a DST step reads as a 3600 s jump and is refused), None if bad
        try:
            return calendar.timegm(time.strptime(s[1:20], '%Y-%m-%d %H:%M:%S')) if re.match(STAMP + r'[] ]', s) else None
        except ValueError:
            return None
    try:
        pid = int(ledger('target_stop.json')['pid'])
    except (OSError, ValueError, KeyError, TypeError):
        return set()
    crash = [i for i, s in enumerate(ls) if re.match(rf'^{STAMP}\] Subprocess scheduler_{rank} \(pid={pid}\) crashed with exit code -9\. '
                                                    r'Triggering SIGQUIT for cleanup\.\.\.$', s)]
    if len(crash) != 1 or wall(ls[crash[0]]) is None:
        return set()
    c, out = crash[0], set()
    tc = wall(ls[c])
    quits = [i for i in range(c + 1, len(ls)) if 'SIGQUIT received' in ls[i]]
    reaps = [i for i in range(c + 1, len(ls)) if 'GHOSTSERVE_NO_REAP' in ls[i]]
    if len(quits) == 1 and len(reaps) == 1 and TP_SIGQUIT.match(ls[quits[0]]) and TP_NOREAP.match(ls[reaps[0]]) \
            and wall(ls[quits[0]]) is not None and 0 <= wall(ls[quits[0]]) - tc <= 2:
        out.add(quits[0])
    entry, first, gate = {}, {}, set()
    for i, s in enumerate(ls):
        m = re.match(rf'^{STAMP} TP(\d+)(?: EP\1)?\] \[E39_PHASE\] phase=reform_entry role=active tp_rank=\1 gen=1 '
                     rf't_ns=\d+ dead_tp={rank}(?: |$)', s)
        if m:
            entry.setdefault(int(m[1]), []).append(i)
        m = re.match(r'^\[[^\]]+\] \[E39_(?:DIGEST|B3)_GATE\] PASS role=survivor tag=\d+ (?:records=\d+ agreed=\d+ )?epoch=(\d+) ', s)
        if m:
            gate.add(int(m[1]))
        m = re.match(STAMP + r' TP(\d+)(?: EP\1)?\] \[E37_COMMIT_TIMEOUT\] barrier_', s)
        if m:
            first.setdefault(int(m[1]), i)
    if len(gate) > 1:
        return out
    for r, i in first.items():
        m = TP_SHM.match(ls[i])
        if not m or r == rank or len(entry.get(r, [])) != 1:
            continue
        tb, te = wall(ls[i]), wall(ls[entry[r][0]])
        if None not in (tb, te) and tc <= tb <= te + 1 and (not gate or int(m[3]) == min(gate) + (m[2] == '1')):
            out.add(i)
    return out

def control_tail_cut():
    import calendar
    expected = {('survivor', r) for r in range(4) if r != rank} | {('spare', rank)}
    t = {}
    for ro, r, s, _ in lines():
        if (ro, r) in expected and (ro, r) not in t and '[E37_PARK] engine parked fail-closed: [E39_KV_GATE]' in s:
            try:
                t[(ro, r)] = calendar.timegm(time.strptime(s[1:20], '%Y-%m-%d %H:%M:%S'))
            except ValueError:
                return None
    return (max(t.values()), max(t.values()) + 60) if set(t) == expected else None

def park_tail(ls, t_park, t_cut):
    import calendar
    seen, dump, out = None, False, set()
    for i, s in enumerate(ls):
        if re.match(r'\[\d{4}-\d\d-\d\d \d\d:\d\d:\d\d[] ]', s):
            try:
                seen = calendar.timegm(time.strptime(s[1:20], '%Y-%m-%d %H:%M:%S'))
            except ValueError:
                pass
        elif seen is not None and seen > t_park and re.match(r'Timeout \(\d+:\d\d:\d\d(?:\.\d+)?\)!', s):
            dump = True
        if dump or (seen is not None and seen > t_cut):
            out.add(i)
    return out

def scan_failures(after_stop=False):
    lid, names = launch_logs()
    cut = control_tail_cut() if ctrl and after_stop else None
    hits = [] if lid else ['singlestep_env.sh: the launch identity of this draw is absent or predates it, so its step log is unknown.']
    for name in names:
        ls = read(d / name).splitlines()
        survivor = after_stop and name == 'sglang_active_X.log'
        skip = (pre_reform_async(ls) | (tp_stop_reaction(ls) if TP else set())) if survivor else set()
        if cut is not None and name.startswith('sglang_'):
            skip = skip | park_tail(ls, *cut)
        hits += [f'{name}:{i}: {s}' for i, s in enumerate(ls, 1)
                 if i - 1 not in skip and FAIL_PAT.search(BENIGN.sub(' ', AFTER_STOP.sub(' ', s) if survivor else s))]
    return hits

def strict_normal_gates(ev, expected, epoch):
    if ctrl:
        return False
    if any('[E39_DIGEST_CTRL]' in s or '[E39_DIGEST_GATE] MISMATCH' in s or '[E39_KV_GATE] PARK' in s
           for _, _, s, _ in ev):
        return False
    if sum('[E39_DIGEST_GATE]' in s for _, _, s, _ in ev) != 4:
        return False
    for role, r in expected:
        ls = [s for ro, rr, s, _ in ev if (ro, rr) == (role, r)]
        dg = [s for s in ls if '[E39_DIGEST_GATE]' in s]
        kv = [s for s in ls if '[E39_KV_GATE]' in s]
        if len(dg) != 1 or len(kv) != 1:
            return False
        f, k = fields(body(dg[0], '[E39_DIGEST_GATE]')), fields(body(kv[0], '[E39_KV_GATE]'))
        want = dict(role=role, tag=str(r), records=RECORDS, agreed=RECORDS, epoch=str(epoch), committed_present='True',
                    rebuilt_present='True', mismatched='[]', provenance_ok='True', lanes_committed='1', lanes_rebuilt='1', lanes_member='1')
        if set(f) != set(want) | {'read_by'} or not all(f.get(a) == b for a, b in want.items()) or f.get('read_by') not in {str(i) for i in range(4) if i != rank}:
            return False
        if k != dict(role=role, tag=str(r), records=RECORDS, agreed=RECORDS, mismatched='0',
                     reference_epoch=str(epoch), reference_read_by=f['read_by']):
            return False
    return True

def control_member(ls, role, r, name, app, epoch):
    if app is None:
        return False
    ds = [s for s in ls if '[E39_DIGEST_GATE]' in s]
    outs = [s for s in ls if '[E39_DIGEST_CTRL]' in s and 'outcome=' in s]
    ks = [s for s in ls if '[E39_KV_GATE]' in s and '[E37_PARK]' not in s and '[E39_FENCE]' not in s]
    if len(ds) != 1 or len(outs) != 1 or len(ks) != 1:
        return False
    f, o, k = fields(body(ds[0], '[E39_DIGEST_GATE]')), fields(body(outs[0], '[E39_DIGEST_CTRL]')), fields(body(ks[0], '[E39_KV_GATE]'))
    want = dict(role=role, tag=str(r), records=RECORDS, agreed=LESS, epoch=str(epoch), committed_present='True',
                rebuilt_present='True', ctrl=name, applied='True', rec=str(app[0]), row=str(app[1]), applied_epoch=str(app[2]),
                mismatched=str([app[0]]), injected_in_mismatch='True', ctrl_outcome='parked_by_digest', mismatch_exact='True',
                provenance_ok='True', lanes_committed='1', lanes_rebuilt='1', lanes_member='1')
    ow = dict(outcome='parked_by_digest', applied='True', rec=str(app[0]), row=str(app[1]), applied_epoch=str(app[2]),
              recovery_epoch=str(epoch), stopped_rank=str(rank), mismatch_exact='True', provenance_ok='True', why='None')
    return (body(ds[0], '[E39_DIGEST_GATE]').startswith('MISMATCH ') and all(f.get(a) == b for a,b in want.items())
            and set(f) == set(want) | {'read_by'} and f.get('read_by') in {str(i) for i in range(4) if i != rank}
            and body(outs[0], '[E39_DIGEST_CTRL]').startswith(name + ' ') and o == ow
            and body(ks[0], '[E39_KV_GATE]').startswith('PARK ')
            and k == dict(role=role, tag=str(r), records=RECORDS, agreed=LESS, reference_present='True', digest='True', reference='False'))

def normal_evidence(ev, expected, epoch, missing):
    result, gens = {}, set()
    try:
        arm_evidence(ev)
        effective_posture()
        before = ledger('pre_stop_evidence.json')
        saved = list(before['lines'])
        for r in range(4):
            require(any(re.search(rf'\b{"TP" if TP else "DP"}{r}\b', x) and re.search(r'\[E39_DIGEST\] xcheck epoch=\d+ fast equals reference', x) for x in saved), 'E3 archived cross-check line.')
        require(before['live_xcheck_ranks'] == list(range(4)), 'E3 pre-stop live cross-checks.')
        require(before['observed_ns'] <= ledger('target_stop.json')['login_t_send_ns'], 'E3 observation after dispatch.')
        for host in (active, spare):
            ref = ledger(f'reference_{host}.json')
            require(ref['end'] is True and ref['host'] == host and ref['reference_files'] == []
                    and ref['launch_id'] == ledger(f'identity_{host}.json')['launch_id'], 'E4 reference files or incomplete scan.')
            require(ref['login_send_ns'] >= ledger('target_stop.json')['login_t_return_ns'], 'E4 scan predates the stop.')
    except (OSError, ValueError, KeyError, TypeError, SystemExit) as e:
        missing.append(f'pre-stop posture and reference evidence: {e}')
    for role, r in sorted(expected):
        ls = [(s, src) for ro, rr, s, src in ev if (ro, rr) == (role, r)]
        def one(pat):
            found = [(i, re.search(pat, s), src) for i, (s, src) in enumerate(ls) if re.search(pat, s)]
            require(len(found) == 1, f'{role} {r}: exactly one {pat}')
            return found[0]
        try:
            phase = {}
            names = ['rebuild_start'] + (['catchup_done'] if role == 'survivor' else []) + ['exchange_start', 'exchange_done']
            names += (['rebuilt_hashed'] if role == 'spare' else []) + ['gate_wait', 'gate_done', 'recapture_start', 'fence_released', 'resume_loop']
            if ARM == 'b3':  # B3 arm: no catch-up, no exchange, no rebuild gate, the survivor gate (pin dsv4_reform.py:1919, 1837)
                names = ['rebuild_start', 'b3_gate_done', 'b3_skip_rebuild', 'recapture_start', 'fence_released', 'resume_loop']
            for name in names:
                i, m, src = one(rf'\[E39_PHASE\] phase={name} role={"active" if role == "survivor" else "spare"} tp_rank={r} gen=(\d+) t_ns=(\d+)(.*)$')
                gen, ns = int(m[1]), int(m[2])
                require(ns > 0, 'E21 invalid phase time.')
                gens.add(gen)
                phase[name] = dict(index=i, t_ns=ns, source=src)
                if TP and name == 'b3_gate_done':
                    timing = fields(m[3])
                    for key in ('gate_ms', 'own_hash_ms'):
                        value = float(timing[key])
                        require(math.isfinite(value) and value >= 0, 'Invalid TP B3 gate timing.')
                        phase[name][key] = value
                if name == 'rebuild_start':
                    require(fields(m[3]).get('target_epoch') == str(epoch), 'E7 rebuild epoch.')
                if name == 'exchange_done':
                    pools = [int(m[1]) for ro, rr, x, _ in ev if ro == 'survivor' for m in [re.search(rf'\[E39_PARITY\] armed rank=\d+ records={RECORDS} pool_bytes=(\d+)', x)] if m]
                    require(len(pools) == 4 and len(set(pools)) == 1 and fields(m[3]).get('bytes') == str(pools[0] * (4 if role == 'spare' else 1)), 'E13 exchange bytes.')
                if name in ('gate_done', 'b3_gate_done'):
                    require(fields(m[3]).get('ok') == 'True', 'E13 gate_done.')
            require(not any('phase=ref_wait' in s for s, _ in ls), 'E13 reference wait present.')
            for a, b in zip(names, names[1:]):
                require(phase[a]['index'] < phase[b]['index'] and phase[a]['t_ns'] <= phase[b]['t_ns'], 'E21 phase order.')
            if role == 'survivor':
                if ARM != 'b3':  # B3 arm: its kv_source line below in place of the rebuild line
                    one(rf'\[E39_REBUILD\] tag={r} epoch={epoch}\b.*tape=')
                _, probe, _ = one(r'revoke probe call_entry_ms=([\d.]+) call_return_ms=([\d.]+) error=None ')
                start_ms, end_ms = map(float, probe.groups())
                require(math.isfinite(start_ms) and math.isfinite(end_ms) and 0 <= start_ms <= end_ms, 'E10 revoke timestamps.')
                require(sum('revoke probe call_entry_ms=' in s for s, _ in ls) == 1, 'E10 duplicate probe.')
                one(r'\[E37_WD\] unblock: pynccl comm revoked \(concurrent')
                di, _, ds = one(rf'graphs destroyed tp_rank={r} .*t_destroyed_ms=\d+')
                si, _, ss = one(rf'\[E39_SHRINK_GUARD\] tp_rank={r} parent async state=0\b')
                require(di < si and ds.split(':')[0] == ss.split(':')[0], 'E10 destruction before shrink.')
                require(not any('pre-surgery release of the old communicator' in s for s, _ in ls[si+1:]), 'E10 late release.')
                one(rf'survivor tp_rank={r} reform OK')
                one(r'test all-reduce \(survivor\d*\): .* ok=True')
                one(r'rank-order gate \[0, 1, 2, 3\]')
                if TP:
                    one(rf'\[E39_DENSE_TP\] tag={r} request broadcast now on the grown gloo group \(gen {gen}, size 4,')
                else:
                    one(rf'\[E39_ADOPT\] survivor tag={r} journal of rank {rank} epoch {epoch}: published [1-9]\d* bytes')
            else:
                one(r'spare grew in')
                one(r'test all-reduce \(spare\).*ok=True')
                ai, m, _ = one(rf'\[E39_ADOPT\] {ADOPT}spare adopted (\d+) request\(s\) of rank {rank} at epoch {epoch}\b')
                if TP:
                    one(rf'\[E39_DENSE_TP\] tag={r} request broadcast now on the grown gloo group \(gen {gen}, size 4,')
                # under background traffic the spare also adopts the rank's background requests (each counted
                # by the background census), so at least the pinned ones
                require(int(m[1]) >= (len(RANKS) if TP else RANKS.count(rank)) if LOAD else int(m[1]) == (len(RANKS) if TP else RANKS.count(rank)),
                        'E14 adopted request count.')
                # with the admission flag on, the X2 check after the fence free passes exactly once, never off
                x2 = [s for s, _ in ls if '[E39_X2]' in s]
                h3 = ledger('posture.json').get('GHOSTSERVE_DSV4_ADMIT_AT_C') == '1'
                ff, bc = (sum(f'[E39_X2] PASS at={w}: ' in s for s in x2) for w in ('fence_free', 'b3_clear'))
                require(ff == int(h3) and ff + bc == len(x2) and bc <= (int(h3) if ARM == 'b3' else 0), 'E14 X2 check.')
                if ARM == 'b3':  # B3 arm: the spare re-queues every adopted request for its re-prefill (dsv4_reform.py:1978),
                    qi, q, _ = one(r'\[E39_B3\] requeued (\d+) request\(s\), allocator cleared')
                    require(int(q[1]) == int(m[1]) and qi < ai, 'B3 re-queue count or order.')
            one(r'SHRINK_FRESH=1 \(fresh communicator only\)=ok')
            one(rf'\[E39_RESUME\] tag={r} device before the loop:')
            ci, cm, _ = one(rf'tag={r} recaptured sizes=\[[^\]]+\] ms=[\d.]+ pool_tensors_reset=\S+ t_recaptured_ms=(\d+)')
            pi, _, _ = one(rf'tag={r} pool check PASS records={RECORDS}\b')
            li, lm, _ = one(rf'tag={r} graphs installed and released gen={gen} .*t_released_ms=(\d+)')
            ri, _, _ = one(rf'\[E39_RESUME\] role={role} tag={r} gen={gen} all 4 members ready\b')
            # the first resumed step may be forced eager by another rank's prefill, the counter rules
            fi, fm, _ = one(rf'first decode step of graphs_gen={gen} graph={"(?:True|False)" if BUILD in V18RC2 else "True"} padded=\d+ t_ms=(\d+)')
            require(sum(f'first decode step of graphs_gen={gen} ' in s for s, _ in ls) == 1, 'E16 duplicate first step.')
            if ARM == 'b3':  # B3 arm: the gate PASS, then the kv_source line, before the recapture
                own = (r'0(?:[.]0+)?' if TP else 'None') if role == 'spare' else r'[0-9.]+'
                gi, _, _ = one(rf'\[E39_B3_GATE\] PASS role={role} tag={r} epoch={epoch} survivors=3 '
                               rf'votes_read={2 if r == 0 else 0} own_hash_ms={own} gate_ms=[0-9.]+')
                ki, _, _ = one(rf'\[E39_B3\] kv_source=reprefill role={role} tag={r} stopped_rank={rank} epoch={epoch} '
                               r'tape=\S+: parity rebuild skipped, survivor digest gate passed')
                chain = [phase['b3_gate_done']['index'], gi, phase['b3_skip_rebuild']['index'], ki] + ([qi] if role == 'spare' else [])
            else:
                gi, _, _ = one(rf'\[E39_DIGEST_GATE\] PASS role={role} tag={r} ')
                ki, _, _ = one(rf'\[E39_KV_GATE\] PASS role={role} tag={r} ')
                chain = [gi, phase['gate_done']['index'], ki]
            require(all(a < b for a, b in zip(chain, chain[1:])) and chain[-1] < phase['recapture_start']['index']
                    < pi < ci < li < phase['fence_released']['index'] < ri < phase['resume_loop']['index'] < fi
                    and int(cm[1]) <= int(lm[1]) <= int(fm[1])
                    and phase['recapture_start']['t_ns'] <= int(cm[1]) * 1_000_000 + 500_000
                    and int(lm[1]) * 1_000_000 <= phase['fence_released']['t_ns'] + 500_000
                    and phase['resume_loop']['t_ns'] <= int(fm[1]) * 1_000_000 + 500_000,
                    'E15/E16 recapture and resume fence order.')
            counters = [(i, re.search(rf'\[E39_GRAPHS\] steps graph=(\d+) eager=(\d+) graphs_gen={gen}\b', s))
                        for i, (s, _) in enumerate(ls) if re.search(rf'\[E39_GRAPHS\] steps .* graphs_gen={gen}\b', s)]
            if counters:
                require(counters[-1][1] and counters[-1][0] >= fi, 'E16 graph step counter missing.')
                g, e = map(int, counters[-1][1].groups())
            else:
                require(not any('[E39_GRAPHS] steps ' in s for s, _ in ls[fi:]), 'E16 a counter line of another generation.')
                g, e = 1, 0
            if BUILD in V18RC2:
                why = eligible([s for s, _ in ls], gen)
                require(why is None, f'E16 {why}.')
            else:
                require(g + e > 0 and g / (g + e) >= .98, 'E16 graph share below 98 percent.')
            host = spare if role == 'spare' else active
            clock = ledger(f'identity_{host}.json')
            # Remote minus login offset lies within [remote-return, remote-send].
            resume_hi = phase['resume_loop']['t_ns'] - clock['remote_ns'] + clock['login_return_ns']
            result[f'{role}:{r}'] = {'phases': phase, 'generation': gen, 'graph_share': g / (g + e),
                                    'resume_login_hi_ns': resume_hi,
                                    'clock_uncertainty_ns': clock['login_return_ns'] - clock['login_send_ns'],
                                    'composite_settlement_catchup_ns': phase['catchup_done']['t_ns'] - phase['rebuild_start']['t_ns'] if role == 'survivor' and ARM != 'b3' else None}
        except (OSError, ValueError, KeyError, TypeError, SystemExit) as e:
            missing.append(f'required member evidence: {e}')
    if BUILD in V18RC2:  # the stopped rank's own counter before the fault, a defect there is missing evidence
        why = pre_fault([s for ro, rr, s, _ in ev if (ro, rr) == ('survivor', rank)])
        if why:
            missing.append(f'E16 the stopped rank {rank}: {why}')
    if len(gens) != 1:
        missing.append('one recovery generation')
    if TP and ARM == 'b3':
        import h15_gopc_contract
        b3_evidence = h15_gopc_contract.tp_b3_evidence(ev, rank)
        missing.extend(b3_evidence['errors'])
        write('tp_b3_evidence.json', b3_evidence)
    write('phase_split.json', {'members': result, 'clock_scope': 'Per-host CLOCK_REALTIME intervals. Cross-host alignment uses bounded SSH clock samples. Clock drift between samples and resume is unmeasured.',
                               'catchup_scope': 'Rebuild start to catchup done is composite tape settlement plus parity catch-up.'})
    return result

def stream_timing(s, w, stop, recovery):
    i = s['stream']
    a = s['arrivals']
    require(all(len(x) == 2 and type(x[0]) is int and 0 < x[0] <= MAX_NEW and math.isfinite(x[1]) and x[1] > 0 for x in a), 'Invalid arrival timeline.')
    send, returned = stop['login_t_send_ns'], stop['login_t_return_ns']
    observed = w['last_arrivals'][i]
    mark = w['tokens'][i]
    role = 'spare' if s['rank_asked'] == rank else 'survivor'
    # globals().get: the timing tests exec this function alone, without the module constants
    member = (max(recovery.values(), key=lambda x: x['resume_login_hi_ns']) if globals().get('TP')
              else recovery[f"{role}:{s['rank_asked']}"])
    resume, width = member['resume_login_hi_ns'], member['clock_uncertainty_ns']
    quiet = member['phases']['resume_loop']['t_ns'] - member['phases']['rebuild_start']['t_ns']
    require(type(width) is int and width >= 0, 'Invalid resume clock bracket.')
    # The member's resume in login time lies in [resume - width, resume] (the identity clock sample's bracket). The
    # member serves no token from its rebuild start to its resume (the phase order above), and that quiet interval,
    # read on the member's own clock, must be longer than the bracket plus 1 s for the delivery of a token generated
    # before the rebuild start, so in login time the bracket's lower end lies 1 s or more inside it.
    # The recovery gap is the largest gap and contains the bracket's lower end: it starts before resume - width and
    # ends at or after it, and after the stop returned. No token can arrive between the lower end and
    # the true resume, so that gap contains the true resume and the whole quiet interval (a safety rule:
    # a later stall inside the bracket, or a short pause inside it after an earlier stall, fails). Every arrival from
    # the gap's end on is after the resume.
    resume_lo = resume - width
    before = [x for x in a if x[1] * 1e9 <= send]
    gaps = list(zip(a, a[1:]))
    # the recovery gap is the gap that holds the bracket's lower end, not the largest one, because a
    # background session's long prefill after the resume can stall decode longer. It must also start before the member's
    # quiet interval began (resume - quiet, 1 s delivery slack), so a short pause inside the bracket after an earlier stall
    # still fails. The largest gap is kept as a record.
    j = next((k for k, (x, y) in enumerate(gaps) if x[1] * 1e9 < resume_lo <= y[1] * 1e9), None)
    largest_gap = max(gaps, key=lambda g: (g[1][1] - g[0][1], g[0][0], g[1][0]), default=None)
    resume_gap = (gaps[j] if j is not None and quiet > width + 1_000_000_000
                  and gaps[j][0][1] * 1e9 <= resume - quiet + 1_000_000_000
                  and gaps[j][1][1] * 1e9 >= max(resume_lo, returned) else None)
    after = a[j + 1:] if resume_gap else []
    # the saved arrival is at most 3 s old when the driver saves it (the live readiness bound) and the
    # stop is sent at most 3 s after the save. That the stream still decoded at the send is proven by the timeline's own
    # last arrival before the send, at most 3 s old (below), never by the snapshot. The old single bound (send minus the
    # saved arrival) also counted the driver's own steps after the save: 4.37 s under AgentX high load, every token right.
    pf = globals().get('PF_MODE', '')
    if pf == 'prefill':  # queued at the stop, no token before it, every token after the earliest resume
        ok = (mark == 0 and observed is None and not before and bool(a) and a[0][1] * 1e9 >= max(resume, returned)
              and a[-1][0] == s['tokens'] and s.get('t_start', send / 1e9) < send / 1e9)
        return {'ok': bool(ok), 'after': a, 'dispatch_ns': send, 'resume_login_hi_ns': resume, 'resume_login_lo_ns': resume_lo,
                'resume_bracket_ns': width, 'member_quiet_ns': quiet, 'dispatch_watermark': 0, 'saved_token_arrival': observed,
                'pause_s': None, 'ttft_s': a[0][1] - s['t_start'] if a and type(s.get('t_start')) in (int, float) else None,
                'largest_gap_s': largest_gap[1][1] - largest_gap[0][1] if largest_gap else None}
    fresh = pf == 'mixed' or (0 <= w['checked_at_ns'] - observed[1] * 1e9 <= 3e9 and 0 <= send - w['checked_at_ns'] <= 3e9)
    ok = (fresh and observed in a and observed[0] == mark and before and after
          and 40 <= before[-1][0] < MAX_NEW and (pf == 'mixed' or 0 <= send - before[-1][1] * 1e9 <= 3e9)
          and after[0][0] > before[-1][0] and s.get('t_start', send / 1e9) < send / 1e9)
    ok = (ok and a[-1][0] == s['tokens'] and resume_gap is not None and resume_gap[1] == after[0])
    # The full cumulative token prefix must extend through every saved watermark.
    return {'ok': bool(ok), 'after': after, 'dispatch_ns': send, 'resume_login_hi_ns': resume,
            'resume_login_lo_ns': resume_lo, 'resume_bracket_ns': width, 'member_quiet_ns': quiet,
            'dispatch_watermark': before[-1][0] if before else None, 'saved_token_arrival': observed,
            'pause_s': resume_gap[1][1] - resume_gap[0][1] if resume_gap else None,
            'largest_gap_s': largest_gap[1][1] - largest_gap[0][1] if largest_gap else None}

if mode == 'posture':
    source = os.environ.get('E39_DRILL_CELL_FILE', '')
    envtext = os.environ.get('E39_DRILL_ENV', '')
    require(bool(source) != bool(envtext), 'Supply exactly one of E39_DRILL_CELL_FILE or E39_DRILL_ENV.')
    if source:
        rows = [s for s in Path(source).read_text().splitlines() if s.strip() and not s.startswith('#')]
        require(len(rows) == 1, 'The cell file must contain exactly one selected cell.')
        cell_fields = rows[0].split('|')
        require(len(cell_fields) == 4 and cell_fields[1] == topo, 'The cell must name the pinned Flash topology.')
        envtext = cell_fields[3]
        (d / 'input.cell').write_text(rows[0] + '\n')
    base = (root / ('harness/data/E39/h10/g45a_cells_v19d8c.txt' if MODEL == 'g45a' else CELLS.get(BUILD, 'harness/data/E39/h4/g3b1_cells_S.txt'))).read_text().splitlines()[1]
    (d / 'baseline.cell').write_text(base + '\n')
    _SITE_KEYS = {'LD_LIBRARY_PATH': '${MENDSET_ENV}/lib/python3.11/site-packages/nvidia/nccl/lib:${MENDSET_LD_EXTRA}', 'NCCL_SOCKET_IFNAME': '${MENDSET_NET_IF}', 'GLOO_SOCKET_IFNAME': '${MENDSET_NET_IF}', 'FI_PROVIDER': '${MENDSET_FI_PROVIDER}', 'NCCL_NET_OFI_PROVIDER': '${MENDSET_FI_PROVIDER}', 'NCCL_NET_PLUGIN': '${MENDSET_NCCL_NET_PLUGIN}'}
    required = {k: os.path.expandvars(_SITE_KEYS.get(k, v)) for k, v in (x.split('=', 1) for x in base.split('|')[3].split(';'))}
    cores = {'CUDA_ENABLE_COREDUMP_ON_EXCEPTION', 'CUDA_ENABLE_LIGHTWEIGHT_COREDUMP',
             'CUDA_COREDUMP_FILE', 'CUDA_COREDUMP_GENERATION_FLAGS'}
    for k in cores:
        required.pop(k, None)
    required['PYTHONPATH'] = pin
    sys.path.insert(0, str(root / 'harness/start'))
    import goss_geometry_h15  # noqa: F401  registers the goss geometry into size_defaults in memory (harness part)
    from h10_mc_sizing_env import apply as apply_sizing
    apply_sizing(required, MODEL, os.environ['E39_DRAW_PARITY'])
    # a dense row without the link path would fail at the first JIT link, so it refuses here
    require(not TP or required.get('LIBRARY_PATH') == LIBP, f'The dense TP row must carry LIBRARY_PATH={LIBP}.')
    V18 = {'GHOSTSERVE_DSV4_ADMIT_AT_C': r'1', 'GHOSTSERVE_DSV4_GRAPHS_STRICT': r'1',
           'GHOSTSERVE_DSV4_GRAPHS_PEAK_BS': r'[1-9][0-9]{0,3}',
           'GHOSTSERVE_DSV4_RECAPTURE_BS': r'[1-9][0-9]{0,3}(,[1-9][0-9]{0,3}){0,31}'}
    levers = {'GHOSTSERVE_DSV4_' + x for x in ('JOURNAL_ASYNC_ROWS', 'JOURNAL_ASYNC_OVL', 'FOLD_SIDE', 'PARITY_ROWS_SCHED', 'PARITY_MASKED_ERR', 'LOG_INPLACE', 'FOLD_RELAXED')}
    env = {}
    for item in envtext.split(';'):
        require(re.fullmatch(r'[A-Z][A-Z0-9_]*=[A-Za-z0-9_./,:+^-]+', item) or
                (BUILD in ('v18rc10c', 'v19d8c', 'v19d8cgo1pc1') and os.environ.get('E39_DRAW_PARITY') == 'dram'
                 and item == 'GHOSTSERVE_DSV4_PARITY_DRAM_CONFIG={dram_config}'), 'Invalid environment assignment.')
        k, v = item.split('=', 1)
        require(k != 'GHOSTSERVE_DENSE_TP_ALLOW_INCR_NOAUDIT', 'Forbidden input key: ' + k)
        require(k != 'GHOSTSERVE_DENSE_TP_RECOVER_KV' or TP and ARM == 'b3', 'Forbidden input recovery key: ' + k)
        require(k != 'GHOSTSERVE_DSV4_RECOVER_KV' or not TP, 'Flash recovery key is forbidden on TP.')
        require(k not in env, f'Duplicate environment key {k}.')
        env[k] = v
    require(pin in env.get('PYTHONPATH', '').split(os.pathsep), 'The posture omits the pin python directory.')
    require(all(env.get(k) == v for k, v in required.items() if k != 'PYTHONPATH'),
            'The posture differs from the N1 baseline on this pin.')
    # levers mode: the levers come only from posture=levers, all seven at 1, before the dependency checks below
    require(not levers & env.keys(), 'A lever flag in the input env, use posture=levers.')
    if POSTURE == 'levers':
        env.update(dict.fromkeys(sorted(levers), '1'))
    # Repeat the arm dependencies before allocating a lane. The runtime arm remains mandatory.
    def on(s):
        return env.get('GHOSTSERVE_DSV4_' + s) == '1'
    require(not on('FOLD_CHECK_EVENT') or on('FOLD_MARK_EPOCH'), 'G2 needs H2.')
    require(not on('JOURNAL_ASYNC_OVL') or on('JOURNAL_ASYNC_ROWS'), 'H1 needs G1.')
    require(not on('FOLD_SIDE') or not on('FOLD_CHECK_EVENT'), 'H3 refuses G2.')
    require(not on('LOG_INPLACE') or on('FOLD_SIDE'), 'H6 needs H3.')
    barrier = '2400' if MODEL == 'g45a' else '3600' if TP and MODEL == 'q235' else '900'
    require(env.get('GHOSTSERVE_LOAD_BARRIER_TIMEOUT_S', barrier) == barrier, f'The load barrier must be {barrier} seconds.')
    env['GHOSTSERVE_LOAD_BARRIER_TIMEOUT_S'] = barrier
    # flags: admission at C and strict graphs (with its peak and
    # its recapture list, never one alone). B3 (RECOVER_KV) has its own driver.
    for k, v in V18.items():
        require(k not in env or re.fullmatch(v, env[k]), f'{k} has a value outside its registered form.')
    # W3: 16 streams per rank need a recaptured graph of 16 (the default list is 1,2,4,8, so the resumed steps
    # would run eager). This build reads GHOSTSERVE_DSV4_RECAPTURE_BS without the strict flag (managers/dsv4_graphs_recover.py
    # :643 of its pin), so on W3 that one key is allowed and every other key still refuses
    w3v17 = BUILD == 'v17h2' and SHAPE == 'W3'
    require(BUILD not in ('v17h2', 'v18d', 'v19d2', 'v19d2b') or not (V18.keys() - ({'GHOSTSERVE_DSV4_RECAPTURE_BS'} if w3v17 else set())) & env.keys(),
            f'A v18-only flag on the {BUILD} build.')
    if BUILD in ('v18rc5', 'v18rc6e5a'):
        require(env.get('GHOSTSERVE_DSV4_DIGEST_STICKY') == '1', 'v18rc5 requires DIGEST_STICKY=1.')
    if BUILD in ('v19d2', 'v19d2b', 'v19d3', 'v19d8c', 'v19d8cgo1pc1'):
        incr = env.get('GHOSTSERVE_DENSE_TP_DIGEST_INCR') == '1'
        require(incr or env.get('GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE') != '1', 'AUDIT_NONDECODE requires INCR.')
        require(not incr or env.get('GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE') == '1',
                'incremental digest needs GHOSTSERVE_DENSE_TP_AUDIT_NONDECODE=1.')
        require(not incr or env.get('GHOSTSERVE_DENSE_TP_GATHER') != '1'
                or env.get('GHOSTSERVE_DENSE_TP_DIGEST_FUSED') == '1',
                'incremental digest with GATHER needs DIGEST_FUSED=1.')
    strict = env.get('GHOSTSERVE_DSV4_GRAPHS_STRICT') == '1'
    require((BUILD in ('v19d8c', 'v19d8cgo1pc1') and env.get('GHOSTSERVE_DSV4_GRAPHS_PEAK_BS') == '64' and env.get('GHOSTSERVE_DSV4_RECAPTURE_BS') == '1,8,16,32,64') or w3v17 or strict == ('GHOSTSERVE_DSV4_GRAPHS_PEAK_BS' in env) == ('GHOSTSERVE_DSV4_RECAPTURE_BS' in env),
            'GRAPHS_STRICT=1 comes with GRAPHS_PEAK_BS and RECAPTURE_BS, never one alone.')
    require(SHAPE != 'K32' or strict and '32' in env.get('GHOSTSERVE_DSV4_RECAPTURE_BS', '').split(','),
            'K32 needs strict graphs and a recaptured batch of 32.')
    require(SHAPE != 'W3' or '16' in env.get('GHOSTSERVE_DSV4_RECAPTURE_BS', '').split(','),
            'W3 (16 streams per rank) needs 16 in GHOSTSERVE_DSV4_RECAPTURE_BS.')
    # load: strict graphs (the recapture list ends at the launch's largest size, checked at arm) and, on,
    # admission at the recovery step
    # the dense TP builds have neither flag (refused above), a background request they lose is LOST_BACKGROUND
    require(not LOAD or TP or strict and (BUILD == 'v17h2' or env.get('GHOSTSERVE_DSV4_ADMIT_AT_C') == '1'),
            'A traffic load needs GHOSTSERVE_DSV4_GRAPHS_STRICT=1 and GHOSTSERVE_DSV4_ADMIT_AT_C=1.')
    require(LOAD != 'agentx' or all(env.get(k) == v for k, v in H2.items()),
            'AgentX requires H2 ingress replay and H17 with the registered decode reserve.')
    # the eligible-step counter on every draw (its graph rule reads it), every key at 1
    require(BUILD not in V18RC2 or env.get('GHOSTSERVE_GRAPH_SHARE_LOG') == '1' and all(env.get(k) == '1' for k in RC2),
            'v18rc2, v18rc3 and v18rc4 need GHOSTSERVE_GRAPH_SHARE_LOG=1 and GHOSTSERVE_DSV4_SURVIVOR_EXTEND_ROLLBACK=1.')
    require(BUILD not in FIXB or env.get(FIX) == '1', f'{BUILD} needs {FIX}=1 (the fix of its pin).')
    # H2 traffic rows: the four H2 keys with their values, all or none
    # on (DEFER_FINISH) is a build flag of its own, the other three H2 keys stay all or none
    require(not (H2.keys() - ({'GHOSTSERVE_DSV4_DEFER_FINISH'} if BUILD in ('v19d3', 'v19d8c', 'v19d8cgo1pc1') else set())) & env.keys()
            or all(env.get(k) == v for k, v in H2.items()),
            f'H2 and H17 come together with their registered values {H2}.')
    for k in D3_FLAGS:
        require(BUILD not in ('v19d3', 'v19d8c', 'v19d8cgo1pc1') or env.get(k) == '1', f'v19d3 requires {k}=1.')
    # B3 arm: exactly reprefill on B3, absent on ours, and the strict digest the gate reads
    recovery_key = 'GHOSTSERVE_DENSE_TP_RECOVER_KV' if TP else 'GHOSTSERVE_DSV4_RECOVER_KV'
    require(ARM != 'b3' or env.get(recovery_key) == 'reprefill' and (TP or env.get('GHOSTSERVE_DSV4_DIGEST') == 'strict'),
            'arm=b3 needs its model recovery key equal to reprefill and the strict digest posture.')
    require(not (TP and ARM == 'b3' and ctrl) or re.fullmatch(r'omit:[0-9]{1,9}', ctrl), 'TP B3 permits only the audited omission control.')
    if ctrl:
        env['GHOSTSERVE_DSV4_PARITY_TARGET'] = str(rank)
        env['GHOSTSERVE_DSV4_DIGEST_CTRL'] = ctrl
    (d / 'posture.env').write_text('\n'.join(f'{k}={v}' for k, v in sorted(env.items())) + '\n')
    write('posture.json', dict(env, draw_kind=KIND) if KIND else env)
elif mode == 'arm':
    events = list(lines())
    arm_evidence(events)
    effective_posture()
    for r in range(4):
        ls = [s for role, rr, s, _ in events if role == 'survivor' and rr == r]
        require(sum('[E37_ARM_CONTRACT] satisfied' in s for s in ls) == 1, f'Rank {r} arm contract is missing or repeated.')
        armed = [s for s in ls if '[E39_DIGEST] armed mode=strict' in s]
        require(len(armed) == 1 and f'rank={r} records={RECORDS} ' in armed[0], f'Rank {r} strict digest arm is incomplete.')
    require(not any('[E39_DIGEST_GATE]' in s or '[E39_GRAPHS_RECOVER] latched' in s for _, _, s, _ in events),
            'Recovery evidence predates this draw.')
    require(not any('[E39_DIGEST_CTRL]' in s and ' APPLIED:' in s for _, _, s, _ in events),
            'A live control applied before the workload.')
    for node, label in [(0, 'active X'), (1, 'spare SX')]:
        stamp = read(d / f'singlestep_node_{node}.log')
        require(f'E37_TREE_STAMP {label} sglang={pin}/sglang/__init__.py ' in stamp,
                f'The executing tree stamp is missing or wrong on node {node}.')
elif mode in ('ready', 'reach'):
    if mode == 'reach' and PF_MODE:
        k, tok, pre_t0 = int(extra[0]), int(extra[1]), int(extra[2])
        plan = ledger('plan.json')
        s = plan['slots'][k - 1]
        require(plan.get('schema') in ('e39.random_stop_plan.v2', 'e39.random_stop_plan.h8_context.v1', 'e39.random_stop_plan.h9_context.v1') and s['slot'] == k and s['rank'] == rank
                and int(os.environ.get('E39_DRAW_STOP_TOKEN') or s['stop_token']) == tok, 'The stop token or the rank differs from the plan.')
        until, rate, proj = time.monotonic() + 20, None, None
        while True:
            try:
                p = ledger('progress.json')
                require(0 <= time.time() - p['t'] <= 3, 'Progress is stale.')
                PP, named, r, age = pf_ready(p)
                if r['committed'] >= PF_C:
                    break
            except (OSError, ValueError, KeyError, TypeError, IndexError, SystemExit) as e:
                if 'stop missed the prefill' in str(e):
                    raise
            if time.monotonic() > until:
                raise SystemExit(3)
            time.sleep(1)
        print(f"FIRE {named['id']} printed {r['committed']} of {named['prompt_len']} in {r['chunks']} chunks, in flight "
              f"{PP.in_flight_chunk(r, named['prompt_len'])}, pinned tokens {p['tokens']}")
    elif mode == 'reach':
        # rc 3: not reached in 20 s, the shell polls again
        k, tok, pre_t0 = int(extra[0]), int(extra[1]), int(extra[2])
        plan = ledger('plan.json')
        s = plan['slots'][k - 1]
        require(plan.get('schema') in ('e39.random_stop_plan.v2', 'e39.random_stop_plan.h8_context.v1', 'e39.random_stop_plan.h9_context.v1') and s['slot'] == k and s['rank'] == rank
                and int(os.environ.get('E39_DRAW_STOP_TOKEN') or s['stop_token']) == tok, 'The stop token or the rank differs from the plan.')
        mine, until, prev, rate, proj = [i for i, r in enumerate(RANKS) if TP or r == rank], time.monotonic() + 20, None, None, None
        while True:
            try:
                p = ledger('progress.json')
                toks = [p['tokens'][i] for i in mine]
                fresh = 0 <= time.time() - p['t'] <= 1.2
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                fresh = False
            hit = False
            if fresh:
                if prev and p['t'] > prev[0]:
                    rate = [max(0.0, (a - b) / (p['t'] - prev[0])) for a, b in zip(toks, prev[1])]
                if not prev or p['t'] > prev[0]:
                    prev = (p['t'], toks)
                if LEAD_S == 0:
                    hit = min(toks) >= tok
                elif rate is not None:
                    proj = [x + v * (time.time() - p['t'] + LEAD_S) for x, v in zip(toks, rate)]
                    hit = min(proj) >= tok
            if hit:
                break
            if time.monotonic() > until:
                raise SystemExit(3)
            time.sleep(.05)
        require(max(p['tokens'][i] for i in mine) <= MAX_NEW - HEADROOM, 'An interrupted stream is past MAX_NEW - HEADROOM.')
    # the log checks first, then the progress read that becomes the saved watermark, so the saved
    # arrival is at most about one client cadence (1 s) old when it is saved. Under AgentX load the log checks took 1.1 to
    # 2.3 s after the reach hit, and that time counted against the saved arrival's age. The stop timing is unchanged.
    live_xchecks(list(lines()))
    if ctrl.startswith('omit_live:'):
        requested = int(ctrl.split(':')[1])
        applied = [s for role, r, s, _ in lines() if role == 'survivor' and r == rank
                   and '[E39_DIGEST_CTRL] omit_live APPLIED:' in s]
        require(any(re.search(r'at epoch (\d+)', s) and int(re.search(r'at epoch (\d+)', s)[1]) >= requested
                    and f'requested epoch {requested})' in s for s in applied), 'Waiting for omit_live APPLIED on the target rank.')
    p = ledger('progress.json')
    require(0 <= time.time() - p['t'] <= 3, 'Progress is stale.')
    if PF_MODE:  # the prefill-mode readiness replaces the two checks below in that mode only
        pf = pf_record(p, *pf_ready(p)[:3])
        require(mode != 'reach' or pf['printed_tokens'] >= PF_C, 'The printed prefill fell below the fire point.')
    else:
        require(len(p['tokens']) == len(RANKS) and len(p['ended']) == len(RANKS) and not any(p['ended'])
                and all(40 <= x < MAX_NEW for x in p['tokens']), 'All streams must be in flight past token 40.')
        require(len(p.get('last_arrivals', [])) == len(RANKS) and all(a and a[0] == n and 0 <= time.time() - a[1] <= 3
                for a, n in zip(p['last_arrivals'], p['tokens'])), 'Each stream needs a fresh token arrival.')
    p['checked_at_ns'] = time.time_ns()
    write('watermarks.json', p)
    if mode == 'reach':
        write('placement.json', dict(valid=True, why=None, case=plan['case'], seed=plan['seed'], slot=k, rank=rank,
                                     stop_token=tok, precheck_start_ns=pre_t0, t0_ns=p['checked_at_ns'],
                                     tokens_at_stop=p['tokens'], ready_checked_at_ns=p['checked_at_ns'],
                                     plan_params_sha256=plan['params_sha256'], stop_lead_s=LEAD_S,
                                     rate_tokens_per_s=rate, projected_tokens=proj, **({'stop_at': pf['stop_at'], 'prefill_stop': pf} if PF_MODE else {})))
        if PF_MODE:
            print('PLACED ' + json.dumps(pf))
elif mode == 'archive':
    import hashlib
    ps = sorted(d / p.name for p in Path(extra[0]).glob('*.log'))
    require(any('active_X' in p.name for p in ps) and any('spare_SX' in p.name for p in ps), 'Incomplete archive.')
    write('archive_manifest.json', {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in ps})
elif mode == 'stamp':
    print(time.time_ns())
elif mode == 'place':
    k, delay_ms, pre_t0 = int(extra[0]), int(extra[1]), int(extra[2])
    plan = json.loads(read(d / 'plan.json'))
    s = plan['slots'][k - 1]
    require(s['slot'] == k and s['rank'] == rank and s['delay_ms'] == delay_ms and 0 <= delay_ms <= 6000,
            'The delay or the rank differs from the plan.')
    steady = ledger('watermarks.json')
    t0, m0 = time.time_ns(), time.monotonic_ns()
    time.sleep(delay_ms / 1000)
    write('placement.json', dict(valid=True, why=None, case=plan['case'], seed=plan['seed'], slot=k, rank=rank,
                                 delay_ms=delay_ms, precheck_start_ns=pre_t0, t0_ns=t0, woke_ns=time.time_ns(),
                                 slept_ns=time.monotonic_ns() - m0, steady_tokens=steady['tokens'],
                                 steady_checked_at_ns=steady['checked_at_ns'], plan_params_sha256=plan['params_sha256']))
elif mode == 'landed':
    p, w = ledger('placement.json'), ledger('watermarks.json')
    p.update(tokens_at_stop=w['tokens'], ready_checked_at_ns=w['checked_at_ns'])
    write('placement.json', p)
elif mode == 'planmatch':
    plan_path, k = Path(extra[0]), int(extra[1])
    raw = plan_path.read_bytes()
    plan = json.loads(raw)
    flags = 'admit' if ledger('posture.json').get('GHOSTSERVE_DSV4_ADMIT_AT_C') == '1' else 'off'
    require(plan['flags'] == flags and plan['control'] == (ctrl or 'none'),
            f"The plan is for flags {plan['flags']} and control {plan['control']}, this draw is {flags} and {ctrl or 'none'}.")
    require('"--expect-starttime"' in read(root / 'harness/lib/kill_stamp.py'),
            'kill_stamp.py has no --expect-starttime (install the v17h3debt patch first).')
    srt, cfg = extra[2], (root / topo).read_bytes()
    model = [i.get('model') for i in json.loads(cfg)['instances'] if i.get('name') == 'X']
    require(re.fullmatch(r'[0-9a-f]{16}', srt) is not None and len(model) == 1 and isinstance(model[0], str),
            'The draw identity (srt hash, config model of instance X) is malformed.')
    inst = next(i for i in json.loads(cfg)['instances'] if i.get('name') == 'X')
    port = inst.get('load_client', {}).get('port', inst.get('port', 30000))
    require(type(port) is int and 1 <= port <= 65535, 'The topology client port is invalid.')
    (d / 'client.url').write_text(f'http://{active}:{port}\n')
    if TP:
        need = len(RANKS) * ({'C8': 8192, 'C32': 32768, 'C32L': 32768, 'K32': 1024, 'C30': 30720, 'C128': int(os.environ.get('E39_DRAW_C128_TOKENS', '122880')), 'C256': int(os.environ.get('E39_DRAW_C128_TOKENS', '245760'))}.get(SHAPE, 8192) + MAX_NEW)
        pools = json.loads(cfg)['instances'] + json.loads(cfg).get('spares', [])
        require(all(type(i.get('max_total_tokens')) is int and i['max_total_tokens'] * (0.95 if SHAPE.startswith('C') else 1) >= need for i in pools),
                f'The TP {SHAPE} shape needs {need} KV slots on the active and spare, with 5 percent context headroom. Use a fitting topology.')
        if SHAPE.startswith('C') and not H9CTX:
            require(plan.get('schema') == 'e39.random_stop_plan.h8_context.v1', 'TP context requires its registered 512-token plan.')
        if SHAPE.startswith('C') and H9CTX:  # the h9_context plan, its MAX_NEW and its stop lead, all three
            require(plan.get('schema') == SCHEMA_CONTEXT_H9 and plan.get('max_new') == PLAN_MAX_NEW and extra[3:4] == [str(MAX_NEW)]
                    and plan.get('stop_lead_s') == H9_LEAD_S == LEAD_S,
                    f'TP context on v19d2b requires its registered h9_context plan, MAX_NEW {MAX_NEW} and lead={H9_LEAD_S}.')
    # driver modes: outside the base W1 draw the plan's label names the shape, so one plan
    # never serves two workload points of one config and build
    words = re.split(r'[_.:-]', plan['case'])
    # a load case names W1 and its rate (SG2, SG4 or SG8) and runs only with that load under its case index, a
    # plan without a rate word never runs with a load
    sg = [w for w in words if re.fullmatch(r'SG[0-9]+(?:p[0-9]+)?', w)]
    # H2 traffic rows: an H2 word in the label exactly when the posture carries H2
    require((('H2' in words) or LOAD == 'agentx' or SHAPE == 'C32L') == (ledger('posture.json').get('GHOSTSERVE_DSV4_INGRESS_REPLAY') == '1'),
            f"The plan label {plan['case']} and the H2 posture disagree (an H2 row's label carries the word H2).")
    # a B3 load label names W1B3, a TP load label is DTP_<MODEL>_<SHAPE>_SG<rate> on its closed twin's index
    ck = re.sub(r'_SG[0-9]+(?:p[0-9]+)?$', '', plan['case']) if TP else plan['case']
    require(('AGX' in words) == (LOAD == 'agentx'), 'AgentX plan label and load disagree.')
    sys.path.insert(0, str(root / 'harness/lib'))
    from h15_gopc_contract import rate_binding
    binding = rate_binding(root, LOAD, plan_path, d.name.removeprefix('drill_'), BUILD)
    write('e5_rate_binding.json', binding)
    # the nominal plan names the entry's level (SG1, SG2, SG3), a closed-loop context cell names no rate
    sgw = [{'low': 'SG1', 'medium': 'SG2', 'high': 'SG3'}[binding['level']]] if binding['level'] else []
    require((sg == sgw) and (not LOAD or (TP or LOAD == 'agentx' or SHAPE == 'C32L' or 'W1' + ('B3' if ARM == 'b3' else '') in words)
            and CASE_INDEX.get(ck) == plan.get('case_index')),
            f"The plan {plan['case']} does not name the load {LOAD or 'none'} with W1 and its case index {CASE_INDEX}.")
    # in the label exactly when the draw is CR-H18, so a plan never runs as a plain W1 draw
    # levers mode: a lever label names the shape with an L (W2L), so a lever plan never runs standard or back.
    # checked in every mode, the base W1 draw included
    sw = SHAPE + ('L' if POSTURE == 'levers' else '') + ('B3' if ARM == 'b3' else '')
    # B3 arm: a B3 label names its shape with B3 (W1B3, W2B3, W4B3), so a B3 plan never runs as ours or back
    require((any(re.fullmatch(r'(?:W[1-4]|K32|T[12]|C8|C32|C32L|C30|C128)B3', w) for w in words) or plan['case'] == 'AGX_FLB3') == (ARM == 'b3'),
            f"The plan label {plan['case']} and the arm {ARM or 'ours'} disagree (a B3 label ends its shape with B3).")
    require(any(re.fullmatch(r'W[124]L', w) for w in words) == (POSTURE == 'levers'),
            f"The plan label {plan['case']} and the posture {POSTURE or 'standard'} disagree (a lever label ends its shape with L).")
    require((BUILD, SHAPE, KIND) == ('v18rc1', 'W1', '') or (LOAD == 'agentx' and plan['case'] == ('AGX_FLB3' if ARM == 'b3' else 'AGX_FL')) or (sw in words and ('H18' in words) == (KIND == 'CR-H18')),
            f"The plan label {plan['case']} does not name the shape {sw}{' and H18' if KIND else ''}, or names H18 off CR-H18.")
    require((BUILD, SHAPE, KIND) == ('v18rc1', 'W1', '') or CASE_INDEX.get(ck) == plan.get('case_index'),
            f"The plan {plan['case']} is not a registered modes case with its case index {CASE_INDEX}.")
    # dense TP: the label names the draw's model and shape, and a DTP label never runs outside the mode
    require(plan['case'] in {f'DTP_{MODEL.upper()}_{sw}' + ''.join('_' + w for w in sgw), *([f'DEV_{MODEL.upper()}_{sw}'] if not LOAD and SHAPE == 'T1' else [])} if TP
            else not plan['case'].startswith('DTP_'),
            f"The plan {plan['case']} is not the dense TP case of model {MODEL or 'none'} and shape {SHAPE}.")
    (d / 'plan.json').write_bytes(raw)
    write('draw.json', dict(draw=d.name, case=plan['case'], slot=k, t_start_ns=time.time_ns(),
                            plan_params_sha256=plan['params_sha256'], model=model[0], srt=srt, config=topo,
                            config_sha256=__import__('hashlib').sha256(cfg).hexdigest(), build='sglang-up-' + BUILD + '-fs1', runtime_build=Path(pin).parent.name,
                            shape=SHAPE, kind=KIND or None, posture=POSTURE or None))
    if ARM:  # B3 arm: read by h15_gopc_reader.py (its stage table and its posture-defect rule)
        write('draw.json', dict(ledger('draw.json'), arm=ARM))
    if LOAD:  # the draw's background traffic, read by h15_gopc_reader.py
        write('draw.json', dict(ledger('draw.json'), load=LOAD, background_warmup_s=300, background_bound_s=1440))
    if TP:  # dense TP: the mode, the model key and the manifest size, read by h15_gopc_reader.py (its TP mode)
        write('draw.json', dict(ledger('draw.json'), mode='tp', model_key=MODEL, records=int(RECORDS)))
    sys.path.insert(0, str(root / 'harness/lib'))
    import h15_gopc_contract
    client = root / ('harness/lib/agentx_load.py' if LOAD == 'agentx' else 'harness/lib/h11_longload.py'
                     if LOAD.split(':')[0] in H11 else 'harness/lib/bg_load.py')
    dj = ledger('draw.json')
    if BUILD in ('v18rc10c', 'v19d8c', 'v19d8cgo1pc1'):
        dj['parity_backend'] = os.environ['E39_DRAW_PARITY']
        from h15_gopc_campaign import entries as h10_entries
        selected = [entry for entry in h10_entries(root, 'dense' if BUILD in ('v19d8c', 'v19d8cgo1pc1') else 'flash') if entry['rows'][0][0] == d.name.removeprefix('drill_')]
        require(len(selected) == 1, 'Candidate registration is missing or ambiguous.')
        raw_h10 = json.dumps(selected[0], sort_keys=True).encode()
        (d / 'h10_registration.json').write_bytes(raw_h10)
        dj['h10_registration_sha256'] = __import__('hashlib').sha256(raw_h10).hexdigest()
    if MODEL == 'g45a':
        from g45a_mc_admission import pool_record, protection_cost, POOL, COST
        measured = pool_record(root)
        dj['protection_cost'] = protection_cost(measured)
        for relative in (POOL, COST):
            (d / Path(relative).name).write_bytes((root / relative).read_bytes())
    dj.update(hold=8, protocol=h15_gopc_contract.protocol(LOAD, client, root / 'harness/drill/gptoss_decode_pc1.sh'))
    dj['evidence_class'] = h15_gopc_contract.evidence_class(dj)
    dj['e5_rate_binding_sha256'] = __import__('hashlib').sha256((d / 'e5_rate_binding.json').read_bytes()).hexdigest()
    if LOAD:
        dj.update(background_warmup_s=300, background_tail_s=600)
    if LOAD == 'agentx':
        import agentx_load
        registry = h15_gopc_contract.plan_registry(root, BUILD, plan_path)
        source = registry.parent / 'agentx_subset.json'
        chosen, digest = agentx_load.load_subset(source, registry, k)
        (d / 'agentx_subset.json').write_bytes(source.read_bytes())
        dj.update(agentx_subset_sha256=digest, agentx_seed=chosen['seed'], agentx_sessions_per_rank=1,
                  background_bound_s=2400, agentx_limits=h15_gopc_contract.AGENTX_LIMITS)
    if LOAD.split(':')[0] in H11:  # the subset bytes, their sha256, the slot's seed and the level
        import h11_longload
        source, reg = root / os.environ['E39_DRAW_H11_SUBSET'], root / os.environ['E39_DRAW_H11_REG']
        obj, chosen, digest = h11_longload.load(source, reg, k, int(LOAD.split(':')[1]))
        (d / source.name).write_bytes(source.read_bytes())
        dj.update(h11_load=dict(subset=str(source.relative_to(root)), subset_sha256=digest, schema=obj['schema'],
                                registry_sha256=__import__('hashlib').sha256(reg.read_bytes()).hexdigest(),
                                pool_tokens=obj['pool_tokens'], sessions_per_rank=int(LOAD.split(':')[1]),
                                seed=chosen['seed'], sessions=[s['id'] for s in chosen['sessions']]),
                  background_bound_s=5660)  # the goss BG_S of a load row (a goss-only driver)
    write('draw.json', dj)
elif mode == 'prompts':
    # W2 and W4: every stream's prompt token ids, a pure function of the plan and the slot (a rerun of the
    # slot sends the same prompts), ids in 1000 to 99999 (ordinary tokens, no special id), no two streams share a page.
    # The seed and the count go to prompts.json and draw.json
    import hashlib
    k, n_in = int(extra[0]), {'W2': 1024, 'W3': 1024, 'W4': 131072, 'C8': 8192, 'C32': 32768, 'C32L': 32768, 'K32': 1024, 'C30': 30720, 'C128': int(os.environ.get('E39_DRAW_C128_TOKENS', '122880')), 'C256': int(os.environ.get('E39_DRAW_C128_TOKENS', '245760')), 'T1': 8192, 'T2': 8192}[SHAPE]
    seed = hashlib.sha256(f"{ledger('plan.json')['params_sha256']}|{k}|prompt".encode()).hexdigest()[:16]
    ids = [[1000 + int.from_bytes(h[j:j + 4], 'big') % 99000 for b in range(-(-n_in // 8))
            for h in [hashlib.sha256(f'{seed}|{i}|{b}'.encode()).digest()] for j in range(0, 32, 4)][:n_in]
           for i in range(len(RANKS))]  # [:n_in] keeps a 41-token anchor exact, multiples of 8 unchanged
    prompt_body = json.dumps(ids, separators=(',', ':'))
    dj = ledger('draw.json')
    dj.update(prompt_seed=seed, prompt_tokens=n_in, prompt_ids_sha256=hashlib.sha256(prompt_body.encode()).hexdigest(),
              **({'gr': os.environ['E39_DRAW_GR']} if os.environ.get('E39_DRAW_GR') else {}),
              **({'q30': os.environ['E39_DRAW_Q30']} if os.environ.get('E39_DRAW_Q30') else {}),
              **({'goss': os.environ['E39_DRAW_GOSS']} if os.environ.get('E39_DRAW_GOSS') else {}))
    (d / 'prompts.json').write_text('{"schema": "e39.draw_prompts.v1", "shape": "%s", "seed": "%s", "tokens_in": %d, '
                                    '"ids": %s}\n' % (SHAPE, seed, n_in, prompt_body))
    write('draw.json', dj)
elif mode == 'target':
    # the world map's pid of the stopped rank is the scheduler the identity observed at that rank, and the
    # stop is bound to that scheduler's start time (kill_stamp --expect-starttime checks it through its pidfd)
    ms = [m for m in ledger('world_map.before.json')['members'].values()
          if m.get('role') == 'active' and m.get('instance') == 'X' and m.get('tp_rank') == rank]
    ps = [x for x in ledger(f'identity_{active}.json')['processes'] if x.get('kind') == 'scheduler' and x.get('rank') == rank]
    require(len(ms) == 1 and len(ps) == 1 and type(ps[0].get('start')) is int and ps[0]['start'] > 0
            and ms[0].get('pid') == ps[0]['pid'], 'The world map pid of the stopped rank is not the observed scheduler.')
    print(ps[0]['start'])
elif mode == 'integrity':
    # the driver's bytes and the pin's tree hash and write bits, read again at the end of the draw
    review, end_sha, want, end_tree, end_ro = extra
    why = [w for ok, w in ((end_sha == review, f'the driver sha256 {end_sha} is not the start sha256 {review}'),
                           (end_tree == want, f'the pin tree hash {end_tree} is not {want}'),
                           (end_ro == 'READ_ONLY', f'the pin is not read-only at the end ({end_ro})')) if not ok]
    # the config the lane read at launch is the one draw.json hashed, read again at the end (the reader binds it)
    try:
        cfg_end = __import__('hashlib').sha256((root / topo).read_bytes()).hexdigest()
        cfg_want = json.loads((d / 'draw.json').read_text())['config_sha256']
    except (OSError, ValueError, KeyError, TypeError):
        cfg_end, cfg_want = None, 'absent'
    if cfg_end != cfg_want:
        why.append(f'the config sha256 at the end {cfg_end} is not the draw.json {cfg_want}')
    write('integrity.json', dict(ok=not why, why='; '.join(why) or None, driver_sha_end=end_sha, tree_hash_end=end_tree,
                                 read_only_end=end_ro, config_sha256_end=cfg_end))
elif mode == 'reader':
    v = ledger('h7_verdict.json')
    require(v.get('verdict') in ('SUCCESS', 'PARKED_AS_DESIGNED', 'REFUSED_AS_DESIGNED', 'FAIL', 'INCOMPLETE', 'SAFETY_VIOLATION',
                                 'FAILED_SAFETY_CONTROL', 'BACKSTOP_HANG', 'INVALID', 'READER_ERROR'),
            'The reader wrote no verdict.')
    print(v['verdict'] + (' GLOBAL_STOP' if v.get('global_stop') else ''))
elif mode == 'unplace':
    p = ledger('placement.json') if (d / 'placement.json').exists() else {}
    p.update(valid=False, why=extra[0])
    write('placement.json', p)
elif mode == 'observation':
    host, kind, sent = extra
    p = d / f'{kind}_{host}.json'
    obs = json.loads(read(p))
    obs.update(login_send_ns=int(sent), login_return_ns=time.time_ns())
    write(p.name, obs)
elif mode == 'clocks':
    # Clock probe: the observation's bracket spans the whole ssh session (about 1 s). CLOCK_N request and reply samples
    # in one ssh session bracket the remote clock by one pipe round trip each. Each request carries a fresh nonce and
    # its sequence number, and each reply must echo both with the remote host name, so a stale, unsolicited or foreign
    # line is never paired with a request. The sample with the smallest round trip replaces the three clock fields when
    # the session closed cleanly, every sample is ordered, and all brackets, the observation's own included, admit one
    # common offset. A transport or protocol failure keeps the observation's own bracket (sound, only wider) with the
    # reason. Samples that are well formed but admit no common offset mean a clock step: recorded as inconsistent, and
    # the evidence check refuses the host's clock (fail closed). The bracket is a bound at the probe, about 1 s after the
    # observation. Drift from there to the resume stays unmeasured, as for the observation's own bracket.
    import secrets, subprocess, threading
    CLOCK_N = 7
    host = extra[0]
    obs = ledger(f'identity_{host}.json')
    own = [obs['login_send_ns'], obs['remote_ns'], obs['login_return_ns']]
    code = ('import socket, sys, time\nwhile True:\n    q = sys.stdin.readline().split()\n    if not q:\n        break\n'
            '    print(q[0], q[1], socket.gethostname().split(chr(46))[0], time.time_ns(), flush=True)\n')
    nonce, samples, why, fired = secrets.token_hex(8), [], None, []
    try:
        pr = subprocess.Popen(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', host,
                               f'{shlex.quote(sys.executable)} -u -c {shlex.quote(code)}'],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        guard = threading.Timer(20, lambda: (fired.append(1), pr.kill()))
        guard.start()
        try:
            for i in range(CLOCK_N):
                t0 = time.time_ns()
                pr.stdin.write(f'{nonce} {i}\n')
                pr.stdin.flush()
                reply = pr.stdout.readline().split()
                t1 = time.time_ns()
                if len(reply) != 4 or reply[:3] != [nonce, str(i), host] or not reply[3].isdigit():
                    why = f'protocol: reply {i} is not this request on {host}'
                    break
                samples.append([t0, int(reply[3]), t1])
        finally:
            try:
                pr.stdin.close()
            except OSError:
                pass
            try:  # every line after the last reply is a protocol failure (the guard bounds this read)
                if pr.stdout.read().strip():
                    why = why or 'protocol: output after the last reply'
            except (OSError, ValueError):
                pass
            try:
                rc = pr.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pr.kill()
                rc = pr.wait()
                why = why or 'transport: the session did not close in 5 s'
            guard.cancel()
        if fired:
            why = why or 'transport: the 20 s guard expired'
        elif rc != 0:
            why = why or f'transport: ssh exit {rc}'
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        why = why or f'transport: {type(e).__name__}: {e}'[:200]
    every = [x for x in samples if x[0] <= x[2]] + [own]
    # a contradiction among the well-formed samples is a clock step whatever else failed (fail closed)
    inconsistent = max(r - c for s, r, c in every) > min(r - s for s, r, c in every)
    if inconsistent:
        why = 'the samples admit no offset common with the observation bracket (a clock step)' + (f'; {why}' if why else '')
    if why is None and not (len(samples) == CLOCK_N and all(s <= c for s, _, c in samples)):
        why = 'protocol: the samples are incomplete or unordered'
    if why is None:
        best = min(samples, key=lambda x: (x[2] - x[0], x[0]))
        obs.update(login_send_ns=best[0], remote_ns=best[1], login_return_ns=best[2])
    obs['clock'] = {'method': f'smallest round trip of {CLOCK_N} samples in one ssh session' if why is None
                    else 'the observation bracket', 'samples': samples, 'observation_bracket': own, 'why': why,
                    'inconsistent': inconsistent, 'width_ns': obs['login_return_ns'] - obs['login_send_ns']}
    write(f'identity_{host}.json', obs)
elif mode == 'pf_started':  # the named request's first chunk is printed and its prefill is not done
    PP, named, r, age = pf_state()
    require(r['found'] and not r['done'], 'The named request has no first chunk line yet.')
elif mode == 'pf_landed':
    sys.path.insert(0, str(root / 'harness/lib'))
    import h13_prefill_progress as PP
    pl = ledger('placement.json')['prefill_stop']
    nm = pl['named']
    ls = read(d / 'sglang_active_X.log').splitlines()
    pr = ledger('prompts.json')  # tokens_in is one int, the queued anchors' prompts are ids[i]
    wait = sum(len(pr['ids'][i]) for i, q in enumerate(pl['requests'][1:]) if q.get('tokens') == 0) if PF_MODE == 'prefill' else 0
    af = PP.after_stop(ls, nm['prompt_len'], nm['id'], nm['start_ns'] / 1e9, waiting_tokens=wait)
    rb = af.get('run_before_rollback') or {}
    out = dict(stop_at=pl['stop_at'], named=nm, at_fire=dict(printed_tokens=pl['printed_tokens'], chunk_in_flight=pl['chunk_in_flight']),
               printed_tokens_before_rollback=rb.get('committed'), printed_chunks_before_rollback=rb.get('chunks'),
               chunk_in_flight_at_stop=(rb['chunks'] + 1 if rb.get('found') and not rb.get('done') else None),
               h1=af['h1'], retained=af['retained'], committed_prefix_tokens=af['committed_prefix_tokens'],
               prefill_recomputed_tokens=af['prefill_recomputed_tokens'], out_of_memory=af['out_of_memory'],
               requests=pl['requests'], missed=None if af['h1'] is None else not af['retained'])
    write('pf_landing.json', out)
    print(('NO TP0 [E39_H1] LINE (the recovery crashed or parked before the rollback): ' if out['missed'] is None else
           'STOP MISSED THE PREFILL (the H1 line does not retain %s): ' % nm['id'] if out['missed'] else 'LANDED ') + json.dumps(out))
elif mode == 'pre_stop':
    live_xchecks(list(lines()))
    write('pre_stop_evidence.json', {'observed_ns': time.time_ns(), 'live_xcheck_ranks': list(range(4)),
        'lines': [s for ro, _, s, _ in lines() if ro == 'survivor' and '[E39_DIGEST] xcheck epoch=' in s]})
elif mode == 'followup':
    import urllib.request
    start = time.time_ns()
    inst = next(i for i in json.loads((root / topo).read_text())['instances'] if i.get('name') == 'X')
    port = inst.get('load_client', {}).get('port', inst.get('port', 30000))
    req = urllib.request.Request(f'http://{active}:{port}/generate', headers={'Content-Type': 'application/json'},
        data=json.dumps({'text': 'Reply with one word.', **({} if TP else {'routed_dp_rank': rank}),
                         'sampling_params': {'temperature': 0, 'max_new_tokens': 1}}).encode())
    with urllib.request.urlopen(req, timeout=20) as resp:
        obj = json.load(resp)
    meta = obj.get('meta_info', {})
    ok = (meta.get('dp_rank') in (None, 0) if TP else meta.get('dp_rank') == rank) and meta.get('completion_tokens', 0) >= 1 and bool(meta.get('finish_reason'))
    write('followup.json', {'ok': ok, 'rank': rank, 'start_ns': start, 'end_ns': time.time_ns(), 'response': obj})
    require(ok, 'E19 follow-up request did not complete on the grown rank.')
elif mode == 'world':
    wm = ledger('world_map.before.json')
    members = list(wm['members'].values())
    for r in range(4):
        for role, instance, host in [('active', 'X', active), ('spare', 'SX', spare)]:
            ms = [m for m in members if m.get('role') == role and m.get('instance') == instance and m.get('tp_rank') == r]
            require(len(ms) == 1 and str(ms[0].get('hostname', '')).split('.')[0] == host and not ms[0].get('dead'),
                    f'World map disagrees with {role} rank {r} on {host}.')
elif mode == 'launch_id':
    ids = re.findall(r"^export GHOSTSERVE_LAUNCH_ID='([0-9]{11,32})'$", read(d / 'singlestep_env.sh'), re.M)
    require(len(ids) == 1 and int(extra[0]) <= int(ids[0][:10]) <= int(time.time()),
            'The serialized launch id is missing or predates this launch.')
    print(ids[0])
elif mode == 'stop':
    require(valid_stop(), 'The worker stop was not confirmed.')
elif mode == 'outcome':
    expected = {('survivor', r) for r in range(4) if r != rank} | {('spare', rank)}
    resumed = r'\[E39_RESUME\] role='
    if TP and ARM == 'b3':
        # B3 resumes into prefill. Keep refreshing the archive until every member's
        # first decode is visible. The final evidence checks still validate its mode and order.
        resumed = r'\[E39_GRAPHS_RECOVER\] first decode step of graphs_gen=[1-9]\d* graph=(?:True|False)\b'
    seen = {(role, r) for role, r, s, _ in lines()
            if re.search(resumed, s) or '[E37_PARK] engine parked fail-closed:' in s}
    require(expected <= seen, 'Waiting for every recovery party.')
elif mode == 'pause':
    import importlib.util
    import shutil
    draw = extra[0]
    view = d / 'pause_input'
    raw = view / 'logs/E39/raw' / ('draw_' + draw)
    raw.mkdir(parents=True, exist_ok=True)
    for p in list(d.glob('sglang_*.log')) + [d / x for x in ('target_stop.json', 'streams.json', 'world_map.before.json')]:
        name = 'world_map.json' if p.name == 'world_map.before.json' else p.name
        link = raw / name
        if p.exists() and not link.exists():
            link.symlink_to(p)
    shutil.copyfile(root / 'harness/lib/h3_graphs_pause.py', d / 'pause_parser.py')
    spec = importlib.util.spec_from_file_location('pause_parser', d / 'pause_parser.py')
    hp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hp)
    if ARM == 'b3':  # B3 arm: the gate boundary is the survivor-gate PASS (no rebuild gate exists on this arm)
        hp.PAT['gate'] = re.compile(r'\[E39_B3_GATE\] (\w+) role=(\w+) tag=(\d+)')
    report = hp.analyse(draw, root=str(view))
    write('pause_split.json', report)
    (d / 'pause_split.txt').write_text(hp.render(report) + '\n')
elif mode == 'evidence':
    sys.path.insert(0, str(root / 'harness/lib'))
    import h8_recompute
    h8_recompute.produce(d)
    import hashlib
    manifest = ledger('archive_manifest.json')
    require(bool(manifest) and all(hashlib.sha256((d / p).read_bytes()).hexdigest() == sha for p, sha in manifest.items()), 'Archive manifest differs.')
    ev = list(lines())
    sys.path.insert(0, str(root / 'harness/lib'))
    import h15_gopc_contract
    if TP and ctrl.startswith('omit:'):
        effective_posture()
        errors = h15_gopc_contract.audit_omission_evidence(ev, ledger('posture.json'))
        status = 'CONTROL_NOT_APPLIED' if errors else 'CONTROL_PARKED'
        write('control.json', dict(control=ctrl, qualified=not errors, evidence_kind='dense_audit', errors=errors))
        write('result.json', dict(status=status, missing=errors, failures=[], gate_ok=False, streams_ok=False))
        (d / 'verdict.txt').write_text(status + ': audited omission, terminal parks, no resume\n')
        sys.exit(6 if errors else 0)
    strict_h8 = ledger('draw.json').get('hold') == 8 if (d / 'draw.json').is_file() else False
    try:
        death_errors = h15_gopc_contract.death_binding(d, ev, strict=strict_h8)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        death_errors = [f'death evidence unreadable: {exc}'] if strict_h8 else []
    write('death_binding.json', {'ok': not death_errors, 'why': death_errors})
    groups = {
        'gates.log': r'\[E39_(DIGEST_GATE|KV_GATE|DIGEST_CTRL)\]|\[E37_PARK\] engine parked',
        'resume.log': r'\[E39_(RESUME|ADOPT|DEDUP)\]',
        'pause_marks.log': r'\[E39_(PHASE|GRAPHS_RECOVER|REBUILD|VCB)\]|\[E37_(REFORM|VERDICT)\]',
        'replay_latch.log': r'\[E39_GRAPHS_RECOVER\] (latched|revoke probe|torch_abort probe)',
        'transport.log': r'NCCL|via NET|via P2P|via SHM',
    }
    for name, pat in groups.items():
        (d / name).write_text(''.join(f'{src}: {s}\n' for _, _, s, src in ev if re.search(pat, s)))
    # Match the transport extraction window and keep the full NCCL log too.
    transport, inside = [], {}
    for _, _, s, src in ev:
        file = src.split(':')[0]
        if any(x in s for x in ('reform OK', 'spare grew in', '[E39_REBUILD] tag=')):
            inside[file] = True
        if inside.get(file) and any(x in s for x in ('via NET', 'NET/Socket', 'via P2P', 'via SHM')):
            transport.append(f'{src}: {s}')
        if 'exchange done' in s:
            inside[file] = False
    (d / 'transport_recovery.log').write_text('\n'.join(transport) + '\n')
    expected = {('survivor', r) for r in range(4) if r != rank} | {('spare', rank)}
    parties, rollback, latches, missing = {}, [], [], []
    if not valid_stop():
        missing.append('confirmed worker stop')
    try:
        pl = ledger('placement.json')
        if pl.get('valid') is not True or pl.get('rank') != rank:
            missing.append(f'placement {pl.get("why")}')
    except (OSError, ValueError, AttributeError):
        missing.append('placement record')
    try:
        pause = ledger('pause_split.json')
        missing += ['pause split ' + x for x in pause['missing']]
        if pause.get('failures') or pause.get('outcome') != 'COMPLETE':
            missing.append('pause split failed or incomplete')
    except (OSError, ValueError, KeyError):
        missing.append('pause split report')
    for role, r in sorted(expected):
        ls = [s for ro, rr, s, _ in ev if (ro, rr) == (role, r)]
        dg = [re.search(r'\[E39_DIGEST_GATE\] (PASS|MISMATCH) role=(\w+) tag=(\d+) records=(\d+) agreed=(\d+) epoch=(\d+)', s)
              for s in ls if '[E39_DIGEST_GATE]' in s]
        dg = [m for m in dg if m]
        kv = [re.search(r'\[E39_KV_GATE\] PASS role=(\w+) tag=(\d+) records=(\d+) agreed=(\d+) mismatched=0', s)
              for s in ls if '[E39_KV_GATE]' in s]
        kv = [m for m in kv if m]
        passed = (len(dg) == len(kv) == 1 and dg[0].groups()[:5] == ('PASS', role, str(r), RECORDS, RECORDS)
                  and kv[0].groups() == (role, str(r), RECORDS, RECORDS))
        parties[f'{role}:{r}'] = {'passed': passed, 'digest': [m.group() for m in dg], 'kv': [m.group() for m in kv]}
        if role == 'survivor':
            rb = [int(m[1]) for s in ls for m in [re.search(r'\[E37_ROLLBACK\] uncommitted decode step rolled back .* committed epoch (\d+)$', s)
                  if TP else re.search(r'\[E39_VCB\] rolled back to epoch (\d+)', s)] if m]
            if BUILD in V18RC2:  # the one epoch every VCB and H1 rollback line of the survivor names
                rb = sorted({int(m[1]) for s in ls for m in [re.search(r'\[E39_(?:VCB|H1)\] rolled back to epoch (\d+)', s)] if m})
            if TP:
                pattern = rf'\[E39_B3_GATE\] PASS role=survivor tag={r} epoch=(\d+)\b' if ARM == 'b3' else rf'\[E39_REBUILD\] tag={r} epoch=(\d+)\b'
                rbe = [int(m[1]) for s in ls for m in [re.search(pattern, s)] if m]
                rb = sorted(set(rb)) if rb else rbe
            rollback.append(rb[0] if len(rb) == 1 else None)
            la = [m.groups() for s in ls for m in [re.search(r'latched gen=(\d+) replay_seq=(\d+) replay_in_flight=(True|False)', s)] if m]
            latches += la
            if len(la) != 1:
                missing.append(f'latch of survivor {r}')
        if not any(f'[E39_RESUME] role={role} tag={r} ' in s for s in ls):
            missing.append(f'resume of {role} {r}')
        if not any(f'tag={r} graphs installed and released ' in s for s in ls):
            missing.append(f'graphs release of {role} {r}')
    gate_epochs = [int(m[1]) for p in parties.values() for s in p['digest'] for m in [re.search(r'epoch=(\d+)', s)]]
    gate_ok = all(p['passed'] for p in parties.values()) and len(set(gate_epochs + rollback)) == 1 and None not in rollback
    write('gate_counts.json', {'parties': parties, 'rollback_epochs': rollback, 'gate_epochs': gate_epochs})
    epoch = gate_epochs[0] if gate_epochs and len(set(gate_epochs)) == 1 else None
    if ARM == 'b3':  # B3 arm: one survivor-gate PASS per grown member at one epoch C equal to
        # every survivor's rollback, and no rebuild gate, parity exchange, B3 park or failed re-queue line anywhere
        b3 = {f'{ro}:{r}': [s for ro2, rr, s, _ in ev if (ro2, rr) == (ro, r) and '[E39_B3_GATE] PASS ' in s]
              for ro, r in sorted(expected)}
        b3e = [int(m[1]) for v in b3.values() for s in v for m in [re.search(r' epoch=(\d+) ', s)] if m]
        bad = [s[:200] for _, _, s, _ in ev if re.search(r'\[E39_B3_GATE\] PARK|\[E39_B3\] PARK|re-queue of the adopted '
                                                       r'requests failed|\[E39_(?:DIGEST|KV)_GATE\]|phase=exchange_|\[E39_REBUILD\] exchange done', s)]
        epoch = b3e[0] if len(b3e) == 4 and len(set(b3e + rollback)) == 1 and None not in rollback else None
        gate_ok = epoch is not None and all(len(v) == 1 for v in b3.values()) and not bad
        parties = {k: {'passed': len(v) == 1 and epoch is not None, 'b3_gate': v} for k, v in b3.items()}
        write('gate_counts.json', {'arm': 'b3', 'parties': parties, 'rollback_epochs': rollback, 'gate_epochs': b3e,
                                   'parity_or_park_lines': bad[:10]})
    else:
        gate_ok &= strict_normal_gates(ev, expected, epoch)
    recovery = normal_evidence(ev, expected, epoch, missing) if not ctrl else {}
    write('required_evidence.json', recovery)
    control_ok = False
    if ctrl:
        name = ctrl.split(':')[0]
        source = ('spare', rank) if name == 'flip_live' else ('survivor', rank)
        applications = [re.search(r'record (\d+).*?row (\d+).*?at epoch (\d+)', s)
                        for ro, r, s, _ in ev if (ro, r) == source and f'[E39_DIGEST_CTRL] {name} APPLIED:' in s]
        applied = (len(applications) == 1 and applications[0] is not None
                   and sum('[E39_DIGEST_CTRL]' in s and ' APPLIED:' in s for _, _, s, _ in ev) == 1)
        application = tuple(map(int, applications[0].groups())) if applied else None
        if applied and name == 'omit_live':
            applied = int(ctrl.split(':')[1]) <= application[2]
        control_parties = []
        for role, r in sorted(expected):
            ls = [s for ro, rr, s, _ in ev if (ro, rr) == (role, r)]
            mismatch = [i for i, s in enumerate(ls) if '[E39_DIGEST_GATE] MISMATCH ' in s
                        and f'role={role} tag={r} ' in s and f'ctrl={name} applied=True ' in s
                        and 'ctrl_outcome=parked_by_digest' in s and 'injected_in_mismatch=True' in s
                        and 'mismatch_exact=True' in s and 'provenance_ok=True' in s]
            park = [i for i, s in enumerate(ls) if '[E37_PARK] engine parked fail-closed: [E39_KV_GATE]' in s]
            attributed = False
            if len(mismatch) == 1:
                s = ls[mismatch[0]]
                a = re.search(r' rec=(\d+) row=(\d+) applied_epoch=(\d+)', s)
                em = re.search(r' epoch=(\d+)', s)
                attributed = bool(a and em and tuple(map(int, a.groups())) == application
                                  and application[2] <= int(em[1])
                                  and (name != 'flip_live' or application[2] == int(em[1])))
            kv_park = any(f'[E39_KV_GATE] PARK role={role} tag={r} records={RECORDS} agreed={LESS} ' in s for s in ls)
            exact = control_member(ls, role, r, name, application, epoch)
            control_parties.append(bool(attributed and exact and kv_park and park and min(park) > min(mismatch)))
        control_ok = (valid_stop() and applied and all(control_parties) and len(gate_epochs) == 4
                      and len(set(gate_epochs + rollback)) == 1 and None not in rollback)
        control_ok &= sum('[E39_DIGEST_GATE]' in s for _, _, s, _ in ev) == 4
        control_ok &= sum('[E39_DIGEST_CTRL]' in s and ' outcome=' in s for _, _, s, _ in ev) == 4
        control_ok &= not any('[E39_RESUME] role=' in s or ('outcome=' in s and '[E39_DIGEST_CTRL]' in s and 'outcome=parked_by_digest ' not in s)
                              or f'[E39_DIGEST_CTRL] {name} NOT APPLIED:' in s for _, _, s, _ in ev)
        write('control.json', {'control': ctrl, 'applied_line': applied, 'parties_parked_by_digest': control_parties,
                               'qualified': control_ok})
    missing += death_errors
    lost, adopted, in_flight = [], None, None
    if not ctrl:
        try:
            census = ledger('streams.json')
            send = ledger('target_stop.json')['login_t_send_ns']
            by_id = {s.get('stream'): s for s in census['streams']}
            for i, r in enumerate(census['ranks']):
                s = by_id.get(i, {})
                resumed = any(len(a) == 2 and a[1] * 1e9 > send for a in s.get('arrivals', []))
                if not (resumed and s.get('done') is True and s.get('tokens') == census['max_new'] and not s.get('error')):
                    lost.append(f'stream {i} rank {r}')
            if census['ranks'] != RANKS or len(census['streams']) != len(census['ranks']):
                lost.append('census differs from the five requests sent')
            in_flight = len(census['ranks']) if TP else census['ranks'].count(rank)
            ad = [int(m[1]) for ro, rr, s, _ in ev if (ro, rr) == ('spare', rank)
                  for m in [re.search(rf'\[E39_ADOPT\] {ADOPT}spare adopted (\d+) request\(s\) of rank {rank} ', s)] if m]
            adopted = ad[0] if len(ad) == 1 else ad
            if len(ad) != 1 or ad[0] < in_flight:
                lost.append(f'spare adopted {adopted} of {in_flight} in flight on rank {rank}')
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            lost = [f'census inputs unreadable ({type(e).__name__})']
        missing += [f'LOST_STREAM {x}' for x in lost]
        write('census.json', {'client_requests': len(RANKS), 'in_flight_on_stopped_rank': in_flight, 'adopted': adopted,
                              'lost': lost, 'admitted_after_the_last_full_step': 'not in the logs'})
    if LOAD and not ctrl:  # every sent background request finishes with every token, on any rank
        sys.path.insert(0, str(root / 'harness/lib'))
        import bg_load
        bg = {}
        try:
            bg = bg_load.read(d / 'background.jsonl', ledger('target_stop.json')['login_t_send_ns'], bg_load.resume_ns(d))
            requests, arrival_record = {}, {}
            requests = bg_load.load(d / 'background.jsonl', arrival_record)
            coverage = h15_gopc_contract.traffic_coverage(d, requests, arrival_record, ledger('target_stop.json')['login_t_send_ns'])
            bg['coverage_errors'] = coverage
            missing += [x for x in coverage if not (PF_MODE and x.startswith('traffic warm-up is shorter'))]
            if LOAD == 'agentx':
                ax = h15_gopc_contract.agentx_evidence(d, requests, rank, ledger('target_stop.json')['login_t_send_ns'], ev)
                bg['agentx'] = ax
                write('draw.json', dict(ledger('draw.json'), agentx=ax))
                if not ax['placement_valid']:
                    write('placement.json', dict(ledger('placement.json'), valid=False,
                          why='no AgentX request in flight on the stopped rank at the stamped stop'))
                if ax['k7_guard_missing']:
                    missing.append('AgentX K7 guard evidence missing: ' + ','.join(ax['k7_guard_missing']))
            if LOAD.split(':')[0] in H11:  # the long-load requests in flight at the stamped stop (recorded)
                ax = h15_gopc_contract.agentx_evidence(d, requests, 0 if TP else rank, ledger('target_stop.json')['login_t_send_ns'], ev)
                bg['h11_load'] = ax
                write('draw.json', dict(ledger('draw.json'), h11_load_at_stop=ax))
                if not ax['placement_valid']:
                    write('placement.json', dict(ledger('placement.json'), valid=False,
                          why='no long-load request in flight on the instance at the stamped stop'))
            write('background.json', bg)
            if bg['lost']:
                missing.append(f"LOST_BACKGROUND {bg['lost_count']} of {bg['requests']} background requests: " + '; '.join(
                    f"{y['i']} {y['cohort']} rank {y['dp_rank']} {y['why']}" for y in bg['lost'][:5]))
        except (OSError, ValueError, KeyError, TypeError) as e:
            missing.append(f'LOST_BACKGROUND the background ledger is unreadable ({type(e).__name__})')
        st = read(d / 'background_status.txt').strip() if (d / 'background_status.txt').exists() else None
        if not (st == 'background_rc=0' or st == 'background_rc=124' and bg.get('drained') is True):
            missing.append('the background client did not exit 0 or has no status')
    try:
        for name, crc, bound in (s.split() for s in read(d / 'content_checks.txt').splitlines() if s.strip()):
            if crc != '0':
                missing.append(f'HARNESS_BOUND {name} check exit {crc} under its {bound} s bound' if crc in ('124', '137')
                               else f'{name} check exit {crc}')
    except (OSError, ValueError):
        pass  # no content check ran (a control, or the draw ended before it): the evidence below reads that
    stream_rows, stream_ok = [], False
    try:
        sj, w, stop = ledger('streams.json'), ledger('watermarks.json'), ledger('target_stop.json')
        ss = sj['streams']
        stream_ok = sj['ranks'] == RANKS and sj['max_new'] == MAX_NEW and len(ss) == len(RANKS)
        evf = d / 'events.jsonl.gz'
        stream_ok &= (sj.get('client') == 'pinned_streams_v18' and sj.get('events_file') == 'events.jsonl.gz'
                      and evf.is_file() and not evf.is_symlink() and evf.stat().st_size <= 256 << 20
                      and __import__('hashlib').sha256(evf.read_bytes()).hexdigest() == sj.get('events_sha256'))
        stream_ok &= sorted(s['stream'] for s in ss) == list(range(len(RANKS)))
        for s in ss:
            i = s['stream']
            mark = w['tokens'][i]
            arrivals = s.get('arrivals', [])
            timing = stream_timing(s, w, stop, recovery)
            after = timing.get('after', [])
            ok = (s.get('done') is True and s.get('positions_ok') is True and s.get('tokens') == MAX_NEW
                  and s.get('n_ids') == MAX_NEW and len(s.get('ids', [])) == MAX_NEW and not s.get('error')
                  and s.get('prefix_violations') == 0 and s.get('rank_asked') == RANKS[i]
                  and (s.get('dp_rank') in (None, 0) if TP else s.get('dp_rank') == RANKS[i])
                  and timing.get('ok', False) and (any(a[0] == mark for a in arrivals) or PF_MODE == 'prefill' and mark == 0)
                  and bool(after)
                  and all(a[0] < b[0] and a[1] <= b[1] for a, b in zip(arrivals, arrivals[1:])))
            stream_rows.append({'stream': i, 'rank': s.get('rank_asked'), 'saved_watermark': mark,
                                'first_observed_after_stop': after[0] if after else None,
                                'pause_after_token': s.get('max_gap_after_token'), 'timing': timing, 'complete': ok})
            stream_ok &= ok
            if s.get('refresh_events') or s.get('repeated_positions'):
                missing.append(f'positions sent again on stream {i} (see the reader verdict)')
        teacher = ledger('teacher.json')
        # every stream scored on every rank, so each rank and the spare serve fresh requests
        scored = [0] if TP else range(4)  # dense TP: one front, every stream scored once on rank 0
        stream_ok &= teacher['errors'] == [] and len(teacher['rows']) == len(scored) * len(RANKS)
        stream_ok &= {(x['stream'], x['scored_on']) for x in teacher['rows']} == {
            (i, r) for i in range(len(RANKS)) for r in scored}
        by_stream = {s['stream']: s for s in ss}
        timing_by_stream = {row['stream']: row['timing'] for row in stream_rows}
        for row in teacher['rows']:
            s = by_stream[row['stream']]
            before, after = row.get('before') or {}, row.get('after') or {}
            cut = s.get('max_gap_after_token')
            at_dispatch = timing_by_stream[row['stream']]['dispatch_watermark']
            # the cut is the client's largest gap, under a long load it can be a background prefill stall
            # before the stop, the two halves still score every id. The resume gap is the timing rule's.
            stream_ok &= ((row.get('served_on') in (None, 0) if TP else row.get('served_on') == row.get('scored_on'))
                          and row.get('owner_rank') == s['rank_asked']
                          and before.get('ids_aligned') is True and after.get('ids_aligned') is True
                          and type(cut) is int and row.get('pause_after_token') == cut
                          and 1 <= cut < len(s['ids']) and type(at_dispatch) is int
                          and (cut >= at_dispatch or LOAD.split(':')[0] in H11)
                          and before.get('n') == cut - 1 and after.get('n') == len(s['ids']) - cut)
        reprefill = ledger('reprefill.json')
        stream_ok &= ledger('followup.json').get('ok') is True and ledger('followup.json')['rank'] == rank
        stream_ok &= ledger('followup.json')['start_ns'] > max(x['resume_login_hi_ns'] for x in recovery.values())
        stream_ok &= not reprefill['errors'] and {x['stream'] for x in reprefill['rows']} == {
            i for i, r in enumerate(RANKS) if TP or r == rank}
    except (OSError, ValueError, KeyError, TypeError, IndexError, SystemExit):
        stream_ok = False
    write('resume_watermarks.json', {'streams': stream_rows, 'complete': stream_ok,
                                   'scope': 'Positions and resent chunks are measured by the v18 client (refresh_events, '
                                            'repeated_positions). The token ids at each position are read by '
                                            'h15_gopc_reader.py from events.jsonl.gz.'})
    failures = scan_failures(after_stop=valid_stop())
    if not ctrl:
        failures += [f'{src}: {s}' for _, _, s, src in ev if '[E37_PARK] engine parked' in s]
    # a retraction while armed leaves the draw without its evidence
    missing += [f'H17 RETRACTED_ARMED, the draw is invalid: {src}: {s[:120]}' for _, _, s, src in ev if '[E39_H17] RETRACTED_ARMED' in s]
    if not transport and ARM != 'b3':  # B3 arm: no parity transfer, so no recovery transport line is expected
        missing.append('NCCL recovery transport')
    status = ('CONTROL_PARKED' if control_ok and not failures else 'CONTROL_NOT_APPLIED') if ctrl else (
        'RECOVERED' if gate_ok and stream_ok and not missing and not failures else 'RECOVERY_INCOMPLETE')
    write('result.json', {'status': status, 'gate_ok': gate_ok, 'streams_ok': stream_ok,
                          'missing': missing, 'failures': failures, 'latches': latches})
    passed = sum(p['passed'] for p in parties.values())
    text = f'{status}: '
    if control_ok and status == 'CONTROL_PARKED':
        text += (f'{name} APPLIED on rank {rank} at epoch {application[2]} (record {application[0]}, row {application[1]}), '
                 f'and the strict digest gate read MISMATCH on exactly record {application[0]} on 4 of 4 at epoch {epoch} and parked. ')
    elif gate_ok and ARM == 'b3':
        text += f'the B3 survivor digest gate passed on 4 of 4 at epoch {epoch} (re-prefill, no parity rebuild). '
    elif gate_ok:
        text += f'the strict digest gate passed {RECORDS} of {RECORDS} on 4 of 4 at epoch {epoch}. '
    else:
        text += f'the strict digest gate has {passed} complete passing parties of 4. '
    text += ''.join(f'{x[0].upper()}{x[1:]}. ' for x in missing if x.startswith('positions sent again'))
    if lost:
        text += 'LOST_STREAM: ' + ', '.join(lost) + '. '
    if not ctrl:
        text += 'A request admitted at the recovery step is not covered (a known defect of this build). '
    text += 'This is development evidence. Cleanup is reported separately.'
    (d / 'verdict.txt').write_text(text + '\n')
    print(text)
    sys.exit(0 if status in ('RECOVERED', 'CONTROL_PARKED') else 6)
else:
    raise SystemExit('Unknown check mode.')
PY
}

# The slot includes preparation, serving, evidence and verified cleanup.
launch_window() {
  local raw now slot
  raw=$(bounded 30 squeue -j "$JOB" -h -o %e) || return 1
  [[ -n "$raw" && "$raw" != Unknown && "$raw" != N/A ]] || return 1
  END_EPOCH=$(date -d "$raw" +%s) || return 1
  now=$(date +%s)
  slot=$SLOT_S
  [[ -z "$CTRL" ]] || slot=$((SLOT_S - 600))
  STOP_EPOCH=$((END_EPOCH - 1800))
  [[ "$END_EPOCH" =~ ^[0-9]+$ ]] || return 1
  (( now < END_EPOCH - 3660 && now + slot <= STOP_EPOCH )) || return 1
  printf 'now=%s slot=%s end=%s stop_by=%s launch_by=%s\n' "$now" "$slot" "$END_EPOCH" "$STOP_EPOCH" "$((END_EPOCH - 3660))" >> "$D/launch_window.log"
}
observe() {
  local kind=$1 h sent lid
  lid=$(check launch_id "$LAUNCH_SINCE") || return 1
  for h in "$H1" "$H2"; do
    sent=$(check stamp) || return 1
    bounded 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" "'$PY' - '$h' '$lid' '$kind'${DMODE:+ tp}" \
      < "$D/observe.py" > "$D/${kind}_$h.json" || return 1
    check observation "$h" "$kind" "$sent" || return 1
    if [[ $kind == identity ]]; then check clocks "$h" || return 1; fi
  done
}

allocation() {
  local job state nodes expanded h
  job=${SLURM_JOB_ID:-}
  [[ "$job" == "$JOB" ]] || return 1
  state=$(bounded 30 squeue -j "$JOB" -h -o %T) || return 1
  [[ "$state" == RUNNING ]] || return 1
  nodes=$(bounded 30 squeue -j "$JOB" -h -o %N) || return 1
  [[ -n "$nodes" && "$nodes" != *$'\n'* ]] || return 1
  expanded=$(bounded 30 scontrol show hostnames "$nodes") || return 1
  for h in "$H1" "$H2"; do
    grep -Fxq -- "$h" <<< "$expanded" || return 1
  done
  printf '%s\n' "job=$JOB state=$state nodes=$nodes" "$expanded" >> "$D/allocation.log"
}
probe() {
  local h=$1 out rc
  out=$(bounded 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s < "$D/probe.body") && rc=0 || rc=$?
  printf '%s rc=%s %s\n' "$h" "$rc" "$out" >> "$D/probes.log"
  [[ $rc == 0 ]] || return 2
  case "$out" in
    'PGREP 1 0 APPS 0 0') return 0 ;;
    'PGREP 0 '[1-9]*|'PGREP 1 0 APPS 0 '[1-9]*) return 1 ;;
    *) return 2 ;;
  esac
}
DRAM_CLEANUP_OUTER_S=$(timeout 15 "$PY" -B "$MAIN/harness/start/dram_config.py" bound --outer) || exit 97
clean_shm() {
  local h=$1 lid=$2 out rc
  # The current launch only, owned by this user, after all processes were probed
  # absent. Recheck absence in the same remote command before removing its files.
  [[ "$lid" =~ ^[0-9]{11,32}$ ]] || return 1
  out=$({ printf 'set -- %q %q %q\n' "$lid" "$LANE_DIR" "$PY"; cat "$D/shm.body"; } | bounded "$DRAM_CLEANUP_OUTER_S" ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s) && rc=0 || rc=$?
  printf '%s launch_id=%s rc=%s %s\n' "$h" "$lid" "$rc" "$out" >> "$D/shm_cleanup.log"
  [[ $rc == 0 && "$out" == SHM_CLEAN ]]
}
# The lane scripts still generate the exact controller. Only their outer detachment
# is intercepted. The spanning step gets a clean environment and its own hard bound.
prepare_tools() {
  bounded 20 mkdir "$D/bin" || return 1
  # Add live arrival evidence to a private copy of the existing HTTP client.
  : > "$D/stream_client.py"  # created before a child names it
  bounded 30 "$PY" - "$MAIN/harness/lib/pinned_streams_v18.py" "$D/stream_client.py" ${PROMPTS:+"$PROMPTS"} <<'PYCLIENT'
import hashlib
from pathlib import Path
import sys
b = Path(sys.argv[1]).read_bytes()
s = b.decode()
old = '"ended": [s["ended"] for s in state]}'
new = '"ended": [s["ended"] for s in state], "last_arrivals": [s["arrivals"][-1] if s["arrivals"] else None for s in state]}'
if s.count(old) != 1:
    raise SystemExit('The stream client changed. Refusing an unreviewed rewrite.')
s = s.replace(old, new)
if len(sys.argv) > 3:
    # W2, W4: each stream sends the draw's prompt ids (prompts.json) in place of the short text prompt
    for old, new in (('payload = {"text": PROMPT.format(i=i), "routed_dp_rank": rank,',
                      'payload = {"input_ids": PROMPT_IDS[i], "routed_dp_rank": rank,'),
                     ('FINISH_OK = ("length", "stop")\n',
                      'FINISH_OK = ("length", "stop")\nPROMPT_IDS = json.load(open(%r))["ids"]\n' % sys.argv[3])):
        if s.count(old) != 1:
            raise SystemExit('The stream client changed. Refusing an unreviewed rewrite.')
        s = s.replace(old, new)
if __import__('os').environ.get('E39_DRAW_MODE') == 'tp':
    # dense TP: no stream names a data-parallel rank (a TP instance ignores 0 and rejects any other value)
    old = 'payload = {"input_ids": PROMPT_IDS[i], "routed_dp_rank": rank,'
    if len(sys.argv) <= 3 or s.count(old) != 1:
        raise SystemExit('The stream client changed. Refusing an unreviewed rewrite.')
    s = s.replace(old, 'payload = {"input_ids": PROMPT_IDS[i],')
if __import__('os').environ.get('E39_DRAW_STOP_FROM'):
    # a data event that only extends the last ids and text is logged as its new part, so the events grow
    # with the output, not its square (24576 tokens on 4 streams: about 10.9 GB cumulative). The readers rebuild the ids.
    for old, new in (('def run_stream(i, rank, args, state, events):\n', 'PARSED, TEXT = {}, {}\n\n\ndef delta_row(i, rec, text):\n    # hold 12 (F2): an event whose output_ids and text extend the last event\'s is logged as ids_from, ids_new,\n    # text_from and text_new (text_from counts the text of the last delta row) with the rest of its body in raw\n    line = text.strip()\n    if not line.startswith("data:") or line[5:].strip() == "[DONE]":\n        return {"raw": text}\n    try:\n        obj = PARSED[i] = json.loads(line[5:])\n    except ValueError:\n        return {"raw": text}\n    if not isinstance(obj, dict):\n        return {"raw": text}\n    ids, t, old, t0 = obj.get("output_ids"), obj.get("text"), rec["ids"], TEXT.get(i, "")\n    if not (isinstance(ids, list) and isinstance(t, str) and len(ids) > len(old) and ids[:len(old)] == old\n            and t.startswith(t0)):\n        return {"raw": text}\n    TEXT[i] = t\n    rest = {k: v for k, v in obj.items() if k not in ("output_ids", "text")}\n    return {"raw": "data: " + json.dumps(rest), "ids_from": len(old), "ids_new": ids[len(old):],\n            "text_from": len(t0), "text_new": t[len(t0):]}\n\n\n' + 'def run_stream(i, rank, args, state, events):\n'),
                     ('                    events(i, k, {"raw": text})\n', '                    events(i, k, delta_row(i, rec, text))\n'),
                     ('                    obj = json.loads(body)\n', '                    obj = PARSED.pop(i) if i in PARSED else json.loads(body)\n'),
                     ('"events_file": "events.jsonl.gz",', '"events_file": "events.jsonl.gz", "events_format": "ids_delta_v1",')):
        if s.count(old) != 1:
            raise SystemExit('The stream client changed. Refusing an unreviewed rewrite.')
        s = s.replace(old, new)
Path(sys.argv[2]).write_text(s)
PYCLIENT
  if [[ -n "$PROMPTS" ]]; then
    cat > "$D/prompted.py" <<'PYPROMPTED'
import json, sys
sys.path.insert(0, sys.argv[1])
import pinned_streams, reprefill_probe, teacher_check
IDS = {pinned_streams.PROMPT.format(i=i): x for i, x in enumerate(json.load(open(sys.argv[2]))['ids'])}
teacher_check.prompt_ids = reprefill_probe.prompt_ids = lambda url, text, rank: list(IDS[text])
if __import__('os').environ.get('E39_DRAW_MODE') == 'tp':
    # dense TP: the content checks send no routed rank (rank 0 is the one front, any other rank refuses)
    def unrouted(post):
        def call(url, payload, *a, **k):
            if payload.get('routed_dp_rank', 0) != 0:
                raise SystemExit('A TP content check asked for a nonzero rank.')
            return post(url, {x: y for x, y in payload.items() if x != 'routed_dp_rank'}, *a, **k)
        return call
    teacher_check.post, reprefill_probe.post = unrouted(teacher_check.post), unrouted(reprefill_probe.post)
mod = {'teacher': teacher_check, 'reprefill': reprefill_probe}[sys.argv[3]]
sys.argv = [mod.__file__] + sys.argv[4:]
mod.main()
PYPROMPTED
  fi
  if [[ $KIND == CR-H18 ]]; then
    # CR-H18: the bodies on stdin
    cat > "$D/df.body" <<'SHDF'
# E39_H18_DF
a=$(df -BG --output=avail /tmp | tail -n 1 | tr -dc 0-9) || exit 2
n=$(find /tmp -maxdepth 1 -name 'e39core_*' | wc -l) || exit 2
printf 'AVAIL_G %s CORES %s\n' "$a" "$n"
SHDF
    cat > "$D/gdb.body" <<'SHGDB'
# E39_H18_GDB
st=0
for c in /tmp/e39core_*; do
  [ -e "$c" ] || continue
  echo "== $c"
  command -v cuda-gdb > /dev/null || { echo "cuda-gdb absent"; st=3; continue; }
  cuda-gdb -batch -ex "target cudacore $c" -ex "info cuda kernels" -ex bt -ex "info cuda devices" || st=4
done
[ "$st" = 0 ] || exit "$st"
echo "== END $(hostname -s)"
SHGDB
    cat > "$D/rmcore.body" <<'SHRM'
# E39_H18_RM
rm -f /tmp/e39core_* || exit 3
left=$(find /tmp -maxdepth 1 -name 'e39core_*' -print -quit) || exit 4
[ -z "$left" ] || exit 5
echo CORES_REMOVED
SHRM
  fi
  cat > "$D/observe.py" <<'PYOBS'
import json, os, re, sys, time
from pathlib import Path
SCHEDULER = re.compile(r'sglang::scheduler_DP(\d+)_TP(\d+)_EP(\d+)')
if sys.argv[4:] == ['tp']:  # dense TP: no DP field, the EP field only with an expert group
    SCHEDULER = re.compile(r'sglang::scheduler_TP(\d+)(?:_EP(\d+))?(?![\w])')
ROOT = re.compile(r'(?:^|/)sglang serve\b|\bsglang serve\b')
DEPTH = 16

def cmdline(p):
    return (p/'cmdline').read_bytes().replace(b'\0', b' ').decode()

def environ(p):
    return dict(x.split('=', 1) for x in (p/'environ').read_bytes().decode().split('\0') if '=' in x)

def start_time(p):
    # field 22 of /proc/<pid>/stat a reused pid has a later start time, so (pid, start) names one process.
    # None when the line is short (a test tree), the stop check then refuses
    s = (p/'stat').read_text()
    try:
        return int(s[s.rindex(')') + 2:].split()[19])
    except (ValueError, IndexError):
        return None

def parent(p):
    # The command name may hold spaces or parentheses. The parent follows the state after the last ')'.
    s = (p/'stat').read_text()
    return int(s[s.rindex(')') + 2:].split()[1])

def root_ancestor(proc, pid, uid, owner):
    # SGLang names each scheduler with setproctitle (managers/scheduler.py:4654 of the pin), which
    # reuses the argv and environ memory, so /proc/<scheduler>/environ no longer reads the environment
    # the scheduler started with. A scheduler inherits that environment from the root sglang serve
    # process through spawned children (the data parallel controller sits between them and also
    # retitles itself, managers/data_parallel_controller.py:813). The nearest root ancestor owned by
    # this user therefore supplies both the launch identity and the posture environment of a scheduler.
    seen = {pid}
    try:
        for _ in range(DEPTH):
            pid = parent(proc/str(pid))
            if pid <= 0 or pid in seen:
                break
            seen.add(pid)
            a = proc/str(pid)
            if not ROOT.search(cmdline(a)):
                continue
            if owner(a) != uid:
                raise RuntimeError('A scheduler root belongs to another user.')
            return pid, environ(a)
    except (OSError, ValueError, IndexError) as e:
        raise RuntimeError(f'A scheduler ancestry is unreadable: {e!r}.')
    raise RuntimeError('A scheduler has no serving root ancestor.')

def identity(proc, uid, lid, owner=lambda p: p.stat().st_uid):
    processes = []
    for p in proc.iterdir():
        if not p.name.isdigit():
            continue
        try:
            if owner(p) != uid:
                continue
            cmd = cmdline(p)
            scheduler = SCHEDULER.search(cmd)
            root = ROOT.search(cmd)
            if not scheduler and not root:
                continue
            if scheduler:
                if len({g for g in scheduler.groups() if g is not None}) != 1:
                    raise RuntimeError('Scheduler rank identity differs.')
                source, env = root_ancestor(proc, int(p.name), uid, owner)
            else:
                source, env = int(p.name), environ(p)
        except FileNotFoundError:
            continue
        if env.get('GHOSTSERVE_LAUNCH_ID') != lid:
            raise RuntimeError('A serving process belongs to another launch.')
        # Preserve only the posture keys, never unrelated process environment values.
        env = {k:v for k,v in env.items() if k.startswith(('GHOSTSERVE_', 'SGLANG_', 'CUDA_', 'NCCL_', 'TVM_', 'DG_', 'FI_'))
               or k in ('PYTHONPATH', 'LIBRARY_PATH', 'LD_LIBRARY_PATH')}
        # env_from names the process whose /proc environ was read: the root itself, or a scheduler's root.
        processes.append(dict(pid=int(p.name), start=start_time(p), cmd=cmd, kind='scheduler' if scheduler else 'root',
                              rank=int(scheduler[1]) if scheduler else None, env=env, env_from=source))
    return processes

if __name__ == '__main__':
    host, lid, kind = sys.argv[1:4]
    assert sys.argv[4:] in ([], ['tp'])
    assert re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]*', host) and re.fullmatch(r'\d{11,32}', lid)
    out = dict(host=host, launch_id=lid, remote_ns=time.time_ns(), end=False)
    if kind == 'identity':
        out['processes'] = identity(Path('/proc'), os.getuid(), lid)
    elif kind == 'reference':
        out['reference_files'] = [p.name for p in Path('/dev/shm').glob(f'ghostserve_e39_ref_{lid}_rank*')]
    else:
        raise SystemExit('Unknown observation.')
    out['end'] = True
    print(json.dumps(out))
PYOBS

  # The shared stop helper also sweeps login-node processes by broad names.
  # This drill cancels only its named step and its lane's topology session.
}
CLEAN_ENV=(env -i "HOME=$HOME" "USER=$USER" "LOGNAME=${LOGNAME:-$USER}" "PATH=$PATH" LANG=C PYTHONDONTWRITEBYTECODE=1)
mapfile -t E5_RDMA_ENV < <("$PY" - "$MAIN/harness/data/E39/h8/e5d2/rdma.json" <<'PYRDMA'
import json, sys
for k, v in json.load(open(sys.argv[1])).items():
    print(k + '=' + __import__('os').path.expandvars(v))
PYRDMA
)
[[ ${#E5_RDMA_ENV[@]} == 25 ]] || refuse 'E5 RDMA block is incomplete.'
CLEAN_ENV+=("${E5_RDMA_ENV[@]}")
ORIGINAL_PATH=$PATH
lane_action() {
  local action=$1 limit=$2 label=$3 rc log
  shift 3
  allocation || { say 'Allocation validation failed before lane action.'; return 1; }
  if [[ "$action" == start ]]; then
    launch_window || return 1
    set -- "$1" "${2%,*}" "${2#*,}" "${@:3}"
  else
    set -- "${1%,*}" "${1#*,}" "${@:2}"
  fi
  say "$action lane $LANE with a $limit second bound"
  bounded "$limit" "${CLEAN_ENV[@]}" "SLURM_JOB_ID=$JOB" "MENDSET_LANE=$LANE" \
      bash "$MAIN/harness/start/lane.sh" "$action" "$@" > "$D/$label.controller.log" 2>&1 &
  CONTROLLER=$!
  wait "$CONTROLLER" && rc=0 || rc=$?
  CONTROLLER=
  log=$(sed -n '1s/^.* log=//p' "$D/$label.controller.log")
  [[ -n "$log" && -f "$log" ]] || return 1
  bounded 20 cp "$log" "$D/$label.log" || return 1
  [[ $rc == 0 ]]
}
snapshot() {
  local rc=0
  shopt -s nullglob
  # a missing singlestep_env.sh is never named in an argument (before the launch writes it)
  bounded 30 cp "$LOGS"/*.log "$D/" || rc=1
  if [[ -e "$LOGS/singlestep_env.sh" ]]; then bounded 30 cp "$LOGS/singlestep_env.sh" "$D/" || rc=1; else rc=1; fi
  if [[ $rc == 0 ]]; then check archive "$LOGS" || rc=1; fi
  shopt -u nullglob
  return "$rc"
}
CLAIMED=() TOUCHED=0 CLIENT= BG= CONTROLLER= FINALIZED=0 CLEANUP=not_started CLAIM_UNCERTAIN=0 LAUNCH_SINCE=
# CR-H18: a hard draw deadline of 600 s after the stop. On expiry the logs are kept, the draw reads NOT recovered
# with the cause stalled dump (never replaced, deadline.json) and the cleanup stops the lane. B is the bound to use.
H18_END= H18_S0=0 H18_STOP_S= CAP_UNTIL= B=
h18_expire() {
  printf '{"expired": true, "deadline_s": 600, "cause": "stalled dump"}\n' > "$D/deadline.json"
  say 'CR-H18: the draw deadline of 600 s after the stop expired (stalled dump).'
}
h18_cross() {  # in the cleanup, record an expiry crossed before the lane stop request (both clocks)
  if [[ -n "$H18_END" && $FINALIZED == 0 && ! -e "$D/deadline.json" ]] \
      && (( SECONDS - H18_S0 >= 600 || $(date +%s) >= H18_END )); then h18_expire; fi
  return 0
}
h18_bound() {
  B=$1
  [[ -n "$H18_END" ]] || return 0
  local left=$((H18_END - $(date +%s)))
  if (( left <= 0 || SECONDS - H18_S0 >= 600 )); then
    h18_expire
    exit 6
  fi
  if (( left < B )); then B=$left; fi
}
# CR-H18, in the cleanup after the lane stop: the stop confirmed by both probes within 30 s of the stop
# request every probe capped to the window, a success after it is no confirmation), else every later CR-H18
# draw refuses and an ALERT line is logged. Then per node the cuda-gdb read under its own bound, appended, a timeout,
# a failed read or a missing end line recorded as unavailable core evidence, this draw's cores removed, /tmp read again
h18_after() {
  local h ok=0 rc out
  CAP_UNTIL=$(( ${H18_STOP_S:-$SECONDS} + 30 ))
  while (( SECONDS < CAP_UNTIL )); do
    if probe "$H1" && probe "$H2" && (( SECONDS <= CAP_UNTIL )); then ok=1; break; fi
    sleep 5
  done
  CAP_UNTIL=
  if [[ $ok != 1 ]]; then
    printf 'drill_%s %s\n' "$ID" "$(date '+%F %T')" > "runs/drills/h18_stop_unconfirmed.$ID"
    say "ALERT: the CR-H18 lane stop was not confirmed within 30 s, every later CR-H18 draw refuses."
    return 1
  fi
  for h in "$H1" "$H2"; do
    bounded 660 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" timeout --signal=TERM --kill-after=10s 600s bash -s \
      < "$D/gdb.body" >> "$D/cores_cudagdb.txt" 2>&1 && rc=0 || rc=$?
    if [[ $rc == 0 && "$(tail -n 1 "$D/cores_cudagdb.txt")" == "== END $h" ]]; then
      printf '%s read complete\n' "$h" >> "$D/cores_status.txt"
    else
      printf '%s core evidence unavailable (rc %s, no end line)\n' "$h" "$rc" >> "$D/cores_status.txt"
    fi
    out=$(bounded 60 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s < "$D/rmcore.body") && [[ "$out" == CORES_REMOVED ]] || ok=0
    printf '%s %s\n' "$h" "${out:-no reply}" >> "$D/cores_cleanup.txt"
    out=$(bounded 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s < "$D/df.body") || ok=0
    printf '%s after %s\n' "$h" "${out:-no reply}" >> "$D/h18_df.txt"
  done
  [[ $ok == 1 ]]
}
cleanup() {
  local rc=$? original_rc=$? clean=1 h steps allocation_ok=1 lid
  trap - EXIT
  trap '' INT TERM HUP PIPE
  exec >>"$D/driver.log" 2>&1
  set +e
  CAP_UNTIL=
  WALL_STOP=0
  if [[ -e "$D/wall_stop.json" ]]
  then
    WALL_STOP=1
    CAP_UNTIL=$((SECONDS + 240))
    bounded 10 "$PY" - "$MAIN" "$$" "$CLIENT" "$BG" "$CONTROLLER" <<'PYSTOPLOCAL' || clean=0
import sys
sys.path.insert(0, sys.argv[1] + '/harness/lib')
from h15_gopc_contract import stop_local_children
stop_local_children(int(sys.argv[2]), [int(x) for x in sys.argv[3:] if x])
PYSTOPLOCAL
    CONTROLLER=
  fi
  # a live step that ran past the CR-H18 deadline and ended the script still records the expiry
  h18_cross
  if [[ -n "$BG" ]]; then : > "$D/background.stop"; fi  # no new background arrival from here on
  if [[ -n "$CLIENT" && ! -e "$D/deadline.json" && $WALL_STOP == 0 ]]; then
    # The client is a timeout child with a 450 second total lifetime.
    wait "$CLIENT"
    CLIENT=
    h18_cross
  fi
  if [[ $TOUCHED == 1 ]]; then
    if [[ $FINALIZED == 0 && ! -e "$D/deadline.json" && $WALL_STOP == 0 ]]; then snapshot; h18_cross; fi
    if [[ $WALL_STOP == 0 ]]
    then
      :
    fi
    h18_cross
    H18_STOP_S=$SECONDS
    lane_action stop "$((WALL_STOP == 1 ? 120 : 300))" final_stop "$HOSTS" || clean=0
    if [[ $FINALIZED == 0 && ( -e "$D/deadline.json" || $WALL_STOP == 1 ) ]]; then snapshot; fi
    if [[ -n "$CLIENT" && $WALL_STOP == 0 ]]; then wait "$CLIENT"; fi
    if [[ -n "$BG" && $WALL_STOP == 0 ]]; then wait "$BG"; fi
    CLIENT= BG=
    allocation || { clean=0; allocation_ok=0; }
    if [[ $allocation_ok == 1 ]]; then
      steps=$(bounded 30 squeue -s -j "$JOB" -h -o '%i %j') || clean=0
      if grep -Eq "^[^ ]+ +gstopo_${LANE}$" <<< "$steps"; then clean=0; fi
      :
      for h in "$H1" "$H2"; do probe "$h" || clean=0; done
    fi
    if [[ $KIND == CR-H18 && $WALL_STOP == 0 ]]; then h18_after || clean=0; fi
    if [[ $clean == 1 && -n "$LAUNCH_SINCE" ]]; then
      lid=$(check launch_id "$LAUNCH_SINCE") || clean=0
      if [[ $clean == 1 ]]; then
        for h in "$H1" "$H2"; do clean_shm "$h" "$lid" || clean=0; done
      fi
    fi
    if [[ $FINALIZED == 0 ]]; then
      check pause "$ID" || true
      check evidence || true
    fi
  fi
  END_SHA=$(bounded 20 sha256sum "$MAIN/harness/drill/gptoss_decode_pc1.sh") || END_SHA=unreadable
  END_TREE=$(bounded 1200 bash -o pipefail -s "$V" < "$D/hash.body") || END_TREE=unreadable
  END_RO=$(bounded 1200 bash -s "$V" < "$D/ro.body") || END_RO=unreadable
  check integrity "${REVIEW_SHA:-none}" "${END_SHA%% *}" "$WANT" "${END_TREE:-none}" "${END_RO:-none}" || true
  if [[ $KIND == CR-H18 && $TOUCHED == 1 ]]; then
    # CR-H18: the isolation rows of / (h18_reader.py reads world_map.json), never a recovery verdict
    bounded 20 cp "$D/world_map.before.json" "$D/world_map.json" || true
    bounded 120 "$PY" harness/lib/h18_reader.py rows "$D" > "$D/h18_rows.json" 2>> "$D/driver.log" \
      || printf '{"error": "h18_reader exited %s"}\n' "$?" > "$D/h18_rows.json"
  fi
  bounded 120 "$PY" harness/lib/h15_gopc_reader.py verdict "$D" > "$D/h7_verdict.json" 2>> "$D/driver.log" && hv=0 || hv=$?
  [[ $hv == 0 ]] || printf '{"verdict": "READER_ERROR", "rc": %s, "global_stop": ["the reader exited %s"]}\n' "$hv" "$hv" > "$D/h7_verdict.json"
  bounded 120 "$PY" harness/lib/h15_gopc_reader.py classify "$D" > "$D/h7_cause.json" 2>> "$D/driver.log" && hv=0 || hv=$?
  [[ $hv == 0 ]] || printf '{"cause": "READER_ERROR", "rc": %s}\n' "$hv" > "$D/h7_cause.json"
  [[ $CLAIM_UNCERTAIN == 0 ]] || clean=0
  if [[ $clean == 1 ]]; then
    for h in "${CLAIMED[@]}"; do
      bounded 20 rm -f "runs/drills/hostclaim/$h.d/owner" && bounded 20 rmdir "runs/drills/hostclaim/$h.d" || clean=0
    done
  fi
  if [[ $clean == 1 ]]; then CLEANUP=confirmed; else CLEANUP=unverified; rc=7; fi
  # h7_verdict.json is the verdict. A safety violation or a global stop exits 9 whatever the
  # driver's own result (cleanup.txt keeps the original status), a reader error exits 9 in place of a success, and a
  # reader verdict other than SUCCESS never exits 0
  READER=$(check reader 2>> "$D/driver.log") || READER=READER_ERROR
  case "$READER" in
    SUCCESS) ;;
    PARKED_AS_DESIGNED)
      if [[ $DMODE == tp && $CTRL == omit:* && $clean == 1 ]]
      then
        rc=0
      fi
      ;;
    SAFETY_VIOLATION*|*GLOBAL_STOP*) rc=9 ;;
    READER_ERROR*) if [[ $rc == 0 ]]; then rc=9; fi ;;
    *) if [[ $rc == 0 ]]; then rc=8; fi ;;
  esac
  printf 'cleanup=%s original_status=%s exit_status=%s\n' "$CLEANUP" "$original_rc" "$rc" > "$D/cleanup.txt"
  if [[ ! -f "$D/verdict.txt" ]]; then printf "DRILL_INCOMPLETE: no qualified evidence.\n" > "$D/verdict.txt"; fi
  if [[ -f "$D/verdict.txt" ]]; then
    if [[ $rc == 0 && $clean == 1 ]]; then
      printf '%s Cleanup %s. Exit %s. Reader: %s\n' "$(cat "$D/verdict.txt")" "$CLEANUP" "$rc" \
        "$(tr -d '\n' < "$D/h7_verdict.json")" > "$D/final_verdict.txt"
    elif [[ $rc == 9 ]]; then
      printf 'READER_STOP %s: exit 9, cleanup %s. Evidence: %s Reader: %s\n' "$READER" "$CLEANUP" "$(cat "$D/verdict.txt")" \
        "$(tr -d '\n' < "$D/h7_verdict.json")" > "$D/final_verdict.txt"
    else
      printf 'DRILL_INCOMPLETE: exit %s, cleanup %s. Evidence: %s Reader: %s\n' "$rc" "$CLEANUP" "$(cat "$D/verdict.txt")" \
        "$(tr -d '\n' < "$D/h7_verdict.json")" > "$D/final_verdict.txt"
    fi
    cat "$D/final_verdict.txt"
  fi
  if [[ $clean != 1 ]]; then say 'Remaining host claims are kept.'; fi
  say "Cleanup $CLEANUP. Exit $rc."
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
if [[ $DMODE == tp && $ARM == b3 ]]; then
  bounded 20 "$PY" - "$V/sglang/srt/managers/dense_tp_reform.py" <<'PYB3' || refuse 'This pin has no TP B3 implementation.'
import ast, pathlib, sys
module = ast.parse(pathlib.Path(sys.argv[1]).read_text())
assert any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'E39_TP_B3_SUPPORTED' for t in n.targets)
           and isinstance(n.value, ast.Constant) and n.value.value is True for n in module.body), 'TP B3 runtime capability absent'
PYB3
fi
check posture
# planmatch walks the pin tree on /work twice (rate_binding -> pending -> h10_builds.verify), 1.7 to 22 s measured
CHECK_S=300 check planmatch "$PLAN" "$SLOT" "$WANT" "$MAX_NEW"
bounded 300 "$PY" - "$MAIN" "$D" <<'PYCAP' || refuse 'The cell reached its draw cap or prior evidence is unreadable.'
import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / 'harness/lib'))
import h15_gopc_contract
d = pathlib.Path(sys.argv[2])
(d / 'admission.json').write_text(json.dumps(h15_gopc_contract.admission(sys.argv[1], d), indent=2) + '\n')
PYCAP
read -r CLIENT_URL < "$D/client.url"
PROMPTS=
if [[ $SHAPE != W1 ]]; then check prompts "$SLOT" || refuse 'The prompts of this draw could not be written.'; PROMPTS=$D/prompts.json; fi
PIN_RECORD=$(bounded 20 cat "$HASHREC")
[[ "$PIN_RECORD" == "$WANT" ]] || refuse "The $BUILD hash record differs from the expected literal."
HAVE=$(bounded 1200 bash -o pipefail -s "$V" < "$D/hash.body")
[[ "$HAVE" == "$WANT" ]] || refuse "The $BUILD runtime tree differs from its recorded hash."
RO=$(bounded 1200 bash -s "$V" < "$D/ro.body") && [[ "$RO" == READ_ONLY ]] || refuse "The $BUILD pin is not a read-only tree ($RO)."
# every record-bound pin on its base pin, one patch each
if [[ $BUILD == v19d2 || $BUILD == v19d2b ]]; then
  bounded 20 "$PY" - "$MAIN" "$D" "$WANT" "$RPATCH" "$BUILD" <<'PYD2PIN'
import hashlib, json, pathlib, sys
root, draw = map(pathlib.Path, sys.argv[1:3])
build = sys.argv[5]
# has its own manifest, the combined patch on the same base
p = root / {'v19d2': 'harness/data/E39/h8/e5d2/runtime_manifest.json', 'v19d2b': 'harness/data/E39/h9/e5d2/runtime_manifest_v19d2b.json'}[build]
raw = p.read_bytes()
m = json.loads(raw)
assert hashlib.sha256(raw).hexdigest() == sys.argv[4]
assert m['build'] == build and m['srt'] == sys.argv[3] and m['base_srt'] == 'c23cc7726b8448fd'
assert hashlib.sha256((root / m['patch']).read_bytes()).hexdigest() == m['patch_sha256']
(draw / ('pin_manifest_' + build + '.txt')).write_bytes(raw)
(draw / (build + '_runtime_review.OK')).write_text(sys.argv[4] + '\n')
PYD2PIN
  [[ $? == 0 ]] || refuse 'E5D2 promotion receipt differs.'
elif [[ $BUILD == v19d3 ]]; then
  bounded 20 cat "$V/../PIN_MANIFEST" > "$D/pin_manifest_v19d3.txt" || refuse 'The v19d3 pin manifest is unreadable.'
  bounded 20 "$PY" - "$MAIN" "$D" "$WANT" "$RPATCH" <<'PYD3PIN'
import hashlib, json, pathlib, re, sys
root, draw = map(pathlib.Path, sys.argv[1:3])
raw = (root / 'harness/data/E39/h9/e5d2/runtime_manifest_v19d3.json').read_bytes()
m = json.loads(raw)
assert hashlib.sha256(raw).hexdigest() == sys.argv[4]
assert m['build'] == 'v19d3' and m['srt'] == sys.argv[3] == 'c253136e60fe8115' and m['base_srt'] == '5a7d1c1cae9a0332'
lines = (draw / 'pin_manifest_v19d3.txt').read_text().splitlines()
assert lines.count('srt_hash=' + m['srt']) == 1 and lines.count('base_srt_hash=' + m['base_srt']) == 1
assert lines.count('rehearsal=no') == 1 and lines.count('base=' + m['base_pin']) == 1 and lines.count('patch_count=2') == 1
assert lines.count('script=PINSCRIPT/pin_tree.sh '
                   'sha256=829a2846bb1c8dd0598addbc6a68f61ae6788cd3e9995e93e11128a131af286d') == 1
assert len([x for x in lines if re.match(r'patch[0-9]+=', x)]) == len(m['patches']) == 2
for i, p in enumerate(m['patches'], 1):
    assert hashlib.sha256((root / p['path']).read_bytes()).hexdigest() == p['sha256']
    assert sum(bool(re.fullmatch(rf'patch{i}=\S+ strip=[12] sha256={p["sha256"]}( .*)?', x)) for x in lines) == 1
(draw / 'runtime_manifest_v19d3.json').write_bytes(raw)
(draw / 'v19d3_runtime_review.OK').write_text(sys.argv[4] + '\n')
PYD3PIN
  [[ $? == 0 ]] || refuse 'The v19d3 pin differs from its runtime manifest, its two patches or the pin script.'
elif [[ $BUILD =~ ^(v18d|v18rc4|v18rc5|v18rc6e5a)$ ]]; then
  case $BUILD in v18d) BNAME=v17h2 BSRT=250f86fb373e141a ;; v19d2) BNAME=v18e BSRT=c1952b23ddf667e0 ;; v18rc4) BNAME=v18rc3 BSRT=96925a93b6d80bd1 ;; v18rc6e5a) BNAME=v18rc5 BSRT=2dcbde9cd38e842d ;; v18rc5) BNAME=v18rc4 BSRT=bc8ff7094f1d72b4 ;; esac
  MF=$D/pin_manifest_$BUILD.txt
  bounded 20 cat "$V/../PIN_MANIFEST" > "$MF" || refuse "The $BUILD pin manifest is unreadable."
  [[ $(grep -c '^srt_hash=' "$MF") == 1 ]] && grep -qx "srt_hash=$WANT" "$MF" \
    && grep -qx "base_srt_hash=$BSRT" "$MF" && grep -qx 'rehearsal=no' "$MF" \
    && grep -qE '^script=PINSCRIPT/pin_tree[.]sh sha256=829a2846bb1c8dd0598addbc6a68f61ae6788cd3e9995e93e11128a131af286d$' "$MF" \
    || refuse "The $BUILD pin manifest does not name the hash record srt, the $BNAME base and the pin script."
  grep -qx 'patch_count=1' "$MF" && [[ $(grep -c '^patch[0-9][0-9]*=' "$MF") == 1 ]] \
    && grep -qE "^patch1=[^ ]+ strip=[12] sha256=$RPATCH( |$)" "$MF" \
    || refuse "The $BUILD pin manifest does not name the one expected runtime patch."
  printf '%s\n' "$RPATCH" > "$D/${BUILD}_runtime_review.OK"
fi
allocation || refuse 'Both hosts must belong to the RUNNING job in SLURM_JOB_ID.'
# Keep the shared and Pro exclusions. No lock is cleared here.
if [[ $BUILD == v18rc10c || ( $BUILD == v19d8c || $BUILD == v19d8cgo1pc1 ) ]]; then
  :
fi
launch_window || refuse 'The run slot does not fit before the allocation cutoff.'
prepare_tools
for h in "$H1" "$H2"; do probe "$h" || refuse "Host $h is busy or its probe is unknown."; done
if [[ $KIND == CR-H18 ]]; then
  for h in "$H1" "$H2"; do
    out=$(bounded 30 ssh -o BatchMode=yes -o ConnectTimeout=10 "$h" bash -s < "$D/df.body") || refuse "The free space of /tmp on $h is unreadable."
    printf '%s before %s\n' "$h" "$out" >> "$D/h18_df.txt"
    [[ "$out" =~ ^AVAIL_G\ ([0-9]+)\ CORES\ ([0-9]+)$ ]] || refuse "The free space read of $h is malformed."
    if (( BASH_REMATCH[1] < 150 )); then
      printf 'drill_%s %s %sG\n' "$ID" "$h" "${BASH_REMATCH[1]}" > runs/drills/h18_campaign.STOP
      refuse "Only ${BASH_REMATCH[1]} GB free in /tmp on $h, below 150 GB: the CR-H18 campaign stops (runs/drills/h18_campaign.STOP)."
    fi
    (( BASH_REMATCH[2] == 0 )) || refuse "$h holds ${BASH_REMATCH[2]} core file(s) of an earlier draw in /tmp."
  done
fi
mapfile -t EXTRA < "$D/posture.env"
{ date -u '+%F %T UTC'; printf 'lane=%s hosts=%s job=%s rank=%s control=%s\npin=%s tree_hash=%s topology=%s\n' \
    "$LANE" "$HOSTS" "$JOB" "$RANK" "$CTRL" "$V" "$HAVE" "$TOPO";
  bounded 30 sha256sum "$MAIN/harness/drill/gptoss_decode_pc1.sh" "$WRAPPER" "$TOPO" "$MAIN/harness/start/lane.sh" \
    harness/lib/kill_stamp.py harness/lib/stop_entry.py harness/lib/random_stop.py harness/lib/h15_gopc_reader.py \
    harness/lib/pinned_streams.py harness/lib/pinned_streams_v18.py "$PLAN" ${PROMPTS:+"$PROMPTS"} ${LOAD:+"$BG_CLIENT"} ${AGX_SUBSET:+"$AGX_SUBSET"} ${H11_REG:+"$H11_REG"} harness/lib/h15_gopc_contract.py harness/lib/h8_recompute.py \
    ${KIND:+harness/lib/h18_reader.py};
  printf 'build=%s shape=%s kind=%s plan=%s lead_s=%s posture=%s\n' "$BUILD" "$SHAPE" "${KIND:-none}" "$PLANV" "$LEAD_S" "${POSTURE:-none}";
  if [[ -n $DMODE ]]; then printf 'mode=%s model=%s records=%s hash_record=%s runtime_review=%s\n' "$DMODE" "$MODEL" "$RECORDS" "$HASHREC" "$RPATCH"; fi;
} > "$D/provenance.txt"
bounded 20 cp "$TOPO" "$HASHREC" "$D/"
TOUCHED=1
lane_action stop 300 initial_stop "$HOSTS"
for h in "$H1" "$H2"; do probe "$h" || refuse "Host $h did not become clean."; done
LAUNCH_SINCE=$(date +%s)
export E39_DRILL_LAUNCH_SINCE=$LAUNCH_SINCE
lane_action start "$START_S" launch "$TOPO" "$HOSTS" "${EXTRA[@]}"
snapshot
observe identity
check arm
pf_client() {  # the pinned stream client of the source driver, unchanged
  bounded "$CLIENT_S" "$PY" "$D/stream_client.py" --url "$CLIENT_URL" --ranks "$RANKS_CSV" \
    --max-new "$MAX_NEW" --timeout "$HTTP_S" --out "$D" > "$D/streams.stdout" 2>&1 &
  CLIENT=$!
}
if [[ $PFMODE == mixed ]]; then
  [[ -n $H11_REG ]] || refuse 'stop_at needs a long load (ax11 or lb11).'
  pf_client
  ready=0 deadline=$((SECONDS + READY_S))
  while (( SECONDS < deadline )); do
    snapshot || true
    if E39_DRAW_STOP_AT= check ready > "$D/readiness_decode.log" 2>&1; then ready=1; break; fi
    [[ -e "$D/streams.json" ]] && break
    sleep 1
  done
  [[ $ready == 1 ]] || refuse 'Mixed stop: the pinned streams did not decode before the long load started.'
fi
[[ $PFMODE != prefill || -n $H11_REG ]] || refuse 'stop_at needs a long load (ax11 or lb11).'
if [[ -n $LOAD ]]; then
  # background traffic first, pinned streams about 300 s after its first request (the stop follows
  # within seconds), the arrivals until about 120 s after the pinned streams end (the resume is before that end)
  # the client's bound: BG_S, and never past the serving lifetime (the controller's 2700 s, or LIFE_S, capped by the
  # allocation cutoff) less both content check bounds and 60 s
  end=$((LAUNCH_SINCE + ${LIFE_S:-2700})); (( end <= STOP_EPOCH )) || end=$STOP_EPOCH
  bgb=$((end - $(date +%s) - TEACH_S - REPRE_S - 60)); (( bgb <= BG_S )) || bgb=$BG_S
  (( bgb >= 1200 )) || refuse "Only $bgb s of serving lifetime remain for the background traffic, below 1200 s."
  BG_ARGS=(--rate "$BG_RATE" --topology "$TOPO" --arrival-budget-s "$BG_S")
  if [[ $LOAD == agentx ]]; then
    BG_ARGS=(--subset "$D/agentx_subset.json" --registered "$PLAN_REGISTRY" --slot "$SLOT"
             --port "$CLIENT_PORT" --duration-s 1800)
  fi
  if [[ -n $H11_REG ]]; then  # k sessions or streams per rank of the subset copied into the draw folder
    BG_ARGS=(--subset "$D/${AGX_SUBSET##*/}" --registered "$H11_REG" --slot "$SLOT" --sessions-per-rank "$H11_LEVEL"
             --port "${CLIENT_URL##*:}" --duration-s 1800)
    if [[ -n $BG_REQ_S ]]; then BG_ARGS+=(--request-timeout-s "$BG_REQ_S"); fi
  fi
  bounded "$bgb" env HF_HUB_OFFLINE=1 HF_HUB_CACHE=${HF_HUB_CACHE} "$PY" "$BG_CLIENT" run --host "$H1" "${BG_ARGS[@]}" \
    --out "$D/background.jsonl" > "$D/background.stdout" 2>&1 &
  BG=$!
  deadline=$((SECONDS + 600))
  until [[ -e "$D/background.started" ]] || (( SECONDS >= deadline )); do sleep 1; done
  [[ -e "$D/background.started" ]] || refuse 'The background traffic sent no request within 600 seconds.'
  [[ -n $PFMODE ]] || sleep "$((BG_WARMUP_S - 20))"  # the trigger waits on the long prefill, not a warm-up
  if [[ $PFMODE == prefill ]]; then
    pfd=$((SECONDS + 300)); until check pf_started > "$D/pf_started.log" 2>&1 || (( SECONDS >= pfd )); do sleep 1; done
  fi
fi
[[ -n $PFMODE ]] || sleep 20
if [[ $PFMODE == mixed ]]; then :; else
bounded "$CLIENT_S" "$PY" "$D/stream_client.py" --url "$CLIENT_URL" --ranks "$RANKS_CSV" \
  --max-new "$MAX_NEW" --timeout "$HTTP_S" --out "$D" > "$D/streams.stdout" 2>&1 &
CLIENT=$!
fi
ready=0 deadline=$((SECONDS + READY_S))
while (( SECONDS < deadline )); do
  snapshot || true
  if check ready > "$D/readiness.log" 2>&1; then ready=1; break; fi
  [[ -e "$D/streams.json" ]] && break
  sleep 1
done
[[ $ready == 1 ]] || refuse 'Streams or omit_live application did not become ready within 300 seconds.'
allocation || refuse 'Allocation changed before fault injection.'
bounded 20 cp "$LOGS/E28_multimodel/world_map.json" "$D/world_map.before.json"
check world
# the slot's rank against the world map (the stop entry's own target check), then the seeded delay after steady
# state, measured from the end of the pre-stop checks. A stream that ends or goes stale in the delay makes the
# placement INVALID before any stop.
SLOT_LINE=$(bounded 30 "$PY" "$STOP_CLIENT" slot "$D/plan.json" "$SLOT" --world-map "$D/world_map.before.json" --instance X) \
  || refuse 'The plan slot does not hold against the world map.'
[[ "${SLOT_LINE%% *}" == "$RANK" ]] || refuse 'The plan slot names another rank.'
if [[ -n $CASE_RANK ]]; then  # the case's fixed token on the stopped rank replaces the slot token
  [[ $CASE_RANK == "$RANK" ]] || refuse 'The stop case names another rank than the plan slot.'
  SLOT_LINE="$RANK $CASE_TOK"
  bounded 30 "$PY" harness/lib/h15_goss_stop_case.py . "$E39_DRAW_STOP_FROM" copy "$D/stop_case.json" || refuse 'The stop case was not copied into the draw.'
fi
START=$(check target) || refuse 'The world map pid of the stopped rank is not the scheduler the identity observed.'
PRE_T0=$(check stamp)
check pre_stop
if [[ $PLANV == v1 ]]; then
check place "$SLOT" "${SLOT_LINE#* }" "$PRE_T0"
# Re-read progress immediately before the single stamped worker stop.
check ready || { check unplace 'a stream ended or went stale during the delay'; refuse 'Placement INVALID: the streams were not in flight at the end of the delay.'; }
check landed
else
  reach=1 rrc=none deadline=$((SECONDS + READY_S))
  while (( SECONDS < deadline )); do
    if check reach "$SLOT" "${SLOT_LINE#* }" "$PRE_T0" > "$D/reach.log" 2>&1; then reach=0; break; else rrc=$?; fi
    [[ $rrc == 3 ]] || break
    snapshot || true
  done
  [[ $reach == 0 ]] || { check unplace "the streams did not reach the stop token in flight (rc $rrc)${PFMODE:+, or the stop missed the prefill: $(tail -n 1 "$D/reach.log")}"; refuse 'Placement INVALID: the streams did not reach the stop token in flight.'; }
  [[ -z $PFMODE ]] || say "prefill stop placed: $(grep -m 1 '^PLACED ' "$D/reach.log")"
fi
if [[ $LOAD == agentx || -n $H11_REG ]]; then  # TP reads the instance's route (TPTARGET 0)
  bounded 15 "$PY" "$BG_CLIENT" inflight "$D/background.jsonl" --rank "${TPTARGET:-$RANK}" > "$D/agentx_at_stop.json" \
    || { check unplace 'no AgentX request in flight on the stopped rank'; refuse 'Placement INVALID: no AgentX request in flight.'; }
fi
bounded 15 "$PY" - "$MAIN" "$D" "$LOGS/coordinator.log" <<'PYDEATH' || refuse 'Death evidence already exists before dispatch.'
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[1]) / 'harness/lib'))
import h15_gopc_contract
h15_gopc_contract.death_precheck(sys.argv[2], sys.argv[3])
PYDEATH
if [[ $KIND == CR-H18 ]]; then H18_END=$(( $(date +%s) + 600 )) H18_S0=$SECONDS CAP_UNTIL=$((SECONDS + 600)); fi
bounded 120 "$PY" harness/lib/stop_entry.py --world-map "$D/world_map.before.json" --instance X --tp-rank "$RANK" \
  --expect-starttime "$START" --out "$D/target_stop.json" > "$D/target_stop.stdout" 2>&1
check stop
observe reference
outcome=0 deadline=$((SECONDS + 720))
while (( SECONDS < deadline )); do
  h18_bound 2
  snapshot || true
  if check outcome > "$D/outcome.log" 2>&1; then outcome=1; break; fi
  sleep 2
done
printf 'all_parties_observed=%s\n' "$outcome" > "$D/outcome_wait.txt"
if [[ -n $PFMODE ]]; then snapshot || true; say "prefill stop: $(check pf_landed 2>&1 | tail -n 1)"; fi
h18_bound 20
sleep "$B"
wait "$CLIENT" && client_rc=0 || client_rc=$?
CLIENT=
printf 'client_rc=%s\n' "$client_rc" > "$D/client_status.txt"
if [[ -n $BG ]]; then
  # The paper protocol leaves arrivals running through stop+600, including the steady window.
  tail_s=$(bounded 20 "$PY" - "$D/target_stop.json" <<'PYTAIL'
import json, math, sys, time
stop = json.load(open(sys.argv[1]))['login_t_send_ns'] / 1e9
print(max(120, math.ceil(stop + 600 - time.time())))
PYTAIL
) || refuse 'The background stop clock is unreadable.'
  sleep "$tail_s"
  : > "$D/background.stop"
  wait "$BG" && bg_rc=0 || bg_rc=$?
  BG=
  printf 'background_rc=%s\n' "$bg_rc" > "$D/background_status.txt"
fi
if [[ -z "$CTRL" && $outcome == 1 && $client_rc == 0 ]]; then
  # each content check's exit status and bound are kept (content_checks.txt), so a check stopped by its
  # harness bound names that bound in the evidence (HARNESS_BOUND) and the draw still reaches its follow-up and record
  if [[ -z "$PROMPTS" ]]; then
  h18_bound 300
  TB=$B
  bounded "$B" "$PY" harness/lib/teacher_check.py --url "$CLIENT_URL" --streams "$D/streams.json" \
    --ranks "$CLIENT_RANKS" --out "$D/teacher.json" > "$D/teacher.stdout" 2>&1 && trc=0 || trc=$?
  h18_bound 300
  RB=$B
  bounded "$B" "$PY" harness/lib/reprefill_probe.py --url "$CLIENT_URL" --streams "$D/streams.json" \
    --target "$RANK" --teacher-ledger "$D/teacher.json" --out "$D/reprefill.json" > "$D/reprefill.stdout" 2>&1 && prc=0 || prc=$?
  else
  TB=$TEACH_S RB=$REPRE_S
  bounded "$TEACH_S" "$PY" "$D/prompted.py" "$MAIN/harness/lib" "$PROMPTS" teacher --url "$CLIENT_URL" \
    --streams "$D/streams.json" --ranks "$CLIENT_RANKS" --out "$D/teacher.json" > "$D/teacher.stdout" 2>&1 && trc=0 || trc=$?
  bounded "$REPRE_S" "$PY" "$D/prompted.py" "$MAIN/harness/lib" "$PROMPTS" reprefill --url "$CLIENT_URL" \
    --streams "$D/streams.json" --target "${TPTARGET:-$RANK}" --teacher-ledger "$D/teacher.json" --out "$D/reprefill.json" > "$D/reprefill.stdout" 2>&1 && prc=0 || prc=$?
  fi
  printf 'teacher %s %s\nreprefill %s %s\n' "$trc" "$TB" "$prc" "$RB" > "$D/content_checks.txt"
  check followup
fi
snapshot
check pause "$ID"
check evidence && result=0 || result=$?
h18_bound 0
FINALIZED=1
exit "$result"
