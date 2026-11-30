#!/bin/bash
# kill_guard.sh: the --remote-python of harness/lib/kill_stamp.py in draw_baseline.sh.
args=("$@"); wm=; pid=
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in --world-map) wm=${args[i+1]:-} ;; --expect-pid) pid=${args[i+1]:-} ;; esac
done
refuse() { printf '{"delivered": false, "state_observed": false, "error": "kill_guard: %s"}\n' "$1"; exit 3; }
E=$(dirname "${wm:-/nonexistent/x}")/kill_guard.expect
[ -n "$pid" ] && [ -s "$E" ] || refuse "no expected pid or no expectation file next to the world map"
want_pid=$(sed -n 's/^pid=//p' "$E"); want_st=$(sed -n 's/^starttime=//p' "$E")
want_tag=$(sed -n 's/^tag=//p' "$E"); py=$(sed -n 's/^py=//p' "$E")
case "$want_tag" in sglang::scheduler*) ;; *) refuse "the expected title is not a scheduler title" ;; esac
[ "$pid" = "$want_pid" ] || refuse "pid $pid is not the expected pid $want_pid"
st=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | cut -d' ' -f20)
[ -n "$st" ] && [ "$st" = "$want_st" ] || refuse "pid $pid start time ${st:-gone} is not the expected $want_st"
tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -Eq "(^| )${want_tag}( |\$)" \
  || refuse "pid $pid does not carry the title $want_tag"
[ -x "$py" ] || refuse "the python $py is not executable"
exec "$py" "$@"
