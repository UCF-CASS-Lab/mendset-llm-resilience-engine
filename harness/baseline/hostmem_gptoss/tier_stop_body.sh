# B4F tier stop body (run remotely with bash -s -- <pid or -> <start ticks or -> <nonce>), shared by
# b4f_queue_h13.sh and harness/baseline/tier/b4f_tier_reap.sh. Stops only the process with the recorded identity.
pid=$1 ticks=$2 nonce=$3
if [ "$pid" = - ]; then  # no recorded pid (a lost start reply): the one process of this user holding the draw nonce
  pid=
  for d in /proc/[0-9]*; do
    [ -O "$d" ] || continue
    case "$(tr "\0" " " < "$d/cmdline" 2>/dev/null)" in *"--nonce $nonce "*) pid=${d#/proc/}; ticks=$(awk "{print \$22}" "$d/stat"); break ;; esac
  done
  [ -n "$pid" ] || { echo "TIERSTOP gone (no process holds nonce $nonce)"; exit 0; }
fi
[ -e "/proc/$pid" ] || { echo "TIERSTOP gone"; exit 0; }
t=$(awk "{print \$22}" "/proc/$pid/stat" 2>/dev/null); c=$(tr "\0" " " < "/proc/$pid/cmdline" 2>/dev/null)
case "$c" in *"--nonce $nonce "*) ;; *) echo "TIERSTOP gone (pid $pid now has another identity)"; exit 0 ;; esac
[ "$t" = "$ticks" ] || { echo "TIERSTOP gone (pid $pid start ticks $t, not $ticks)"; exit 0; }
kill -TERM "$pid"; for i in $(seq 50); do [ -e "/proc/$pid" ] || break; sleep 0.2; done
[ ! -e "/proc/$pid" ] || { kill -KILL "$pid"; sleep 1; }
[ -e "/proc/$pid" ] && echo "TIERSTOP alive" || echo "TIERSTOP stopped"
