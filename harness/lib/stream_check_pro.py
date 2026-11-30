#!/usr/bin/env python3
"""the client-side parts of the Pro-scaled graphs-control rule.

  --slow-ms T         the slow-gap threshold of --slow-share in milliseconds (default 60, the Flash rule, so
                      without the new flags this file gives the verdicts). Pro part (a): the share
                      of the rank's gaps above T is at most the --slow-share fraction.
  --median-cap-ms C   Pro part (b): the median of the rank's gaps is at most C milliseconds.
  --mean-cap-ms D     Pro part (b'): the mean of the rank's gaps is at most D milliseconds.
Usage: stream_check_pro.py <streams.json> <n> <max_new> [<ranks csv>] [--slow-share 0.02] [--slow-ms 101.3]
       [--median-cap-ms 42.2] [--mean-cap-ms 36.55]"""
import json
import os
import statistics
import sys


def _pop(argv, name):
    """Remove `name value` from argv, return (argv, float value or None)."""
    if name not in argv:
        return argv, None
    i = argv.index(name)
    return argv[:i] + argv[i + 2:], float(argv[i + 1])


def stream_checks(ss, n, max_new, ranks):
    """The strict stream checks. None when every check passes."""
    if len(ss) != n:
        return f"FAIL {len(ss)} streams, expected {n}"
    if ranks is not None and sorted(int(s.get("rank_asked", -1)) for s in ss) != ranks:
        return "FAIL the asked ranks differ from the expected ones"
    for s in ss:
        fr = s.get("finish_reason")
        fr = fr.get("type") if isinstance(fr, dict) else fr
        bad = [k for k, ok in (("done", s.get("done")), ("tokens", s.get("n_ids") == max_new), ("finish", fr == "length"),
                               ("positions", s.get("positions_ok") is True),
                               ("routing", s.get("dp_rank") == s.get("rank_asked")),
                               ("error", not s.get("error"))) if not ok]
        if bad:
            return f"FAIL stream {s.get('stream')}: {','.join(bad)}"
    return None


def rank_gaps(ss):
    """{rank asked: [gap seconds, ...]} pooled over the rank's streams."""
    by_rank = {}
    for s in ss:
        a = s.get("arrivals") or []
        by_rank.setdefault(int(s.get("rank_asked", -1)), []).extend(
            (a[i + 1][1] - a[i][1]) / max(1, a[i + 1][0] - a[i][0]) for i in range(len(a) - 1))
    return by_rank


def evaluate(path, n, max_new, ranks=None, slow=None, slow_ms=None, cap_ms=None, mean_cap_ms=None):
    """Return (verdict line, stats dict or None). The stats dict is filled when a Pro flag is given and the stream
    checks passed."""
    if slow_ms is not None and slow is None:
        return "FAIL usage: --slow-ms needs --slow-share (part (a) is a share above the threshold)", None
    try:
        ss = json.load(open(path))["streams"]
    except Exception as e:  # noqa: BLE001
        return f"FAIL unreadable ledger {path}: {e!r}", None
    bad = stream_checks(ss, n, max_new, ranks)
    if bad:
        return bad, None
    if slow is None and cap_ms is None and mean_cap_ms is None:
        return "OK", None
    thr_s = (60.0 if slow_ms is None else slow_ms) / 1000.0
    by_rank = rank_gaps(ss)
    share = {r: sum(1 for g in gaps if g > thr_s) / len(gaps) for r, gaps in by_rank.items() if gaps}
    med = {r: statistics.median(gaps) for r, gaps in by_rank.items() if gaps}
    mean = {r: statistics.fmean(gaps) for r, gaps in by_rank.items() if gaps}
    stats = None
    if slow_ms is not None or cap_ms is not None or mean_cap_ms is not None:
        wa = max(share, key=lambda r: share[r]) if share else None
        wb = max(med, key=lambda r: med[r]) if med else None
        wm = max(mean, key=lambda r: mean[r]) if mean else None
        stats = {"ledger": os.path.basename(os.path.dirname(os.path.abspath(path))), "ranks": len(by_rank),
                 "a_share_cap": slow if slow is not None else "none", "a_slow_ms": f"{thr_s * 1000:.1f}",
                 "a_worst_share": share[wa] if wa is not None else "none", "a_worst_rank": wa if wa is not None else "none",
                 "b_cap_ms": cap_ms if cap_ms is not None else "none",
                 "b_worst_median_ms": med[wb] * 1000 if wb is not None else "none",
                 "b_worst_rank": wb if wb is not None else "none",
                 "bp_cap_ms": mean_cap_ms if mean_cap_ms is not None else "none",
                 "bp_worst_mean_ms": mean[wm] * 1000 if wm is not None else "none",
                 "bp_worst_rank": wm if wm is not None else "none"}
    # per RANK: a rank with no gap evidence fails
    for r, gaps in sorted(by_rank.items()):
        if not gaps:
            return f"FAIL rank {r}: no gap evidence", stats
        if slow is not None and share[r] > slow:
            return (f"FAIL rank {r}: slow-gap share {share[r]:.4f} above {slow}"
                    + ("" if slow_ms is None else f" (gaps over {slow_ms} ms)")), stats
        if cap_ms is not None and med[r] * 1000.0 > cap_ms:
            return f"FAIL rank {r}: median gap {med[r] * 1000.0:.2f} ms above the cap {cap_ms} ms", stats
        if mean_cap_ms is not None and mean[r] * 1000.0 > mean_cap_ms:
            return f"FAIL rank {r}: mean gap {mean[r] * 1000.0:.2f} ms above the cap {mean_cap_ms} ms", stats
    return "OK", stats


def main(argv):
    argv, slow = _pop(argv, "--slow-share")
    argv, slow_ms = _pop(argv, "--slow-ms")
    argv, cap_ms = _pop(argv, "--median-cap-ms")
    argv, mean_cap_ms = _pop(argv, "--mean-cap-ms")
    path, n, max_new = argv[0], int(argv[1]), int(argv[2])
    ranks = sorted(int(x) for x in argv[3].split(",")) if len(argv) > 3 and argv[3] else None
    out, stats = evaluate(path, n, max_new, ranks, slow, slow_ms, cap_ms, mean_cap_ms)
    if stats is not None:
        print("PRO_RULE " + " ".join(f"{k}={v}" for k, v in stats.items()), file=sys.stderr)
    return out


if __name__ == "__main__":
    out = main(sys.argv[1:])
    print(out)
    sys.exit(0 if out == "OK" else 1)
