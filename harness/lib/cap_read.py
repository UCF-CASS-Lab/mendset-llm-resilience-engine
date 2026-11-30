#!/usr/bin/env python3
"""CR-CAP reader: per cell and case key, "N of 5 runs OK" with the median and the range (min to max) of the achieved
request throughput over the five counted runs.

Reads the run dirs <root>/CR-CAP_<cell>_r<J>. SAFETY is read FIRST in every dir, apart
from validity and whatever else the dir holds or lacks: <dir>/SAFETY, a SAFETY note in cap.DONE or
an olg ledger with wrong tokens makes the run SAFETY and the reader exit 5. Then:
  no cap.START   with a cap.DONE: refused before any request was sent, not a run, listed apart.
                 with no cap.DONE: OPEN.
  OPEN           no cap.DONE (still running, or the starter was lost), a cap.DONE with no numeric client rc (an
                 unexpected starter exit), a cap.DONE that says the starter got a signal or exited early (the client
                 was stopped by the harness, not failed by the server), READ_NEEDED or an unreadable safety field, an empty case_key, rc 0 with no
                 readable output file or ledger, or a record that does not parse: read by hand, outside the counted five, and
                 no "N of 5" line is printed for the cell while one is open (a lost record is not a FAIL).
  sharegpt, mix  the one result line of <label>.jsonl (bench_serving --output-details): OK when rc is 0, completed
                 equals the expected count, and every request's input and output length equal <label>.expected.json
                 with no error (a short or aborted HTTP 200 stream is not complete). Else FAIL with its cause.
  agentx         olg/olg_ledger.json: a ledger whose only validity reasons are the send-lateness gate is INVALID,
                 not counted. Any other reason, an unconfirmed ledger, a short count or a nonzero rc is a FAIL.
The throughput of a counted run is kept whenever its record gives one, FAIL included (bench_serving
request_throughput, or olg completed requests over last t_end minus T0). The median and range are over the counted
runs that have one, with that count printed. Exit 5 when any run is SAFETY, else 0.
Usage: cap_read.py <root>
"""
import glob
import hashlib
import json
import math
import os
import re
import statistics
import sys

CELLS = ("sharegpt", "sharegpt_tp", "mix", "agentx")


def kv(path):
    try:
        return dict(l.rstrip("\n").split("=", 1) for l in open(path) if "=" in l)
    except (OSError, UnicodeDecodeError):
        return None


def load(path):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return None


def safety(d):
    """(safety causes, whether the ledger's safety field is unreadable). Never raises."""
    why, led = [], load(os.path.join(d, "olg", "olg_ledger.json"))
    if os.path.lexists(os.path.join(d, "SAFETY")):
        why.append("SAFETY file")
    note = (kv(os.path.join(d, "cap.DONE")) or {}).get("rc", "")
    if "SAFETY" in note:
        why.append("cap.DONE: rc=" + note)
    try:
        wrong = led["safety"]["wrong_token_requests"] if led is not None else []
        bad = not isinstance(wrong, list)
    except (TypeError, KeyError):
        wrong, bad = [], True
    if bad:
        wrong = []
    if wrong:
        why.append("%d requests with wrong tokens" % len(wrong))
    return why, bad


def rate(x):
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x >= 0 else None


NO_TEXT = "cap_mix: no text chunk, the output length was not observed"


def judge(d, cell, start, rc):
    """(outcome, throughput or None, cause). Raises on a malformed record (the caller reads it as OPEN)."""
    exp = int(start["expected"])
    if cell == "agentx":
        led = load(os.path.join(d, "olg", "olg_ledger.json"))
        if led is None:
            if rc == "0":
                raise ValueError("rc 0 and no readable olg ledger")
            return "FAIL", None, "no readable olg ledger (rc=%s)" % rc
        reasons = led["validity"]["reasons"]
        ends = [r["t_end"] for r in led["requests"] if str(r["outcome"]).startswith("complete")]
        tp = rate(len(ends) / (max(ends) - led["T0"])) if ends and max(ends) > led["T0"] else None
        if reasons and all("send lateness" in r for r in reasons):
            return "INVALID", None, "; ".join(reasons)
        if rc != "0" or not led.get("flush_confirmed") or reasons:
            return "FAIL", tp, "rc=%s %s" % (rc, "; ".join(reasons) or "ledger not confirmed")
        if len(ends) != exp:
            return "FAIL", tp, "completed %d of %d requests" % (len(ends), exp)
        return "OK", tp, ""
    try:
        lines = [json.loads(l) for l in open(os.path.join(d, start["label"] + ".jsonl")) if l.strip()]
    except (OSError, ValueError):
        lines = None
    tp = rate(lines[0].get("request_throughput")) if lines and len(lines) == 1 else None
    if rc != "0":
        return "FAIL", tp, "benchmark rc=%s%s" % (rc, " (timeout after %s s)" % start.get("timeout_s")
                                                  if rc in ("124", "137") else "")
    if lines is None:
        raise ValueError("rc 0 and no readable bench_serving output file")
    if len(lines) != 1:
        return "FAIL", None, "%d result lines in the output file, 1 expected" % len(lines)
    r = lines[0]
    want = load(os.path.join(d, start["label"] + ".expected.json"))
    got = [list(t) for t in zip(r.get("input_lens") or [], r.get("output_lens") or [])]
    errs = r.get("errors") or []
    # a request of at most 2 expected output tokens whose tokens decode to empty text streams no text chunk,
    # so cap_mix cannot observe its length (Llama-3.1-70B, 3 of 1000). The server completed it: count it complete.
    art = {k for k in range(min(len(errs), len(want) if isinstance(want, list) else 0))
           if errs[k] == NO_TEXT and int(want[k][1]) <= 2} if isinstance(want, list) else set()
    if (r.get("completed") or 0) + len(art) != exp:
        return "FAIL", tp, "completed %s of %d requests" % (r.get("completed"), exp)
    if not isinstance(want, list) or len(want) != exp or len(got) != exp or len(errs) != exp:
        return "FAIL", tp, "no per-request lengths to check (expected.json or --output-details)"
    short = sum((got[k] != list(want[k]) or bool(errs[k])) and k not in art for k in range(exp))
    if short:
        return "FAIL", tp, "%d of %d requests short, failed or of another length" % (short, exp)
    if tp is None:
        return "FAIL", None, "no request_throughput"
    if cell == 'sharegpt_tp' and (exp != 1000 or start.get('offered_rate') != 'inf'):
        return "FAIL", tp, "TP capacity requires 1000 prompts at an unbounded offered rate"
    offered = start.get('offered_rate', '8' if cell == 'sharegpt' else 'inf')
    if cell in ('sharegpt', 'sharegpt_tp') and offered != 'inf':
        offered = float(offered)
        if not math.isfinite(offered) or offered <= 0 or tp >= .9 * offered:
            return "FAIL", tp, "not saturated: throughput is within 10 percent of offered rate"
    return "OK", tp, ""


def main(argv):
    if len(argv) != 1:
        sys.exit(__doc__)
    any_safety = False
    for cell in CELLS:
        groups, refused, opened = {}, [], []
        for d in sorted(glob.glob(os.path.join(argv[0], "CR-CAP_%s_r*" % cell))):
            name = os.path.basename(d)
            if not re.fullmatch(r"CR-CAP_%s_r[1-9][0-9]*" % cell, name):
                continue
            why, bad = safety(d)
            start, done = kv(os.path.join(d, "cap.START")), kv(os.path.join(d, "cap.DONE"))
            try:
                t, key = float(start["start_epoch"]), start["case_key"]
            except (TypeError, KeyError, ValueError):
                t, key = math.inf, None
            if why:  # safety first, whatever the rest of the dir holds
                any_safety = True
                groups.setdefault(key or "no case key", []).append((t, name, "SAFETY", None, "; ".join(why)))
            elif start is None:
                if done is not None:
                    refused.append("%s rc=%s" % (name, done.get("rc", "")))
                else:
                    opened.append("%s no cap.START and no cap.DONE (the starter is in its checks, or lost)" % name)
            elif (done is None or bad or os.path.lexists(os.path.join(d, "READ_NEEDED")) or not key
                  or not (done.get("rc") or "x").split()[0].isdigit()
                  or re.search(r"starter got|STARTER_EXIT_UNEXPECTED", done.get("rc") or "")):
                opened.append("%s %s" % (name, "no cap.DONE (running or lost)" if done is None else
                                         "no case_key or start_epoch in cap.START" if not key else
                                         "the ledger's safety field is not readable" if bad or os.path.lexists(
                                             os.path.join(d, "READ_NEEDED")) else
                                         "cap.DONE has no client rc (rc=%s)" % done.get("rc")
                                         if not (done.get("rc") or "x").split()[0].isdigit() else
                                         "the starter got a signal or exited early, the client was stopped (rc=%s)"
                                         % done.get("rc")))
            else:
                try:
                    out = judge(d, cell, start, done["rc"].split()[0])
                except (KeyError, TypeError, ValueError, IndexError, AttributeError, ZeroDivisionError) as e:
                    opened.append("%s malformed record (%s: %s)" % (name, type(e).__name__, e))
                    continue
                groups.setdefault(key, []).append((t, name) + out)
        if not groups and not refused and not opened:
            continue
        for x in opened:
            print("CR-CAP %s: OPEN %s, read by hand, no N of 5 is printed for this cell" % (cell, x))
        for key in sorted(groups):
            runs = sorted(groups[key])
            counted = [r for r in runs if r[2] != "INVALID"][:5]
            ok = sum(r[2] == "OK" for r in counted)
            vals = [r[3] for r in counted if r[3] is not None]
            print("CR-CAP %s case %s (%s)" % (cell, hashlib.sha256(key.encode()).hexdigest()[:12], key))
            if not opened:
                head = ("%d of 5 runs OK" % ok if len(counted) == 5 else
                        "%d of %d runs OK, short of 5" % (ok, len(counted)))
                tp = ("request throughput median %.3f req/s (range %.3f to %.3f) over %d of %d counted runs" %
                      (statistics.median(vals), min(vals), max(vals), len(vals), len(counted)) if vals else
                      "no measured throughput")
                print("  %s, %s" % (head, tp))
            for r in runs:
                tag = "EXTRA " if r[2] != "INVALID" and r not in counted else ""
                if r[2] != "OK" or tag:
                    print("  %s%s %s%s%s" % (tag, r[1], r[2], " %.3f req/s" % r[3] if r[3] is not None else "",
                                             ": " + r[4] if r[4] else ""))
            print("  INVALID %d" % sum(r[2] == "INVALID" for r in runs))
        for x in refused:
            print("  REFUSED (not a run) %s" % x)
    if any_safety:
        print("SAFETY STOP: wrong data served in CR-CAP, the campaign stops")
    return 5 if any_safety else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
