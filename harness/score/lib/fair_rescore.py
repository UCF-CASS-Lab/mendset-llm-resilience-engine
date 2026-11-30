#!/usr/bin/env python3
"""Fair re-score of the draws with ONE pause rule for every arm (read only, no GPU).

Rule (death-spanning gap): the death lies, on the client (login) clock, inside the causal window
[Lo, Hi] = [(death_interval_ns[0] - offset_bounds_from_kill_ns[1]) / 1e9, (death_interval_ns[1] - offset_bounds_from_kill_ns[0]) / 1e9]
of target_stop.json (the same bounds baseline_summary.py uses for U). For every stream in flight at the death
(start <= Hi and end >= Lo), the pause is the largest gap between consecutive token arrivals (t_prev, t_next) with
t_prev <= Hi + 0.25 s and t_next >= Lo, i.e. the largest gap that can contain the death (0.25 s is the delivery
slack: a token made just before the death reaches the client up to a few ms after Hi). A later stall (starting
after Hi + 0.25 s) is never chosen, it is reported apart. A stream whose last arrival lies inside the window is
"ended inside the death window" (no evidence of an interruption) and is not scored. The same rule runs on the
Mendset arms and on B4, B4K and RB. A sensitivity copy uses a 1 s slack.

Per-token sources:
  baselines: streams.json streams[].arrivals [token, t_s, segment], kind anchor or traffic,
      rank = segments[0].dp_rank (else rank_asked), TP when cell.json resolved.dp == 1.
  streams.json streams[].arrivals [token, t_s] (the anchor streams, dp_rank),
      background.jsonl "end" events chunks [t_ns, token] (the long AgentX or LongBench sessions, dp_rank).
Cohorts: "long" = traffic (AgentX or LongBench requests), "anchor" = the pinned or anchor streams. At the long-context
points (no load) the anchor streams ARE the long-context streams.
Usage: fair_rescore.py --repo REPO --out-json OUT.json
"""
import argparse
import json
import os
import statistics
import sys

PY_SCORE = "docs/E39/h11/score_h11.json"
LOAD_POINTS = {"AXL", "AXM", "AXH", "LBL", "LBM", "LBH", "AX", "LB"}
LC_POINTS = {("FL", "W4"), ("FL", "W4K"), ("FL", "W4H"), ("FL", "W4X"), ("GR", "S128"), ("GR", "S256"), ("GR", "S320"),
             ("Q30", "S256"), ("Q30", "S512"), ("Q30", "S1M")}


SLACK_S = 0.25  # delivery slack: a token made just before the death reaches the client a few ms after Hi (seen: 0.5 to 3 ms)


def span_gap(ts, start, end, done, lo, hi, slack=SLACK_S):
    """ts sorted arrival times. Returns (class, gap, t_prev, t_next, later_max_gap)."""
    h = hi + slack
    if start is not None and start > hi:
        return ("not_in_flight", None, None, None, None)
    if end is not None and end < lo:
        return ("not_in_flight", None, None, None, None)
    if ts and ts[0] > h:
        return ("no_token_before_death", None, None, ts[0], None)
    if not ts or ts[-1] <= h:  # nothing arrived after the death window: finished inside it, or lost
        return ("ended_inside_death_window" if done else "no_token_after_death", None, ts[-1] if ts else None, None, None)
    best = None
    for k in range(1, len(ts)):
        if ts[k - 1] > h:
            break
        if ts[k] >= lo:
            g = ts[k] - ts[k - 1]
            if best is None or g > best[0]:
                best = (g, k)
    g, k = best
    later = max((ts[j] - ts[j - 1] for j in range(k + 1, len(ts))), default=0.0)
    return ("gap", g, ts[k - 1], ts[k], later)


def selftest():
    ts = [0.0, 0.02, 0.04, 10.04, 10.06, 40.06, 40.08]  # death in [0.03, 1.0], a later 30 s stall
    c, g, a, b, later = span_gap(ts, -1, 50, True, 0.03, 1.0)
    assert c == "gap" and abs(g - 10.0) < 1e-9 and abs(later - 30.0) < 1e-9, (c, g, later)
    ts = [0.0, 0.5, 1.003, 28.0, 28.02]  # last pre-death token arrives 3 ms after Hi
    assert abs(span_gap(ts, -1, 29, True, 0.0, 1.0)[1] - 26.997) < 1e-9
    assert span_gap([0.0, 0.5], -1, 0.6, True, 1.0, 2.0)[0] == "not_in_flight"
    assert span_gap([5.0, 5.1], 0.0, 6.0, True, 1.0, 2.0)[0] == "no_token_before_death"
    assert span_gap([0.0, 0.5], 0.0, None, False, 1.0, 2.0)[0] == "no_token_after_death"
    assert span_gap([0.0, 1.5], 0.0, 1.5, True, 1.0, 2.0)[0] == "ended_inside_death_window"
    assert span_gap([3.0], 2.5, 4, True, 1.0, 2.0)[0] == "not_in_flight"


def death_window(ts):
    di, ob = ts.get("death_interval_ns"), ts.get("offset_bounds_from_kill_ns")
    if not (isinstance(di, list) and len(di) == 2 and isinstance(ob, list) and len(ob) == 2):
        return None
    return {"lo": (di[0] - ob[1]) / 1e9, "hi": (di[1] - ob[0]) / 1e9, "victim_t": di[0] / 1e9,
            "probe_t": (di[0] - ts["clock_probe"]["offset_est_ns"]) / 1e9 if (ts.get("clock_probe") or {}).get("offset_est_ns") is not None else None,
            "stop_rank": ts.get("tp_rank"), "login_host": ts.get("login_host")}


def iter_streams(path):
    """Decode streams.json one stream object at a time and drop the token id lists (files reach 961 MB)."""
    s = open(path).read()
    i = s.find('"streams": [')
    if i < 0:
        return
    dec, pos = json.JSONDecoder(), i + len('"streams": [')
    while True:
        while s[pos] in " \n\r\t,":
            pos += 1
        if s[pos] == "]":
            return
        o, pos = dec.raw_decode(s, pos)
        o.pop("prompt_ids", None)
        o.pop("ids", None)
        yield o


def baseline_streams(d):
    out = []
    for o in iter_streams(os.path.join(d, "streams.json")):
        if o.get("instance", "A") != "A":
            continue
        segs = o.get("segments") or []
        rank = segs[0].get("dp_rank") if segs and segs[0].get("dp_rank") is not None else o.get("rank_asked")
        start = segs[0].get("t_send") if segs else o.get("t_arrival")
        out.append({"id": o["stream"], "cohort": "long" if o.get("kind") == "traffic" else "anchor", "rank": rank,
                    "ts": sorted(a[1] for a in o.get("arrivals") or []), "start": start, "end": o.get("t_end"), "done": bool(o.get("completed")),
                    "prompt_source": o.get("prompt_source")})
    return out


def drill_streams(d):
    out = []
    p = os.path.join(d, "streams.json")
    if os.path.exists(p):
        for o in json.load(open(p)).get("streams", []):
            out.append({"id": "a%s" % o["stream"], "cohort": "anchor", "rank": o.get("dp_rank"),
                        "ts": sorted(a[1] for a in o.get("arrivals") or []), "start": o.get("t_start"), "end": o.get("t_end"),
                        "done": bool(o.get("done"))})
    p = os.path.join(d, "background.jsonl")
    no_chunks = 0
    if os.path.exists(p):
        starts, ends = {}, {}
        for line in open(p):
            e = json.loads(line)
            if e.get("ev") == "start":
                starts[e["i"]] = e
            elif e.get("ev") == "end":
                ends[e["i"]] = e
        for i, st in starts.items():
            en = ends.get(i)
            ch = (en or {}).get("chunks")
            if en is not None and ch is None:
                no_chunks += 1
            out.append({"id": "b%s" % i, "cohort": "long", "rank": st.get("dp_rank"),
                        "ts": sorted(c[0] / 1e9 for c in ch or []), "start": st["t_ns"] / 1e9,
                        "end": en["t_ns"] / 1e9 if en else None, "no_end_event": en is None,
                        "done": bool((en or {}).get("success"))})
    return out, no_chunks


def stats(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    return {"n": len(xs), "median": round(statistics.median(xs), 3), "min": round(min(xs), 3), "max": round(max(xs), 3)}


def score_draw(repo, row):
    d = os.path.join(repo, row["draw_dir"])
    out = {"draw_id": row["draw_id"], "model": row["model"], "arm": row["arm"], "point": row["point"],
           "verdict": row["verdict"], "draw_dir": row["draw_dir"], "scored_pause_stopped_s": row.get("pause_stopped_s"),
           "scored_rule": row.get("pause_rule")}
    tsp = os.path.join(d, "target_stop.json")
    if not os.path.exists(tsp):
        out["status"] = "no target_stop.json: the death cannot be placed, not computed"
        return out
    w = death_window(json.load(open(tsp)))
    if w is None:
        out["status"] = "target_stop.json has no death_interval_ns or offset_bounds_from_kill_ns, not computed"
        return out
    out["death_window_s"] = round(w["hi"] - w["lo"], 4)
    is_b4 = "/h8/b4/" in d
    if is_b4:
        if not os.path.exists(os.path.join(d, "streams.json")):
            out["status"] = "no streams.json, not computed"
            return out
        cell = json.load(open(os.path.join(d, "cell.json"))) if os.path.exists(os.path.join(d, "cell.json")) else {}
        tp = (cell.get("resolved") or {}).get("dp") == 1
        ss, no_chunks = baseline_streams(d), 0
        out["tp_source"] = "cell.json resolved.dp"
    else:
        ss, no_chunks = drill_streams(d)
        anchors = [s for s in ss if s["cohort"] == "anchor"]
        tp = all(s["rank"] is None for s in anchors) if anchors else row["model"] != "FL"
        out["tp_source"] = "streams.json dp_rank absent" if anchors else "model (no streams.json)"
        if not ss:
            out["status"] = "no streams.json and no background.jsonl, not computed"
            return out
    out["tp"] = tp
    stop = w["stop_rank"]
    out["stop_rank"] = stop
    out["files"] = {"anchor": "streams.json" if any(s["cohort"] == "anchor" for s in ss) else None,
                    "long": ("streams.json kind traffic" if is_b4 else "background.jsonl end.chunks")
                    if any(s["cohort"] == "long" for s in ss) else None}
    out["long_end_events_without_chunks"] = no_chunks
    res = {}
    for coh in ("long", "anchor"):
        cs = [s for s in ss if s["cohort"] == coh]
        if not cs:
            res[coh] = None
            continue
        per, cls = [], {}
        for s in cs:
            if s.get("no_end_event") and not (s["start"] is not None and s["start"] > w["hi"]):
                c, g, a, b, later, g1 = "no_per_token_times", None, None, None, None, None  # background.jsonl wrote no end event
            else:
                c, g, a, b, later = span_gap(s["ts"], s["start"], s["end"], s["done"], w["lo"], w["hi"])
                g1 = span_gap(s["ts"], s["start"], s["end"], s["done"], w["lo"], w["hi"], 1.0)[1]  # sensitivity, slack 1 s
            cls[c] = cls.get(c, 0) + 1
            if c == "not_in_flight":
                continue
            on_stop = tp or s["rank"] == stop
            rec = {"id": s["id"], "rank": s["rank"], "on_stopped": on_stop, "class": c,
                   "gap_s": round(g, 4) if g is not None else None, "gap_slack1_s": round(g1, 4) if g1 is not None else None, "later_max_gap_s": round(later, 4) if later is not None else None}
            if c == "gap":
                # distance of the victim-clock death instant (offset read as 0, NTP) from the chosen gap, a sensitivity check
                rec["victim_clock_death_outside_gap_s"] = round(max(0.0, a - w["victim_t"], w["victim_t"] - b), 4)
                rec["last_before_minus_lo_s"] = round(a - w["lo"], 4)
            if c == "no_token_before_death" and b is not None:
                rec["first_token_after_lo_s"] = round(b - w["lo"], 4)
            if s.get("no_end_event"):
                rec["no_end_event"] = True
            per.append(rec)
        gaps = [p for p in per if p["class"] == "gap"]
        stopped = [p for p in gaps if p["on_stopped"]]
        res[coh] = {
            "classes": cls,
            "stopped": stats([p["gap_s"] for p in stopped]),
            "all": stats([p["gap_s"] for p in gaps]),
            "stopped_first_in_file": stopped[0]["gap_s"] if stopped else None,
            "stopped_slack1": stats([p["gap_slack1_s"] for p in stopped]),
            "stopped_later_max_gap_s": stats([p["later_max_gap_s"] for p in stopped]),
            "gap_misses_victim_clock_death_by_over_0p1s": sum(1 for p in gaps if p["victim_clock_death_outside_gap_s"] > 0.1),
            "prefill_at_death_stopped": stats([p.get("first_token_after_lo_s") for p in per
                                               if p["class"] == "no_token_before_death" and p["on_stopped"]]),
            "no_token_after_death": sum(1 for p in per if p["class"] == "no_token_after_death"),
            "no_end_event": sum(1 for p in per if p.get("no_end_event")),
            "streams": per,
        }
    out["cohorts"] = res
    # The scorer's own aggregation on the anchor cohort: Mendset takes the first stopped-rank stream in streams.json
    # (score_h11.py:281-284), the baselines the median of the stopped-rank anchors (score_h11.py:384-385), TP the median.
    a = res.get("anchor")
    if a and a["stopped"]:
        mine = a["stopped"]["median"] if (is_b4 or tp) else a["stopped_first_in_file"]
        out["anchor_same_aggregation_s"] = mine
        sc = row.get("pause_stopped_s")
        if isinstance(sc, (int, float)) and sc:
            out["anchor_vs_scored_rel"] = round((mine - sc) / sc, 4)
            out["flag_over_10pct"] = abs(mine - sc) / sc > 0.10
    out["status"] = "computed"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--only", default=None, help="comma list of draw ids")
    a = ap.parse_args()
    selftest()
    rows = json.load(open(os.path.join(a.repo, PY_SCORE)))["rows"]
    pick = []
    for r in rows:
        if not r.get("draw_dir") or not r.get("model"):
            continue
        load = r["point"] in LOAD_POINTS and r["model"] in ("FL", "GR", "Q235", "Q30")
        lc = (r["model"], r["point"]) in LC_POINTS
        if load or lc:
            pick.append((r, "load" if load else "long_context"))
    if a.only:
        keep = set(a.only.split(","))
        pick = [p for p in pick if p[0]["draw_id"] in keep]
    out = []
    for r, kind in pick:
        sys.stderr.write("scoring %s\n" % r["draw_id"])
        x = score_draw(a.repo, r)
        x["set"] = kind
        out.append(x)
    json.dump({"schema": "e39.h11.fair_rescore.v1", "rule": __doc__.split("Per-token sources:")[0].strip(),
               "source_score": PY_SCORE, "rows": out}, open(a.out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
