#!/usr/bin/env python3
"""Build a figure data folder from an evaluator's runs, in the layout of data/paper.

Usage: scripts/paper/fresh_data.py RUNS OUT
  RUNS  the runs folder of scripts/run_cells.sh, scored into RUNS/scored
  OUT   the data folder to write (make_paper.sh --runs passes <out>/data)

It copies the fresh score tables under the shipped names, takes the Mendset value of Figure 6(c) from the
survivor-keep draws only, writes the two failure-free receipts that Figure 7 reads, reads the next-turn TTFT of the
three idle draws of Figure 6(d), and copies the parity memory data of Figure 4 from data/paper (no run grid cell
measures it). A figure whose cells have not all ended DONE and been scored is not drawn, and OUT/<figure>.missing
lists why (each missing cell of configs/cells/full.tsv runs with run_cells.sh --mode full --only <cell>).
"""
import csv
import json
import os
import shutil
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CELLS = {r["cell_id"]: r for r in csv.DictReader(open(ROOT / "configs/cells/full.tsv"), delimiter="\t")}
# the harness readers resolve dataset and model paths at import, which reading a ledger never uses
os.environ.setdefault("MENDSET_DATA", "")
os.environ.setdefault("HF_HUB_CACHE", "")
sys.path.insert(0, str(ROOT / "harness/lib"))
import bg_load  # noqa: E402
import h14_idleload as il  # noqa: E402

DECODE = ("mendset_decode", "baseline_b4f", "baseline_b4", "baseline_b4k", "baseline_rb")
PREFILL = ("mendset_prefill", "baseline_b4f_prefill", "baseline_b4_prefill", "baseline_b4k_prefill", "baseline_rb_prefill")
# the slots of fig_wins panel (d): Mendset without the kept prefix, with it, the host-memory reroute
SLOTS = {"d176": "flash-agentx-1m-high-keep-prefix-idle-off", "d177": "flash-agentx-1m-high-keep-prefix-idle",
         "d178": "flash-agentx-1m-high-b4f-idle"}
# the failure-free pairs of fig_overhead
PAIRS = {"pair06": "flash-agentx-1m-medium-nofault-prefill-build-t02",
         "pair08": "qwen30b-agentx-1m-nofault-decode-build-t01"}
# the follow-up rows of fig_wins panel (c), (dataset, load): their survivor-keep cells
FOLLOWUP = {("AgentX", "medium"): ["flash-agentx-1m-medium-survivor-keep"],
            ("AgentX", "high"): ["flash-agentx-1m-high-survivor-keep", "flash-agentx-1m-high-survivor-keep-d2"],
            ("LongBench v2", "medium"): ["flash-longbench-1m-medium-survivor-keep"],
            ("LongBench v2", "high"): ["flash-longbench-1m-high-survivor-keep"]}
TABLES = (("main_table", "pkg/results/*_table.csv"), ("kept_lost", "pkg/results/*_kept_lost.csv"),
          ("pause_breakdown", "pkg/results/*_pause_breakdown.csv"), ("followup_table", "pkg14/results/*_table.csv"))
OUTPUTS = [f"results/{n}.csv" for n, _ in TABLES] + [f"nofault/{p}.receipt.txt" for p in PAIRS] + [
    "drills/next_turn.csv", "drills/mirror_mem.out"]


def kinds(*ks):
    """Cells of the paper's two models (not gpt-oss) with one of these kinds. The second Mendset draw of V4 Flash
    LongBench v2 at low load is not in the paper's figures, so no figure waits for it."""
    return [c for c, r in CELLS.items() if r["kind"] in ks and r["model"] in ("flash", "qwen30b")
            and c != "flash-longbench-1m-low-mendset-decode-d2"]


NEED = {
    "fig_motivation": kinds("mendset_decode", "baseline_b4f", "baseline_b4", "baseline_rb"),
    "fig_pause": kinds(*DECODE),
    "fig_wins": [c for c in kinds(*DECODE) if c.startswith("flash-agentx-1m-high-")]
                + kinds(*PREFILL, "survivor_keep_prefill") + list(SLOTS.values()),
    "fig_overhead": list(PAIRS.values()),
}


def js(p):
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def counted(d, ledger_name, resume_ns):
    """The idle sessions at the stamped stop and their first turn after it, as h14_idleload.idle_ttft reads them,
    with the ledger named (a drill writes background.jsonl, the host-memory reroute agentx.jsonl)."""
    send = il.stop_send_ns(d)
    if send is None:
        return {"value": "NA (reason: no stamped stop, target_stop.json)", "n": 0, "sessions": [], "states_at_stop": []}
    starts, ends = il.ledger(d / ledger_name)
    rec = {"stop_send_ns": send, "sessions": il.states_at(starts, ends, send)}
    rows = il.first_after(starts, ends, rec)
    for r in rows:
        r["after_resume"] = None if resume_ns is None or r["start_ns"] is None else r["start_ns"] >= resume_ns
        r["counted"] = bool(r["after_resume"] and r["success"] and r["ttft_s"] is not None)
        r["why"] = ("counted" if r["counted"] else "no turn sent after the stop" if r["i"] is None
                    else "no resume read" if resume_ns is None
                    else "sent before the resume" if not r["after_resume"] else "the turn failed or has no TTFT")
    v = [r["ttft_s"] for r in rows if r["counted"]]
    value = (round(statistics.median(v), 3) if v else
             "NA (reason: no session idle at the stamped stop)" if not rows else
             "NA (reason: %s)" % "; ".join(sorted({r["why"] for r in rows})))
    return {"value": value, "n": len(v), "sessions": rows, "states_at_stop": rec["sessions"]}


def reroute_resume(d, send):
    """The reroute's resume (reroute_ready.json), refused unless it follows this stop under a full reroute and agrees
    with the router's receiver event in streams.json when that is flushed."""
    r = js(d / "reroute_ready.json")
    if not r or not str(r.get("schema", "")).endswith("b4f_reroute_ready.v1") or type(r.get("resume_ns")) is not int:
        return None, "no reroute_ready.json"
    if r.get("stop_send_ns") != send or r["resume_ns"] < send or r.get("full") is not True:
        return None, "reroute_ready.json is not after this stop under a full reroute"
    ev = [e for e in ((js(d / "streams.json") or {}).get("router_events") or []) if e.get("event") == "receiver"]
    if ev and (len(ev) != 1 or ev[0].get("stop_send_ns") != send or abs(ev[0]["t"] * 1e9 - r["resume_ns"]) > 1e9):
        return None, "reroute_ready.json differs from the receiver event in streams.json"
    return r["resume_ns"], None


def next_turn(runs, did):
    """(session rows, None) of one idle draw, or (None, reason) when its next-turn TTFT is not valid."""
    d = runs / "drills" / f"drill_{did}"
    if d.is_dir():
        if ((js(d / "draw.json") or {}).get("h11_load") or {}).get("schema") != il.SCHEMA:
            return None, "not an idle-session drill"
        try:
            res = bg_load.resume_ns(d)
        except (OSError, ValueError, KeyError, TypeError):
            res = None
        r = counted(d, "background.jsonl", res)
        ref = il.idle_ttft(d, res)   # the harness reader of the same drill must agree
        if (ref.get("value"), ref.get("n", 0)) != (r["value"], r["n"]):
            return None, f"the two readings differ ({ref.get('value')!r} and {r['value']!r})"
    else:
        d = runs / "baseline" / f"draw_{did}"
        if not d.is_dir():
            return None, "no draw folder"
        if not str((js(d / "cell.json") or {}).get("agentx_client", "")).endswith("/h14_idleload.py"):
            return None, "not an idle-session reroute cell"
        if not js(d / "tier_snap_stop.json"):   # the KV tier's key set at the stop, what the receiver can read
            return None, "no tier snapshot at the stop (tier_snap_stop.json)"
        res, why = reroute_resume(d, il.stop_send_ns(d))
        if why:
            return None, why
        r = counted(d, "agentx.jsonl", res)
    if not isinstance(r["value"], float):
        return None, str(r["value"])
    rank = (js(d / "target_stop.json") or {}).get("tp_rank")
    if not any(s["dp_rank"] == rank and s["state"] == "idle" for s in r["states_at_stop"]):
        return None, f"no session of the stopped rank {rank} idle at the stop"
    return r["sessions"], None


def survivor_rows(runs, rows, why):
    """Rewrite the Mendset value of each follow-up row from its survivor-keep draws only. The scorer also counts the
    plain prefill draw of the same configuration (another build) into that row, so a pooled row gets the median over
    the survivor-keep draws of each draw's median stop to 256th token, as the scorer computes it per draw."""
    found = list((runs / "scored").glob("pkg14/results/*_mixed_requests.csv"))
    per = {}
    for r in csv.DictReader(open(found[0])) if len(found) == 1 else []:
        try:
            per.setdefault(r["draw_id"], []).append((float(r["stop_to_256th_token_s"]), r["build"]))
        except ValueError:
            pass   # a request with no 256th token after the stop
    for r in rows:
        key = (r["dataset"], r["load"])
        if not (r["model"].startswith("DeepSeek-V4-Flash") and r["context"] == "1M" and r["stop"] == "mixed"
                and key in FOLLOWUP) or any(c in why["fig_wins"] for c in FOLLOWUP[key]):
            continue
        want = {CELLS[c]["draw_id"] for c in FOLLOWUP[key]}
        have = set(r["Mendset_draw_id"].split())
        if have == want:
            continue
        if want - have:
            why["fig_wins"].append(f"follow-up row {key[0]} {key[1]}: survivor-keep draws {' '.join(sorted(want - have))} "
                                   "are not in the score tables (score the runs again)")
            continue
        if any(d not in per for d in want):
            why["fig_wins"].append(f"follow-up row {key[0]} {key[1]}: no request of the survivor-keep draws "
                                   f"{' '.join(sorted(d for d in want if d not in per))} reached its 256th token after the "
                                   "stop (run the cell again)")
            continue
        meds = [statistics.median(v for v, _ in per[d]) for d in sorted(want)]
        r["Mendset_stop_to_256th_median_over_decoding_s"] = repr(round(statistics.median(meds), 3))
        r["Mendset_draw_id"] = " ".join(sorted(want))
        r["Mendset_build"] = " and ".join(sorted({b for d in want for _, b in per[d]}))


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    runs, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
    if not (runs / "cells").is_dir():
        sys.exit(f"fresh_data.py: no cells folder in {runs}")
    for sub in ("results", "nofault", "drills"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for p in [*out.glob("*.missing"), *(out / o for o in OUTPUTS)]:   # never read a file left by an earlier call
        p.unlink(missing_ok=True)
    why = {f: [c for c in cells if not (runs / "cells" / c / "DONE").is_file()] for f, cells in NEED.items()}
    why["fig_breakdown"] = ["its reroute step split is fixed to the paper's draws (fig_breakdown.py SPLIT)"]

    for name, pattern in TABLES:
        found = list((runs / "scored").glob(pattern))
        if len(found) == 1:   # the scorer writes one such table, a figure that needs a missing one fails to render
            shutil.copyfile(found[0], out / f"results/{name}.csv")
    # every needed decode or prefill cell must be counted in the main table: a run stopped before its scoring step, or a
    # draw the scorer did not count, leaves it out
    main_t = out / "results/main_table.csv"
    ids = {i for r in (csv.DictReader(open(main_t, newline="")) if main_t.is_file() else []) for k, v in r.items()
           if k.endswith("_draw_id") for i in (v or "").split()}
    for f, cells in NEED.items():
        why[f] += [f"{c}: DONE but not in the score tables (score the runs again)" for c in cells
                   if c not in why[f] and CELLS[c]["kind"] in DECODE + PREFILL and CELLS[c]["draw_id"] not in ids]
    fup = out / "results/followup_table.csv"
    if fup.is_file():
        fu = list(csv.DictReader(open(fup, newline="")))
        before = [dict(r) for r in fu]
        survivor_rows(runs, fu, why)
        if fu != before:   # rewritten only when a row changed, with the scorer's line ends
            end = "\r\n" if b"\r\n" in fup.read_bytes() else "\n"
            with open(fup, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(fu[0]), lineterminator=end)
                w.writeheader()
                w.writerows(fu)
    rows = []
    for slot, cell in SLOTS.items():
        if cell in why["fig_wins"]:
            continue   # not run, already named
        try:
            sessions, bad = next_turn(runs, CELLS[cell]["draw_id"])
        except (OSError, ValueError, KeyError, TypeError) as e:
            sessions, bad = None, f"unreadable ({e!r})"
        if bad:
            why["fig_wins"].append(f"{cell}: next-turn TTFT refused, {bad}")
        else:
            rows += [[slot, s["session_index"], s["counted"], repr(s["ttft_s"])] for s in sessions]
    with open(out / "drills/next_turn.csv", "w", newline="") as f:
        csv.writer(f).writerows([["draw", "session_index", "counted", "ttft_s"]] + rows)
    for pair, cell in PAIRS.items():
        if cell in why["fig_overhead"]:
            continue
        (folder,) = [o for o in CELLS[cell]["outputs"].split() if o.startswith("nf/") and not o.startswith("nf/gates/")]
        keys = ("valid", "output_ratio", "tpot_p50_ratio", "ttft_p50_ratio")   # the fields the shipped receipts keep
        try:
            kv = dict(f.split("=", 1) for f in (runs / folder / "receipt.txt").read_text().split())
            text = " ".join([f"pair={pair}"] + [f"{k}={kv[k]}" for k in keys]) + "\n"
        except (OSError, ValueError, KeyError) as e:
            why["fig_overhead"].append(f"{cell}: {folder}/receipt.txt unreadable ({e!r})")
            continue
        if kv["valid"] != "True":
            why["fig_overhead"].append(f"{cell}: its receipt is not valid ({folder}/receipt.txt)")
        (out / f"nofault/{pair}.receipt.txt").write_text(text)
    shutil.copyfile(ROOT / "data/paper/drills/mirror_mem.out", out / "drills/mirror_mem.out")
    print(f"fresh_data.py: fig_parity from the shipped data (data/paper/drills/mirror_mem.out), data in {out}")

    for f, w in why.items():
        if w:
            (out / f"{f}.missing").write_text("".join(x + "\n" for x in w))
        print(f"fresh_data.py: {f} " + ("not drawn, missing:\n  " + "\n  ".join(w) if w else "complete"))
    if any(w for f, w in why.items() if f != "fig_breakdown"):
        print("fresh_data.py: run each missing cell with scripts/run_cells.sh --mode full --only <cell>. To score the runs "
              f"again: $MENDSET_PY harness/score/score_runs.py {runs} {runs}/scored --rescore")


if __name__ == "__main__":
    main()
