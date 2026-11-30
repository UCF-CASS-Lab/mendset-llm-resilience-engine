#!/usr/bin/env python3
"""Write results/e39_h12_table.csv, the table: 81 rows, one per model, dataset,
load and band, each with Mendset, B4, B4K and RB.

Usage: table_h12.py [--repo R] [--out FILE]
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import time
from collections import defaultdict
from pathlib import Path

MODELS = ("DeepSeek-V4-Flash", "Qwen3-30B-A3B-Instruct-2507", "Llama-3-70B-Instruct-Gradient-1048k")
MKEY = dict(zip(MODELS, ("fl", "q30", "gr")))
DATASETS = ("AgentX", "LongBench v2", "synthetic")
DKEY = {"AgentX": "ax", "LongBench v2": "lb", "synthetic": "ax"}  # synthetic takes the AgentX pool verdict of its band
LOADS = ("high", "medium", "low")
BANDS = ("1M", "512K", "256K")
ARMS = ("Mendset", "B4", "B4K", "RB")
NOT_METRIC = {"model", "layout", "dataset", "band", "prompt_tokens", "level", "arm", "draw_id", "verdict", "pause_s",
              "rate_csv", "score_file", "status", "reason"}
SMET = ("digest_gate", "pause_n_min_max", "during_ttft", "during_tpot", "context_at_stop", "dm11_min_pause")
CLOSED = {("DeepSeek-V4-Flash", "LongBench v2", "1M", "medium", "B4"): "closed as final"}  # arms closed as final
NOSTOP = "no target_stop.json death window"
QRE = re.compile(r"^(FL|Q30|GR)\.(AX|LB)(1M|512|256)K?(L|M|H|ONE)\.(MC|B4K|B4|RB)\.")
QMODEL = dict(zip(("FL", "Q30", "GR"), MODELS))
QLEVEL = {"L": "low", "M": "medium", "H": "high", "ONE": "one"}
NUM = r"-?\d+(\.\d+)?"
TIER = re.compile(r"P\d+( item \d+)?|[^.,]*")  # the tier word at the head of a grid reason


def per_draw(vals):
    """one value when the counted draws agree, else each draw's value in draw id order (only the pause is a median)."""
    return vals[0] if len(set(vals)) == 1 else " and ".join(v or "empty" for v in vals)


def smet(r):
    """the values of one score row, "not in score file" where the row lacks the field."""
    nn = lambda v: "none" if v is None else v  # noqa: E731
    lw = r.get("load_windows")
    dur = lw.get("during") if isinstance(lw, dict) else lw

    def win(m):
        x = dur.get(m) if isinstance(dur, dict) else None
        return dur if not isinstance(dur, dict) else x and (
            f"p50 {nn(x.get('p50_s'))} s, p99 {nn(x.get('p99_s'))} s ({x.get('p99_label')}), n {x.get('n')}")
    p, dm = r.get("pause"), r.get("dm11_min_pause")
    v = {"digest_gate": r.get("digest_gate"),
         "pause_n_min_max": f"n {p['n']}, min {p['min']}, max {p['max']}" if p else
         (r["pause_s"] if isinstance(r.get("pause_s"), str) else None),
         "during_ttft": win("ttft"), "during_tpot": win("tpot"), "context_at_stop": r.get("context_at_stop"),
         "dm11_min_pause": dm and (f"ok {str(dm['ok']).lower()}, {dm['checked']} checked, failed "
                                   f"{' '.join(map(str, dm['failed'])) or 'none'}")}
    return {k: "not in score file" if x is None else str(x) for k, x in v.items()}


def check(path):
    """81 unique rows, a status and a reason on every row, a verdict on every arm, and on an arm with draws a pause (a
    number or NA) and every score cell. Raises AssertionError."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    keys = {(r["model"], r["dataset"], r["load"], r["band"]) for r in rows}
    assert len(rows) == 81 and len(keys) == 81, (len(rows), len(keys))
    for r in rows:
        k = (r["model"], r["dataset"], r["load"], r["band"])
        assert r["row_status"] and r["row_reason"], k
        for arm in ARMS:
            assert r[f"{arm}_verdict"], k + (arm,)
            assert not r[f"{arm}_draw_id"] or (re.fullmatch(NUM + "|NA", r[f"{arm}_pause_s"])
                                               and all(r[f"{arm}_{m}"] for m in SMET)), k + (arm,)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parents[3]))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    repo = Path(a.repo)
    out = Path(a.out) if a.out else repo / "results/e39_h12_table.csv"
    spec = importlib.util.spec_from_file_location("rc", repo / "scripts/e39/h12/results_csv_h12.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)

    res = json.loads((repo / "docs/E39/h12/score_h12.json").read_text())
    ov = {d for d, v in json.loads((repo / "docs/E39/h12/b4k_overlap.json").read_text()).items() if v["overlapped_with"]}
    cases, skipped, nostop, nocase = defaultdict(lambda: defaultdict(list)), defaultdict(int), defaultdict(list), []
    for r in res["rows"]:  # the same filter as results_csv_h12.py main
        c = r.get("case")
        if not c:
            nocase.append(r["draw_id"])
            continue
        if r.get("verdict") in ("QUEUED", "RUNNING", None) or "INVALID" in str(r.get("cause")):
            continue
        k = (c["model"], c["dataset"], c["band"], str(c["prompt_tokens"]), c["level"])
        if r["draw_id"] in ov:
            skipped[k + (c["arm"],)] += 1
        elif str(r.get("status")).startswith(NOSTOP):  # no stop reached, no fault injected (table only)
            nostop[k + (c["arm"],)].append(r)
        else:
            cases[k][c["arm"]].append(r)
    nf = {}
    for n in res.get("nofault_pairs", []):
        c = n.get("case")
        if c and n.get("valid") and c["arm"].endswith("no-fault"):
            nf.setdefault((c["model"], c["dataset"], c["band"], c["level"], c["arm"].split()[0]), n)

    with (repo / "results/e39_h12_grid.csv").open() as fh:
        grid = list(csv.DictReader(fh))
    metrics = [c for c in grid[0] if c not in NOT_METRIC]
    by_draw = {g["draw_id"]: g for g in grid if g["draw_id"]}
    levels = {}
    for f in ("levels_stage1.tsv", "levels_stage2.tsv"):
        with (repo / "logs/E39/h12/loads" / f).open() as fh:
            for x in csv.DictReader(fh, delimiter="\t"):
                levels[(x["model"], x["dataset"], x["band"], x["level"])] = x | {"file": f}
    qdir = repo / "logs/E39/h8/queue"
    queued = defaultdict(list)
    for lane in ("G", "R", "Q"):
        hbf = qdir / f"{lane}.lane.hb"
        hb = hbf.read_text().split() if hbf.exists() else []
        for line in (qdir / f"{lane}.plan").read_text().splitlines():
            q = next((t for t in line.split() if t.endswith(".q")), None)
            m = QRE.match(q or "")
            if not m or line.startswith("#"):
                continue
            qf = qdir / q
            ids = {x.split()[0] for x in (qf.read_text().splitlines() if qf.exists() else []) if x.strip() and x[0] != "#"}
            mk = next((s for s in ("DONE", "FAIL", "SKIP") if (qdir / f"{q}.{s}").exists()), None)
            state = (f"{mk} (not in the score file yet)" if mk else
                     f"running (lane heartbeat {int(time.time()) - int(hb[0])} s old)" if q in hb or ids & set(hb[3:])
                     else "pending")
            arm = "M-C" if m[5] == "MC" else m[5]
            queued[(QMODEL[m[1]], {"AX": "AgentX", "LB": "LongBench v2"}[m[2]], {"1M": "1M", "512": "512K", "256": "256K"}[m[3]],
                    QLEVEL[m[4]], arm)].append(f"queue {q} on lane {lane}, {state}")

    def why(model, ds, band, level, arm, prompt):
        g = [x for x in grid if (x["model"], x["dataset"], x["band"], x["level"], x["arm"]) == (model, ds, band, level, arm)
             and (ds != "synthetic" or x["prompt_tokens"] == prompt) and x["status"] == "PLANNED"]
        parts = [f"grid tier {TIER.match(g[0]['reason'])[0]}"] if g else ["no planned grid row"]
        return ", ".join(parts + queued.get((model, ds, band, level, arm), ["not on a lane plan"]))

    nogrid, touched, used = [], [], set()

    def cell(rs, arm, closed):
        """pause, verdict, draw ids, metrics, rate paths, note, final flag of one arm (results_csv_h12.arm_value)."""
        v, ok, note = rc.arm_value(rs)
        rs5 = sorted(rs, key=rc.chrono)[:5]
        shown = [r for r in rs5 if r.get("verdict") == "RECOVERED" and isinstance(r.get("pause_s"), (int, float))]
        if not shown and all(r.get("verdict") == "RECOVERED" and r.get("refused") for r in rs5):
            shown, ok = rs5, bool(closed)
            note = (f"{len(rs5)} of {len(rs5)} recovered, none measurable (no long request in flight at the stop, "
                    + (f"{closed})" if closed else "the arm is not closed yet)"))
        shown = shown or rs5[:1]
        nogrid.extend(r["draw_id"] for r in shown if r["draw_id"] not in by_draw)
        rows = [by_draw.get(r["draw_id"], {}) for r in shown]
        mets = {m: per_draw([x.get(m, "") for x in rows]) for m in metrics}
        sm = [smet(r) for r in shown]
        mets |= {m: per_draw([x[m] for x in sm]) for m in SMET}
        if len(shown) > 1 and isinstance(v, (int, float)):
            note = f"median of {len(shown)}, {note}"
        return (str(v), str(shown[0].get("verdict")), " ".join(r["draw_id"] for r in shown), mets,
                " ".join(str(r.get("rate_csv", "")) for r in shown), f"{arm} {note}", ok)

    cols = ["model", "dataset", "load", "band"] + [f"{a}_{f}" for a in ARMS for f in ("pause_s", "verdict", "draw_id")]
    cols += ["Mendset_arm"] + [f"{a}_{m}" for a in ARMS for m in SMET] + [f"{a}_{m}" for a in ARMS for m in metrics]
    cols += [f"{a}_rate_csv" for a in ARMS] + ["row_status", "row_reason"]
    table = []
    for model in MODELS:
        for ds in DATASETS:
            for load in LOADS:
                for band in BANDS:
                    row = dict.fromkeys(cols, "") | {"model": model, "dataset": ds, "load": load, "band": band}
                    table.append(row)
                    nb = levels.get((MKEY[model], DKEY[ds], band, "-"))
                    if nb:
                        row["row_status"] = "does not fit"
                        row["row_reason"] = f"{nb['note']} ({nb['file']})"
                        continue
                    keys = [k for k in cases if k[:3] == (model, ds, band)]
                    if ds == "synthetic":
                        lvl = load if any(k[4] == load for k in keys) else "none"
                        keys = sorted((k for k in keys if k[4] == lvl), key=lambda k: -int(k[3]))
                        if model != MODELS[0] and lvl == "none" and load != "low":
                            pool = cases[keys[0]]["M-C"][0].get("realized_pool_tokens") if keys else "not in score file"
                            row["row_status"] = "same as low"
                            row["row_reason"] = f"one request fills the pool ({pool} tokens), one level"
                            continue
                        if model == MODELS[0] and lvl == "none" and load != "high":
                            row["row_status"] = "not run"
                            row["row_reason"] = ("not run: runs only after every"
                                                 " load row")
                            continue
                        used.update(keys)
                        prompt = keys[0][3] if keys else ""
                        notes = [f"prompt {prompt}"] + [f"other prompt {k[3]} of this band in results/e39_results.csv"
                                                         for k in keys[1:]]
                        arms = cases[keys[0]] if keys else {}
                    else:
                        lv = levels[(MKEY[model], DKEY[ds], band, load)]
                        one = any(g["level"] == "one" for g in grid if (g["model"], g["dataset"], g["band"]) ==
                                  (model, ds, band))
                        if lv["collapsed"] == "yes":
                            base = next(x for x in ("low", "medium") if levels[(MKEY[model], DKEY[ds], band, x)]["sessions"]
                                        == lv["sessions"])
                            row["row_status"] = f"same as {base}"
                            row["row_reason"] = (f"{lv['sessions']} session(s) at both levels ({lv['file']}), "
                                                 + ("one session fills the instance" if one else
                                                    "collapsed to one level"))
                            continue
                        lvl = "one" if one else load
                        prompt = next((k[3] for k in keys if k[4] == lvl), next(
                            (g["prompt_tokens"] for g in grid if (g["model"], g["dataset"], g["band"], g["level"]) ==
                             (model, ds, band, lvl) and g["prompt_tokens"]), ""))
                        arms = defaultdict(list)
                        for k in keys:
                            if k[4] == lvl:
                                used.add(k)
                                for arm, rs in cases[k].items():
                                    arms[arm] += rs
                        notes = [f"{lv['sessions']} session(s), busy ranks {lv['busy_ranks']} ({lv['file']})"]
                    filled = 0
                    for arm in ARMS:
                        names = rc.MENDSET if arm == "Mendset" else (arm,)
                        got = None
                        for n in names:  # Mendset: the first RECOVERED arm in the order M-C, M-G, M-V
                            if arms.get(n):
                                c = cell(arms[n], n, CLOSED.get((model, ds, band, load, n)))
                                if got is None or c[6]:
                                    got = c + (n,)
                                notes.append(c[5])
                                if c[6]:
                                    break
                        for n in names:
                            if skipped[(model, ds, band, prompt, lvl, n)]:
                                notes.append(f"{n} {skipped[(model, ds, band, prompt, lvl, n)]} draw(s) overlapped another"
                                             " B4K draw on the shared tier, not counted")
                            if n == "B4K" and any(r.get("tokens_restored") == 0 for r in arms.get(n, [])):
                                notes.append("B4K tier missed, a B4 repeat: 0 tokens restored, the stopped requests' pages"
                                             " were not in the tier at the stop")
                            for r in nostop[(model, ds, band, prompt, lvl, n)]:
                                touched.append(r["draw_id"])
                                notes.append(f"{n} not counted, refused before the stop: {r['draw_id']} ({r.get('verdict')}, "
                                             f"{r.get('cause')}, no death window so no fault was injected)")
                        if got is None:
                            row[f"{arm}_verdict"] = "not run"
                            notes.append(f"{arm}: not run, {why(model, ds, band, lvl, names[0], prompt)}")
                            continue
                        row[f"{arm}_pause_s"], row[f"{arm}_verdict"], row[f"{arm}_draw_id"] = got[:3]
                        row[f"{arm}_rate_csv"] = got[4]
                        row.update({f"{arm}_{m}": v for m, v in got[3].items()})
                        if arm == "Mendset":
                            row["Mendset_arm"] = got[7]
                        pair = nf.get((model, ds, band, lvl, "M-C" if arm == "Mendset" else arm))
                        for m in ("nofault_out_ratio", "nofault_tpot50_ratio", "nofault_ttft50_ratio"):
                            if pair and not row[f"{arm}_{m}"]:
                                row[f"{arm}_{m}"] = str(pair[m])
                        filled += got[6]
                    row["row_status"] = ("done" if filled == len(ARMS) else "not run" if all(
                        row[f"{x}_verdict"] == "not run" for x in ARMS) else "partial")
                    row["row_reason"] = ". ".join(notes)
    for r in table:  # a row that is not a case prints its status in every arm's verdict
        for arm in ARMS:
            r[f"{arm}_verdict"] = r[f"{arm}_verdict"] or r["row_status"]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    with tmp.open("w", newline="") as fh:
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(table)
    check(tmp)
    bad = [ch for ch in (chr(0x3B), chr(0x2014)) if ch in tmp.read_text()]
    if bad:
        print(f"forbidden characters {bad} in {tmp}, {out} not replaced")
        return 1
    os.replace(tmp, out)
    counts = defaultdict(int)
    for r in table:
        counts[r["row_status"]] += 1
    print(f"score rows with no case: {nocase}")
    print(f"score cases with no table row: {sorted(({*cases} | {k[:5] for k, v in nostop.items() if v}) - used)}")
    print(f"counted draws missing from the grid: {nogrid}")
    print(f"not counted, refused before the stop: {touched}")
    print(f"wrote {out} rows={len(table)} status={dict(counts)} forbidden={bad}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
