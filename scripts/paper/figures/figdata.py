"""Data readers shared by the figure scripts. Every plotted value is read from the shipped data (data/paper)."""
from __future__ import annotations

import csv

import common as V

DATA = V.DATA
TABLE = DATA / "results/main_table.csv"
KEPT = DATA / "results/kept_lost.csv"
BREAK = DATA / "results/pause_breakdown.csv"
NOFAULT = DATA / "nofault"
MIRROR = DATA / "drills/mirror_mem.out"
NEXT_TURN = DATA / "drills/next_turn.csv"
FOLLOWUP = DATA / "results/followup_table.csv"

METHODS = {   # one name and colour per method in every figure, no hatching
    "m": {"name": "Mendset", "color": V.COLORS["ours"], "hatch": ""},
    "b4f": {"name": "Reroute with KV transfer (host memory)", "color": "#44AA99", "hatch": ""},
    "b4k": {"name": "Reroute with KV transfer (file tier)", "color": "#332288", "hatch": ""},
    "b4": {"name": "Reroute and recompute", "color": V.COLORS["recompute"], "hatch": ""},
    "rb": {"name": "Reboot and restart", "color": V.COLORS["restart"], "hatch": ""},
}
ORDER = ("m", "b4f", "b4k", "b4", "rb")
COL = {"m": "Mendset", "b4f": "B4F", "b4": "B4", "b4k": "B4K", "rb": "RB"}   # the method's column prefix in the data
MODEL = {"fl": "DeepSeek-V4-Flash", "q30": "Qwen3-30B"}
NAME = {"fl": "DeepSeek V4 Flash", "q30": "Qwen3-30B"}
WORK = {"ax": "AgentX", "lb": "LongBench v2"}
WORKNAME = {"ax": "AgentX", "lb": "LongBench v2"}
LOADS = {"fl": "high", "q30": "one"}   # the main configuration: V4 Flash at high load, Qwen3-30B at its one load


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def lead(s):
    """The leading number of a cell such as "145.409 s (144.043 to 146.775, 2 of 2)"."""
    return float(str(s).split()[0])


def _key(r, field="model"):
    return next(k for k, v in MODEL.items() if r[field].startswith(v))


def rows():
    """Standard-stop rows of the main table by (model, work, load, band)."""
    out = {}
    for r in csv.DictReader(open(TABLE)):
        if r["stop"] != "standard":
            continue
        key = (_key(r), next(k for k, v in WORK.items() if r["dataset"] == v), r["load"], r["band"])
        assert key not in out, f"figdata: two standard rows for {key}"
        out[key] = r
    return out


def mixed_rows():
    """Mixed-stop rows (the failure lands while a long request is in prefill) at 1M."""
    return [r for r in csv.DictReader(open(TABLE)) if r["stop"] == "mixed" and r["context"] == "1M"]


def cell(R, model, work, load, band, arm):
    r = R[(model, work, load, band)]
    v = num(r[f"{COL[arm]}_pause_s"])
    if v is None:
        raise SystemExit(f"figdata: no {arm} pause for {model} {work} {load} {band}: {r[f'{COL[arm]}_pause_s']}")
    return v


def pause_cells(band):
    """{(model, work, load, arm): pause} for every configuration of the given band."""
    R = rows()
    out = {}
    for (model, work, load, b) in R:
        if b == band:
            for a in ORDER:
                out[(model, work, load, a)] = cell(R, model, work, load, band, a)
    return out


def breakdown(band="1M"):
    """{(model, work, load, arm): row} for the standard-stop rows of the pause breakdown."""
    out = {}
    for r in csv.DictReader(open(BREAK)):
        if r["context"] != band or r["case"] != "standard":
            continue
        key = (_key(r), next(k for k, v in WORK.items() if r["dataset"] == v), r["load"], r["arm"])
        assert key not in out, f"figdata: two breakdown rows for {key}"
        out[key] = r
    return out


def receipt(pair):
    """The key=value fields of a failure-free pair's receipt, which must be valid."""
    kv = dict(f.split("=", 1) for f in (NOFAULT / f"{pair}.receipt.txt").read_text().split())
    assert kv["pair"] == pair and kv["valid"] == "True", kv
    return kv
