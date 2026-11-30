#!/usr/bin/env python3
"""Recompute every value the paper prints from the shipped data in data/paper, and compare it with the printed text.

  python scripts/paper/values.py [--data DIR]
"""
import argparse, csv, json, math, os, re, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / "data" / "paper"

def rows(name, delimiter=","):
    with open(D / name, newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def js(name):
    with open(D / name) as f:
        return json.load(f)


def text(name):
    with open(D / name, errors="replace") as f:
        return f.read()


# ---------------------------------------------------------------- format rules
WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}


def f(n):                      # fixed decimals, correctly rounded
    return lambda x: "%.*f" % (n, x)


def i0(x):                     # nearest integer
    return "%d" % round(x)


def word(x):                   # a small count, written as a word
    assert x == int(x), x
    return WORDS[int(x)]


def comma(x):                  # an integer with thousands separators
    return "{:,}".format(int(x))


def kilo0(x):                  # thousands, no decimal, with K
    return "%dK" % round(x / 1000.0)


def kilo1(x):                  # thousands, one decimal, with K
    return "%.1fK" % (x / 1000.0)


def floor0(x):                 # an "at least" bound: the integer part
    return "%d" % math.floor(x)


def million_words(x):          # a token count in millions, as words
    return "%s million" % WORDS[round(x / 1e6)]


def rng(n):                    # a range "a to b"
    return lambda t: "%.*f to %.*f" % (n, t[0], n, t[1])


def rng_i0(t):
    return "%d to %d" % (round(t[0]), round(t[1]))


def same(x):                   # a version string, printed as it is
    return str(x)


V = {}


def value(key, printed, fmt):
    def deco(fn):
        V[key] = dict(fn=fn, printed=printed, fmt=fmt)
        return fn
    return deco


def one(values):               # every source must agree on a single value
    s = set(values)
    assert len(s) == 1, s
    return s.pop()


# ---------------------------------------------------------------- shared tables
def table_std():
    """Main table, 1M context, standard stop, keyed by (model, dataset, load)."""
    return {(r["model"], r["dataset"], r["load"]): r for r in rows("results/main_table.csv") if r["band"] == "1M" and r["stop"] == "standard"}


def breakdown_std():
    """Pause breakdown, 1M context, standard stop, keyed by (cell, arm)."""
    return {(r["cell_key"], r["arm"]): r for r in rows("results/pause_breakdown.csv") if r["context"] == "1M" and r["case"] == "standard"}


def stall():
    """Stall time of every (cell, arm): the pause minus that arm's own failure detection time."""
    T, P = table_std(), breakdown_std()
    return {k: float(T[(r["model"], r["dataset"], r["load"])][k[1] + "_pause_s"]) - float(r["detection_s"]) for k, r in P.items()}


def cells():
    return sorted({c for c, a in breakdown_std()})


FLC = lambda: [c for c in cells() if c.startswith("FL.")]
QC = lambda: [c for c in cells() if c.startswith("Q30.")]
FL_AX_H = ("DeepSeek-V4-Flash", "AgentX", "high")
FL_LB_H = ("DeepSeek-V4-Flash", "LongBench v2", "high")


def ratio(arm, cs=None):
    S = stall()
    return [S[(c, arm)] / S[(c, "Mendset")] for c in (cs if cs is not None else cells())]


# ---------------------------------------------------------------- abstract and introduction
@value("77.1", "6.6", f(1))
def v77_1(): return min(v for (c, a), v in stall().items() if a == "Mendset")


@value("77.2", "14.1", f(1))
def v77_2(): return max(v for (c, a), v in stall().items() if a == "Mendset")


@value("78.1", "31.8", f(1))
def v78_1(): return max(ratio("B4"))


@value("78.2", "2.2", f(1))
def v78_2(): return max(ratio("B4F"))


@value("115.1", "0.80", f(2))
def v115_1(): return float(table_std()[FL_AX_H]["Mendset_context_at_stop"]) / 1e6


@value("115.2", "four", word)
def v115_2(): return js("code/launch_settings.json")["flash_dp4ep4"]["tp"]


@value("115.3", "3.29", f(2))
def v115_3(): return float(table_std()[FL_AX_H]["B4_tokens_recomputed"]) / 1e6


def erlang_b(E, a):
    return (a ** E / math.factorial(E)) / sum(a ** j / math.factorial(j) for j in range(E + 1))


def sizing_10k():
    """The spare pool of a 10,000-GPU fleet at the paper's failure rate, sized for 99 percent coverage (Erlang B)."""
    r = [r for r in rows("sim/fleet.csv") if r["fleet_gpus_nominal"] == "10000" and r["layout"] == "standard" and r["rate"] == "paper"][0]
    I = js("sim/sizing_inputs.json")
    H = I["t_prep_h"] + I["p"] * I["t_replace_days"] * 24 + (1 - I["p"]) * I["t_reset_h"]
    M = int(r["fleet_gpus"])
    a = I["c"] * float(r["lam_gpu_day"]) / 24 * M * H
    E = next(E for E in range(1, 100) if 1 - erlang_b(E, a) >= I["coverage_target"])
    G = (M - int(r["spare_gpus"])) // int(r["live_instances"])
    return r, E, G, M, a


@value("132.1", "0.2", f(1))
def v132_1():
    r, E, G, M, a = sizing_10k()
    return 100.0 * E * G / M


@value("132.2", "10,000", comma)
def v132_2():
    s = {int(r["fleet_gpus_nominal"]) for r in rows("sim/fleet.csv")}
    assert 10000 in s
    return 10000


@value("132.3", "99", floor0)
def v132_3():
    r, E, G, M, a = sizing_10k()
    v = 100 * (1 - erlang_b(E, a))
    assert abs(v - 100 * float(r["sizing_coverage_paper"])) < 1e-6
    return v


# ---------------------------------------------------------------- design
@value("160.1", "31.8", f(1))
def v160_1(): return max(ratio("B4"))


@value("160.2", "2.2", f(1))
def v160_2(): return max(ratio("B4F"))


@value("160.3", "211.0", f(1))
def v160_3(): return stall()[("FL.AX.H", "B4")]


@value("160.4", "6.6", f(1))
def v160_4(): return stall()[("FL.AX.H", "Mendset")]


@value("171.1", "four", word)
def v171_1(): return js("code/launch_settings.json")["qwen_tp4"]["tp"]


@value("171.2", "four", word)
def v171_2(): return js("models/qwen3_30b_a3b_config.json")["num_key_value_heads"]


@value("186.1", "516", i0)
def v186_1(): return min(v for (c, a), v in stall().items() if a == "RB")


@value("186.2", "592", i0)
def v186_2(): return max(v for (c, a), v in stall().items() if a == "RB")


def spare_ready(draw):
    """Spare launch to parked: the last spare rank's PARKED time minus the node start, less the control-plane start and
    the wait the launcher keeps until the active instance is ready."""
    from datetime import datetime
    r = [r for r in rows("drills/spare_launch.csv") if r["draw"] == draw][0]
    ts = lambda s: datetime.strptime(s, "%Y-%m-%d %H:%M:%S")
    pk = max(ts(x) for x in r["spare_parked"].split(";"))
    return (pk - ts(r["node_start"])).total_seconds() - int(r["cp_port_up_s"]) - int(r["active_ready_wait_s"])


@value("188.1", "141", i0)
def v188_1(): return spare_ready("d117")      # Qwen3-30B, LongBench v2


@value("188.2", "241", i0)
def v188_2(): return spare_ready("d031")      # V4 Flash, AgentX, high load


@value("208.1", "three", word)
def v208_1(): return int(table_std()[FL_LB_H]["Mendset_sessions_at_stop"])


@value("208.2", "four", word)
def v208_2(): return int(table_std()[FL_AX_H]["Mendset_sessions_at_stop"])


@value("208.3", "five", word)
def v208_3():
    from collections import Counter
    C = Counter((r["cell"], r["draw_id"]) for r in rows("results/anchor_requests.csv") if r["kind"] == "anchor" and r["cell"].startswith("FL."))
    return one(C.values())


@value("210.1", "0.80", f(2))
def v210_1(): return float(table_std()[FL_AX_H]["Mendset_context_at_stop"]) / 1e6


@value("210.2", "0.88", f(2))
def v210_2(): return float(table_std()[FL_LB_H]["Mendset_context_at_stop"]) / 1e6


@value("210.3", "2.68", f(2))
def v210_3(): return float(table_std()[FL_LB_H]["B4_tokens_recomputed"]) / 1e6


@value("210.4", "3.29", f(2))
def v210_4(): return float(table_std()[FL_AX_H]["B4_tokens_recomputed"]) / 1e6


def ff_bytes():
    return [r for r in rows("results/failure_bytes.csv") if r["arm"] == "B4F" and r["case"] == "standard" and r["quantity"] == "ff_bytes_before_stop"]


@value("215.1", "6.2", f(1))
def v215_1(): return min(float(r["value_min"]) for r in ff_bytes()) / 1e9


@value("215.2", "79.3", f(1))
def v215_2(): return max(float(r["value_max"]) for r in ff_bytes()) / 1e9


@value("219.1", "four", word)
def v219_1(): return js("models/qwen3_30b_a3b_config.json")["num_key_value_heads"]


@value("249.1", "seven", word)
def v249_1():
    with open(D / "results/pause_breakdown.csv", newline="") as fh:
        h = next(csv.reader(fh))
    return len(["detection_s"] + [c for c in h if c.startswith("phase_") and c.endswith("_s")])


# The code constants the paper prints, as they appear in the shipped code: (part of the file name, pattern). A patch
# line may start with "+", and a line of a patch counts under the name of the file the patch changes.
CODE = {
    "node_watcher.py": ("node_watcher", r'[A-Z_]*FAST_DEATH_POLL_S", "[0-9.]+"'),
    "control_plane.py": ("control_plane", r"^\+?(BEAT_SECONDS = [0-9.]+)"),
    "mixed_stall.py": ("mixed_stall", r"t256 = .*x\[0\] >= n0 \+ \d+"),
    "draw_driver.sh": ("", r"'W1': \[[0-9, ]+\]"),
}
NOTES = {}


def code_files():
    """Code files of the repository, without hidden folders, the data and this folder."""
    skip = {ROOT / "data", ROOT / "scripts" / "paper"}
    for dp, dn, fn in os.walk(ROOT):
        dn[:] = sorted(d for d in dn if not d.startswith(".") and d != "__pycache__" and Path(dp, d) not in skip)
        for n in sorted(fn):
            if n.endswith((".py", ".sh", ".patch", ".diff")):
                yield Path(dp, n)


_found = None


def scan_code():
    global _found
    if _found is None:
        _found = {k: [] for k in CODE}
        for p in code_files():
            try:
                lines = p.read_text(errors="replace").split("\n")
            except OSError:
                continue
            target = p.name
            for n, line in enumerate(lines, 1):
                if p.suffix in (".patch", ".diff") and line.startswith("+++ "):
                    target = line[4:].strip()
                    continue
                if line.startswith("-"):
                    continue
                for k, (part, rx) in CODE.items():
                    m = part in target and re.search(rx, line)
                    if m:
                        _found[k].append((m.group(m.lastindex or 0), "%s:%d" % (p.relative_to(ROOT), n)))
    return _found


def fragment(name):
    """The text that holds a code constant: from the shipped code when it is there (every copy must agree), else from
    code/code_fragments.csv."""
    csv_text = [r["fragment"] for r in rows("code/code_fragments.csv") if r["file"] == name][0]
    hits = scan_code()[name]
    if not hits:
        NOTES[name] = "not found in the shipped code, read from data/paper/code/code_fragments.csv"
        return csv_text
    texts = {t for t, w in hits}
    assert len(texts) == 1, "%s: the shipped copies differ: %s" % (name, sorted(texts))
    t = texts.pop()
    more = " and %d more copies, all equal" % (len(hits) - 1) if len(hits) > 1 else ""
    NOTES[name] = "read from %s%s%s" % (hits[0][1], more, "" if t in csv_text else " (differs from code_fragments.csv)")
    return t


@value("252.1", "50", i0)
def v252_1(): return float(re.search(r'FAST_DEATH_POLL_S", "([0-9.]+)"', fragment("node_watcher.py")).group(1)) * 1000


@value("252.2", "0.5", f(1))
def v252_2(): return float(re.search(r"^BEAT_SECONDS = ([0-9.]+)", fragment("control_plane.py")).group(1))


@value("272.1", "two", word)
def v272_1(): return max(int(r["prepares_undone"]) for r in rows("drills/rollback_events.csv"))


# ---------------------------------------------------------------- implementation and evaluation setup
def pro_first():
    return [r for r in rows("drills/pro_anyrank_runs.csv") if r["model"] == "Pro" and r["first_campaign"] == "True"]


@value("331.1", "3", i0)
def v331_1(): return sum(1 for r in pro_first() if r["nccl_init_fail"] == "True")


@value("331.2", "17", i0)
def v331_2(): return len(pro_first())


def mb(pattern):
    return [float(r["median"]) for r in rows("results/microbench.csv") if re.fullmatch(pattern, r["quantity"])]


@value("334.1", "0.25", f(2))
def v334_1(): return min(mb(r"comm_build_(8|12|16|24)rank_\dnode_s"))


@value("334.2", "0.27", f(2))
def v334_2(): return max(mb(r"comm_build_(8|12|16|24)rank_\dnode_s"))


@value("335.1", "3.1", f(1))
def v335_1(): return min(mb(r"comm_build_world(8|12|16|24)_first_init_s"))


@value("335.2", "6.9", f(1))
def v335_2(): return max(mb(r"comm_build_world(8|12|16|24)_first_init_s"))


def setting(cfg, pattern):
    return re.findall(pattern, " ".join(js("code/launch_settings.json")[cfg]["tokens"]))


@value("340.1", "five", word)
def v340_1(): return one(len(setting(c, r"GHOSTSERVE_DSV4_RECAPTURE_BS=([0-9,]+)")[0].split(",")) for c in ("flash_dp4ep4", "qwen_tp4"))


@value("340.2", "four", word)
def v340_2():
    s = {re.search(r"pending \[([0-9, ]+)\]", r["recapture_mode"]).group(1) for r in rows("results/pause_breakdown.csv")
         if r["arm"] == "Mendset" and r["model"].startswith("DeepSeek")}
    return len(one(s).split(","))


@value("340.3", "1.7", f(1))
def v340_3():
    return st.median(float(r["later_max_gap_s"]) for r in rows("results/pause_breakdown.csv")
                     if r["arm"] == "Mendset" and r["case"] == "standard" and r["context"] == "1M" and r["model"].startswith("DeepSeek"))


@value("356.1", "32", i0)
def v356_1(): return int(setting("flash_dp4ep4", r"GHOSTSERVE_DSV4_PARITY_CHUNK=(\d+)")[0])


@value("356.2", "128", i0)
def v356_2(): return int(setting("qwen_tp4", r"GHOSTSERVE_DSV4_PARITY_CHUNK=(\d+)")[0])


def fail_bytes(model):
    return [float(r["value_median"]) for r in rows("results/failure_bytes.csv")
            if r["arm"] == "Mendset" and r["quantity"] == "failure_bytes" and r["case"] == "standard" and r["model"] == model][0] / 1e9


@value("364.1", "31.1", f(1))
def v364_1(): return fail_bytes("DeepSeek-V4-Flash")


@value("364.2", "103.1", f(1))
def v364_2(): return fail_bytes("Qwen3-30B-A3B-Instruct-2507")


def exchange_rates():
    s = text("drills/mirror_mem.out")
    return [int(b) / float(t) / 1e9 for b, t in re.findall(r"measured exchange into the spare: (\d+) = [0-9.]+ GiB in ([0-9.]+) s", s)]


@value("365.1", "19.9", f(1))
def v365_1(): return min(exchange_rates())


@value("365.2", "21.4", f(1))
def v365_2(): return max(exchange_rates())


def sendrecv():
    v = mb(r"sendrecv_bw_2rank_xnode")
    v.append(float(re.search(r"sendrecv_bw_2rank_xnode \| 1024 MiB \| ([0-9.]+) GB/s", text("results/bw_probe_two_nodes.txt")).group(1)))
    return v


@value("365.3", "23.3", f(1))
def v365_3(): return min(sendrecv())


@value("365.4", "23.6", f(1))
def v365_4(): return max(sendrecv())


@value("380.1", "4", i0)
def v380_1(): return one(js("code/launch_settings.json")[c]["tp"] for c in ("flash_dp4ep4", "qwen_tp4"))


def mirror_ratio():
    s = text("drills/mirror_mem.out")
    x = [float(a) for a in re.findall(r"XOR parity host bytes on the active node: .* = ([0-9.]+) GiB", s)]
    m = [float(a) for a in re.findall(r"host mirror \(4 rank banks, each double buffered\): .* = ([0-9.]+) GiB", s)]
    return [b / a for a, b in zip(x, m)]


@value("380.2", "1.6", f(1))
def v380_2(): return min(mirror_ratio())


@value("380.3", "2.1", f(1))
def v380_3(): return max(mirror_ratio())


def code_lines(runtime, q):
    return int([r["lines"] for r in rows("code/code_size.csv") if r["runtime"] == runtime and r["quantity"] == q][0])


@value("425.1", "13K", kilo0)
def v425_1():
    a, b = code_lines("flash", "useful"), code_lines("qwen", "useful")
    assert kilo0(a) == kilo0(b)          # both runtimes print the same rounded size
    return a


@value("425.2", "1.2K", kilo1)
def v425_2():
    run = {"control_plane.py", "weight_evict.py", "events.py", "types.py", "__init__.py", "topo.py", "fast_death.py", "decider.py"}
    return sum(int(r["add_code"]) for r in rows("code/control_plane_lines.csv") if r["file"] in run)


@value("427.1", "2.30.4", same)
def v427_1(): return one(r["nccl_version"] for r in rows("results/setup.csv")).split("+cuda")[0]


@value("427.2", "12.9", same)
def v427_2(): return one(r["nccl_version"] for r in rows("results/setup.csv")).split("+cuda")[1]


def fact(name):
    return [r for r in rows("drills/server_facts.csv") if r["fact"] == name]


@value("427.3", "1.18.0", same)
def v427_3():
    v = fact("aws_ofi_nccl_version")[0]["value"]
    assert setting("flash_dp4ep4", r"aws-ofi-nccl-([0-9.]+)-")[0] == v
    return v


@value("436.1", "8", i0)
def v436_1():
    c = js("code/runtime_defaults.json")["qwen"]["cpu_set"]
    assert len(json.loads(fact("publish_cores")[0]["value"])) == len(c)
    return len(c)


@value("436.2", "16", i0)
def v436_2():
    v = js("code/runtime_defaults.json")["flash"]["min_publish_cpus"]
    assert int(fact("min_publish_cpus")[0]["value"]) == v
    return v


@value("437.1", "64", i0)
def v437_1():
    d = js("code/runtime_defaults.json")
    return one([d["flash"]["tile_bytes"] >> 20, d["qwen"]["tile_bytes"] >> 20])


def gpu_sentence():
    return one(r["gpu"] for r in rows("results/setup.csv"))


@value("445.1", "96", i0)
def v445_1(): return int(re.search(r"(\d+) GB HBM", gpu_sentence()).group(1))


@value("445.2", "120", i0)
def v445_2(): return int(re.search(r"(\d+) GB LPDDR", gpu_sentence()).group(1))


def card():
    return text("models/model_card_lines.txt")


@value("448.1", "284", i0)
def v448_1(): return int(re.search(r"\| DeepSeek-V4-Flash \| (\d+)B \| (\d+)B \|", card()).group(1))


@value("448.2", "13", i0)
def v448_2(): return int(re.search(r"\| DeepSeek-V4-Flash \| (\d+)B \| (\d+)B \|", card()).group(2))


@value("448.3", "30.5", f(1))
def v448_3(): return float(re.search(r"Number of Parameters: ([0-9.]+)B in total and ([0-9.]+)B activated", card()).group(1))


@value("448.4", "3.3", f(1))
def v448_4(): return float(re.search(r"Number of Parameters: ([0-9.]+)B in total and ([0-9.]+)B activated", card()).group(2))


@value("448.5", "one million", million_words)
def v448_5():
    d = js("models/qwen3_30b_a3b_yarn1m_config.json")
    assert d["rope_scaling"]["rope_type"] == "yarn"
    return d["max_position_embeddings"]


@value("449.1", "2,048", comma)
def v449_1(): return int(one(r["chunked_prefill_size"] for r in rows("results/setup.csv") if r["model_code"] == "FL"))


@value("449.2", "8,192", comma)
def v449_2():
    s = setting("qwen_tp4", r"--chunked-prefill-size (\d+)")
    assert {r["chunked_prefill_size"] for r in rows("results/setup.csv") if r["model_code"] == "Q30"} == set(s)
    return int(one(s))


def contexts_all_arms():
    v = []
    for r in rows("results/main_table.csv"):
        if r["band"] != "1M" or not r["Mendset_stop"].startswith("the standard"):
            continue
        for a in ("Mendset", "B4F", "B4K", "B4", "RB"):
            v += [float(x) for x in r[a + "_context_at_stop"].split(" and ")]
    return v


@value("452.1", "0.79", f(2))
def v452_1(): return min(contexts_all_arms()) / 1e6


@value("452.2", "0.88", f(2))
def v452_2(): return max(contexts_all_arms()) / 1e6


@value("452.3", "five", word)
def v452_3():
    w = json.loads(re.search(r"'W1': (\[[0-9, ]+\])", fragment("draw_driver.sh")).group(1))
    assert {r["value"] for r in fact("shape")} == {"W1"}
    n = {(r["dataset"], r["load"]): int(r["n_decoding_requests"]) for r in rows("results/stall_spread.csv")
         if r["arm"] == "Mendset" and r["context"] == "1M" and r["case"] == "standard" and r["model"].startswith("DeepSeek")}
    s = {(r["dataset"], r["load"]): int(r["Mendset_sessions_at_stop"]) for r in rows("results/main_table.csv")
         if r["band"] == "1M" and r["Mendset_stop"].startswith("the standard") and r["model"].startswith("DeepSeek")}
    assert one(n[k] - s[k] for k in n) == len(w)
    return len(w)


# ---------------------------------------------------------------- evaluation
def n256():
    return int(re.search(r"n0 \+ (\d+)", fragment("mixed_stall.py")).group(1))


@value("466.1", "256", i0)
def v466_1(): return n256()


def detect_gap():
    P = breakdown_std()
    return [float(P[(c, a)]["detection_s"]) - float(P[(c, "Mendset")]["detection_s"]) for c in cells() for a in ("B4F", "B4K", "B4", "RB")]


@value("466.2", "0.7", f(1))
def v466_2(): return min(detect_gap())


@value("466.3", "2.2", f(1))
def v466_3(): return max(detect_gap())


@value("486.1", "five", word)
def v486_1(): return len({a for c, a in breakdown_std()})


@value("486.2", "eight", word)
def v486_2(): return len(cells())


def mstall(cs):
    S = stall()
    return [S[(c, "Mendset")] for c in cs]


@value("487.1", "6.6 to 7.2", rng(1))
def v487_1(): v = mstall(FLC()); return (min(v), max(v))


@value("487.2", "12.6 to 14.1", rng(1))
def v487_2(): v = mstall(QC()); return (min(v), max(v))


@value("487.3", "3.3", f(1))
def v487_3():
    b = {r["model_code"]: float(r["value"]) for r in rows("results/cost.csv") if r["quantity"] == "protected_kv_bytes_per_token_per_rank"}
    return b["Q30"] / b["FL"]


def phase(name, cs):
    P = breakdown_std()
    return [float(P[(c, "Mendset")][name]) for c in cs]


@value("487.4", "2.2", f(1))
def v487_4(): return min(phase("phase_rebuild_s", FLC()))


@value("487.5", "3.0", f(1))
def v487_5(): return max(phase("phase_rebuild_s", FLC()))


@value("487.6", "6.7", f(1))
def v487_6(): return min(phase("phase_rebuild_s", QC()))


@value("487.7", "8.2", f(1))
def v487_7(): return max(phase("phase_rebuild_s", QC()))


@value("487.8", "2.0", f(1))
def v487_8(): return min(phase("phase_recapture_s", cells()))


@value("487.9", "2.8", f(1))
def v487_9(): return max(phase("phase_recapture_s", cells()))


@value("487.10", "9.9", f(1))
def v487_10(): return stall()[("FL.AX.L", "B4F")]


@value("487.11", "14.4", f(1))
def v487_11(): return stall()[("FL.AX.H", "B4F")]


@value("488.1", "15.9", f(1))
def v488_1(): return min(ratio("B4"))


@value("488.2", "31.8", f(1))
def v488_2(): return max(ratio("B4"))


@value("488.3", "38.5", f(1))
def v488_3(): return min(ratio("RB"))


@value("488.4", "86.7", f(1))
def v488_4(): return max(ratio("RB"))


def b4k_cells():
    return [c for c in cells() if c != "FL.LB.H"]


@value("488.5", "3.4", f(1))
def v488_5(): return min(ratio("B4K", b4k_cells()))


@value("488.6", "5.8", f(1))
def v488_6(): return max(ratio("B4K", b4k_cells()))


@value("488.7", "26.2", f(1))
def v488_7(): return ratio("B4K", ["FL.LB.H"])[0]


def b4f_slower():
    S = stall()
    return [c for c in cells() if S[(c, "B4F")] > S[(c, "Mendset")]]


@value("489.1", "1.4", f(1))
def v489_1(): return min(ratio("B4F", b4f_slower()))


@value("489.2", "2.2", f(1))
def v489_2(): return max(ratio("B4F", b4f_slower()))


@value("489.3", "seven", word)
def v489_3(): return len(b4f_slower())


@value("489.4", "eight", word)
def v489_4(): return len(cells())


@value("489.5", "1.8", f(1))
def v489_5(): return float(breakdown_std()[("FL.LB.L", "B4F")]["tier_read_s"])


@value("489.6", "2.2", f(1))
def v489_6():
    r = breakdown_std()[("FL.LB.L", "B4F")]
    return float(r["first_token_s"]) - float(r["tier_read_s"])


@value("489.7", "4.0", f(1))
def v489_7(): return stall()[("FL.LB.L", "B4F")]


@value("489.8", "7.2", f(1))
def v489_8(): return stall()[("FL.LB.L", "Mendset")]


def kept_lost(arm):
    k = {r["arm"]: r for r in rows("results/kept_lost.csv") if r["model"] == "DeepSeek-V4-Flash" and r["dataset"] == "AgentX"
         and r["load"] == "high" and r["context"] == "1M" and r["case"] == "standard"}
    return int(k[arm]["tokens_recomputed"]) / 1e6


@value("490.1", "0.14", f(2))
def v490_1(): return kept_lost("B4F")


@value("490.2", "3.29", f(2))
def v490_2(): return kept_lost("B4")


@value("493.1", "30", i0)
def v493_1():
    n = [r["draw_id"] for f_ in ("results/correctness_main.csv", "results/correctness_followup.csv") for r in rows(f_)
         if r["kind"] == "mendset digest gate" and r["status"] == "counted" and r["verdict"] == "RECOVERED"
         and r["gate_records_passed"] == r["gate_records_total"] and r["gate_ranks_passed"] == r["gate_ranks_total"] == "4"]
    assert len(n) == len(set(n))
    return len(n)


@value("493.2", "5", i0)
def v493_2():
    return len([r for r in rows("results/planted_controls.csv") if r["candidate"].startswith("C1") and r["cell"] == "control"
                and not r["model"].startswith("gpt-oss")])


def tpot_rise(prefix):
    return [100 * (float(r["after_tpot_p50_s"]) / float(r["before_tpot_p50_s"]) - 1) for r in rows("results/service.csv")
            if r["arm"] == "Mendset" and r["context"] == "1M" and r["case"] == "standard" and r["cell_key"].startswith(prefix)]


@value("496.1", "13 to 57", rng_i0)
def v496_1(): v = tpot_rise("FL"); return (min(v), max(v))


@value("496.2", "25", i0)
def v496_2(): return one(round(x, 6) for x in tpot_rise("Q30"))


def long_prefill_committed():
    return [int(r["committed_at_stop"]) for r in rows("results/mixed_requests.csv") if r["context"] == "1M" and r["arm"] != "Mendset"
            and r["long"] == "True" and r["phase_at_stop"] == "prefill" and r["committed_at_stop"].isdigit()]


@value("502.1", "0.39", f(2))
def v502_1(): return min(long_prefill_committed()) / 1e6


@value("502.2", "0.58", f(2))
def v502_2(): return max(long_prefill_committed()) / 1e6


def mixed():
    return [r for r in rows("results/main_table.csv") if r["stop"] == "mixed" and r["context"] == "1M"]


def long_ttft(model, arm):
    return st.median(float(r[arm + "_long_ttft_s"]) for r in mixed() if r["model"].startswith(model))


def s256(arm):
    return [float(r[arm + "_stop_to_256th_median_over_decoding_s"]) for r in mixed() if r["model"].startswith("DeepSeek") and r["load"] in ("medium", "high")]


@value("503.1", "200.8", f(1))
def v503_1(): return long_ttft("DeepSeek", "Mendset")


@value("503.2", "232.9", f(1))
def v503_2(): return long_ttft("Qwen", "Mendset")


@value("503.3", "244.2", f(1))
def v503_3(): return min(long_ttft(m, a) for m in ("DeepSeek", "Qwen") for a in ("B4F", "B4K", "B4"))


@value("503.4", "319.0", f(1))
def v503_4(): return max(long_ttft(m, a) for m in ("DeepSeek", "Qwen") for a in ("B4F", "B4K", "B4"))


@value("504.1", "256", i0)
def v504_1(): return n256()


@value("504.2", "239", i0)
def v504_2(): return min(s256("Mendset"))


@value("504.3", "344", i0)
def v504_3(): return max(s256("Mendset"))


@value("504.4", "156", i0)
def v504_4(): return min(x for a in ("B4F", "B4K", "B4") for x in s256(a))


@value("504.5", "209", i0)
def v504_5(): return max(x for a in ("B4F", "B4K", "B4") for x in s256(a))


def survivor_build():
    """Follow-up table, mixed stop, 1M context, the build that keeps the survivors' requests (build_C)."""
    return [r for r in rows("results/followup_table.csv") if r["context"] == "1M" and r["stop"] == "mixed" and r["Mendset_build"] == "build_C"]


num = lambda s: float(s.split()[0])


@value("507.1", "0.47", f(2))
def v507_1(): return min(num(r["Mendset_survivor_tokens_kept"]) for r in survivor_build() if r["load"] in ("medium", "high")) / 1e6


@value("507.2", "1.42", f(2))
def v507_2(): return max(num(r["Mendset_survivor_tokens_kept"]) for r in survivor_build() if r["load"] in ("medium", "high")) / 1e6


@value("507.3", "256", i0)
def v507_3(): return n256()


@value("507.4", "110", i0)
def v507_4(): return min(num(r["Mendset_stop_to_256th_median_over_decoding_s"]) for r in survivor_build())


@value("507.5", "162", i0)
def v507_5(): return max(num(r["Mendset_stop_to_256th_median_over_decoding_s"]) for r in survivor_build())


def fcost(pair, q):
    return [float(r["value"]) for r in rows("results/followup_cost.csv") if r["pair"] == pair and r["quantity"] == q][0]


def nf(pair, key="ratios_m_over_c0"):
    return js("nofault/%s.json" % pair)[key]["output_tok_per_s"]


@value("507.6", "8.2", f(1))
def v507_6(): return 100 * (1 - fcost("pair10", "output_tok_per_s_ratio"))


@value("507.7", "8.5", f(1))
def v507_7(): return 100 * (1 - fcost("pair13", "output_tok_per_s_ratio"))


def next_turn(draw):
    return st.median(float(r["ttft_s"]) for r in rows("drills/next_turn.csv") if r["draw"] == draw and r["counted"] == "True")


@value("510.1", "2.3", f(1))
def v510_1(): return next_turn("d177")


@value("510.2", "317", i0)
def v510_2(): return next_turn("d176")


@value("510.3", "4.4", f(1))
def v510_3(): return next_turn("d178")


@value("510.4", "10.6", f(1))
def v510_4(): return 100 * (1 - fcost("pair12", "output_tok_per_s_ratio"))


@value("510.5", "17.8", f(1))
def v510_5(): return 100 * (1 - st.median(fcost(p, "output_tok_per_s_ratio") for p in ("pair14", "pair15", "pair16", "pair17", "pair18")))


def grid_stall():
    return [float(r["pause_s"]) - float(r["detect_s"]) for r in rows("results/followup_grid.csv")
            if r["arm"] == "M-C keep prefix on" and r["context"] == "1M" and r["model"] == "DeepSeek-V4-Flash"]


@value("510.6", "7.8", f(1))
def v510_6(): return min(grid_stall())


@value("510.7", "11.1", f(1))
def v510_7(): return max(grid_stall())


def flash_overheads():
    return [100 * (1 - fcost("pair10", "output_tok_per_s_ratio")), 100 * (1 - nf("pair06")), 100 * (1 - nf("pair05"))]


@value("521.1", "20.1", f(1))
def v521_1(): return 100 * (1 - nf("pair06"))


@value("521.2", "11.1", f(1))
def v521_2(): return 100 * (1 - nf("pair08"))


@value("521.3", "8.2", f(1))
def v521_3(): return min(flash_overheads())


@value("521.4", "20.4", f(1))
def v521_4(): return max(flash_overheads())


@value("521.5", "24.8", f(1))
def v521_5(): return 100 * (fcost("pair10", "ttft_p50_ratio") - 1)


@value("521.6", "23.2", f(1))
def v521_6(): return 100 * (1 - nf("pair07"))


@value("522.1", "4.6", f(1))
def v522_1(): return 100 * (1 - nf("pair09"))


@value("522.2", "6.8", f(1))
def v522_2(): return 100 * (1 - nf("pair08") / nf("pair09"))


def host_mem(model_code):
    return max(float(r["value"]) for r in rows("results/followup_cost.csv")
               if r["model_code"] == model_code and r["quantity"] == "host_mem_used_delta_bytes_per_node_measured") / 2 ** 30


@value("523.1", "132", i0)
def v523_1(): return host_mem("FL")


@value("523.2", "146", i0)
def v523_2(): return host_mem("Q30")


@value("523.3", "447", i0)
def v523_3(): return 4 * int(re.search(r"(\d+) GB LPDDR", rows("results/setup.csv")[0]["gpu"]).group(1)) * 1e9 / 2 ** 30


@value("523.4", "1.2", f(1))
def v523_4():
    r = [nf("pair23"), nf("pair21", "ratios_b4f_over_vanilla"), nf("pair20"), nf("pair22", "ratios_b4f_over_vanilla")]
    return max(100 * (1 - x) for x in r)


@value("523.5", "0.3", f(1))
def v523_5(): return 100 * (1 - nf("pair21", "ratios_b4f_over_vanilla"))


def sim():
    return js("sim/sizing_model.json")


@value("533.1", "1.2", f(1))
def v533_1(): return sim()["paper"]["c"]


@value("533.2", "7.89", f(2))
def v533_2():
    P = sim()["paper"]
    return P["t_prep_h"] + P["p"] * P["t_replace_h"] + (1 - P["p"]) * P["t_reset_h"]


def lam(key):
    return [r["lam"] for r in sim()["rates"] if r["key"] == key][0]


@value("534.1", "0.10", f(2))
def v534_1(): return lam("paper") * 365


@value("534.2", "0.11", f(2))
def v534_2(): return lam("rsc2") * 365


@value("534.3", "0.30", f(2))
def v534_3(): return lam("rsc1") * 365


@value("535.1", "99", i0)
def v535_1(): return 100 * js("sim/sizing_inputs.json")["coverage_target"]


def fleet_listed(F):
    assert F in js("sim/fleet_sizing.json")["fleets"]
    return F


@value("535.2", "1,000", comma)
def v535_2(): return fleet_listed(1000)


@value("535.3", "10,000", comma)
def v535_3(): return fleet_listed(10000)


@value("535.4", "100,000", comma)
def v535_4(): return fleet_listed(100000)


def erlang_b_rec(E, a):
    b = 1.0
    for k in range(1, E + 1):
        b = a * b / (k + a * b)
    return b


def fleet_row(F, k):
    return [x for x in js("sim/fleet_sizing.json")["sizing"] if x["layout"] == "standard" and x["fleet_gpus_nominal"] == F][0][k]


def units(F):
    P, RT = sim()["paper"], {r["key"]: r["lam"] for r in sim()["rates"]}
    a = P["c"] * RT["paper"] / 24 * F * P["H_h"]
    return next(u for u in range(1, F // 4) if 1 - erlang_b_rec(u, a) >= 0.99)


def spares(F):
    v = 4 * units(F)
    assert v == fleet_row(F, "spare_gpus")
    return v


def coverage_highest(F):
    P, RT = sim()["paper"], {r["key"]: r["lam"] for r in sim()["rates"]}
    v = 100 * (1 - erlang_b_rec(units(F), P["c"] * RT["rsc1"] / 24 * F * P["H_h"]))
    assert abs(v - 100 * fleet_row(F, "coverage_highest")) < 1e-9
    return v


@value("535.5", "8", i0)
def v535_5(): return spares(1000)


@value("535.6", "20", i0)
def v535_6(): return spares(10000)


@value("535.7", "76", i0)
def v535_7(): return spares(100000)


@value("535.8", "96.3", f(1))
def v535_8(): return coverage_highest(1000)


@value("535.9", "87.2", f(1))
def v535_9(): return coverage_highest(10000)


@value("535.10", "55.8", f(1))
def v535_10(): return coverage_highest(100000)


# ---------------------------------------------------------------- discussion and conclusion
@value("576.1", "14.1", f(1))
def v576_1(): return max(v for (c, a), v in stall().items() if a == "Mendset")


@value("576.2", "27.8", f(1))
def v576_2(): return max(v for (c, a), v in stall().items() if a == "B4F")


@value("576.3", "235.3", f(1))
def v576_3(): return max(v for (c, a), v in stall().items() if a == "B4")


def all_overheads():
    return [100 * (1 - x) for x in [fcost("pair10", "output_tok_per_s_ratio"), nf("pair05"), nf("pair06"), nf("pair07"), nf("pair08")]]


@value("577.1", "8", i0)
def v577_1(): return min(all_overheads())


@value("577.2", "23", i0)
def v577_2(): return max(all_overheads())


@value("577.3", "6.8", f(1))
def v577_3(): return 100 * (1 - nf("pair08") / nf("pair09"))


def nvl72_rise(model):
    """The TPOT rise after a failure, projected to an NVL72 fabric: scaled by the measured cross-node send/recv bandwidth
    over the published NVL72 bandwidth."""
    fac = st.median(x * 1e9 for x in mb(r"sendrecv_bw_2rank_xnode")) / (js("sim/literature_inputs.json")["nvl72_GBps"] * 1e9)
    return [100 * (fac * (float(r["after_tpot_p50_s"]) / float(r["before_tpot_p50_s"]) - 1)) for r in rows("results/service.csv")
            if r["context"] == "1M" and r["case"] == "standard" and r["arm"] == "Mendset" and r["model"].startswith(model)]


@value("581.1", "0.35", f(2))
def v581_1(): return min(nvl72_rise("DeepSeek"))


@value("581.2", "1.49", f(2))
def v581_2(): return max(nvl72_rise("DeepSeek"))


@value("581.3", "0.65", f(2))
def v581_3(): return max(nvl72_rise("Qwen"))


@value("592.1", "31.8", f(1))
def v592_1(): return max(ratio("B4"))


@value("592.2", "2.2", f(1))
def v592_2(): return max(ratio("B4F"))


@value("592.3", "8", i0)
def v592_3(): return min(all_overheads())


@value("592.4", "23", i0)
def v592_4(): return max(all_overheads())


# ---------------------------------------------------------------- main
def main():
    global D
    ap = argparse.ArgumentParser(description="Recompute every value the paper prints from the shipped data.")
    ap.add_argument("--data", default=str(D), help="the data folder (default: data/paper of this repository)")
    D = Path(ap.parse_args().data).resolve()
    bad = 0
    print("%-7s %-14s %-14s %-24s %s" % ("key", "printed", "recomputed", "raw", "match"))
    for k in sorted(V, key=lambda s: tuple(int(x) for x in s.split("."))):
        e = V[k]
        try:
            raw = e["fn"](); got = e["fmt"](raw); err = ""
        except Exception as ex:  # a failed recompute is a mismatch, never a skip
            raw, got, err = None, None, " error: %s: %s" % (type(ex).__name__, ex)
        ok = got == e["printed"]
        bad += not ok
        rs = ("(%s)" % ", ".join("%.6g" % x for x in raw)) if isinstance(raw, tuple) else ("%.6g" % raw if isinstance(raw, (int, float)) else str(raw))
        print("%-7s %-14s %-14s %-24s %s%s" % (k, e["printed"], got, rs, "yes" if ok else "NO", err))
    for name, note in sorted(NOTES.items()):
        print("code constant %s: %s" % (name, note))
    print("values %d, matched %d, mismatched %d" % (len(V), len(V) - bad, bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
