"""fig_wins (page width): where Mendset wins at 1M, four measured panels. Every value is read from data/paper.
(a) Tokens recomputed after the failure, DeepSeek V4 Flash AgentX 1M high load, standard stop, all five methods
    (results/kept_lost.csv, tokens_recomputed).
(b) Failure during prefill: the failed GPU's long request TTFT, median over the 1M mixed-stop configurations of each
    model, V4 Flash (6) and Qwen3-30B (2) (results/main_table.csv, <method>_long_ttft_s), drawn at 0.1 s as printed.
(c) The survivors keep their partly prefilled requests, V4 Flash 1M mixed stop, medium and high load, AgentX and
    LongBench v2: the short streams' time from the failure to their 256th new token. Mendset from the follow-up build
    that keeps them (results/followup_table.csv), the other methods from results/main_table.csv
    (<method>_stop_to_256th_median_over_decoding_s).
(d) An idle session's next-turn TTFT after the failure, V4 Flash AgentX 1M high load, median and range of 4 idle
    sessions per draw (drills/next_turn.csv), drawn at 1 ms as printed, log axis. Ranges are drawn as whiskers.
"""
import csv
import sys
from statistics import median
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

V.house()
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

mpl.rcParams["hatch.linewidth"] = 0.6
STEM = "fig_wins"
SMALL = 8
LABEL = {"m": "Mendset", "b4f": "Host-memory reroute", "b4k": "File-tier reroute", "b4": "Reroute and recompute",
         "rb": "Reboot and restart"}
printed = []


def recomputed():
    """(a) tokens_recomputed by method, standard stop, V4 Flash AgentX 1M high load."""
    arm = {"Mendset": "m", "B4F": "b4f", "B4K": "b4k", "B4": "b4", "RB": "rb"}
    out = {}
    for r in csv.DictReader(open(D.KEPT)):
        if (r["model"].startswith(D.MODEL["fl"]) and r["dataset"] == "AgentX" and r["load"] == "high"
                and r["context"] == "1M" and r["case"] == "standard"):
            a = arm[r["arm"]]
            assert a not in out, f"fig_wins: two rows for {a}"
            out[a] = float(r["tokens_recomputed"])
    assert set(out) == set(D.ORDER), f"fig_wins: rows {sorted(out)}"
    return out


def long_ttft():
    """(b) median long-request TTFT (s) over the 1M mixed-stop configurations of each model, at 0.1 s as printed."""
    M = D.mixed_rows()
    return {k: {a: round(median(float(r[f"{D.COL[a]}_long_ttft_s"]) for r in M if r["model"].startswith(D.MODEL[k])), 1)
                for a in D.ORDER} for k in ("fl", "q30")}


def survivors(cfgs):
    """(c) stop to the 256th new token (s), V4 Flash 1M mixed stop. Mendset from the follow-up build that keeps the
    survivors' partly prefilled requests, the other methods from the main table."""
    fl = D.MODEL["fl"]
    M = [r for r in D.mixed_rows() if r["model"].startswith(fl)]
    F = [r for r in csv.DictReader(open(D.FOLLOWUP))
         if r["model"].startswith(fl) and r["context"] == "1M" and r["stop"] == "mixed"]
    out = {}
    for c in cfgs:
        (m,) = [r for r in M if (r["dataset"], r["load"]) == c]
        (f,) = [r for r in F if (r["dataset"], r["load"]) == c]
        out[c] = {a: float(m[f"{D.COL[a]}_stop_to_256th_median_over_decoding_s"]) for a in D.ORDER if a != "m"}
        out[c]["m"] = D.lead(f["Mendset_stop_to_256th_median_over_decoding_s"])
    return out


def next_turn(draw):
    """(d) next-turn TTFT (s) of the counted idle sessions of one draw: median, min, max, at 1 ms as printed."""
    v = [float(r["ttft_s"]) for r in csv.DictReader(open(D.NEXT_TURN)) if r["draw"] == draw and r["counted"] == "True"]
    return round(median(v), 3), round(min(v), 3), round(max(v), 3)


A = recomputed()
B = long_ttft()
C_CFG = [("AgentX", "medium"), ("AgentX", "high"), ("LongBench v2", "medium"), ("LongBench v2", "high")]
C = survivors(C_CFG)
# (d) the draws: Mendset keeping the idle session's prefix cache, the host-memory reroute, Mendset without it
DD = [(a, lab, *next_turn(d)) for a, lab, d in (("m", "Mendset\nkept", "d177"), ("b4f", "Host\nmemory\nreroute", "d178"),
                                                ("m_lost", "Mendset\nlost", "d176"))]


def bar(ax, x, v, a, w):
    m = D.METHODS[a]
    ax.bar(x, v, w, color=m["color"], hatch=m["hatch"], edgecolor=m.get("hatch_color", "black"), linewidth=0, zorder=3)
    ax.bar(x, v, w, fill=False, edgecolor="black", linewidth=0.5, zorder=4)


def grouped(ax, groups, vals, w=0.16):
    for g, key in enumerate(groups):
        for j, a in enumerate(D.ORDER):
            bar(ax, g + (j - 2) * w, vals[key][a], a, w)


fig, axs = plt.subplots(1, 4, figsize=(V.WIDTHS["page"], 1.8), gridspec_kw={"width_ratios": [0.95, 1.05, 1.8, 1.2]})
aa, ab, ac, ad = axs

# (a)
for j, a in enumerate(D.ORDER):
    v = A[a] / 1e6
    bar(aa, j, v, a, 0.72)
    p = A[D.ORDER[j - 1]] / 1e6
    if a in ("b4k", "rb"):   # one label centred over each pair, both values when the pair rounds differently
        t = f"{v:.2f}" if f"{p:.2f}" == f"{v:.2f}" else f"{p:.2f}/{v:.2f}"
        aa.text(j - 0.5, max(v, p) + 0.05, t, ha="center", va="bottom", fontsize=SMALL)
    printed.append(("a", LABEL[a], A[a]))
assert A["m"] == 0, f"fig_wins: Mendset recomputed {A['m']} tokens, the panel says 0"
aa.annotate("0, rebuilds\nfrom parity", xy=(0, 0.03), xytext=(-0.45, 1.55), ha="left", va="bottom", fontsize=SMALL,
            linespacing=1.0, arrowprops=dict(arrowstyle="-|>", lw=0.6, color="black", shrinkA=1, shrinkB=0, mutation_scale=6))
aa.set_xlim(-0.6, 4.6)
aa.set_ylim(0, 3.9)
aa.set_xticks([])
aa.set_ylabel("Tokens recomputed (M)")
aa.set_title("(a) Tokens recomputed", fontsize=V.TEXT_PT)

# (b)
grouped(ab, ("fl", "q30"), B)
for k in ("fl", "q30"):
    for a in D.ORDER:
        printed.append(("b", D.NAME[k], LABEL[a], B[k][a]))
ab.set_xticks([0, 1], ["V4\nFlash", "Qwen3-\n30B"])
ab.set_xlim(-0.5, 1.5)
ab.set_ylim(0, 700)
ab.set_ylabel("Long-request TTFT (s)")
ab.set_title("(b) Failure during prefill", fontsize=V.TEXT_PT)

# (c)
grouped(ac, C_CFG, C)
for c in C_CFG:
    for a in D.ORDER:
        printed.append(("c", *c, LABEL[a], C[c][a]))
ac.set_xticks(range(4), ["Medium", "High", "Medium", "High"])
for k, w in enumerate(("AgentX", "LongBench v2")):
    ac.annotate(w, (2 * k + 0.5, 0), xycoords=ac.get_xaxis_transform(), xytext=(0, -13), textcoords="offset points",
                ha="center", va="top", fontsize=SMALL)
ac.axvline(1.5, color="#888888", lw=0.6, zorder=1)
ac.set_xlim(-0.5, 3.5)
ac.set_ylim(0, 600)
ac.set_ylabel("Time to 256th token (s)")
ac.set_title("(c) Survivors keep partial prefills", fontsize=V.TEXT_PT)

# (d)
for j, (a, lab, v, lo, hi) in enumerate(DD):
    if a == "m_lost":   # Mendset without the prefix cache kept: open vermillion bar
        ad.bar(j, v, 0.62, color="#F4B78F", edgecolor="black", linewidth=0.5, zorder=3)   # light vermillion, no hatch
    else:
        bar(ad, j, v, a, 0.62)
    ad.errorbar(j, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor="black", elinewidth=0.6, capsize=1.5, zorder=5)
    ad.text(j, hi * 1.25, f"{v:.1f} s" if v < 100 else f"{v:.0f} s", ha="center", va="bottom", fontsize=SMALL)
    printed.append(("d", lab.replace("\n", " "), v, lo, hi))
assert min(d[3] for d in DD) >= 1, "fig_wins: a next-turn TTFT below the 1 s floor of panel (d) would be hidden"
ad.set_yscale("log")
ad.set_ylim(1, 3000)
ad.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1000"])
ad.minorticks_off()
ad.set_xlim(-0.5, 2.5)
ad.set_xticks(range(3), [d[1] for d in DD])
ad.tick_params(axis="x", labelsize=SMALL)
ad.set_ylabel("Next-turn TTFT (s)")
ad.set_title("(d) Next turn", fontsize=V.TEXT_PT)

for ax in axs:
    lo, hi = ax.get_ylim()
    if ax.dataLim.y1 > hi:   # a fresh value above the paper's axis top: grow the axis, never clip the bar
        ax.set_ylim(lo, ax.dataLim.y1 * (4 if ax.get_yscale() == "log" else 1.15))
    ax.grid(axis="y", color=V.COLORS["grid"], lw=0.6, zorder=0)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0, pad=2, labelsize=SMALL)
    ax.tick_params(axis="y", labelsize=SMALL)

handles = [Patch(facecolor=D.METHODS[a]["color"], hatch=D.METHODS[a]["hatch"], edgecolor=D.METHODS[a].get("hatch_color", "black"),
                 linewidth=0, label=LABEL[a]) for a in D.ORDER]
fig.legend(handles=handles, loc="upper center", ncol=5, frameon=False, fontsize=V.TEXT_PT, handlelength=1.3, handletextpad=0.35,
           columnspacing=1.1, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.1)
fig.subplots_adjust(left=0.06, right=0.995, top=0.80, bottom=0.2, wspace=0.42)

for p in printed:
    print("VALUE", *p)
V.save(fig, STEM, "page")
