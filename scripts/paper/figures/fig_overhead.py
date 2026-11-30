"""fig_overhead (column): failure-free cost of protection at 1M against SGLang without Mendset, in percent, both
models in one panel: the drop in output throughput and the rise in median TTFT, one group of two bars per
configuration (V4 Flash AgentX at medium load, Qwen3-30B AgentX). Every bar is a cost, taller is worse.
Values from the failure-free pair receipts (data/paper/nofault/<pair>.receipt.txt: output_ratio, ttft_p50_ratio),
percent = 100 (1 - ratio) for throughput and 100 (ratio - 1) for TTFT, one decimal.
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

V.house()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

def pct(m, r):
    """Protected over unprotected ratio to percent cost: throughput drop 100 (1 - r), TTFT rise 100 (r - 1)."""
    return round(100 * ((1 - r) if m == "out" else (r - 1)), 1), r


OUT = ("out", "output_ratio")
TTFT = ("ttft", "ttft_p50_ratio")
# (model, group label, pair): V4 Flash AgentX at medium load, labelled AgentX (the caption says medium load), and
# Qwen3-30B AgentX, then {metric: (percent, ratio)}
GROUPS = [("fl", "V4 Flash\nAgentX", "pair06"), ("q30", "Qwen3-30B\nAgentX", "pair08")]
GROUPS = [(mo, lab, {m: pct(m, float(D.receipt(p)[k])) for m, k in (OUT, TTFT)}) for mo, lab, p in GROUPS]
VALS = [v[0] for g in GROUPS for v in g[2].values()]

METRICS = (("out", "Output throughput drop"), ("ttft", "Median TTFT rise"))
TINT = {"out": V.COLORS["ours"], "ttft": "#F4B78F"}   # Mendset vermillion and its light tint, both are costs of Mendset
W, GAP, MGAP = 0.84, 0.4, 0.2   # horizontal bars: names on one line (vertical "LongBench" overran its group)
# The x axis runs over multiples of 5, from 0 to at least 25 (the paper's axis), with room for the largest value's
# label. It starts below 0 only when a fresh run measures a value below 0 (Mendset faster than SGLang within noise).
XLO = min(0, 5 * math.floor(1.2 * min(VALS) / 5))
XHI = max(25, 5 * math.ceil(1.2 * max(VALS) / 5))

BOX = dict(boxstyle="square,pad=0", fc="white", ec="none")   # opaque so a grid line never crosses a value
fig, ax = plt.subplots(figsize=(V.WIDTHS["column"], 1.42))
y, ticks, labels = 0.0, [], []
for gi, (model, lab, vals) in enumerate(GROUPS):
    if gi and model != GROUPS[gi - 1][0]:
        ax.axhline(y + (MGAP - GAP - 1) / 2, color="#888888", lw=0.6, ls=(0, (3, 2)), zorder=1)   # model divider
        y += MGAP
    for i, (m, name) in enumerate(METRICS):
        by = y + i
        v, r = vals[m]
        ax.barh(by, v, W, color=TINT[m], edgecolor="black", linewidth=0.6, zorder=3)
        labels.append(ax.text(max(v, 0) + 0.8, by, f"{v:.1f}", ha="left", va="center", fontsize=V.TEXT_PT, zorder=6,
                              bbox=BOX))
        print(f"VALUE {D.NAME[model]} | {' '.join(lab.split())} | {name} {v:.1f} % (ratio {r})")
    ticks.append(y + 0.5)
    y += len(METRICS) + GAP
ax.set_yticks(ticks, [g[1] for g in GROUPS])
ax.tick_params(axis="y", length=0, pad=3)
ax.set_ylim(y - GAP - 0.4, -0.6)   # first group on top
ax.set_xlim(XLO, XHI)
STEP = 5 * math.ceil((XHI - XLO) / 30)
ax.set_xticks(range(-STEP * (-XLO // STEP), XHI + 1, STEP))   # multiples of the step, so 0 is always a tick
ax.set_xlabel("Drop or rise against SGLang (%)")
ax.grid(axis="x", color=V.COLORS["grid"], lw=0.6)
ax.grid(axis="y", visible=False)
ax.set_axisbelow(True)
handles = [Patch(facecolor=TINT[m], edgecolor="black", linewidth=0.6, label=t) for m, t in METRICS]
fig.legend(handles=handles, loc="upper center", ncol=2, frameon=True, edgecolor="#BBBBBB", handlelength=1.2,
           columnspacing=1.0, handletextpad=0.4, bbox_to_anchor=(0.5, 1.0), borderaxespad=0.2)
fig.subplots_adjust(left=0.25, right=0.975, top=0.80, bottom=0.27)
fig.canvas.draw()
rd = fig.canvas.get_renderer()
fig.canvas.draw()   # self-check: every value label sits inside the panel
for t in labels:
    assert ax.get_window_extent(rd).contains(*t.get_window_extent(rd).p1), t.get_text()

PDF = V.save(fig, "fig_overhead", "column")
import fitz  # noqa: E402  the cropped PDF is at most the column width, so 9 pt text prints at 9 pt or larger
assert fitz.open(PDF)[0].rect.width <= 72 * V.WIDTHS["column"] + 0.01, fitz.open(PDF)[0].rect
