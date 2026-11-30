"""fig_breakdown (column): the stall by recovery step for Mendset and the host-memory reroute, the 8 configurations
at 1M. The paper does not include this figure. make_paper.sh renders it with --breakdown.
"""
from __future__ import annotations

import sys
from statistics import median
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

STEM, WIDTH, HEIGHT, PITCH = "fig_breakdown", "column", 3.30, 1.15
BAND, SMALL, TICK = "1M", 8.0, 7.0
# every bar carries its method's name as a y tick label, and the legend splits into two titled
# groups of steps, so no legend entry is a bare method swatch
MNAMES = {"Mendset": "Mendset", "B4F": "Reroute"}   # the legend title and caption name it the host-memory reroute
LOADS = {"fl": ("low", "medium", "high"), "q30": ("one",)}
# step -> (legend label, fill), one colour per step (no detection step).
# Repair is vermillion, the one Okabe-Ito hue left that is not blue and not another step (method identity is the hatch).
STEPS = {
    "quiesce": ("Quiesce", "#F0E442"), "repair": ("Communicator recreation", "#D55E00"),
    "rebuild": ("Rebuild and check", "#009E73"), "recapture": ("Graph recapture", "#000000"),
    "resume": ("Resume", "#CC79A7"), "intake": ("Request intake", "#BBBBBB"), "tier": ("KV loading", "#E69F00"),
    "busy": ("Other re-prefills", "#0072B2"), "first": ("First chunk", "#D9D9D9"),
    "reprefill": ("Uncached re-prefill", "#999999"),
}
RSTEPS = ("intake", "tier", "busy", "first", "reprefill")
# draw -> (intake, tier read, busy other prefill, first chunk window, uncached after chunk 1) in s
SPLIT = {
    "d092": (2.315, 5.073, 0.0, 4.554, 16.03),
    "d093": (2.073, 4.261, 0.0, 4.592, 16.013),
    "d108": (2.23, 4.909, 0.0, 4.7055, 17.361),
    "d002": (7.272, 1.592, 2.546, 0.311, 0.0),
    "d017": (2.2145, 2.019, 3.6935, 0.555, 5.499),
    "d032": (5.246, 3.219, 1.045, 0.654, 5.677),
    "d047": (0.5325, 1.766, 2.7685, 0.316, 0.0),
    "d062": (5.5275, 2.614, 0.6775, 0.966, 6.18),
    "d077": (0.7405, 2.539, 0.8755, 1.085, 6.199),
}
HATCH = "\\\\\\"   # the reroute's hatch
ARMS = ("Mendset", "B4F", "B4", "B4K", "RB")


def segments(B, model, work, load):
    """[(step, seconds)] per method. The reroute's is the per-segment median of its draws' log split."""
    m = B[(model, work, load, "Mendset")]
    mend = [(p, D.num(m[f"phase_{p}_s"])) for p in ("quiesce", "repair")]
    mend += [("rebuild", D.num(m["phase_rebuild_s"]) + D.num(m["phase_check_s"]))]
    mend += [(p, D.num(m[f"phase_{p}_s"])) for p in ("recapture", "resume")]
    ids = B[(model, work, load, "B4F")]["draw_ids"].split()
    rer = [(st, median(SPLIT[d][i] for d in ids)) for i, st in enumerate(RSTEPS)]
    rer = [(st, v) for st, v in rer if v > 0]      # Qwen3-30B has no other re-prefill, Flash low no uncached chunk
    assert all(v is not None and v >= 0 for _, v in mend + rer), (model, work, load)
    return {"Mendset": mend, "B4F": rer}, ids


def layout():
    """(y, model, work, load) per bar pair plus (y, model) per group heading. Heading rows are thinner."""
    pairs, heads, y = [], [], 0.0
    for model in D.MODEL:
        heads.append((y, model))
        y += 0.8
        for work in D.WORK:
            for load in LOADS[model]:
                pairs.append((y, model, work, load))
                y += PITCH
    return pairs, heads, y - 0.5


def main():
    B, R = D.breakdown(BAND), D.rows()
    V.house()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    pairs, heads, ymax = layout()
    fig, ax = plt.subplots(figsize=(V.WIDTHS[WIDTH], HEIGHT))
    W = V.WIDTHS[WIDTH]
    L, RM, TOP = 1.50, 0.06, 0.92   # left: model heading, workload, load, then each bar's method name
    fig.subplots_adjust(left=L / W, right=1 - RM / W, bottom=0.40 / HEIGHT, top=1 - TOP / HEIGHT)
    col0 = -(L - 0.02) / (W - L - RM)
    XMAX, OFF, H = 37.0, 0.27, 0.36   # rows 1.15 apart and bars 0.54 apart so the 7 pt method names clear each other
    NUDGE = 0.02                  # each sum moves away from its pair partner inside its own band, equal 0.50 row gaps
    GAP, DH = 2.0, 2.2            # pt: label gap, diamond half width (3.6 pt marker plus edge)
    rend = fig.canvas.get_renderer()
    ppx = ax.get_window_extent(rend).width / XMAX * 72 / fig.dpi   # pt per second on the x axis
    marks = []                    # (x0, x1, y0, y1) in pt of every diamond and label, for the overlap check
    for y, model, work, load in pairs:
        segs, ids = segments(B, model, work, load)
        for arm, dy in (("Mendset", -OFF), ("B4F", OFF)):
            left = 0.0
            for step, v in segs[arm]:
                ax.barh(y + dy, v, left=left, height=H, color=STEPS[step][1], edgecolor="black", linewidth=0.4,
                        hatch=HATCH if arm == "B4F" else None, zorder=2)
                print(f"seg {model} {work} {load} {arm} {step} {v:.3f}")
                left += v
            rec = D.cell(R, model, work, load, BAND, {"Mendset": "m", "B4F": "b4f"}[arm])
            det = D.num(B[(model, work, load, arm)]["detection_s"])
            dia = rec - det   # the measured pause after detection
            assert dia > 0, (model, work, load, arm, rec, det)
            print(f"total {model} {work} {load} {arm} {left:.3f} -> {left:.1f} s, diamond {dia:.3f} = pause of record "
                  f"{rec} - detection {det}"
                  + ("" if arm == "Mendset" else f", remainder (diamond - sum, not drawn) {dia - left:+.3f}, draws {ids}"))
            ty = y + dy + (-NUDGE if arm == "Mendset" else NUDGE)
            t = ax.text(left, ty, f"{left:.1f} s", va="center", ha="left", fontsize=SMALL)
            w = t.get_window_extent(rend).width * 72 / fig.dpi
            x0 = left * ppx + GAP
            t.set_x(x0 / ppx)
            print(f"label {model} {work} {load} {arm} at {x0 / ppx:.2f} s (end {left:.2f}, diamond {dia:.2f})")
            marks.append((x0, x0 + w, ty, "label"))
    # no label may overlap another label or a diamond (8 pt digits are about 5.4 pt tall, row units converted to pt)
    ppy = ax.get_window_extent(rend).height / (ymax + 0.5) * 72 / fig.dpi
    for i, a in enumerate(marks):
        for b in marks[i + 1:]:
            if "label" not in (a[3], b[3]):
                continue
            hx = min(a[1], b[1]) - max(a[0], b[0])
            hy = (5.4 if a[3] == b[3] == "label" else 4.5) - abs(a[2] - b[2]) * ppy
            assert not (hx > 0 and hy > 0), ("overlap", a, b)
    tr = ax.get_yaxis_transform()
    for y, model in heads:
        ax.text(col0, y, D.NAME[model], va="center", ha="left", fontweight="bold", transform=tr)
    # each bar is named directly: Mendset above, the host-memory reroute below, in every pair
    ax.set_yticks([y + dy for y, *_ in pairs for dy in (-OFF, OFF)])
    ax.set_yticklabels([MNAMES[a] for _ in pairs for a in ("Mendset", "B4F")], fontsize=TICK)
    ax.tick_params(axis="y", length=0, pad=2)
    ax.set_ylim(ymax, -0.5)
    ax.set_xlim(0, XMAX)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_xlabel("Steps after failure detection (s)")
    ax.grid(True, axis="x", color="#EEEEEE")
    ax.grid(False, axis="y")
    ax.set_axisbelow(True)
    fig.canvas.draw()
    ticks = ax.get_yticklabels()
    for a, b in zip(ticks[::2], ticks[1::2]):   # the two names of a pair must not touch
        ea, eb = a.get_window_extent(rend), b.get_window_extent(rend)
        assert ea.y0 >= eb.y1 or eb.y0 >= ea.y1, ("method names overlap", a.get_text(), ea, eb)
    axw = ax.get_window_extent(rend).width
    xload = -(max(t.get_window_extent(rend).width for t in ticks) + 6 * fig.dpi / 72) / axw   # 6 pt left of the names
    seen = set()
    for y, model, work, load in pairs:
        lt = None
        if load != "one":
            lt = ax.text(xload, y, load.capitalize(), va="center", ha="right", fontsize=SMALL, transform=tr)
        if (model, work) not in seen:
            seen.add((model, work))
            wt = ax.text(col0 + 0.04, y, D.WORKNAME[work], va="center", ha="left", transform=tr)
            if lt is not None:
                gap = (lt.get_window_extent(rend).x0 - wt.get_window_extent(rend).x1) * 72 / fig.dpi
                assert gap >= 3, f"fig_breakdown: workload and load labels {gap:.1f} pt apart"
    assert all(t.get_window_extent(rend).x0 >= 0 for t in ax.texts), "fig_breakdown: a left label leaves the figure"

    def patch(step, hatch=None):
        return Patch(facecolor=STEPS[step][1], edgecolor="black", linewidth=0.4, hatch=hatch)

    # two titled legends, one per method, each step in time order, every entry a visible swatch
    groups = (("Mendset steps", [(patch(st), STEPS[st][0])
                                 for st in ("quiesce", "repair", "rebuild", "recapture", "resume")], 0.0),
              ("Host-memory reroute steps", [(patch(st, HATCH), STEPS[st][0]) for st in RSTEPS], 0.5))
    legs = []
    for title, items, x in groups:
        leg = fig.legend(*zip(*items), title=title, loc="upper left", ncol=1, frameon=False, bbox_to_anchor=(x, 1.0),
                         fontsize=SMALL, title_fontsize=SMALL, alignment="left", handlelength=1.0, handleheight=0.8,
                         handletextpad=0.3, labelspacing=0.25, borderpad=0.1)
        leg.get_title().set_fontweight("bold")
        legs.append(leg)
    fig.canvas.draw()
    ab = ax.get_window_extent(rend)
    for leg in legs:
        lb = leg.get_window_extent(rend)
        assert lb.x0 >= 0 and lb.x1 <= fig.bbox.width, "fig_breakdown: legend wider than the column"
        assert lb.y0 >= ab.y1, f"fig_breakdown: legend overlaps the axes ({lb.y0:.1f} < {ab.y1:.1f} px)"
    l0, l1 = (leg.get_window_extent(rend) for leg in legs)
    assert l0.x1 <= l1.x0, "fig_breakdown: the two legends overlap"
    print("detection at 1M, standard stop, per method (median per configuration, across configurations)")
    for arm in ARMS:
        vals = [(D.num(r["detection_s"]), f"{k[0]}.{k[1]}.{k[2]}") for k, r in B.items() if k[3] == arm]
        lo, hi = min(vals), max(vals)
        print(f"detect {arm} min {lo[0]} ({lo[1]}) max {hi[0]} ({hi[1]}) over {len(vals)} configurations")
    V.save(fig, STEM, WIDTH)
    plt.close(fig)


if __name__ == "__main__":
    main()
