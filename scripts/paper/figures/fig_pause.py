"""fig_pause (page width): stall time of the interrupted requests at 1M after failure detection, grouped bars.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

STEM = "fig_pause"
BAND = "1M"
GROUPS = [("fl", w, l) for w in ("ax", "lb") for l in ("low", "medium", "high")] + \
         [("q30", w, "one") for w in ("ax", "lb")]
LOADNAME = {"low": "Low", "medium": "Medium", "high": "High", "one": "One load"}
SHORT = {"m": "Mendset", "b4f": "Host-memory reroute", "b4k": "File-tier reroute",
         "b4": "Reroute and recompute", "rb": "Reboot and restart"}
LO, HI = 1, 1000
H = 1.9   # canvas height, inches


def detection(B, model, work, load, arm):
    """The same method's detection_s from the pause breakdown (1M, standard stop)."""
    r = B[(model, work, load, D.COL[arm])]
    d = D.num(r["detection_s"])
    assert d is not None and d >= 0, f"fig_pause: detection {model} {work} {load} {arm}: {r['detection_s']}"
    return d


def spans(keys):
    """Runs of equal consecutive keys as (key, first index, last index)."""
    out = []
    for i, k in enumerate(keys):
        if out and out[-1][0] == k:
            out[-1][2] = i
        else:
            out.append([k, i, i])
    return out


def main():
    V.house()
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    import matplotlib.patheffects as pe
    from matplotlib.patches import Patch

    mpl.rcParams["hatch.linewidth"] = 0.6
    assert set(SHORT) == set(D.ORDER)
    P = D.pause_cells(BAND)
    B = D.breakdown(BAND)
    fig, ax = plt.subplots(figsize=(V.WIDTHS["page"], H))
    fig.subplots_adjust(left=0.075, right=0.995, bottom=0.25, top=0.88)
    n = len(D.ORDER)
    step, bw = 0.84 / n, 0.15
    for g, (model, work, load) in enumerate(GROUPS):
        for k, arm in enumerate(D.ORDER):
            x = g - 0.42 + step * (k + 0.5)
            pause = P[(model, work, load, arm)]
            det = detection(B, model, work, load, arm)
            v = pause - det
            assert v > LO, f"fig_pause: {model} {work} {load} {arm} after detection {v} below the axis floor"
            m = D.METHODS[arm]
            ax.bar(x, v - LO, bottom=LO, width=bw, color=m["color"], hatch=m["hatch"],
                   edgecolor=m.get("hatch_color", "black"), linewidth=0)
            ax.bar(x, v - LO, bottom=LO, width=bw, fill=False, edgecolor="black", linewidth=0.6)
            print(f"VALUE {D.NAME[model]} | {D.WORKNAME[work]} | {LOADNAME[load]} | {SHORT[arm]} | after detection "
                  f"{v:.3f} = pause {pause} - detection {det}")
            if arm == "m":
                ax.text(x, v * 1.1, f"{v:.1f}", rotation=90, ha="center", va="bottom", fontsize=V.TEXT_PT,
                        path_effects=[pe.withStroke(linewidth=1.0, foreground="white")], zorder=3)
    ax.set_yscale("log")
    top = HI
    while top <= ax.dataLim.y1:   # a fresh stall above the paper's axis top gets one more decade, never a clipped bar
        top *= 10
    ax.set_ylim(LO, top)
    ticks = {1: "1", 10: "10", 100: "100", 1000: "1000", 10**4: "10k", 10**5: "100k"}   # short labels keep the y title on the canvas
    ax.set_yticks([t for t in ticks if t <= top])
    ax.set_yticklabels([s for t, s in ticks.items() if t <= top])
    ax.minorticks_off()
    ax.set_ylabel("Stall time after detection (s)", labelpad=2)
    ax.set_xlim(-0.5, len(GROUPS) - 0.5)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels([LOADNAME[l] for _, _, l in GROUPS])
    ax.tick_params(axis="x", length=0, pad=2)
    ax.grid(axis="y", color=V.COLORS["grid"], linewidth=0.6)
    ax.grid(axis="x", visible=False)
    ax.set_axisbelow(True)

    # Label rows under the load ticks: workload, then model, each centred under its run of groups
    lab = dict(xycoords=("data", "axes fraction"), textcoords="offset points", ha="center", va="top",
               fontsize=V.TEXT_PT, annotation_clip=False)
    for row, keys, name, dy in ((1, [(mo, w) for mo, w, _ in GROUPS], lambda k: D.WORKNAME[k[1]], -13),
                                (2, [mo for mo, _, _ in GROUPS], lambda k: D.NAME[k], -25)):
        for key, a, b in spans(keys):
            ax.annotate(name(key), ((a + b) / 2, 0), xytext=(0, dy), **lab)
    # separators: thin between workloads, solid between models
    for key, a, b in spans([(mo, w) for mo, w, _ in GROUPS])[1:]:
        ax.axvline(a - 0.5, color=V.COLORS["grid"], linewidth=0.8, zorder=0)
    for key, a, b in spans([mo for mo, _, _ in GROUPS])[1:]:
        ax.axvline(a - 0.5, color="black", linewidth=0.8, zorder=1)

    def handle(a):
        m = D.METHODS[a]
        return (Patch(facecolor=m["color"], hatch=m["hatch"], edgecolor=m.get("hatch_color", "black"), linewidth=0),
                Patch(fill=False, edgecolor="black", linewidth=0.6))

    fig.legend([handle(a) for a in D.ORDER], [SHORT[a] for a in D.ORDER], ncol=n, loc="upper center",
               bbox_to_anchor=(0.535, 0.995), frameon=False, handlelength=1.3, columnspacing=1.0, handletextpad=0.3,
               borderpad=0.1, borderaxespad=0)
    r = fig.canvas.get_renderer()
    b = ax.get_window_extent(r)
    for t in [t for t in ax.texts if t.get_rotation() == 90]:   # every value label stays inside the plot
        e = t.get_window_extent(r)
        assert b.y0 <= e.y0 and e.y1 <= b.y1, f"fig_pause: label {t.get_text()} outside"
    yl = ax.yaxis.label.get_window_extent(r)
    assert yl.y0 >= 0 and yl.y1 <= fig.bbox.height, "fig_pause: y label taller than the canvas"
    V.save(fig, STEM, "page")


if __name__ == "__main__":
    main()
