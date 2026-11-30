"""fig_motivation (column): the KV a reroute rebuilds after one GPU fails, at 1M context, two stacked panels.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

STEM, WIDTH, HEIGHT = "fig_motivation", "column", 2.1
LOADS = ("low", "medium", "high")
LOST = "#BBBBBB"   # V.COLORS["lost"]: the interrupted request's KV, not a method


def _first(v):
    return float(str(v).split(" and ")[0])


def cells():
    rows = [r for r in csv.DictReader(open(D.TABLE)) if r["band"] == "1M" and r["stop"] == "standard"]
    out = {}
    for r in rows:
        total = float(r["B4_tokens_recomputed"]) / 1e6
        # B4 and RB are separate draws that stop at nearly the same context, within 1 percent
        assert abs(float(r["RB_tokens_recomputed"]) / 1e6 - total) < 0.01 * total, r
        assert abs((float(r["B4F_tokens_restored"]) + _first(r["B4F_tokens_recomputed"])) / 1e6 - total) < 0.01 * total, r
        if r["model"] == D.MODEL["fl"]:
            lost = _first(r["Mendset_context_at_stop"]) / 1e6   # a row of two draws prints "a and b"
        else:
            assert r["model"].startswith("Qwen3-30B"), r["model"]
            lost = total / 4   # TP4 over four KV heads: the failed GPU held one head of every token
        assert lost < total, r
        out[(r["model"], r["dataset"], r["load"])] = (lost, total)
    assert len(out) == 8, len(out)
    return out


def main():
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    V.house()
    C = cells()
    other = D.METHODS["b4"]
    fl, q30 = D.MODEL["fl"], next(m for (m, _, _) in C if m != D.MODEL["fl"])
    # V4 Flash at its high load and Qwen3-30B at its one load, no load named on the figure. Each panel on its own
    # scale so Qwen3-30B's quarter is wide enough to read
    panels = [("V4 Flash, DP attention", [(fl, D.WORK["ax"], "high"), (fl, D.WORK["lb"], "high")], [D.WORK["ax"], D.WORK["lb"]]),
              ("Qwen3-30B, TP", [(q30, D.WORK["ax"], "one"), (q30, D.WORK["lb"], "one")], [D.WORK["ax"], D.WORK["lb"]])]
    fig, axes = plt.subplots(2, 1, figsize=(V.WIDTHS[WIDTH], HEIGHT))
    fig.subplots_adjust(left=0.27, right=0.95, top=0.84, bottom=0.2, hspace=0.75)
    H = 0.66
    for ax, (title, keys, ticks) in zip(axes, panels):
        top = max(C[k][1] for k in keys)
        for y, k in enumerate(keys):
            lost, total = C[k]
            ax.barh(y, lost, H, color=LOST, edgecolor="none", lw=0, zorder=2)
            ax.barh(y, total - lost, H, left=lost, color=other["color"], edgecolor="none", lw=0, zorder=2)
            ax.barh(y, total, H, fill=False, edgecolor="black", lw=0.6, zorder=3)   # one outline per whole bar
            ax.text(total + top * 0.02, y, f"{total:.2f}", ha="left", va="center", zorder=4, fontweight="bold")
            ax.text(lost / 2, y, f"{lost:.2f}", ha="center", va="center", zorder=4)
            # printed parts add to the printed total
            ax.text(lost + (total - lost) / 2, y, f"{round(total, 2) - round(lost, 2):.2f}", ha="center", va="center", zorder=4)
        ax.set_yticks(range(len(keys)), ticks)
        ax.set_ylim(len(keys) - 0.5, -0.5)
        ax.set_title(title, pad=2)
        ax.set_xlim(0, top * 1.17)
        ax.grid(axis="x", color=V.COLORS["grid"], lw=0.6, zorder=0)
        ax.tick_params(axis="both", length=2)
    axes[-1].set_xlabel("KV a reroute rebuilds (M tokens)")
    handles = [Patch(facecolor=LOST, edgecolor="black", lw=0.6, label="KV lost with the failed GPU"),
               Patch(facecolor=other["color"], edgecolor="black", lw=0.6, label="KV intact but rebuilt")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               handlelength=1.0, columnspacing=0.6, handletextpad=0.3, borderaxespad=0.1)
    for k, (lost, total) in sorted(C.items()):
        print(f"{k[0][:12]:12s} {k[1]:13s} {k[2]:6s} lost {lost:.2f} intact {total - lost:.2f} total {total:.2f} M")
    V.save(fig, STEM, WIDTH)


if __name__ == "__main__":
    main()
