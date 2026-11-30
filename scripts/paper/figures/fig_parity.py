"""fig_parity (column): host memory of XOR parity against replication, per node, two stacked panels.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as V  # noqa: E402
import figdata as D  # noqa: E402

STEM, WIDTH, HEIGHT = "fig_parity", "column", 2.5
OUT = D.MIRROR
GIB = 2 ** 30
CELLS = (("fl", "V4 Flash", "V4 Flash LongBench v2 1M low"), ("q30", "Qwen3-30B", "Qwen3-30B AgentX 1M"))
TWIN = "Qwen3-30B LongBench v2 1M"   # must equal the Qwen3-30B AgentX 1M section
GPUS = (2, 4, 8)
RUN_G = 4

PATTERNS = {   # field: (regex on one line, group conversions)
    "bank": r"measured bank_bytes \(two XOR banks\) (\d+) =",
    "image": r"one rank KV image \(bank_bytes/2\) (\d+) =",
    "log": r"rank log ring measured or registered (\d+) = .* x (\d+) ranks",
    "ws": r"workspace ([\d.]+) GiB, staging tiles ([\d.]+) GiB",
    "xor_total": r"XOR parity host bytes .* = ([\d.]+) GiB",
    "mirror_total": r"host mirror \(.*\): 8 x image .* = ([\d.]+) GiB",
}


def parse():
    """{section title: {field: (values, 'mirror_mem.out:<line>')}}, every field found exactly once per section."""
    secs, cur = {}, None
    for n, line in enumerate(OUT.read_text().splitlines(), 1):
        m = re.match(r"== (.+?) \(", line)
        if m:
            cur = secs.setdefault(m.group(1), {})
            continue
        for k, p in PATTERNS.items():
            m = re.search(p, line)
            if m:
                assert cur is not None and k not in cur, (k, n)
                cur[k] = (tuple(float(g) for g in m.groups()), f"mirror_mem.out:{n}")
    for t, s in secs.items():
        assert set(s) == set(PATTERNS), (t, sorted(s))
    return secs


def components(s):
    """Per-node host GiB by component, asserted against the file's own totals."""
    img = s["image"][0][0]
    assert 2 * img == s["bank"][0][0], "two banks of one image each"
    ring, count = s["log"][0]
    assert count == 4, count
    c = {"logs": count * ring / GIB, "ws": sum(s["ws"][0]), "pool": img / GIB}
    c["xor_img"], c["mirror_img"] = 2 * c["pool"], 2 * count * c["pool"]
    c["xor"] = c["logs"] + c["ws"] + c["xor_img"]
    c["mirror"] = c["logs"] + c["ws"] + c["mirror_img"]
    assert abs(c["xor"] - s["xor_total"][0][0]) < 0.01, (c["xor"], s["xor_total"])
    assert abs(c["mirror"] - s["mirror_total"][0][0]) < 0.01, (c["mirror"], s["mirror_total"])
    return c


def main():
    secs = parse()
    assert {k: v[0] for k, v in secs[TWIN].items()} == {k: v[0] for k, v in secs[CELLS[1][2]].items()}, "twin rows differ"
    C = {key: components(secs[title]) for key, _, title in CELLS}
    pool = C["q30"]["pool"]
    mirror_g = [2 * g * pool for g in GPUS]
    xor_g = [2 * pool for _ in GPUS]
    assert abs(mirror_g[GPUS.index(RUN_G)] - C["q30"]["mirror_img"]) < 1e-9 and abs(xor_g[0] - C["q30"]["xor_img"]) < 1e-9
    assert [round(v) for v in mirror_g] == [96, 192, 384] and round(xor_g[0]) == 48

    print("NUMBERS")
    for key, label, title in CELLS:
        c, s = C[key], secs[title]
        print(f"  (a) {label}: row logs {c['logs']:.3f} [{s['log'][1]}], workspace+tiles {c['ws']:.3f} [{s['ws'][1]}], "
              f"pool {c['pool']:.4f} [{s['image'][1]}], parity images {c['xor_img']:.3f}, mirror images {c['mirror_img']:.3f}, "
              f"parity total {c['xor']:.3f} [{s['xor_total'][1]}], mirror total {c['mirror']:.3f} [{s['mirror_total'][1]}]")
    print(f"  (b) pool per GPU {pool:.4f} [{secs[CELLS[1][2]]['image'][1]}], mirror {[round(v, 2) for v in mirror_g]}, "
          f"parity {[round(v, 2) for v in xor_g]}")

    V.house()
    import matplotlib.pyplot as plt
    import matplotlib.transforms as mtr
    from matplotlib.legend_handler import HandlerTuple
    from matplotlib.patches import Patch

    # One message: parity keeps the same small amount of host memory whatever the GPU count,
    # replication grows with every GPU. (a) two parts per bar only, the shared delta logs and buffers (light grey, the
    # same length in both bars) and the KV copies in the method colour, the total printed. (b) KV copies against N with
    # "2 pools" and "2N pools" printed on the lines. No hatching.
    METH = (("xor", "Parity", "#B2182B", "o"), ("mirror", "Replication", "#2166AC", "s"))   # dark red and dark blue
    BASE = "#E6E6E6"
    EDGE = dict(edgecolor="black", lw=0.6)

    fig, (axa, axb) = plt.subplots(2, 1, figsize=(V.WIDTHS[WIDTH], HEIGHT), gridspec_kw={"height_ratios": [1.05, 1]})
    fig.subplots_adjust(left=0.40, right=0.97, top=0.885, bottom=0.155, hspace=0.66)

    # (a) per node at N = 4: the shared base, then the KV copies, model names in a column left of the method labels
    BH, ys, ticks = 0.36, [], []
    lab = mtr.blended_transform_factory(fig.transFigure, axa.transData)
    for i, (key, name, _) in enumerate(CELLS):
        c = C[key]
        for j, (m, mname, col, _) in enumerate(METH):
            y = i * 1.0 + j * 0.42
            base = c["logs"] + c["ws"]
            kv = c[f"{m}_img"]
            axa.barh(y, base, BH, color=BASE, zorder=2, **EDGE)
            axa.barh(y, kv, BH, left=base, color=col, zorder=2, **EDGE)
            if kv >= 40:   # the KV copies' size inside its part when it fits, else just after the total
                axa.text(base + kv / 2, y, f"{kv:.0f}", ha="center", va="center", color="white", zorder=3)
            axa.text(base + kv + 5, y, f"{c[m]:.1f}" + ("" if kv >= 40 else f" ({kv:.1f} KV)"), ha="left", va="center",
                      bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"), zorder=4)
            ys.append(y)
            ticks.append(mname)
        axa.text(0.012, i * 1.0 + 0.21, name, transform=lab, ha="left", va="center")
    axa.set_yticks(ys, ticks)
    axa.tick_params(axis="y", length=0)
    axa.set_ylim(1.62, -0.24)
    axa.set_xlim(0, 345)
    axa.set_xticks([0, 100, 200, 300])
    axa.set_xlabel("(a) Host memory per node (GiB)", labelpad=1)
    axa.grid(axis="x", color=V.COLORS["grid"], lw=0.6)
    axa.grid(axis="y", visible=False)
    axa.set_axisbelow(True)
    key = [Patch(facecolor=BASE, **EDGE), tuple(Patch(facecolor=col, **EDGE) for _, _, col, _ in METH)]
    LEGEND = ["Delta logs and buffers", "KV copies"]
    axa.legend(key, LEGEND, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, ncol=2,
               loc="lower left", bbox_to_anchor=(0.0, 1.0), bbox_transform=mtr.blended_transform_factory(fig.transFigure, axa.transAxes),
               frameon=False, handlelength=1.6, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.15, borderpad=0.1)

    # (b) KV copies against N, every point computed from the measured pool size, direct labels
    for m, mname, col, mk in METH:
        v = mirror_g if m == "mirror" else xor_g
        axb.plot(GPUS, v, color=col, lw=1.4, zorder=3)
        for g, y in zip(GPUS, v):
            axb.plot([g], [y], marker=mk, ms=3.7, color=col, mec=col, mew=0.8, mfc=col, zorder=8 if m == "xor" else 7, clip_on=False)   # every point alike, above the label boxes, parity on top so the N = 2 pair (48 GiB, about 6 pt apart) never clips
    for g, y in zip(GPUS, mirror_g):   # above left of each point (the line rises to the right), the last one right of its point in the extra x room
        last = g == GPUS[-1]
        axb.text(g + 0.3 if last else g - 0.28, y if last else y + 18, f"{y:.0f}", ha="left" if last else "right",
                 va="center" if last else "bottom", bbox=dict(boxstyle="square,pad=0.08", facecolor="white", edgecolor="none"),
                 zorder=5)
    axb.text(9.6, 212, "Replication, 2N pools", ha="right", va="center", color="#2166AC",
             bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"), zorder=5)   # under the rising line, white so gridlines stop
    axb.text(5.6, xor_g[0] + 16, f"Parity, 2 pools ({xor_g[0]:.0f})", ha="center", va="bottom", color="#B2182B")
    axb.text(1.0, 410, f"one pool = {pool:.0f} GiB, Qwen3-30B", ha="left", va="top",
             bbox=dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none"), zorder=5)
    axb.set_xlim(0.8, 9.7)   # room right of N = 8 for its value, clear of the line and the frame
    axb.set_xticks(GPUS, [str(g) for g in GPUS])
    axb.set_ylim(0, 430)   # headroom for the 384 label, the N = 2 pair keeps its white gap with the smaller markers
    axb.set_yticks([0, 200, 400])
    axb.set_xlabel("(b) GPUs in the instance, N", labelpad=1)
    axb.set_ylabel("KV copies\nper node (GiB)", labelpad=2)
    axb.grid(axis="y", color=V.COLORS["grid"], lw=0.6)
    axb.grid(axis="x", visible=False)
    axb.set_axisbelow(True)
    pb = axb.get_position()
    axb.set_position([0.2, pb.y0, pb.x1 - 0.2, pb.height])   # (b) needs no label column, so it takes the width

    assert LEGEND == ["Delta logs and buffers", "KV copies"]
    assert all(not pa.get_hatch() for ax in (axa, axb) for pa in ax.patches), "no hatching"

    V.save(fig, STEM, WIDTH)


if __name__ == "__main__":
    main()
