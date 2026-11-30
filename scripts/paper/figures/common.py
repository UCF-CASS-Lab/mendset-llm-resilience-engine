"""Shared setup of the paper figures: arguments, house style, layout checks and the save step.

Every figure script takes the same arguments:
  --out DIR     folder for the figure PDF (default: ./paper_figures)
  --data DIR    the shipped data (default: data/paper of this repository)
  --fonts DIR   the URW base35 fonts from env/fonts.sh (default: $MENDSET_FONT_DIR)
"""
from __future__ import annotations

import argparse
import itertools
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("SOURCE_DATE_EPOCH", "1790218171")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def _args():
    ap = argparse.ArgumentParser(description="Render one paper figure.")
    ap.add_argument("--out", default="paper_figures", help="output folder for the PDF")
    ap.add_argument("--data", default=str(ROOT / "data" / "paper"), help="the shipped data folder")
    ap.add_argument("--fonts", default=os.environ.get("MENDSET_FONT_DIR"), help="font folder made by env/fonts.sh")
    return ap.parse_args()


ARGS = _args()
OUT = Path(ARGS.out).resolve()
DATA = Path(ARGS.data).resolve()

WIDTHS = {"column": 3.25, "page": 6.75}
TEXT_PT = 9.0          # the template's caption size
MIN_PT = 7.0           # smallest label
PAD_PT = 2.0           # the house white border

# One meaning per colour across every figure (Okabe-Ito, colour-blind safe). Red is used only for a failure.
COLORS = {
    "weights": "#0072B2",     # model weights
    "kv": "#009E73",          # request state (KV cache)
    "parity": "#E69F00",      # XOR parity
    "lost": "#BBBBBB",        # lost or discarded
    "fail": "#C0392B",        # the failure mark only
    "ours": "#D55E00",        # Mendset
    "restart": "#56B4E9",     # restart
    "recompute": "#CC79A7",   # recomputation (and rerouting, which recomputes)
    "other": "#999999",       # other baselines
    "text": "#000000",
    "grid": "#D9D9D9",
}


def house():
    """Load the house style, the body font and the caption size."""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from cycler import cycler
    from body_font import use_body_font

    mpl.rcdefaults()
    plt.style.use(HERE / "paper.mplstyle")
    use_body_font(ARGS.fonts, size=TEXT_PT)
    mpl.rcParams.update({
        "axes.titlesize": TEXT_PT, "axes.labelsize": TEXT_PT, "xtick.labelsize": TEXT_PT,
        "ytick.labelsize": TEXT_PT, "legend.fontsize": TEXT_PT, "legend.title_fontsize": TEXT_PT,
        "figure.titlesize": TEXT_PT,
    })
    # only palette colours in the default cycle, so no stray hue reaches a canvas through a default
    mpl.rcParams["axes.prop_cycle"] = cycler(color=[COLORS["ours"], COLORS["restart"], COLORS["recompute"], "#000000"])


def _drawn_text(fig):
    """Text actually drawn, without dormant and out-of-range ticks."""
    from unittest.mock import patch
    from matplotlib.text import Text

    drawn = {}
    original = Text.draw

    def record(artist, renderer):
        if artist.get_visible() and artist.get_text().strip():
            drawn[id(artist)] = artist
        return original(artist, renderer)

    with patch.object(Text, "draw", record):
        fig.canvas.draw()
    return list(drawn.values())


def _text_box(artist, renderer):
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox

    box = Text.get_window_extent(artist, renderer)   # an annotation's own extent includes its arrow
    backing = artist.get_bbox_patch()
    if backing is not None and backing.get_visible():
        box = Bbox.union([box, backing.get_window_extent(renderer)])
    return box


def _checks(fig, stem):
    from matplotlib.legend import Legend

    results = []

    def check(name, ok, detail):
        results.append(bool(ok))
        print(f"CHECK {stem} {name} {'PASS' if ok else 'FAIL'} {' '.join(str(detail).split())}", flush=True)

    texts = _drawn_text(fig)
    renderer = fig.canvas.get_renderer()
    sizes = [t.get_fontsize() for t in texts]
    check("text_min", bool(sizes) and min(sizes) >= MIN_PT - 1e-6, f"min {min(sizes, default=0):g} pt, floor {MIN_PT:g} pt")
    labels = [lab for ax in fig.axes for lab in (ax.xaxis.label, ax.yaxis.label) if lab in texts]
    small = [lab.get_text() for lab in labels if lab.get_fontsize() < TEXT_PT - 1e-6]
    check("axis_labels", not small, f"floor {TEXT_PT:g} pt, undersized={small}")
    boxes = [(t, _text_box(t, renderer)) for t in texts]
    outside = [t.get_text() for t, b in boxes if b.x0 < -0.01 or b.y0 < -0.01 or b.x1 > fig.bbox.width + 0.01
               or b.y1 > fig.bbox.height + 0.01]
    check("text_bounds", not outside, f"outside={outside}")
    overlaps = [(a.get_text(), b.get_text()) for (a, p), (b, q) in itertools.combinations(boxes, 2)
                if min(p.x1, q.x1) - max(p.x0, q.x0) > 0.01 and min(p.y1, q.y1) - max(p.y0, q.y0) > 0.01]
    check("text_overlap", not overlaps, f"{overlaps}")
    legs = [lg for lg in fig.findobj(match=Legend)
            if not fig.bbox.fully_contains(*lg.get_window_extent(renderer).p0)
            or not fig.bbox.fully_contains(*lg.get_window_extent(renderer).p1)]
    check("legend_bounds", not legs, f"{len(legs)} outside")
    return results, check


def _fonts_ok(pdf, check):
    """Every font embedded, TrueType, in the body family (or a math family), none of Type 3."""
    import fitz
    with fitz.open(pdf) as d:
        fonts = d[0].get_fonts(full=True)
    names = [f[3].split("+", 1)[-1] for f in fonts]
    body = all(re.search(r"(NimbusRom|NimbusRoman|Times|Termes|CMMI|CMR|CMSY|CMEX|STIX)", n) for n in names)
    t3 = any(f[2] == "Type3" for f in fonts)
    emb = all(f[1] != "n/a" for f in fonts)
    check("pdf_fonts", bool(fonts) and body and not t3 and emb, f"fonts={names} type3={t3}")


def save(fig, stem: str, width: str) -> Path:
    """Check the layout, write OUT/<stem>.pdf, crop it to the house border. Raises when a check fails."""
    import matplotlib as mpl
    from uniform_margins import crop

    fig.set_size_inches(WIDTHS[width], fig.get_figheight(), forward=True)
    results, check = _checks(fig, stem)
    OUT.mkdir(parents=True, exist_ok=True)
    pdf = OUT / f"{stem}.pdf"
    with mpl.rc_context({"savefig.bbox": None, "savefig.pad_inches": 0, "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig.savefig(pdf, bbox_inches=None, metadata={"Title": stem})
    _fonts_ok(pdf, check)
    crop(pdf, PAD_PT)   # prints the borders it reached (a diagram that touches the edge can stay 0.4 pt off)
    if not all(results):
        raise RuntimeError(f"{stem}: {results.count(False)} checks failed")
    print(f"WROTE {pdf}")
    return pdf
