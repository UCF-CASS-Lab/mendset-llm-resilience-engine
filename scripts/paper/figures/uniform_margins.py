"""Crop a figure PDF to its ink plus the same white border on every side.
"""
import os

import fitz  # PyMuPDF

ZOOM = 8.0          # 576 dpi, so the ink box is exact to 0.125 pt
WHITE = 250         # grey level above which a pixel counts as paper


def ink_box(page):
    """The ink bounding box of a page in PDF points, from a grey render."""
    pix = page.get_pixmap(matrix=fitz.Matrix(ZOOM, ZOOM), alpha=False, colorspace=fitz.csGRAY)
    w, h, s = pix.width, pix.height, pix.samples
    top = bottom = left = right = None
    for y in range(h):
        row = s[y * w:(y + 1) * w]
        if min(row) < WHITE:
            if top is None:
                top = y
            bottom = y
            xs = [x for x in range(w) if row[x] < WHITE]
            left = xs[0] if left is None else min(left, xs[0])
            right = xs[-1] if right is None else max(right, xs[-1])
    if top is None:
        return None
    r = page.rect
    return fitz.Rect(r.x0 + left / ZOOM, r.y0 + top / ZOOM, r.x0 + (right + 1) / ZOOM, r.y0 + (bottom + 1) / ZOOM)


def borders(path):
    with fitz.open(path) as d:
        page = d[0]
        ink = ink_box(page)
        r = page.rect
    return None if ink is None else (ink.y0 - r.y0, r.y1 - ink.y1, ink.x0 - r.x0, r.x1 - ink.x1)


def fix(path, pad):
    src = fitz.open(path)
    ink = ink_box(src[0])
    if ink is None:
        src.close()
        raise RuntimeError("%s: blank page" % path)
    clip = fitz.Rect(ink.x0 - pad, ink.y0 - pad, ink.x1 + pad, ink.y1 + pad)
    out = fitz.open()
    page = out.new_page(width=clip.width, height=clip.height)
    page.show_pdf_page(page.rect, src, 0, clip=clip)
    out.save(str(path) + ".tmp.pdf", garbage=3, deflate=True)
    out.close()
    src.close()
    os.replace(str(path) + ".tmp.pdf", path)


def crop(path, pad):
    """Crop until every side is within 0.25 pt of the pad (content that touches the canvas edge can shift once)."""
    for _ in range(3):
        fix(path, pad)
        b = borders(path)
        if all(abs(v - pad) <= 0.25 for v in b):
            break
    print("%s: border top %.2f bottom %.2f left %.2f right %.2f pt" % ((os.path.basename(path),) + tuple(b)))
    return b
