"""The paper's body font (Nimbus Roman) for matplotlib figures.
"""
import os

FAMILY = "Nimbus Roman Paper"
FACES = {"Regular": "", "Bold": "Bold", "Italic": "Italic", "BoldItalic": "Bold Italic"}


def _convert(src, dst, face):
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.ttLib import TTFont, newTable

    f = TTFont(src)
    gs = f.getGlyphSet()
    glyf = newTable("glyf")
    glyf.glyphOrder = f.getGlyphOrder()
    glyf.glyphs = {}
    for name in f.getGlyphOrder():
        pen = TTGlyphPen(gs)
        gs[name].draw(Cu2QuPen(pen, 0.5, reverse_direction=True))
        glyf[name] = pen.glyph()
    f["glyf"] = glyf
    f["loca"] = newTable("loca")
    maxp = f["maxp"]
    maxp.tableVersion = 0x00010000
    for attr in ("maxTwilightPoints", "maxStorage", "maxFunctionDefs", "maxInstructionDefs", "maxStackElements",
                 "maxSizeOfInstructions", "maxComponentElements", "maxComponentDepth"):
        setattr(maxp, attr, 0)
    maxp.maxZones = 1
    del f["CFF "]
    if "VORG" in f:
        del f["VORG"]
    f["head"].glyphDataFormat = 0
    f.sfntVersion = "\x00\x01\x00\x00"
    post = f["post"]
    post.formatType = 2.0
    post.extraNames = []
    post.mapping = {}
    post.glyphOrder = f.getGlyphOrder()
    for rec in f["name"].names:
        if rec.nameID in (1, 16):
            rec.string = FAMILY
        elif rec.nameID == 4:
            rec.string = (FAMILY + " " + FACES[face]).strip()
    f.save(dst)


def font_files(font_dir):
    if not font_dir:
        raise SystemExit("body_font: no font folder, pass --fonts DIR or set MENDSET_FONT_DIR (see env/fonts.sh)")
    cache = os.path.join(font_dir, "ttf-%s" % os.environ.get("SOURCE_DATE_EPOCH", "unset"))
    os.makedirs(cache, exist_ok=True)
    out = []
    for face in FACES:
        dst = os.path.join(cache, "NimbusRomanPaper-%s.ttf" % face)
        if not os.path.isfile(dst):
            src = os.path.join(font_dir, "NimbusRoman-%s.otf" % face)
            if not os.path.isfile(src):
                raise SystemExit("body_font: %s is missing, run env/fonts.sh %s" % (src, font_dir))
            part = "%s.%d.part" % (dst, os.getpid())   # a parallel run never reads a half-written face
            _convert(src, part, face)
            os.replace(part, dst)
        out.append(dst)
    return out


def use_body_font(font_dir, size=8):
    """Register the body family and make it the default for text and math (Type 42, never Type 3)."""
    import matplotlib as mpl
    from matplotlib import font_manager as fm

    for p in font_files(font_dir):
        fm.fontManager.addfont(p)
    mpl.rcParams.update({
        "font.family": FAMILY,
        "font.serif": [FAMILY],
        "font.size": size,
        "mathtext.fontset": "custom",
        "mathtext.rm": FAMILY,
        "mathtext.it": FAMILY + ":italic",
        "mathtext.bf": FAMILY + ":bold",
        "mathtext.fallback": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "text.usetex": False,
    })
