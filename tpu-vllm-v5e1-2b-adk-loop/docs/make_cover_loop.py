"""Textless cover: research pages go round a loop with a balance scale, on top of a TPU chip, and a
finished course book comes out. Writes devto-loop-cover.<hash>.jpg (1376x578) and
builder-loop-cover.<hash>.jpg (1200x675)."""
import hashlib
import io
import math
import pathlib

from PIL import Image, ImageDraw

PAPER, INK, BLUE, DEEP, ORANGE, GREEN, WHITE, GREY = (
    "#f4efe4", "#2b2b29", "#3f7fd6", "#244f8f", "#d95926", "#2e8b57", "#ffffff", "#b9b3a5")
S = 2


def draw(w, h):
    im = Image.new("RGB", (w * S, h * S), PAPER)
    d = ImageDraw.Draw(im)
    cx, cy = w / 2, h / 2

    def p(*xy):
        return [((cx + x) * S, (cy + y) * S) for x, y in xy]

    def box(x0, y0, x1, y1, r=0, **k):
        if "width" in k:
            k["width"] *= S
        d.rounded_rectangle(p((x0, y0), (x1, y1)), r * S, **k)

    def line(*xy, fill=INK, width=6):
        d.line(p(*xy), fill=fill, width=width * S, joint="curve")

    def dot(x, y, r, **k):
        if "width" in k:
            k["width"] *= S
        d.ellipse(p((x - r, y - r), (x + r, y + r)), **k)

    # the chip everything stands on
    for i in range(22):
        x = -483 + i * 46
        box(x - 9, 196, x + 9, 232, 3, fill=ORANGE if i % 2 else GREY)
    box(-520, 130, 520, 206, 16, fill=DEEP)
    box(-520, 130, 520, 148, 9, fill=BLUE)

    # the loop: two arcs with arrowheads, around centre (-190, -40)
    lx, ly, rx, ry = -190, -42, 172, 140
    for a0, a1, col in ((200, 336, ORANGE), (42, 112, BLUE)):
        pts = [(lx + rx * math.cos(math.radians(a)), ly + ry * math.sin(math.radians(a))) for a in range(a0, a1 + 1, 2)]
        line(*pts, fill=col, width=13)
        (x0, y0), (x1, y1) = pts[-3], pts[-1]
        t = math.atan2(y1 - y0, x1 - x0)
        d.polygon(p(*[(x1 + r * math.cos(t + o), y1 + r * math.sin(t + o)) for r, o in ((30, 0), (24, 2.2), (24, -2.2))]), fill=col)

    # research: a page under a magnifying glass (left of the loop)
    box(-452, -110, -332, 42, 8, fill=WHITE, outline=INK, width=5)
    for i in range(5):
        line((-434, -84 + i * 24), (-350 - (i % 2) * 18, -84 + i * 24), fill=GREY, width=6)
    line((-328, 30), (-296, 64), fill=INK, width=15)
    dot(-356, 0, 40, fill="#dcebff", outline=INK, width=8)

    # the judge: a balance scale (right of the loop)
    jx = 8
    line((jx, -104), (jx, 92), width=10)
    box(jx - 48, 88, jx + 48, 104, 6, fill=INK)
    line((jx - 84, -70), (jx + 84, -94), width=9)
    dot(jx, -106, 12, fill=ORANGE)
    for sx, sy, col in ((-84, -70, GREEN), (84, -94, ORANGE)):
        x = jx + sx
        line((x, sy), (x - 34, sy + 78), width=4)
        line((x, sy), (x + 34, sy + 78), width=4)
        d.pieslice(p((x - 42, sy + 50), (x + 42, sy + 106)), 0, 180, fill=col)

    # out of the loop: the course book
    line((132, 20), (206, 20), fill=GREEN, width=13)
    d.polygon(p((238, 20), (202, -2), (202, 42)), fill=GREEN)
    d.polygon(p((376, -66), (262, -92), (262, 66), (376, 98)), fill=WHITE, outline=INK, width=5 * S)
    d.polygon(p((376, -66), (490, -92), (490, 66), (376, 98)), fill=WHITE, outline=INK, width=5 * S)
    d.polygon(p((280, -66), (358, -48), (358, -16), (280, -34)), fill=ORANGE)
    for i in range(3):
        line((280, -8 + i * 22), (358, 10 + i * 22), fill=GREY)
    for i in range(5):
        line((394, -42 + i * 24), (472, -60 + i * 24), fill=BLUE if i == 0 else GREY)
    return im.resize((w, h), Image.LANCZOS)


here = pathlib.Path(__file__).parent
for stem, size in (("devto-loop-cover", (1376, 578)), ("builder-loop-cover", (1200, 675))):
    b = io.BytesIO()
    draw(*size).save(b, "JPEG", quality=92)
    name = f"{stem}.{hashlib.sha256(b.getvalue()).hexdigest()[:8]}.jpg"
    (here / name).write_bytes(b.getvalue())
    print(name, size, len(b.getvalue()))
