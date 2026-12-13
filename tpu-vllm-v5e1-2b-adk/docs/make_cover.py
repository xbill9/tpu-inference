"""Textless cover: a laptop running the agent (a clock on its screen) linked by a request arc to a TPU chip.

    python3 docs/make_cover.py       # writes docs/devto-cover.<hash>.jpg and docs/builder-cover.<hash>.jpg
"""

import hashlib
import math
import pathlib

from PIL import Image, ImageDraw, ImageFilter

SURFACE = (26, 26, 25)
TILE = (40, 40, 38)
RULE = (70, 70, 66)
PAPER = (236, 233, 222)
BLUE = (57, 135, 229)
ORANGE = (217, 89, 38)
GREEN = (46, 125, 82)
S = 2
OUT = pathlib.Path(__file__).parent


def scene(w, h):
    W, H = w * S, h * S
    img = Image.new("RGB", (W, H), SURFACE)
    glow = Image.new("RGB", (W, H), (0, 0, 0))
    d, g = ImageDraw.Draw(img), ImageDraw.Draw(glow)
    u = H / 578
    cy = H * 0.52

    # Laptop on the left: screen with a clock face, a keyboard deck below.
    lx, lw, lh = W * 0.12, 300 * u, 190 * u
    top = cy - lh * 0.75
    d.rounded_rectangle([lx, top, lx + lw, top + lh], radius=14 * u, fill=TILE, outline=RULE, width=int(4 * u))
    d.polygon([(lx - 30 * u, top + lh + 6 * u), (lx + lw + 30 * u, top + lh + 6 * u),
               (lx + lw + 50 * u, top + lh + 34 * u), (lx - 50 * u, top + lh + 34 * u)], fill=RULE)
    ccx, ccy, r = lx + lw / 2, top + lh / 2, 62 * u
    d.ellipse([ccx - r, ccy - r, ccx + r, ccy + r], outline=PAPER, width=int(6 * u))
    for k in range(12):
        a = k * math.pi / 6
        d.line([ccx + r * 0.78 * math.cos(a), ccy + r * 0.78 * math.sin(a),
                ccx + r * 0.9 * math.cos(a), ccy + r * 0.9 * math.sin(a)], fill=PAPER, width=int(4 * u))
    d.line([ccx, ccy, ccx + r * 0.5 * math.cos(-2.2), ccy + r * 0.5 * math.sin(-2.2)], fill=ORANGE, width=int(8 * u))
    d.line([ccx, ccy, ccx + r * 0.72 * math.cos(-0.35), ccy + r * 0.72 * math.sin(-0.35)], fill=ORANGE, width=int(6 * u))

    # TPU chip on the right: a square die with pins on all four sides.
    tx, ts = W * 0.70, 210 * u
    ty = cy - ts / 2 - 20 * u
    g.rectangle([tx - 30 * u, ty - 30 * u, tx + ts + 30 * u, ty + ts + 30 * u], fill=(20, 50, 110))
    for k in range(7):
        o = ts * (0.12 + k * 0.127)
        for x0, y0, x1, y1 in ((tx + o, ty - 26 * u, tx + o + 12 * u, ty), (tx + o, ty + ts, tx + o + 12 * u, ty + ts + 26 * u),
                               (tx - 26 * u, ty + o, tx, ty + o + 12 * u), (tx + ts, ty + o, tx + ts + 26 * u, ty + o + 12 * u)):
            d.rectangle([x0, y0, x1, y1], fill=(190, 160, 70))
    d.rounded_rectangle([tx, ty, tx + ts, ty + ts], radius=10 * u, fill=(44, 44, 42), outline=BLUE, width=int(5 * u))
    m = 44 * u
    d.rectangle([tx + m, ty + m, tx + ts - m, ty + ts - m], fill=(32, 32, 31), outline=BLUE, width=int(3 * u))

    # Two arcs: the request out (blue, upper) and the reply back (green, lower), dashes with a bright head.
    x0, x1 = lx + lw + 40 * u, tx - 40 * u
    for sign, col, rev in ((-1, BLUE, False), (1, GREEN, True)):
        pts = []
        for i in range(41):
            t = i / 40
            x = x0 + (x1 - x0) * t
            y = cy - 40 * u + sign * (70 * u * math.sin(math.pi * t)) + (30 * u if sign > 0 else 0)
            pts.append((x, y))
        for i in range(0, 40, 2):
            d.line([pts[i], pts[i + 1]], fill=col, width=int(7 * u))
        hx, hy = pts[0] if rev else pts[-1]
        g.ellipse([hx - 26 * u, hy - 26 * u, hx + 26 * u, hy + 26 * u], fill=tuple(int(c * 0.8) for c in col))
        d.ellipse([hx - 10 * u, hy - 10 * u, hx + 10 * u, hy + 10 * u], fill=(255, 255, 255))

    glow = glow.filter(ImageFilter.GaussianBlur(26 * u))
    out = Image.merge("RGB", [Image.eval(Image.blend(a, b, 0.5), lambda v: min(255, v * 2)) for a, b in zip(img.split(), glow.split())])
    return out.resize((w, h), Image.LANCZOS)


for name, size in (("devto-cover", (1376, 578)), ("builder-cover", (1200, 675))):
    tmp = OUT / f"{name}.tmp.jpg"
    scene(*size).save(tmp, quality=90)
    dest = OUT / f"{name}.{hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]}.jpg"
    tmp.rename(dest)
    print(dest.name, size)
