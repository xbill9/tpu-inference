"""Textless cover for the second article: the agent (a clock) and the TPU chip inside one VM, joined by a short loop.

    python3 docs/make_cover_vm.py    # writes docs/devto-vm-cover.<hash>.jpg and docs/builder-vm-cover.<hash>.jpg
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
    cx, cy = W / 2, H * 0.5

    # The VM: one rounded box, centred, with a rack-style rail of status lights along its top edge.
    bw, bh = 760 * u, 330 * u
    bx, by = cx - bw / 2, cy - bh / 2
    d.rounded_rectangle([bx, by, bx + bw, by + bh], radius=22 * u, fill=TILE, outline=RULE, width=int(5 * u))
    for k in range(5):
        lx = bx + 40 * u + k * 26 * u
        d.ellipse([lx, by + 22 * u, lx + 12 * u, by + 34 * u], fill=GREEN if k < 3 else RULE)

    # The agent: a clock face on the left half.
    ccx, ccy, r = bx + bw * 0.27, cy + 14 * u, 78 * u
    d.ellipse([ccx - r, ccy - r, ccx + r, ccy + r], outline=PAPER, width=int(7 * u))
    for k in range(12):
        a = k * math.pi / 6
        d.line([ccx + r * 0.78 * math.cos(a), ccy + r * 0.78 * math.sin(a),
                ccx + r * 0.9 * math.cos(a), ccy + r * 0.9 * math.sin(a)], fill=PAPER, width=int(4 * u))
    d.line([ccx, ccy, ccx + r * 0.5 * math.cos(-2.2), ccy + r * 0.5 * math.sin(-2.2)], fill=ORANGE, width=int(9 * u))
    d.line([ccx, ccy, ccx + r * 0.72 * math.cos(-0.35), ccy + r * 0.72 * math.sin(-0.35)], fill=ORANGE, width=int(7 * u))

    # The TPU chip on the right half.
    ts = 170 * u
    tx, ty = bx + bw * 0.73 - ts / 2, ccy - ts / 2
    g.rectangle([tx - 30 * u, ty - 30 * u, tx + ts + 30 * u, ty + ts + 30 * u], fill=(20, 50, 110))
    for k in range(6):
        o = ts * (0.13 + k * 0.15)
        for x0, y0, x1, y1 in ((tx + o, ty - 22 * u, tx + o + 11 * u, ty), (tx + o, ty + ts, tx + o + 11 * u, ty + ts + 22 * u),
                               (tx - 22 * u, ty + o, tx, ty + o + 11 * u), (tx + ts, ty + o, tx + ts + 22 * u, ty + o + 11 * u)):
            d.rectangle([x0, y0, x1, y1], fill=(190, 160, 70))
    d.rounded_rectangle([tx, ty, tx + ts, ty + ts], radius=10 * u, fill=(44, 44, 42), outline=BLUE, width=int(5 * u))
    m = 36 * u
    d.rectangle([tx + m, ty + m, tx + ts - m, ty + ts - m], fill=(32, 32, 31), outline=BLUE, width=int(3 * u))

    # A short loop between them: request (blue) over, reply (green) under, inside the box.
    x0, x1 = ccx + r + 24 * u, tx - 34 * u
    for sign, col, rev in ((-1, BLUE, False), (1, GREEN, True)):
        pts = [(x0 + (x1 - x0) * i / 20, ccy + sign * (22 * u + 26 * u * math.sin(math.pi * i / 20))) for i in range(21)]
        for i in range(0, 20, 2):
            d.line([pts[i], pts[i + 1]], fill=col, width=int(7 * u))
        hx, hy = pts[0] if rev else pts[-1]
        g.ellipse([hx - 22 * u, hy - 22 * u, hx + 22 * u, hy + 22 * u], fill=tuple(int(c * 0.8) for c in col))
        d.ellipse([hx - 9 * u, hy - 9 * u, hx + 9 * u, hy + 9 * u], fill=(255, 255, 255))

    glow = glow.filter(ImageFilter.GaussianBlur(26 * u))
    out = Image.merge("RGB", [Image.eval(Image.blend(a, b, 0.5), lambda v: min(255, v * 2)) for a, b in zip(img.split(), glow.split())])
    return out.resize((w, h), Image.LANCZOS)


for name, size in (("devto-vm-cover", (1376, 578)), ("builder-vm-cover", (1200, 675))):
    tmp = OUT / f"{name}.tmp.jpg"
    scene(*size).save(tmp, quality=90)
    dest = OUT / f"{name}.{hashlib.sha256(tmp.read_bytes()).hexdigest()[:8]}.jpg"
    tmp.rename(dest)
    print(dest.name, size)
