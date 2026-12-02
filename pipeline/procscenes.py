"""Procedural painted scenes: sky, props and 15 setting renderers. Everything is deterministic from the script text."""
from __future__ import annotations

import math

import numpy as np

from .canvas import mix, mul, ridge, y_at, spline

W, H = 1280, 960
INK = (36, 24, 18)
LIGHT = {"day": ((1, 1, 1), 1.0), "dawn": ((1, .88, .78), .95), "dusk": ((1, .72, .62), .82), "night": ((.42, .5, .85), .55)}
SKY = {"day": ((64, 128, 204), (238, 226, 196)), "dawn": ((92, 112, 168), (250, 192, 134)),
       "dusk": ((58, 56, 118), (240, 126, 82)), "night": ((8, 12, 34), (38, 56, 98))}
HORIZON = {"sea": .56, "desert": .58, "arctic": .52, "mountain": .62, "forest": .60, "castle": .60, "city": .62, "interior": .5,
           "battle": .60, "space": .64, "farm": .56, "sky": .78, "industry": .62, "underground": .5, "landscape": .58}


def L(I, c):
    t, b = LIGHT[I.tod]
    return tuple(max(0, min(255, round(c[i] * t[i] * b * I.dim))) for i in range(3))


def setup(I):
    r = I.rng
    v = getattr(I, "var", None) or {}
    if v.get("tod") and not I.tod_explicit:
        I.tod = v["tod"]
    I.hy = (HORIZON[I.setting] + v.get("hy_shift", 0.0)) * H
    I.gy = H * .91
    I.dim = {"storm": .72, "rain": .8, "fog": .92, "snow": .96}.get(I.weather, 1.0)
    I.sx = W * (v["sun_x"] if "sun_x" in v else float(r.choice([.24, .36, .5, .66, .76])))
    I.sy = I.hy - 36 if I.tod in ("dawn", "dusk") else float(r.uniform(120, 250))
    I.after = None
    I.nofig = I.setting in ("sky",)
    top, hor = SKY[I.tod]
    if I.weather in ("storm", "rain"):
        top, hor = mix(top, (70, 76, 88), .65), mix(hor, (120, 126, 134), .6)
    elif I.weather in ("fog", "snow"):
        top, hor = mix(top, (190, 196, 204), .5), mix(hor, (222, 224, 226), .6)
    if I.weather == "fire" or I.setting == "battle":
        top, hor = mix(top, (90, 50, 50), .3), mix(hor, (232, 104, 40), .5)
    if I.setting == "industry":
        hor = mix(hor, (214, 140, 80), .4)
    I.top, I.hor = top, hor


# ---------------------------------------------------------------- sky
def sky(cv, I):
    r = I.rng
    cv.vgrad(0, I.hy, I.top, I.hor)
    cv.rect(0, I.hy - 1, W, H, I.hor)
    if I.tod == "night" and I.weather in ("clear", "snow"):
        with cv.layer() as l:
            for _ in range(190):
                x, y, rad = r.uniform(0, W), r.uniform(0, I.hy * .9), r.choice([.8, 1.1, 1.6, 2.2])
                l.ell(x, y, rad, rad, (255, 255, 235, int(r.uniform(110, 255))))
        cv.glow(I.sx, I.sy, 170, (190, 205, 255), .5)
        cv.ell(I.sx, I.sy, 36, 36, (238, 240, 222))
        for dx, dy, rr in [(-10, -6, 8), (9, 8, 6), (-4, 12, 4)]:
            cv.ell(I.sx + dx, I.sy + dy, rr, rr, (206, 210, 196))
    elif I.weather not in ("storm", "rain"):
        a = .4 if I.weather == "fog" else .6
        cv.glow(I.sx, I.sy, 460, (255, 214, 140) if I.tod != "day" else (255, 240, 190), a)
        cv.glow(I.sx, I.sy, 150, (255, 250, 230), .85)
        cv.ell(I.sx, I.sy, 44, 44, (255, 250, 222))
    clouds(cv, I)


def clouds(cv, I):
    r = I.rng
    storm = I.weather in ("storm", "rain")
    n = 18 if storm else int(r.integers(4, 9))
    base = {"day": (255, 255, 255), "dawn": (255, 214, 190), "dusk": (255, 170, 140), "night": (52, 66, 104)}[I.tod]
    if storm:
        base = (76, 80, 92)
    shade = mix(base, (90, 96, 120), .45)
    with cv.layer(blur=6) as l:
        for _ in range(n):
            cx, cy = r.uniform(-40, W + 40), r.uniform(30, I.hy * (.45 if storm else .72))
            for _ in range(7):
                rx, ry = r.uniform(60, 150), r.uniform(18, 38)
                ox, oy = r.uniform(-120, 120), r.uniform(-14, 14)
                l.ell(cx + ox, cy + oy + 14, rx, ry * .8, shade + (150,))
                l.ell(cx + ox, cy + oy, rx, ry, base + (205,))
    if storm and "lightning" in I.words:
        x, y = float(r.uniform(300, 900)), 40.0
        pts = [(x, y)]
        while y < I.hy:
            x += r.uniform(-34, 34)
            y += r.uniform(30, 60)
            pts.append((x, y))
        with cv.layer(blur=4) as l:
            l.line(pts, (200, 220, 255, 220), 14)
        cv.line(pts, (255, 255, 255), 4)


# ---------------------------------------------------------------- helpers
def land(cv, I, base, amp, col, haze=0., rough=.55, x0=-20, x1=W + 20, octs=6):
    pts = ridge(I.rng, x0, x1, base, amp, rough, octs=octs)
    cv.poly(pts + [(x1, H + 20), (x0, H + 20)], L(I, mix(col, I.hor, haze)))
    return pts


def snowcap(cv, I, pts, top_y, rock):
    """Draw snow on ridge `pts`: thicker on high peaks."""
    ys = [p[1] for p in pts]
    lo = min(ys)
    snow = [(x, y) for x, y in pts]
    cv.poly(snow + [(pts[-1][0], H + 20), (pts[0][0], H + 20)], L(I, (240, 244, 250)))
    under = [(x, y + 16 + 130 * max(0.0, min(1.0, (top_y - y) / max(1.0, top_y - lo))) ** 1.3) for x, y in pts]
    cv.poly(under + [(pts[-1][0], H + 20), (pts[0][0], H + 20)], L(I, rock))


def pine(cv, I, x, y, h, col, snow=False):
    w = h * .40
    cv.rect(x - h * .03, y - h * .16, x + h * .03, y, L(I, (70, 48, 32)))
    for i in range(4):
        t = i / 4
        yy = y - h * .12 - h * .84 * t
        ww = w * (1 - t * .68)
        top = yy - h * .30 * (1 - t * .2)
        cv.poly([(x - ww / 2, yy), (x + ww / 2, yy), (x, top)], L(I, mul(col, 1.0 - t * .1)))
        cv.poly([(x, top), (x + ww / 2, yy), (x + ww * .05, yy)], L(I, mul(col, .74 - t * .08)))
        if snow:
            cv.poly([(x - ww * .3, yy - h * .095), (x + ww * .3, yy - h * .095), (x, top)], L(I, (238, 244, 250)))


def broad(cv, I, x, y, h, col):
    cv.rect(x - h * .04, y - h * .42, x + h * .04, y, L(I, (78, 54, 36)))
    rr, cy = h * .2, y - h * .62
    for dx, dy in [(-.9, .35), (.9, .35), (0, -.1), (-.5, -.65), (.55, -.6), (0, .38)]:
        cv.ell(x + dx * rr * 1.1, cy + dy * rr * 1.1, rr, rr * .92, L(I, mul(col, .84)))
    for dx, dy in [(-.55, .1), (.3, -.45), (-.2, -.7), (.7, .15)]:
        cv.ell(x + dx * rr, cy + dy * rr - rr * .12, rr * .62, rr * .55, L(I, mul(col, 1.14)))


def palm(cv, I, x, y, h):
    top = (x + h * .18, y - h)
    cv.line(spline([(x, y), (x - h * .05, y - h * .5), top], 6), L(I, (112, 80, 52)), h * .05)
    for a in np.linspace(-2.6, -.4, 7):
        ex, ey = top[0] + math.cos(a) * h * .5, top[1] + math.sin(a) * h * .22 + h * .2
        cv.line(spline([top, (top[0] + math.cos(a) * h * .3, top[1] + math.sin(a) * h * .26 - h * .06), (ex, ey)], 5), L(I, (62, 120, 62)), h * .05)


def house(cv, I, x, y, w, h, wall, roof, lit=None, chimney=True):
    lit = I.tod in ("night", "dusk") if lit is None else lit
    cv.rect(x - w / 2, y - h, x + w / 2, y, L(I, wall))
    cv.rect(x + w * .18, y - h, x + w / 2, y, L(I, mul(wall, .78)))
    cv.poly([(x - w * .6, y - h), (x + w * .6, y - h), (x, y - h - w * .44)], L(I, roof))
    cv.poly([(x, y - h - w * .44), (x + w * .6, y - h), (x + w * .1, y - h)], L(I, mul(roof, .72)))
    if chimney:
        cv.rect(x + w * .22, y - h - w * .42, x + w * .34, y - h - w * .12, L(I, (110, 84, 72)))
    cv.rect(x - w * .08, y - h * .42, x + w * .08, y, L(I, (62, 40, 28)))
    wc = (255, 214, 120) if lit else (126, 152, 170)
    for sx in (-.3, .3):
        cv.rect(x + sx * w - w * .07, y - h * .72, x + sx * w + w * .07, y - h * .5, L(I, wc) if not lit else wc)


def castle(cv, I, x, y, s):
    st, dk = (150, 142, 132), (96, 90, 86)
    lit = I.tod in ("night", "dusk")
    cv.rect(x - 70 * s, y - 150 * s, x + 70 * s, y, L(I, st))
    cv.rect(x + 20 * s, y - 150 * s, x + 70 * s, y, L(I, mul(st, .8)))
    for i in range(7):
        cv.rect(x - 70 * s + i * 20 * s, y - 166 * s, x - 62 * s + i * 20 * s, y - 150 * s, L(I, st))
    for tx in (-118, 118):
        cv.rect(x + tx * s - 24 * s, y - 220 * s, x + tx * s + 24 * s, y, L(I, st))
        cv.rect(x + tx * s + 6 * s, y - 220 * s, x + tx * s + 24 * s, y, L(I, mul(st, .8)))
        cv.poly([(x + tx * s - 32 * s, y - 220 * s), (x + tx * s + 32 * s, y - 220 * s), (x + tx * s, y - 290 * s)], L(I, (150, 56, 48)))
        cv.line([(x + tx * s, y - 290 * s), (x + tx * s, y - 318 * s)], L(I, INK), 2)
        cv.poly([(x + tx * s, y - 318 * s), (x + tx * s + 22 * s, y - 310 * s), (x + tx * s, y - 302 * s)], L(I, (200, 50, 50)))
        cv.rect(x + tx * s - 4 * s, y - 180 * s, x + tx * s + 4 * s, y - 156 * s, (255, 214, 120) if lit else L(I, dk))
    cv.ell(x, y - 60 * s, 20 * s, 24 * s, L(I, (40, 30, 26)))
    cv.rect(x - 20 * s, y - 60 * s, x + 20 * s, y, L(I, (40, 30, 26)))
    for wx in (-40, 40):
        cv.rect(x + wx * s - 4 * s, y - 120 * s, x + wx * s + 4 * s, y - 96 * s, (255, 214, 120) if lit else L(I, dk))


def pyramid(cv, I, x, y, w):
    h = w * .64
    cv.poly([(x - w / 2, y), (x, y - h), (x + w * .16, y)], L(I, (232, 196, 128)))
    cv.poly([(x, y - h), (x + w / 2, y), (x + w * .16, y)], L(I, (178, 138, 84)))
    for i in range(1, 6):
        yy = y - h * i / 6
        cv.line([(x - (w / 2) * (1 - i / 6) * .96 + w * .02, yy), (x + (w / 2) * (1 - i / 6) * .96, yy)], L(I, (150, 114, 70)), 1.2, cap=False)


def windmill(cv, I, x, y, s):
    cv.poly([(x - 30 * s, y), (x + 30 * s, y), (x + 18 * s, y - 120 * s), (x - 18 * s, y - 120 * s)], L(I, (214, 196, 166)))
    cv.poly([(x + 4 * s, y), (x + 30 * s, y), (x + 18 * s, y - 120 * s), (x + 4 * s, y - 120 * s)], L(I, (176, 158, 132)))
    cv.poly([(x - 24 * s, y - 120 * s), (x + 24 * s, y - 120 * s), (x, y - 156 * s)], L(I, (120, 70, 50)))
    a0 = float(I.rng.uniform(0, 1.5))
    for k in range(4):
        a = a0 + k * math.pi / 2
        ex, ey = x + math.cos(a) * 92 * s, y - 128 * s + math.sin(a) * 92 * s
        cv.line([(x, y - 128 * s), (ex, ey)], L(I, (96, 72, 52)), 4)
        px, py = -math.sin(a) * 16 * s, math.cos(a) * 16 * s
        mx, my = x + math.cos(a) * 44 * s, y - 128 * s + math.sin(a) * 44 * s
        cv.poly([(mx, my), (ex, ey), (ex + px, ey + py), (mx + px, my + py)], L(I, (236, 228, 208)))


def smoke(cv, I, x, y, s, col=(90, 90, 96), n=9, drift=60):
    r = I.rng
    with cv.layer(blur=9) as l:
        for i in range(n):
            t = i / n
            l.ell(x + drift * t * s + r.uniform(-8, 8), y - t * 150 * s, (14 + t * 36) * s, (12 + t * 30) * s, col + (int(200 * (1 - t * .8)),))


def flag(cv, I, x, y, s, col):
    cv.line([(x, y), (x, y - 90 * s)], L(I, (80, 60, 44)), 3)
    cv.poly([(x, y - 90 * s), (x + 46 * s, y - 80 * s), (x + 30 * s, y - 68 * s), (x + 46 * s, y - 56 * s), (x, y - 62 * s)], col)


def iceberg(cv, I, x, y, s):
    P = [(-1, 0), (-.72, -.46), (-.46, -.34), (-.14, -1), (.16, -.62), (.44, -.82), (.78, -.3), (1, 0)]
    pts = [(x + px * 170 * s, y + py * 190 * s) for px, py in P]
    cv.poly(pts, L(I, (232, 244, 252)))
    cv.poly([(x - .14 * 170 * s, y - 190 * s), pts[4], pts[5], pts[6], pts[7], (x + 30 * s, y)], L(I, (150, 190, 214)))
    cv.poly([pts[3], pts[4], (x + 20 * s, y - 120 * s)], L(I, (196, 224, 240)))
    with cv.layer(blur=2) as l:
        l.poly([(x - 170 * s, y), (x + 170 * s, y), (x + 100 * s, y + 110 * s), (x - 60 * s, y + 150 * s)], (96, 190, 214, 90))


def ship(cv, I, x, y, s, kind):
    night = I.tod in ("night", "dusk")
    if kind == "steam":
        w, h = 380 * s, 46 * s
        cv.poly([(x - w / 2, y - h), (x + w / 2 + 26 * s, y - h - 10 * s), (x + w / 2 - 14 * s, y), (x - w / 2 + 16 * s, y)], L(I, (28, 30, 38)))
        cv.poly([(x - w / 2 + 6 * s, y - h * .34), (x + w / 2 - 6 * s, y - h * .34), (x + w / 2 - 14 * s, y), (x - w / 2 + 16 * s, y)], L(I, (150, 40, 36)))
        for i, (ww, hh) in enumerate([(.9, 24), (.7, 22), (.5, 20)]):
            top = y - h - sum([24, 22, 20][:i + 1]) * s
            cv.rect(x - w * ww / 2 * .98, top, x + w * ww / 2 * .98 - w * .04, top + hh * s, L(I, (236, 232, 222)))
            for k in range(int(ww * 26)):
                cv.ell(x - w * ww / 2 * .9 + k * (w * ww * .9 / (ww * 26)), top + hh * s * .5, 2 * s, 2 * s, (255, 214, 120) if night else L(I, (90, 110, 130)))
        for k in range(4):
            fx = x - w * .22 + k * w * .15
            cv.rect(fx - 10 * s, y - h - 118 * s, fx + 10 * s, y - h - 40 * s, L(I, (222, 166, 80)))
            cv.rect(fx - 11 * s, y - h - 118 * s, fx + 11 * s, y - h - 104 * s, L(I, (24, 24, 28)))
        smoke(cv, I, x - w * .22 + 3 * w * .15, y - h - 120 * s, s * 1.4, (84, 84, 90), 8, 110)
        for mx in (x - w * .4, x + w * .38):
            cv.line([(mx, y - h - 44 * s), (mx, y - h - 126 * s)], L(I, (40, 34, 30)), 2.2 * s)
    else:
        w, h = 300 * s, 54 * s
        cv.poly([(x - w / 2, y - h), (x + w / 2, y - h - 12 * s), (x + w / 2 - 36 * s, y), (x - w / 2 + 30 * s, y)], L(I, (84, 56, 38)))
        cv.poly([(x - w / 2, y - h), (x + w / 2, y - h - 12 * s), (x + w / 2 - 6 * s, y - h * .7), (x - w / 2 + 6 * s, y - h * .7)], L(I, (186, 150, 90)))
        for k, (mx, mh) in enumerate([(-.28, 210), (0, 260), (.26, 200)]):
            px = x + mx * w
            cv.line([(px, y - h), (px, y - h - mh * s)], L(I, (60, 44, 32)), 3.5 * s)
            for j in range(2):
                y0 = y - h - mh * s * (.08 + j * .5)
                y1 = y0 - mh * s * .42
                sw = 40 * s * (1 - j * .2)
                cv.poly(spline([(px - sw, y0), (px - sw * .9, y1), (px + sw * .9, y1), (px + sw, y0), (px, y0 + 14 * s)], 4, True), L(I, (238, 228, 200)))
        flag(cv, I, x, y - h - 262 * s, s * .5, (200, 50, 50))
    with cv.layer(blur=1.5) as l:
        l.line([(x - 220 * s, y + 3), (x + 220 * s, y + 3)], (255, 255, 255, 170), 5)


def locomotive(cv, I, x, y, s):
    cv.rect(x - 150 * s, y - 80 * s, x + 70 * s, y - 20 * s, L(I, (40, 42, 50)), r=24 * s)
    cv.rect(x + 40 * s, y - 128 * s, x + 130 * s, y - 20 * s, L(I, (120, 40, 36)))
    cv.rect(x + 30 * s, y - 140 * s, x + 140 * s, y - 128 * s, L(I, (30, 30, 34)))
    cv.rect(x + 62 * s, y - 112 * s, x + 108 * s, y - 80 * s, (255, 214, 120) if I.tod in ("night", "dusk") else L(I, (150, 170, 180)))
    cv.poly([(x - 128 * s, y - 80 * s), (x - 104 * s, y - 80 * s), (x - 98 * s, y - 128 * s), (x - 134 * s, y - 128 * s)], L(I, (28, 28, 32)))
    cv.poly([(x - 150 * s, y - 20 * s), (x - 176 * s, y), (x - 150 * s, y)], L(I, (60, 60, 66)))
    for wx, wr in [(-100, 22), (-40, 22), (60, 28)]:
        cv.ell(x + wx * s, y - wr * s * .5, wr * s, wr * s, L(I, (140, 36, 32)), INK, 2)
        cv.ell(x + wx * s, y - wr * s * .5, 4 * s, 4 * s, L(I, (40, 40, 40)))
    smoke(cv, I, x - 116 * s, y - 130 * s, s * 1.3, (60, 60, 66), 8, -70)


def plane(cv, I, x, y, s, modern):
    col = L(I, (210, 214, 220) if modern else (186, 60, 50))
    dk = L(I, (90, 96, 108))
    if modern:
        cv.poly(spline([(x - 190 * s, y), (x - 120 * s, y - 24 * s), (x + 150 * s, y - 20 * s), (x + 210 * s, y), (x + 150 * s, y + 18 * s), (x - 120 * s, y + 16 * s)], 5, True), col, INK, 2)
        cv.poly([(x - 20 * s, y + 8 * s), (x + 60 * s, y + 70 * s), (x + 100 * s, y + 70 * s), (x + 60 * s, y + 8 * s)], dk)
        cv.poly([(x - 20 * s, y - 8 * s), (x + 50 * s, y - 70 * s), (x + 86 * s, y - 70 * s), (x + 60 * s, y - 8 * s)], dk)
        cv.poly([(x - 170 * s, y - 14 * s), (x - 190 * s, y - 70 * s), (x - 150 * s, y - 70 * s), (x - 110 * s, y - 20 * s)], col, INK, 2)
    else:
        cv.poly(spline([(x - 150 * s, y + 6), (x - 100 * s, y - 20 * s), (x + 90 * s, y - 16 * s), (x + 130 * s, y + 4), (x + 80 * s, y + 24 * s), (x - 100 * s, y + 20 * s)], 5, True), col, INK, 2)
        for wy in (-58, 20):
            cv.rect(x - 90 * s, y + wy * s, x + 90 * s, y + (wy + 14) * s, L(I, (236, 226, 200)), INK, 2)
        for px in (-50, 50):
            cv.line([(x + px * s, y - 44 * s), (x + px * s, y + 22 * s)], L(I, INK), 3)
        cv.poly([(x - 150 * s, y), (x - 176 * s, y - 40 * s), (x - 130 * s, y - 10 * s)], col, INK, 2)
        with cv.layer(blur=2) as l:
            l.ell(x + 140 * s, y + 4, 8 * s, 46 * s, (230, 230, 230, 150))


def rocket(cv, I, x, y, s):
    cv.poly([(x - 30 * s, y - 40 * s), (x - 70 * s, y + 40 * s), (x - 30 * s, y + 10 * s)], (200, 50, 50), INK, 2)
    cv.poly([(x + 30 * s, y - 40 * s), (x + 70 * s, y + 40 * s), (x + 30 * s, y + 10 * s)], (200, 50, 50), INK, 2)
    cv.poly(spline([(x - 32 * s, y + 20 * s), (x - 34 * s, y - 70 * s), (x, y - 170 * s), (x + 34 * s, y - 70 * s), (x + 32 * s, y + 20 * s)], 6), (236, 238, 244), INK, 2)
    cv.poly([(x - 22 * s, y - 118 * s), (x, y - 170 * s), (x + 22 * s, y - 118 * s)], (200, 50, 50))
    cv.ell(x, y - 70 * s, 14 * s, 14 * s, (120, 190, 230), INK, 2)
    with cv.layer(blur=5) as l:
        l.poly([(x - 22 * s, y + 20 * s), (x + 22 * s, y + 20 * s), (x, y + 120 * s)], (255, 180, 60, 230))


def person_silhouette(cv, x, y, h, col, spear=False):
    r = h * .11
    cv.poly([(x - h * .14, y - h * .78), (x + h * .14, y - h * .78), (x + h * .18, y - h * .3), (x - h * .18, y - h * .3)], col)
    cv.rect(x - h * .12, y - h * .32, x - h * .02, y, col)
    cv.rect(x + h * .02, y - h * .32, x + h * .12, y, col)
    cv.ell(x, y - h * .9, r, r, col)
    if spear:
        cv.line([(x + h * .22, y), (x + h * .22, y - h * 1.35)], col, max(1.2, h * .04))
        cv.poly([(x + h * .22 - h * .05, y - h * 1.35), (x + h * .22 + h * .05, y - h * 1.35), (x + h * .22, y - h * 1.5)], col)


# ---------------------------------------------------------------- settings
def sc_sea(cv, I):
    r, hy = I.rng, I.hy
    wt, wb = L(I, mix(I.hor, (46, 96, 128), .5)), L(I, (16, 44, 72))
    cv.vgrad(hy, H, wt, wb)
    land(cv, I, hy - 2, 12, (70, 90, 100), haze=.55) if r.random() < .4 else None
    cv.vgrad(hy + 2, H, wt, wb)
    col = (255, 236, 170) if I.tod != "night" else (210, 220, 255)
    with cv.layer(blur=2) as l:
        for i in range(46):
            t = i / 46
            l.ell(I.sx + r.uniform(-6, 6) * (1 + t * 3), hy + 6 + t * (H - hy) * .8, (14 + t * 130) * r.uniform(.5, 1), 1.5 + t * 3.2, col + (int(150 * (1 - t * .6)),))
    with cv.layer(blur=.5) as l:
        for i in range(320):
            t = r.random() ** 1.5
            y, x, ln = hy + 4 + t * (H - hy) * .97, r.uniform(-40, W), 18 + t * 150
            c = mix(wt, (255, 255, 255), .35) if r.random() < .5 else mix(wb, (0, 0, 0), .2)
            l.line([(x, y), (x + ln * .5, y - 1 - t * 3), (x + ln, y)], c + (int(70 + 90 * t),), 1 + t * 3)
    if "iceberg" in I.props:
        iceberg(cv, I, W * .72, hy + 40, 1.0)
    if "ship" in I.props or "sailor" in I.people or r.random() < .7:
        steam = I.era in ("victorian", "modern") or "steam" in I.words or "titanic" in I.words
        ship(cv, I, W * (.34 if "iceberg" in I.props else float(r.choice([.4, .6]))), hy + 34, 1.0, "steam" if steam else "sail")
    if "ship" in I.props or "sailor" in I.people:
        I.gy = H * .95
        cv.poly([(0, H * .80), (W, H * .78), (W, H), (0, H)], L(I, (112, 78, 50)))
        for i in range(8):
            y = H * .80 + i * H * .027
            cv.line([(0, y), (W, y - H * .02 * (1 - i / 8))], L(I, (70, 46, 30)), 2, cap=False)
        cv.line([(0, H * .735), (W, H * .715)], L(I, (80, 54, 36)), 12)
        for x in range(30, W, 96):
            cv.rect(x - 5, H * .72 + (30 - x) * .0, x + 5, H * .80, L(I, (80, 54, 36)))
    else:
        I.gy = H * .93
        cv.poly(spline([(0, H * .86), (W * .3, H * .84), (W * .6, H * .88), (W, H * .85), (W, H), (0, H)], 8), L(I, (206, 184, 140)))
        with cv.layer(blur=1.5) as l:
            l.line(spline([(0, H * .86), (W * .3, H * .84), (W * .6, H * .88), (W, H * .85)], 8), (255, 255, 255, 190), 8)
        for x, rr in [(90, 48), (1140, 60), (980, 28)]:
            cv.ell(x, H * .93, rr, rr * .6, L(I, (90, 84, 82)))


def sc_desert(cv, I):
    r, hy = I.rng, I.hy
    land(cv, I, hy, 18, (216, 178, 120), haze=.6)
    for x, w in [(W * .3, 300), (W * .56, 220), (W * .78, 150)]:
        pyramid(cv, I, x, hy + 14, w)
    land(cv, I, hy + 70, 30, (222, 182, 120), haze=.3)
    land(cv, I, hy + 150, 40, (210, 164, 100), haze=.1)
    if r.random() < .7:
        palm(cv, I, W * (.88 if (getattr(I, 'var', None) or {}).get('side', 1) == -1 else .12), hy + 130, 230)
    I.gy = H * .94
    cv.poly(spline([(0, H * .88), (W * .4, H * .84), (W * .7, H * .9), (W, H * .86), (W, H), (0, H)], 8), L(I, (200, 150, 88)))


def sc_arctic(cv, I):
    r, hy = I.rng, I.hy
    if I.tod == "night":
        with cv.layer(blur=18) as l:
            for k in range(3):
                x0 = r.uniform(100, 700)
                pts = [(x0 + i * 70, 120 + 60 * math.sin(i * .7 + k)) for i in range(9)]
                l.poly(pts + [(p[0], p[1] + 160) for p in reversed(pts)], ([(90, 255, 170), (120, 200, 255), (190, 120, 255)][k]) + (110,))
    pts = land(cv, I, hy - 10, 80, (190, 214, 230), haze=.5, rough=.5)
    snowcap(cv, I, pts, hy - 10, (150, 182, 206))
    land(cv, I, hy + 70, 26, (228, 238, 246), haze=.2)
    for x in np.linspace(60, W - 60, 7):
        if r.random() < .6:
            pine(cv, I, float(x) + r.uniform(-30, 30), hy + 96 + r.uniform(0, 40), r.uniform(90, 170), (44, 86, 70), snow=True)
    if "iceberg" in I.props or r.random() < .35:
        iceberg(cv, I, W * .7, hy + 110, .8)
    I.gy = H * .94
    cv.poly(spline([(0, H * .86), (W * .35, H * .83), (W * .7, H * .88), (W, H * .84), (W, H), (0, H)], 8), L(I, (240, 246, 252)))


def sc_mountain(cv, I):
    r, hy = I.rng, I.hy
    for k, (b, a, c, hz) in enumerate([(hy - 130, 150, (150, 160, 184), .55), (hy - 60, 130, (118, 128, 150), .35), (hy + 6, 90, (84, 96, 112), .15)]):
        pts = land(cv, I, b, a, c, haze=hz, rough=.62, octs=7)
        if k < 2:
            snowcap(cv, I, pts, b - 20, mix(c, I.hor, hz))
    land(cv, I, hy + 90, 30, (60, 96, 70), haze=.05)
    for x in np.linspace(0, W, 16):
        pine(cv, I, float(x) + r.uniform(-30, 30), hy + 120 + r.uniform(0, 60), r.uniform(90, 190), (38, 78, 56))
    I.gy = H * .94
    cv.poly(spline([(0, H * .86), (W * .4, H * .83), (W * .7, H * .88), (W, H * .85), (W, H), (0, H)], 8), L(I, (92, 112, 70)))


def sc_forest(cv, I):
    r, hy = I.rng, I.hy
    cv.vgrad(0, H, mix(I.top, (40, 70, 60), .35), mix(I.hor, (120, 150, 100), .4))
    if I.tod != "night":
        with cv.layer(blur=10) as l:
            for k in range(5):
                x = r.uniform(100, W - 100)
                l.poly([(x, 0), (x + 40, 0), (x + 40 + 220, H * .8), (x - 60 + 160, H * .8)], (255, 244, 190, 60))
    for k, (y, n, hmin, hmax, col, hz) in enumerate([(hy - 20, 26, 110, 200, (60, 100, 78), .6), (hy + 40, 18, 150, 250, (44, 84, 62), .4), (hy + 110, 12, 220, 340, (34, 70, 50), .2)]):
        for x in sorted(r.uniform(-40, W + 40) for _ in range(n)):
            c = mix(col, I.hor, hz)
            (pine if r.random() < .55 else broad)(cv, I, float(x), y + r.uniform(-10, 20), r.uniform(hmin, hmax), c)
    land(cv, I, hy + 170, 20, (58, 96, 58), haze=0)
    for x in (-40, W - 20):
        cv.rect(x - 20, 0, x + 120, H, L(I, (56, 40, 30)))
        cv.rect(x + 60, 0, x + 120, H, L(I, (40, 28, 22)))
    I.gy = H * .96
    cv.poly(spline([(0, H * .88), (W * .5, H * .86), (W, H * .89), (W, H), (0, H)], 8), L(I, (50, 90, 52)))


def sc_castle(cv, I):
    r, hy = I.rng, I.hy
    land(cv, I, hy - 60, 70, (96, 120, 120), haze=.55, rough=.6)
    pts = land(cv, I, hy + 10, 40, (80, 116, 76), haze=.25)
    cx = W * float(r.choice([.34, .64]))
    cy = y_at(pts, cx) + 6
    castle(cv, I, cx, cy, 1.5)
    for k in range(5):
        x = float(r.uniform(60, W - 60))
        if abs(x - cx) > 250:
            house(cv, I, x, y_at(pts, x) + 60, r.uniform(60, 90), r.uniform(46, 66), (206, 190, 160), (140, 70, 52))
    for x in np.linspace(0, W, 9):
        broad(cv, I, float(x) + r.uniform(-30, 30), hy + 120 + r.uniform(0, 50), r.uniform(110, 180), (62, 108, 60))
    land(cv, I, hy + 180, 20, (70, 110, 64), haze=0)
    if r.random() < .8:
        flag(cv, I, float(r.uniform(80, 400)), hy + 200, 1.3, (190, 44, 48))
    I.gy = H * .95


def sc_city(cv, I):
    r, hy = I.rng, I.hy
    old = I.era in ("ancient", "medieval", "classic")
    modern = I.era == "modern"
    for k, (base, hz, n) in enumerate([(hy, .6, 22), (hy + 30, .3, 16)]):
        x = -20.0
        while x < W + 20:
            w = float(r.uniform(50, 110) * (1.3 - k * .2))
            h = float(r.uniform(90, 330 if modern else 190) * (1 - k * .15))
            wall = mix((170, 150, 130) if old else ((120, 140, 160) if modern else (150, 96, 78)), I.hor, hz)
            if old:
                house(cv, I, x + w / 2, base + 80, w, h * .55, mix((206, 190, 160), I.hor, hz), mix((150, 70, 52), I.hor, hz))
            else:
                cv.rect(x, base + 80 - h, x + w, base + 80, L(I, wall))
                cv.rect(x + w * .7, base + 80 - h, x + w, base + 80, L(I, mul(wall, .8)))
                lit = I.tod in ("night", "dusk")
                for wy in np.arange(base + 80 - h + 14, base + 70, 26):
                    for wx in np.arange(x + 10, x + w - 14, 20):
                        on = lit and r.random() < .6
                        cv.rect(float(wx), float(wy), float(wx) + 9, float(wy) + 13, (255, 214, 120) if on else L(I, mul(wall, 1.2 if modern else .7)))
                if not modern and r.random() < .5:
                    cv.rect(x + w * .2, base + 80 - h - 30, x + w * .32, base + 80 - h, L(I, (90, 70, 62)))
            x += w + float(r.uniform(-8, 6))
    if "tower" in I.props or r.random() < .4:
        tx = float(r.choice([W * .25, W * .75]))
        cv.rect(tx - 30, hy - 170, tx + 30, hy + 90, L(I, (150, 140, 130)))
        cv.poly([(tx - 40, hy - 170), (tx + 40, hy - 170), (tx, hy - 250)], L(I, (110, 80, 70)))
        cv.ell(tx, hy - 120, 16, 16, L(I, (236, 230, 210)), INK, 2)
    I.gy = H * .95
    vp = W / 2
    cv.poly([(0, H * .8), (W, H * .8), (W, H), (0, H)], L(I, (118, 108, 98)))
    for k in range(-8, 9):
        cv.line([(vp + k * 14, H * .8), (vp + k * 160, H)], L(I, (84, 76, 70)), 1.5, cap=False)
    for k in range(1, 7):
        y = H * .8 + (H * .2) * (k / 6) ** 1.7
        cv.line([(0, y), (W, y)], L(I, (84, 76, 70)), 1.2, cap=False)
    for x in (W * .12, W * .88):
        cv.line([(x, H * .8), (x, H * .5)], L(I, (40, 36, 34)), 6)
        cv.ell(x, H * .49, 14, 18, (255, 226, 150) if I.tod != "day" else L(I, (230, 226, 200)), INK, 2)
        if I.tod != "day":
            cv.glow(x, H * .49, 120, (255, 210, 120), .6)


def sc_interior(cv, I):
    r = I.rng
    I.hy, I.gy = H * .5, H * .86
    wall = (118, 84, 56) if I.era != "modern" else (176, 168, 156)
    cv.vgrad(0, H, L(I, mul(wall, 1.15)), L(I, mul(wall, .7)))
    for y in range(0, int(H), 46):
        cv.line([(0, y), (W, y)], L(I, mul(wall, .62)), 1.5, cap=False)
    cols = [(168, 70, 52), (60, 110, 130), (80, 120, 76), (190, 150, 64), (120, 80, 120), (200, 190, 170)]
    for row, y in enumerate([H * .22, H * .42, H * .62]):
        cv.rect(0, y, W, y + 12, L(I, (84, 56, 36)))
        x = 20.0
        while x < W - 20:
            kind = r.integers(0, 3)
            c = cols[int(r.integers(0, len(cols)))]
            if kind == 0:
                w, h = float(r.uniform(40, 64)), float(r.uniform(62, 96))
                cv.rect(x, y - h, x + w, y, L(I, c), L(I, INK), 1.4, r=10)
                cv.rect(x + w * .15, y - h - 10, x + w * .85, y - h, L(I, (110, 80, 52)))
                cv.rect(x + w * .2, y - h * .62, x + w * .8, y - h * .3, L(I, (230, 218, 190)))
            elif kind == 1:
                w, h = float(r.uniform(20, 32)), float(r.uniform(74, 108))
                cv.rect(x, y - h, x + w, y, L(I, c), L(I, INK), 1.2)
            else:
                w, h = float(r.uniform(50, 76)), float(r.uniform(40, 58))
                cv.ell(x + w / 2, y - h * .5, w / 2, h / 2, L(I, c), L(I, INK), 1.4)
                cv.rect(x + w * .3, y - h - 6, x + w * .7, y - h * .85, L(I, (110, 80, 52)))
            x += w + float(r.uniform(4, 16))
    wx = float(r.choice([W * .12, W * .86]))
    cv.rect(wx - 70, H * .12, wx + 70, H * .55, L(I, (60, 40, 28)))
    cv.rect(wx - 58, H * .14, wx + 58, H * .53, (190, 220, 240) if I.tod == "day" else (40, 50, 90))
    cv.line([(wx, H * .14), (wx, H * .53)], L(I, (60, 40, 28)), 5)
    cv.line([(wx - 58, H * .335), (wx + 58, H * .335)], L(I, (60, 40, 28)), 5)
    with cv.layer(blur=14) as l:
        l.poly([(wx - 58, H * .14), (wx + 58, H * .14), (wx + 340 * (1 if wx < W / 2 else -1), H * .9), (wx - 100 * (1 if wx < W / 2 else -1), H * .9)], (255, 236, 180, 70))
    lx = W * .5
    cv.line([(lx, 0), (lx, H * .1)], L(I, (40, 30, 24)), 3)
    cv.glow(lx, H * .13, 260, (255, 200, 110), .55)
    cv.ell(lx, H * .13, 20, 24, (255, 226, 150))

    def counter():
        cv.rect(0, H * .8, W, H, L(I, (96, 62, 40)))
        cv.rect(0, H * .8, W, H * .83, L(I, (132, 90, 58)))
        for x in range(0, W, 120):
            cv.line([(x, H * .83), (x, H)], L(I, (70, 44, 30)), 2, cap=False)
        cv.rect(W * .12, H * .8 - 14, W * .22, H * .8, L(I, (200, 70, 60)))
        cv.ell(W * .86, H * .8 - 14, 36, 14, L(I, (150, 144, 136)), INK, 2)
        cv.poly([(W * .55, H * .8), (W * .64, H * .8), (W * .62, H * .775), (W * .57, H * .775)], L(I, (236, 226, 200)), INK, 1.5)
    I.after = counter


def sc_battle(cv, I):
    r, hy = I.rng, I.hy
    cv.glow(W * .5, hy, 700, (255, 110, 40), .55)
    land(cv, I, hy - 20, 40, (72, 56, 56), haze=.45)
    for k in range(4):
        smoke(cv, I, float(r.uniform(100, W - 100)), hy + 10, float(r.uniform(1.4, 2.4)), (50, 44, 44), 10, float(r.uniform(-80, 80)))
    land(cv, I, hy + 40, 30, (62, 50, 46), haze=.2)
    for x in np.linspace(20, W - 20, 30):
        person_silhouette(cv, float(x) + r.uniform(-12, 12), hy + 100 + r.uniform(-6, 14), float(r.uniform(52, 70)), L(I, (30, 24, 26)), spear=r.random() < .6)
    for x in (W * .2, W * .78):
        flag(cv, I, float(x), hy + 100, 1.4, (190, 44, 48))
    land(cv, I, hy + 170, 24, (54, 44, 40), haze=0)
    with cv.layer(blur=3) as l:
        for _ in range(60):
            x, y = r.uniform(0, W), r.uniform(hy - 200, hy + 160)
            l.ell(x, y, 2.5, 2.5, (255, 170, 60, int(r.uniform(120, 240))))
    I.gy = H * .95


def sc_space(cv, I):
    r, hy = I.rng, I.hy
    cv.vgrad(0, H, (4, 6, 18), (18, 14, 40))
    with cv.layer(blur=40) as l:
        for c in [(120, 60, 180), (40, 100, 190), (180, 60, 120)]:
            l.ell(r.uniform(200, W - 200), r.uniform(100, 500), r.uniform(160, 300), r.uniform(80, 160), c + (80,))
    with cv.layer() as l:
        for _ in range(320):
            x, y, rad = r.uniform(0, W), r.uniform(0, H * .8), r.choice([.8, 1.1, 1.6, 2.2])
            l.ell(x, y, rad, rad, (255, 255, 240, int(r.uniform(110, 255))))
    px, py, pr = float(r.choice([W * .28, W * .7])), H * .32, float(r.uniform(150, 230))
    pc = [(196, 120, 80), (90, 140, 200), (210, 190, 140)][int(r.integers(0, 3))]
    cv.glow(px, py, pr * 1.9, mix(pc, (255, 255, 255), .3), .4)
    dark, bright = mix(pc, (0, 0, 0), .62), mix(pc, (255, 255, 255), .18)
    cv.ell(px, py, pr, pr, dark)
    for k in range(1, 13):
        t = k / 12
        cv.ell(px - pr * .28 * t, py - pr * .28 * t, pr * (1 - .55 * t), pr * (1 - .55 * t), mix(dark, bright, t))
    with cv.layer() as l:
        for k in range(6):
            yy = py - pr * .8 + k * pr * .3
            half = math.sqrt(max(pr * pr - (abs(yy - py) + pr * .08) ** 2, 1))
            l.rect(px - half, yy, px + half, yy + pr * .06, mix(pc, (255, 255, 255) if k % 2 else (40, 30, 30), .25) + (110,))
    land(cv, I, H * .84, 24, (118, 112, 118), haze=0)
    cv.poly(spline([(0, H * .86), (W * .4, H * .84), (W, H * .87), (W, H), (0, H)], 8), (136, 130, 136))
    for _ in range(16):
        x, y = float(r.uniform(0, W)), float(r.uniform(H * .88, H * .99))
        rr = float(r.uniform(12, 50))
        cv.ell(x, y, rr, rr * .28, (92, 88, 94))
        cv.ell(x, y - 2, rr * .85, rr * .2, (150, 146, 152))
    if "rocket" in I.props or r.random() < .5:
        rocket(cv, I, float(r.choice([W * .84, W * .16])), H * .84, .9)
    I.gy = H * .96


def sc_farm(cv, I):
    r, hy = I.rng, I.hy
    land(cv, I, hy - 20, 30, (110, 140, 100), haze=.5)
    pts = land(cv, I, hy + 20, 40, (168, 160, 84), haze=.25)
    for k in range(10):
        y0 = hy + 60 + k * 26
        cv.line(spline([(0, y0), (W * .5, y0 - 18 + k), (W, y0 + 6)], 8), L(I, (196, 164, 70) if k % 2 else (120, 140, 70)), 22 + k * 2, cap=False)
    windmill(cv, I, float(r.choice([W * .2, W * .8])), hy + 40, 1.1)
    house(cv, I, W * .52, hy + 70, 130, 70, (200, 70, 58), (96, 60, 48))
    for x in np.linspace(0, W, 7):
        broad(cv, I, float(x) + r.uniform(-30, 30), hy + 60 + r.uniform(0, 30), r.uniform(80, 130), (70, 112, 62))
    I.gy = H * .95
    cv.poly(spline([(0, H * .88), (W * .5, H * .86), (W, H * .89), (W, H), (0, H)], 8), L(I, (84, 118, 60)))


def sc_sky(cv, I):
    r, hy = I.rng, I.hy
    cv.vgrad(0, H, I.top, I.hor)
    with cv.layer(blur=12) as l:
        for _ in range(26):
            cx, cy = r.uniform(-50, W + 50), r.uniform(H * .55, H * 1.02)
            for _ in range(5):
                l.ell(cx + r.uniform(-110, 110), cy + r.uniform(-14, 14), r.uniform(80, 170), r.uniform(24, 46), (255, 255, 255, 215))
    modern = I.era == "modern"
    plane(cv, I, W * .5, H * .4, 1.5, modern)
    with cv.layer(blur=8) as l:
        for k in range(6):
            l.ell(W * .5 - 280 - k * 80, H * .4 + 6, 70, 9, (255, 255, 255, 120))
    I.gy = H * .96


def sc_industry(cv, I):
    r, hy = I.rng, I.hy
    cv.glow(W * .5, hy, 800, (230, 140, 70), .45)
    for k, (base, hz) in enumerate([(hy + 10, .55), (hy + 60, .3)]):
        x = -20.0
        while x < W + 20:
            w, h = float(r.uniform(90, 170)), float(r.uniform(60, 130))
            c = mix((92, 76, 70), I.hor, hz)
            cv.rect(x, base - h, x + w, base + 100, L(I, c))
            cv.poly([(x, base - h), (x + w * .5, base - h - 30), (x + w, base - h)], L(I, mul(c, .8)))
            if r.random() < .6:
                cx = x + w * float(r.uniform(.2, .8))
                cv.rect(cx - 12, base - h - 160, cx + 12, base - h, L(I, mul(c, .75)))
                smoke(cv, I, cx, base - h - 160, 1.1, (70, 66, 70), 8, float(r.uniform(-90, 90)))
            for wx in np.arange(x + 12, x + w - 16, 26):
                cv.rect(float(wx), base - h + 18, float(wx) + 10, base - h + 34, (255, 196, 100) if r.random() < .5 else L(I, mul(c, .6)))
            x += w + float(r.uniform(-10, 4))
    I.gy = H * .95
    cv.rect(0, H * .8, W, H, L(I, (66, 56, 52)))
    for k in range(2):
        y = H * .86 + k * 40
        cv.line([(0, y), (W, y)], L(I, (150, 150, 156)), 5, cap=False)
    for x in range(0, W, 46):
        cv.rect(x, H * .85, x + 12, H * .98, L(I, (84, 58, 40)))
    locomotive(cv, I, W * float(r.choice([.3, .7])), H * .86, 1.3)


def sc_underground(cv, I):
    r = I.rng
    I.hy, I.gy = H * .5, H * .93
    cv.vgrad(0, H, (46, 34, 30), (22, 16, 16))
    for _ in range(40):
        x, y, w = r.uniform(0, W), r.uniform(0, H), r.uniform(60, 200)
        cv.poly(spline([(x, y), (x + w * .5, y - w * .3), (x + w, y + w * .1), (x + w * .5, y + w * .5)], 4, True), (38 + int(r.integers(0, 18)), 35 + int(r.integers(0, 14)), 34 + int(r.integers(0, 12))))
    for k in range(14):
        x = k * 100 + float(r.uniform(-30, 30))
        hh = float(r.uniform(60, 200))
        cv.poly([(x - 30, 0), (x + 30, 0), (x + float(r.uniform(-8, 8)), hh)], (74, 58, 50))
    for _ in range(6):
        x, y = float(r.uniform(80, W - 80)), float(r.uniform(H * .6, H * .88))
        c = [(120, 220, 255), (255, 120, 200), (130, 255, 160)][int(r.integers(0, 3))]
        cv.glow(x, y, 80, c, .5)
        cv.poly([(x - 12, y + 20), (x - 4, y - 40), (x + 4, y - 40), (x + 14, y + 20)], c)
    for x in (W * .18, W * .82):
        cv.rect(x - 12, 0, x + 12, H * .93, L(I, (92, 62, 40)))
    cv.rect(W * .18 - 12, 0, W * .82 + 12, 34, L(I, (92, 62, 40)))
    tx = float(r.choice([W * .3, W * .7]))
    cv.line([(tx, H * .3), (tx, H * .4)], (60, 44, 34), 4)
    cv.glow(tx, H * .42, 380, (255, 160, 70), .8)
    cv.poly([(tx - 10, H * .4), (tx + 10, H * .4), (tx + 5, H * .46), (tx - 5, H * .46)], (255, 190, 90))
    cv.poly(spline([(0, H * .88), (W * .5, H * .86), (W, H * .9), (W, H), (0, H)], 6), (52, 40, 34))
    for x in range(40, W, 150):
        cv.rect(x, H * .9, x + 12, H * .96, (80, 58, 40))
    cv.line([(0, H * .93), (W, H * .93)], (120, 120, 126), 4, cap=False)


def sc_landscape(cv, I):
    r, hy = I.rng, I.hy
    land(cv, I, hy - 40, 60, (110, 140, 130), haze=.55)
    pts = land(cv, I, hy + 10, 40, (98, 140, 80), haze=.25)
    land(cv, I, hy + 70, 36, (86, 128, 70), haze=.1)
    with cv.layer(blur=1) as l:
        l.poly(spline([(W * .46, hy + 80), (W * .58, hy + 160), (W * .4, hy + 250), (W * .5, H)], 6) + [(W * .62, H), (W * .52, hy + 250), (W * .66, hy + 160), (W * .52, hy + 80)], L(I, mix(I.hor, (70, 120, 150), .5)) + (230,))
    house(cv, I, float(r.choice([W * .2, W * .8])), hy + 100, 100, 60, (216, 196, 160), (150, 70, 50))
    for x in np.linspace(0, W, 10):
        broad(cv, I, float(x) + r.uniform(-30, 30), hy + 120 + r.uniform(0, 60), r.uniform(100, 170), (66, 114, 64))
    I.gy = H * .95
    cv.poly(spline([(0, H * .88), (W * .5, H * .86), (W, H * .89), (W, H), (0, H)], 8), L(I, (80, 124, 64)))


SETTINGS = {"sea": sc_sea, "desert": sc_desert, "arctic": sc_arctic, "mountain": sc_mountain, "forest": sc_forest, "castle": sc_castle,
            "city": sc_city, "interior": sc_interior, "battle": sc_battle, "space": sc_space, "farm": sc_farm, "sky": sc_sky,
            "industry": sc_industry, "underground": sc_underground, "landscape": sc_landscape}
FULL = {"interior", "space", "sky", "underground", "forest"}   # these paint their own background
