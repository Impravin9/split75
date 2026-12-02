"""Procedural painted story plate (4:3) from a script scene: no AI, no network, no fonts, no keys."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import procscenes as ps
from .canvas import Canvas, mix, mul
from .procscenes import H, INK, L, W
from .storyparse import analyze

SS = 1.5
SKINS = [(240, 204, 170), (214, 168, 128), (176, 122, 86), (120, 82, 58)]
HAIR = [(40, 30, 26), (92, 60, 36), (150, 110, 60), (200, 190, 180), (24, 20, 20)]
CLOTH = [(150, 60, 50), (60, 92, 134), (72, 112, 82), (172, 132, 62), (110, 72, 112), (92, 72, 54)]


def person(cv, I, x, gy, h, role, female, face=1, pose=0):
    r = I.rng
    skin = SKINS[int(r.integers(0, len(SKINS)))]
    hair = HAIR[int(r.integers(0, len(HAIR)))]
    cloth = CLOTH[int(r.integers(0, len(CLOTH)))]
    cloth2 = CLOTH[int(r.integers(0, len(CLOTH)))]
    hr = h * .105
    sh_y, hem = gy - h * .78, gy - h * .38
    long_robe = female or role in ("royal", "priest") or I.era in ("ancient", "medieval") and role in ("citizen", "scholar", "merchant")
    sw = h * .15
    trim = None
    hat = None
    armor = False
    astro = I.setting == "space"
    if astro:
        cloth, hat = (236, 238, 244), "helmet"
    elif role == "royal":
        cloth, trim, hat, long_robe = ((120, 30, 52) if r.random() < .5 else (58, 44, 120)), (230, 190, 70), "crown", True
    elif role == "soldier":
        if I.era in ("ancient", "medieval"):
            cloth, armor, hat = (122, 128, 138), True, "helm"
        else:
            cloth, hat = (82, 96, 64), "cap"
    elif role == "priest":
        cloth, hat, long_robe = ((96, 72, 52) if r.random() < .5 else (232, 228, 214)), "hood", True
    elif role == "sailor":
        cloth, trim, hat = (34, 52, 92), (236, 232, 222), "captain"
    elif role == "scholar":
        cloth, hat = ((236, 234, 228) if I.era in ("victorian", "modern", "classic") else (90, 64, 110)), ("none" if I.era == "modern" else "scholar")
    elif role == "worker":
        cloth, hat = (150, 118, 80), "flat"
    elif role == "merchant":
        cloth, trim, hat = (120, 56, 64), (212, 170, 70), ("turban" if I.era == "ancient" else "hat")
    else:
        hat = {"ancient": "band", "medieval": "hood", "classic": "hat", "victorian": ("bonnet" if female else "top"), "modern": "cap"}[I.era]
    if setting_dark(I):
        pass
    c_body, c_dark = L(I, cloth), L(I, mul(cloth, .74))
    c_skin, c_hair = L(I, skin), L(I, hair)
    leg = L(I, mul(cloth2, .55) if not long_robe else cloth)
    # shadow on ground
    cv.ell(x, gy, h * .26, h * .035, (0, 0, 0, 70))
    # legs
    if not long_robe:
        for dx in (-.07, .07):
            cv.rect(x + dx * h - h * .05, hem - h * .02, x + dx * h + h * .05, gy, leg, L(I, INK), 1.4)
            cv.ell(x + dx * h + face * h * .02, gy - h * .01, h * .07, h * .03, L(I, (40, 30, 26)))
    # body / robe
    if long_robe:
        body = [(x - sw, sh_y), (x + sw, sh_y), (x + sw * 1.15, sh_y + h * .22), (x + h * .2, gy - h * .01), (x - h * .2, gy - h * .01), (x - sw * 1.15, sh_y + h * .22)]
    else:
        body = [(x - sw * .9, sh_y), (x + sw * .9, sh_y), (x + sw * .78, sh_y + h * .2), (x + sw * 1.1, hem), (x - sw * 1.1, hem), (x - sw * .78, sh_y + h * .2)]
    cv.poly(body, c_body, L(I, INK), 1.6)
    half = [(x + sw * .1, sh_y), (x + sw * .9, sh_y), body[2], body[3], (x + sw * .1, hem)]
    if long_robe:
        half = [(x + sw * .1, sh_y), (x + sw, sh_y), body[2], body[3], (x + sw * .1, body[3][1])]
    cv.poly(half, c_dark)
    if trim:
        cv.rect(x - sw * .15, sh_y, x + sw * .15, (body[3][1] if long_robe else hem) - 2, L(I, trim))
        cv.rect(x - sw * .92, sh_y, x + sw * .92, sh_y + h * .035, L(I, trim))
    elif not long_robe:
        cv.rect(x - sw * 1.1, hem - h * .045, x + sw * 1.1, hem, L(I, cloth2))
    if armor:
        cv.ell(x, sh_y + h * .12, sw * .7, h * .09, L(I, (170, 176, 186)))
    if role == "scholar" and cloth == (236, 234, 228):
        cv.line([(x, sh_y), (x, hem)], L(I, (200, 198, 190)), 1.5, cap=False)
    # arms behind body
    ang = [(-.62, .0), (-.4, -.18), (-.2, .12)][pose % 3]
    for side, (dx0, dy1) in ((-1, (-.04, .0)), (1, (.04, .0))):
        sx0, sy0 = x + side * sw * .9, sh_y + h * .04
        if pose == 1 and side == face:
            ex, ey = x + side * h * .36, sh_y - h * .1
        elif pose == 2:
            ex, ey = x + face * h * .17, sh_y + h * .26
        else:
            ex, ey = x + side * h * .22, sh_y + h * .36
        cv.line([(sx0, sy0), ((sx0 + ex) / 2, (sy0 + ey) / 2 + h * .02), (ex, ey)], L(I, INK), h * .068)
        cv.line([(sx0, sy0), ((sx0 + ex) / 2, (sy0 + ey) / 2 + h * .02), (ex, ey)], c_body, h * .056)
        cv.ell(ex, ey, h * .03, h * .03, c_skin, L(I, INK), 1)
    # neck + head
    hy_ = gy - h + hr
    cv.rect(x - hr * .38, hy_ + hr * .7, x + hr * .38, sh_y + 2, c_skin)
    # hair behind (female long hair)
    if female and hat not in ("hood", "helmet"):
        cv.poly([(x - hr * 1.15, hy_ - hr * .2), (x + hr * 1.15, hy_ - hr * .2), (x + hr * 1.3, sh_y + h * .18), (x - hr * 1.3, sh_y + h * .18)], c_hair, L(I, INK), 1.2)
    cv.ell(x, hy_, hr, hr * 1.1, c_skin, L(I, INK), 1.6)
    # face
    ex = face * hr * .22
    for dx in (-.38, .38):
        cv.ell(x + ex + dx * hr, hy_ - hr * .05, hr * .09, hr * .12, L(I, INK))
    cv.line([(x + ex - hr * .6, hy_ - hr * .3), (x + ex - hr * .2, hy_ - hr * .34)], L(I, INK), 1.2)
    cv.line([(x + ex + hr * .2, hy_ - hr * .34), (x + ex + hr * .6, hy_ - hr * .3)], L(I, INK), 1.2)
    cv.line([(x + ex + face * hr * .05, hy_ + hr * .05), (x + ex + face * hr * .22, hy_ + hr * .3)], L(I, (150, 100, 80)), 1.2)
    cv.line([(x + ex - hr * .25, hy_ + hr * .55), (x + ex + hr * .25, hy_ + hr * .55)], L(I, (140, 70, 60)), 1.4)
    if not female and hat not in ("helm", "helmet", "crown", "hood") and r.random() < .5 and role != "royal":
        cv.poly([(x - hr * .7, hy_ + hr * .35), (x + hr * .7, hy_ + hr * .35), (x, hy_ + hr * 1.35)], c_hair)
    # headgear
    top = hy_ - hr
    if hat == "crown":
        cv.rect(x - hr * .9, top - hr * .1, x + hr * .9, top + hr * .5, L(I, (232, 192, 70)), L(I, INK), 1.2)
        for k in range(4):
            cv.poly([(x - hr * .9 + k * hr * .6, top - hr * .1), (x - hr * .6 + k * hr * .6, top - hr * .7), (x - hr * .3 + k * hr * .6, top - hr * .1)], L(I, (232, 192, 70)), L(I, INK), 1)
    elif hat in ("helm", "helmet"):
        c = L(I, (170, 176, 186)) if hat == "helm" else L(I, (240, 242, 246))
        cv.ell(x, hy_ - hr * .1, hr * 1.18, hr * 1.2, c, L(I, INK), 1.8)
        if hat == "helmet":
            cv.ell(x + face * hr * .1, hy_, hr * .85, hr * .9, (120, 170, 210, 190), L(I, INK), 1.2)
        else:
            cv.rect(x - hr * .1, hy_ - hr * .8, x + hr * .1, hy_ + hr * .3, L(I, (120, 126, 136)))
    elif hat == "hood":
        cv.poly(spline_pts(x, hy_, hr), c_dark, L(I, INK), 1.6)
        cv.ell(x + face * hr * .15, hy_ + hr * .08, hr * .78, hr * .9, c_skin)
        for dx in (-.3, .3):
            cv.ell(x + face * hr * .3 + dx * hr, hy_, hr * .09, hr * .12, L(I, INK))
    elif hat == "top":
        cv.rect(x - hr * 1.3, top + hr * .15, x + hr * 1.3, top + hr * .4, L(I, (30, 28, 30)))
        cv.rect(x - hr * .8, top - hr * 1.25, x + hr * .8, top + hr * .2, L(I, (34, 32, 34)), L(I, INK), 1)
    elif hat in ("hat", "flat", "cap", "captain", "scholar", "bonnet"):
        col = {"hat": (96, 70, 50), "flat": (110, 96, 80), "cap": (70, 80, 90), "captain": (30, 44, 80), "scholar": (50, 40, 70), "bonnet": (226, 214, 190)}[hat]
        cv.ell(x, top + hr * .35, hr * 1.2, hr * .62, L(I, col), L(I, INK), 1.4)
        if hat in ("hat", "bonnet"):
            cv.rect(x - hr * 1.5, top + hr * .38, x + hr * 1.5, top + hr * .55, L(I, col), L(I, INK), 1)
        if hat == "captain":
            cv.ell(x, top + hr * .2, hr * 1.2, hr * .35, L(I, (236, 232, 222)))
    elif hat == "turban":
        cv.ell(x, top + hr * .3, hr * 1.25, hr * .85, L(I, (236, 226, 204)), L(I, INK), 1.4)
    elif hat == "band":
        cv.rect(x - hr * 1.02, top + hr * .5, x + hr * 1.02, top + hr * .75, L(I, (170, 60, 50)))
    if hat in ("none", None) or hat == "band" or (hat in ("hat", "flat", "cap", "top") and not female):
        if hat not in ("helm", "helmet", "hood", "crown", "turban"):
            cv.ell(x, hy_ - hr * .72, hr * .98, hr * .5, c_hair)
    if role == "soldier" and I.era in ("ancient", "medieval"):
        cv.line([(x + face * h * .34, gy), (x + face * h * .34, gy - h * 1.05)], L(I, (110, 84, 60)), h * .02)
        cv.poly([(x + face * h * .34 - h * .03, gy - h * 1.05), (x + face * h * .34 + h * .03, gy - h * 1.05), (x + face * h * .34, gy - h * 1.17)], L(I, (190, 194, 200)))


def spline_pts(x, y, r):
    return [(x - r * 1.15, y + r * 1.0), (x - r * 1.2, y - r * .2), (x - r * .7, y - r * 1.15), (x, y - r * 1.4), (x + r * .7, y - r * 1.15), (x + r * 1.2, y - r * .2), (x + r * 1.15, y + r * 1.0)]


def setting_dark(I):
    return I.tod == "night"


def figures(cv, I):
    if I.nofig:
        return
    r = I.rng
    if I.crowd and I.setting not in ("battle", "space", "underground", "interior"):
        for k in range(int(r.integers(8, 15))):
            x = float(r.uniform(20, W - 20))
            hh = float(r.uniform(70, 120))
            ps.person_silhouette(cv, x, I.gy - float(r.uniform(40, 110)), hh, L(I, (36, 28, 30)))
    roles = I.people
    n = 2 if len(roles) >= 2 else 1
    if I.setting == "interior":
        n = max(n, 1)
    v = getattr(I, "var", None) or {}
    side = v.get("side", int(r.choice([-1, 1])))
    if n == 1:
        xs = [W * float(r.choice({-1: [.16, .2], 1: [.8, .84], 0: [.5]}[side]))]
    else:
        xs = {-1: [W * .14, W * .4], 1: [W * .6, W * .86], 0: [W * .3, W * .7]}[side]
    hh = H * (.46 if n == 1 else .42) * v.get("scale", 1.0)
    for k in range(n):
        role = roles[k % len(roles)]
        female = (I.female and k == 0) or role == "royal" and I.female
        if n == 2 and k == 1 and not I.female and r.random() < .35:
            female = True
        person(cv, I, xs[k], I.gy, hh * float(r.uniform(.94, 1.04)), role, female, face=1 if xs[k] < W * .5 else -1, pose=int(r.integers(0, 3)))


def atmosphere(cv, I):
    r = I.rng
    if I.setting in ("interior", "underground", "space"):
        return
    if I.weather == "rain" or I.weather == "storm":
        with cv.layer() as l:
            for _ in range(420):
                x, y = r.uniform(0, W + 100), r.uniform(0, H)
                l.line([(x, y), (x - 14, y + 34)], (214, 224, 240, 120), 1.4, cap=False)
    elif I.weather == "snow":
        with cv.layer() as l:
            for _ in range(320):
                x, y, rr = r.uniform(0, W), r.uniform(0, H), r.choice([1.5, 2.2, 3.2])
                l.ell(x, y, rr, rr, (255, 255, 255, int(r.uniform(150, 255))))
    elif I.weather == "fog":
        with cv.layer(blur=40) as l:
            for _ in range(6):
                l.ell(r.uniform(0, W), r.uniform(H * .5, H * .9), r.uniform(240, 460), r.uniform(40, 90), (225, 226, 228, 120))
    elif I.weather == "fire":
        with cv.layer(blur=2.5) as l:
            for _ in range(90):
                x, y = r.uniform(0, W), r.uniform(H * .3, H)
                l.ell(x, y, 2, 3.5, (255, 170, 60, int(r.uniform(120, 240))))


def strokes(img, rng, dens):
    """Oil-paint look: short semi-transparent strokes along the image contours, coloured from the image itself."""
    from PIL import ImageDraw
    w, h = img.size
    k = w / 1280.0
    n = int(15000 * dens * (w * h) / (1280 * 960))
    src = np.asarray(img.filter(ImageFilter.GaussianBlur(3 * k)), dtype=np.float32)
    gy_, gx_ = np.gradient(src.mean(axis=2))
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    xs, ys = rng.integers(0, w, n), rng.integers(0, h, n)
    ln, wd = rng.uniform(8, 20, n) * k, rng.uniform(3, 6, n) * k
    for x, y, l_, w_ in zip(xs, ys, ln, wd):
        ang = math.atan2(gy_[y, x], gx_[y, x]) + math.pi / 2 if abs(gx_[y, x]) + abs(gy_[y, x]) > 1.5 * k else rng.uniform(-.5, .5)
        dx, dy = math.cos(ang) * l_ / 2, math.sin(ang) * l_ / 2
        c = src[y, x]
        d.line([(x - dx, y - dy), (x + dx, y + dy)], fill=(int(c[0]), int(c[1]), int(c[2]), 105), width=max(1, int(w_)))
    return Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")


def finish(img, I):
    st = I.style
    img = strokes(img, np.random.default_rng(I.seed ^ 0x51ED), st.stroke)
    a = np.asarray(img, dtype=np.float32)
    h, w, _ = a.shape
    rng = np.random.default_rng(I.seed ^ 0x9E3779B1)
    g = Image.fromarray(np.clip(rng.normal(128, 40, (h, w)), 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.9 * w / 1280))
    grain = (np.asarray(g, dtype=np.float32) - 128) * st.grain
    lo = rng.normal(0, 1, (max(2, h // 36), max(2, w // 36))).astype(np.float32)
    blot = np.asarray(Image.fromarray(((lo * 28) + 128).clip(0, 255).astype(np.uint8)).resize((w, h), Image.BICUBIC), dtype=np.float32) - 128
    a += (grain + blot * .22)[..., None]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot((xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2))
    a *= (1 - st.vignette * np.clip(rr - .5, 0, 1) ** 1.5)[..., None]
    lum = a.mean(axis=2, keepdims=True)
    a = lum + (a - lum) * st.sat
    tint = np.array(st.tint, dtype=np.float32) * (np.array([.88, .98, 1.18], dtype=np.float32) if I.tod == "night" else 1.0)
    a = ((a * tint) - 128) * st.contrast + 128
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def render_plate(text, style, title="", out=(1280, 960), var=None, salt=0):
    I = analyze(text, title, salt)
    I.var, I.style = var or {}, style
    ps.setup(I)
    cv = Canvas(W, H, SS, (0, 0, 0, 255))
    if I.setting not in ps.FULL or I.setting == "forest":
        ps.sky(cv, I)
    ps.SETTINGS[I.setting](cv, I)
    bg = cv.rgb().filter(ImageFilter.MedianFilter(5))
    cv2 = Canvas(W, H, SS, image=bg.convert("RGBA"))
    figures(cv2, I)
    if I.after:
        I.after()
    atmosphere(cv2, I)
    img = cv2.rgb().resize(out, Image.LANCZOS)
    v = I.var
    if v.get("mirror"):
        img = ImageOps.mirror(img)
    z = v.get("zoom", 1.0)
    if z > 1.0:
        w2, h2 = out[0] / z, out[1] / z
        x0 = (out[0] - w2) * (.5 + v.get("pan_x", 0.0) * .5)
        y0 = (out[1] - h2) * (.5 + v.get("pan_y", 0.0) * .5)
        img = img.crop((round(x0), round(y0), round(x0 + w2), round(y0 + h2))).resize(out, Image.LANCZOS)
    return finish(img, I), I
