"""Supersampled RGBA drawing canvas (design-space coordinates) + colour/noise helpers for the procedural art engine."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def mix(a, b, t):
    return tuple(round(a[i] * (1 - t) + b[i] * t) for i in range(3))


def mul(c, f):
    return tuple(max(0, min(255, round(c[i] * f))) for i in range(3))


def fnoise(rng, n, octs=6, rough=.55):
    out, amp, tot = np.zeros(n), 1.0, 0.0
    for o in range(octs):
        k = 2 ** (o + 1) + 1
        out += np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.uniform(-1, 1, k)) * amp
        tot += amp
        amp *= rough
    return out / tot


def ridge(rng, x0, x1, base, amp, rough=.55, n=140, octs=6):
    ys = base + amp * fnoise(rng, n, octs, rough)
    return list(zip(np.linspace(x0, x1, n), ys))


def y_at(pts, x):
    xs = [p[0] for p in pts]
    return float(np.interp(x, xs, [p[1] for p in pts]))


def spline(pts, n=8, closed=False):
    """Catmull-Rom smoothing of a polyline."""
    P = list(pts)
    if closed:
        P = [P[-1]] + P + [P[0], P[1]]
    else:
        P = [P[0]] + P + [P[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for j in range(n):
            t = j / n
            t2, t3 = t * t, t * t * t
            out.append(tuple(.5 * ((2 * p1[k]) + (-p0[k] + p2[k]) * t + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t2 +
                                   (-p0[k] + 3 * p1[k] - 3 * p2[k] + p3[k]) * t3) for k in (0, 1)))
    out.append(P[-2])
    return out


class Canvas:
    def __init__(self, w, h, S, fill=(0, 0, 0, 0), image=None):
        self.w, self.h, self.S = w, h, S
        self.im = image if image is not None else Image.new("RGBA", (round(w * S), round(h * S)), fill)
        self.d = ImageDraw.Draw(self.im)

    def _p(self, pts):
        return [(x * self.S, y * self.S) for x, y in pts]

    def layer(self, blur=0, alpha=1.0):
        return _Layer(self, blur, alpha)

    def poly(self, pts, fill, ink=None, ow=0):
        P = self._p(pts)
        self.d.polygon(P, fill=fill)
        if ink and ow:
            self.d.line(P + [P[0]], fill=ink, width=max(1, round(ow * self.S)), joint="curve")

    def ell(self, cx, cy, rx, ry, fill, ink=None, ow=0):
        S = self.S
        box = [(cx - rx) * S, (cy - ry) * S, (cx + rx) * S, (cy + ry) * S]
        if ink and ow:
            self.d.ellipse(box, fill=fill, outline=ink, width=max(1, round(ow * S)))
        else:
            self.d.ellipse(box, fill=fill)

    def rect(self, x0, y0, x1, y1, fill, ink=None, ow=0, r=0):
        S = self.S
        box = [x0 * S, y0 * S, x1 * S, y1 * S]
        kw = dict(fill=fill, outline=ink if (ink and ow) else None, width=max(1, round(ow * S)) if (ink and ow) else 0)
        if r:
            self.d.rounded_rectangle(box, r * S, **kw)
        else:
            self.d.rectangle(box, **kw)

    def line(self, pts, fill, w, cap=True):
        P = self._p(pts)
        W = max(1, round(w * self.S))
        self.d.line(P, fill=fill, width=W, joint="curve")
        if cap:
            r = W / 2
            for x, y in (P[0], P[-1]):
                self.d.ellipse([x - r, y - r, x + r, y + r], fill=fill)

    def vgrad(self, y0, y1, c0, c1, x0=0, x1=None):
        S = self.S
        x1 = self.w if x1 is None else x1
        Y0, Y1, X0, X1 = round(y0 * S), round(y1 * S), round(x0 * S), round(x1 * S)
        n = max(1, Y1 - Y0)
        t = np.linspace(0, 1, n)[:, None, None]
        a = np.array(c0, dtype=np.float32) * (1 - t) + np.array(c1, dtype=np.float32) * t
        arr = np.broadcast_to(a, (n, max(1, X1 - X0), 3)).astype(np.uint8)
        self.im.paste(Image.fromarray(arr, "RGB"), (X0, Y0))

    def glow(self, cx, cy, r, color, a=.8, power=2.0):
        S = self.S
        n = max(2, int(2 * r * S))
        yy, xx = np.mgrid[0:n, 0:n]
        d = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
        al = (np.clip(1 - d, 0, 1) ** power * a * 255).astype(np.uint8)
        src = Image.new("RGBA", (n, n), tuple(color[:3]) + (0,))
        src.putalpha(Image.fromarray(al))
        x0, y0 = int((cx - r) * S), int((cy - r) * S)
        sx, sy = max(-x0, 0), max(-y0, 0)
        dx, dy = max(x0, 0), max(y0, 0)
        cw, ch = min(n - sx, self.im.width - dx), min(n - sy, self.im.height - dy)
        if cw > 0 and ch > 0:
            self.im.alpha_composite(src.crop((sx, sy, sx + cw, sy + ch)), (dx, dy))

    def rgb(self):
        return self.im.convert("RGB")


class _Layer(Canvas):
    def __init__(self, parent, blur, alpha):
        super().__init__(parent.w, parent.h, parent.S)
        self.p, self.blur, self.alpha = parent, blur, alpha

    def __enter__(self):
        return self

    def __exit__(self, *a):
        im = self.im
        if self.blur:
            im = im.filter(ImageFilter.GaussianBlur(self.blur * self.S))
        if self.alpha < 1:
            r, g, b, al = im.split()
            im = Image.merge("RGBA", (r, g, b, al.point(lambda v: int(v * self.alpha))))
        self.p.im.alpha_composite(im)
