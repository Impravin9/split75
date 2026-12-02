"""Uniqueness engine (YouTube 'inauthentic content' hygiene): per-video style bible, per-scene variety plan,
perceptual-hash duplicate guard across scenes AND previous videos, and a script repetition audit."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

GRADES = [
    {"name": "storybook", "tint": (1.06, 1.0, .90), "sat": 1.0, "contrast": 1.07},
    {"name": "golden", "tint": (1.10, .98, .82), "sat": 1.12, "contrast": 1.05},
    {"name": "teal", "tint": (.92, 1.0, 1.08), "sat": .96, "contrast": 1.08},
    {"name": "vintage", "tint": (1.04, 1.0, .92), "sat": .72, "contrast": .97},
    {"name": "gouache", "tint": (1.0, 1.0, 1.0), "sat": 1.30, "contrast": 1.10},
    {"name": "indigo", "tint": (.94, .97, 1.10), "sat": .92, "contrast": 1.12},
    {"name": "sage", "tint": (.97, 1.04, .94), "sat": .92, "contrast": 1.04},
    {"name": "rose", "tint": (1.08, .94, .98), "sat": 1.05, "contrast": 1.06},
]
PAPERS = [(250, 243, 225), (236, 248, 240), (252, 236, 236), (232, 242, 252), (244, 236, 214), (246, 240, 252)]
ACCENTS = [(250, 204, 40), (255, 170, 90), (150, 220, 170), (170, 200, 250), (250, 160, 190)]
LAYOUTS = ["steps", "hero", "grid", "timeline"]
TODS = ["day", "dawn", "dusk", "night"]
PLATE_MIN, PANEL_MIN, MAX_TRIES = 36, 26, 14


def video_id(title, texts):
    return hashlib.sha1((title + "\n" + "\n".join(texts)).encode("utf-8")).hexdigest()[:12]


def video_style(title, texts):
    seed = int(video_id(title, texts), 16) % (2 ** 32)
    r = np.random.default_rng(seed)
    from .procpanel import RIBBONS
    g = GRADES[int(r.integers(0, len(GRADES)))]
    rib = [RIBBONS[i] for i in r.permutation(len(RIBBONS))[:3]]
    return SimpleNamespace(seed=seed, grade=g["name"], tint=g["tint"], sat=g["sat"], contrast=g["contrast"],
                           stroke=float(r.uniform(.75, 1.3)), grain=float(r.uniform(.2, .42)), vignette=float(r.uniform(.25, .5)),
                           paper=PAPERS[int(r.integers(0, len(PAPERS)))], accent=ACCENTS[int(r.integers(0, len(ACCENTS)))],
                           ribbons=rib, border=int(r.integers(0, 3)))


def theme(style, i):
    return {"paper": style.paper, "ribbons": style.ribbons[i % 3], "border": style.border, "accent": style.accent}


def plan(n, style):
    """Variety plan: composition/lighting/layout vary scene to scene; consecutive scenes always differ."""
    r = np.random.default_rng(style.seed ^ 0xBEEF)
    out, prev, lay_q = [], None, []
    for i in range(n):
        if not lay_q:
            q = [LAYOUTS[j] for j in r.permutation(len(LAYOUTS))]
            if out and q[0] == out[-1]["layout"]:
                q[0], q[-1] = q[-1], q[0]
            lay_q = q
        v = {"layout": lay_q.pop(0), "side": int(r.choice([-1, 1, 0], p=[.4, .4, .2])), "scale": float(r.uniform(.9, 1.12)),
             "mirror": bool(r.random() < .5), "zoom": float(r.choice([1.0, 1.0, 1.12, 1.22, 1.32])),
             "pan_x": float(r.uniform(-1, 1)), "pan_y": float(r.uniform(-1, 1)), "hy_shift": float(r.uniform(-.06, .06)),
             "sun_x": float(r.uniform(.15, .85)), "tod": TODS[int(r.integers(0, 4))]}
        if prev:
            if v["side"] == prev["side"]:
                v["side"] = {-1: 1, 1: -1, 0: -1}[prev["side"]]
            if v["zoom"] == prev["zoom"] and v["mirror"] == prev["mirror"]:
                v["mirror"] = not v["mirror"]
        out.append(v)
        prev = v
    return out


def vary(v, attempt, style):
    """Deterministic extra variation for a retry (grows with the attempt number)."""
    r = np.random.default_rng(style.seed ^ (attempt * 7919))
    w = dict(v)
    w["mirror"] = not v["mirror"] if attempt % 2 else v["mirror"]
    w["side"] = int(r.choice([s for s in (-1, 0, 1) if s != v["side"]]))
    w["zoom"] = min(1.6, v["zoom"] + .07 * attempt)
    w["pan_x"], w["pan_y"] = float(r.uniform(-1, 1)), float(r.uniform(-1, 1))
    w["hy_shift"] = float(np.clip(v["hy_shift"] + r.uniform(-.1, .1), -.14, .14))
    w["sun_x"] = float(r.uniform(.1, .9))
    w["tod"] = TODS[int(r.integers(0, 4))]
    w["scale"] = float(r.uniform(.85, 1.2))
    w["layout"] = LAYOUTS[(LAYOUTS.index(v["layout"]) + attempt) % len(LAYOUTS)]
    return w


def signature(img, kind):
    g = img.convert("L").resize((17, 16), Image.LANCZOS)
    a = np.asarray(g, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    dh = int("".join("1" if b else "0" for b in bits), 2)
    c = np.asarray(img.convert("RGB").resize((4, 4), Image.BOX), dtype=np.int32).flatten().tolist()
    return {"k": kind, "dh": format(dh, "064x"), "cg": c}


def dist(a, b):
    return bin(int(a["dh"], 16) ^ int(b["dh"], 16)).count("1")


def min_dist(sig, pool):
    ds = [dist(sig, p) for p in pool if p["k"] == sig["k"]]
    return min(ds) if ds else 256


def need(kind):
    return PLATE_MIN if kind == "plate" else PANEL_MIN


class Registry:
    """Cross-video memory: perceptual signatures of every plate/panel produced for other videos in this project."""

    def __init__(self, path, vid):
        self.path, self.vid = Path(path), vid
        try:
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.data = {"videos": {}}

    def others(self):
        return [s for k, v in self.data["videos"].items() if k != self.vid for s in v]

    def commit(self, sigs):
        self.data["videos"][self.vid] = sigs
        self.path.write_text(json.dumps(self.data), encoding="utf-8")


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def audit_script(texts):
    """Repetition metrics on the narration itself (the part YouTube reviewers actually judge)."""
    sents = [_norm(x) for t in texts for x in re.split(r"(?<=[.!?])\s+", t) if len(_norm(x).split()) >= 3]
    dup = len(sents) - len(set(sents))
    words = _norm(" ".join(texts)).split()
    grams = [" ".join(words[i:i + 5]) for i in range(max(0, len(words) - 4))]
    rep5 = 1 - len(set(grams)) / len(grams) if grams else 0.0
    ttr = len(set(words)) / len(words) if words else 0.0
    opens = [" ".join(_norm(t).split()[:2]) for t in texts if t.strip()]
    open_rep = 1 - len(set(opens)) / len(opens) if opens else 0.0
    warn = []
    if dup:
        warn.append(f"{dup} repeated sentence(s): rewrite or merge them")
    if rep5 > .08:
        warn.append(f"{rep5:.0%} of 5-word phrases repeat: vary the wording")
    if len(words) > 150 and ttr < .38:
        warn.append(f"low vocabulary variety ({ttr:.2f}): add concrete detail and your own analysis")
    if open_rep > .35:
        warn.append(f"{open_rep:.0%} of scenes start with the same words: vary scene openings")
    return {"words": len(words), "repeated_sentences": dup, "repeat_5gram_ratio": round(rep5, 3), "vocab_ratio": round(ttr, 3),
            "opening_repeat_ratio": round(open_rep, 3), "warnings": warn}
