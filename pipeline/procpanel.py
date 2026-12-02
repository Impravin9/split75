"""Procedural doodle concept panel (tall 4:9): marker-font labels, hand-drawn icons, 4 layouts, per-video themes."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageFilter

from . import doodlefont as DF
from .canvas import Canvas, mix, spline
from .storyparse import analyze

PW, PH, PS = 320, 720, 3
INK = (34, 26, 22)
RED, BLUE, GREEN, YEL, ORG, PUR = (231, 76, 60), (52, 152, 219), (46, 174, 96), (250, 204, 40), (243, 156, 18), (142, 68, 173)
BROWN, GREY, WHITE = (150, 100, 62), (150, 160, 166), (255, 255, 255)
RIBBONS = [(RED, BLUE, GREEN), (BLUE, ORG, PUR), (GREEN, RED, YEL), (PUR, GREEN, ORG), (ORG, BLUE, RED), (BLUE, GREEN, PUR)]

LEXICON = {
    "sun": "sun", "sunrise": "sun", "morning": "sun", "moon": "moon", "night": "moon", "star": "star", "space": "rocket", "rocket": "rocket", "orbit": "rocket",
    "cloud": "cloud", "rain": "drop", "water": "drop", "flood": "drop", "river": "drop", "ice": "drop", "snow": "drop", "fire": "fire", "burn": "fire", "flame": "fire",
    "lightning": "bolt", "storm": "bolt", "electric": "bolt", "power": "bolt", "energy": "bolt", "tree": "tree", "forest": "tree", "wood": "tree", "jungle": "tree",
    "mountain": "mountain", "peak": "mountain", "iceberg": "mountain", "sea": "wave", "ocean": "wave", "wave": "wave", "ship": "ship", "boat": "ship", "titanic": "ship",
    "voyage": "ship", "train": "train", "railway": "train", "locomotive": "train", "car": "car", "road": "car", "plane": "plane", "flight": "plane", "aircraft": "plane",
    "house": "house", "home": "house", "village": "house", "castle": "castle", "fortress": "castle", "king": "crown", "queen": "crown", "crown": "crown", "throne": "crown",
    "royal": "crown", "emperor": "crown", "pharaoh": "crown", "pyramid": "pyramid", "egypt": "pyramid", "tower": "tower", "sword": "sword", "war": "sword", "battle": "sword",
    "army": "shield", "soldier": "shield", "defense": "shield", "money": "coin", "gold": "coin", "coin": "coin", "trade": "coin", "wealth": "coin", "price": "coin",
    "book": "book", "read": "book", "school": "book", "letter": "scroll", "law": "scroll", "treaty": "scroll", "decree": "scroll", "key": "key", "secret": "key",
    "idea": "bulb", "invent": "bulb", "discover": "bulb", "innovation": "bulb", "gear": "gear", "engine": "gear", "machine": "gear", "motor": "gear", "factory": "factory",
    "industry": "factory", "coal": "factory", "steam": "factory", "time": "clock", "year": "clock", "century": "clock", "history": "clock", "clock": "clock",
    "world": "globe", "earth": "globe", "global": "globe", "empire": "globe", "map": "globe", "love": "heart", "heart": "heart", "death": "skull", "plague": "skull",
    "disease": "skull", "poison": "skull", "danger": "skull", "medicine": "flask", "drug": "flask", "chemical": "flask", "science": "flask", "lab": "flask",
    "experiment": "flask", "apothecary": "flask", "flag": "flag", "anchor": "anchor", "port": "anchor", "harbor": "anchor", "plant": "plant", "crop": "plant",
    "farm": "plant", "harvest": "plant", "wheat": "plant", "people": "people", "crowd": "people", "citizens": "people", "population": "people", "bomb": "bomb",
    "explosion": "bomb", "cannon": "bomb", "bridge": "bridge", "bottle": "flask", "shop": "house", "fear": "skull", "fall": "drop", "captain": "anchor", "worker": "people", "field": "plant", "outside": "cloud", "bridge": "bridge", "search": "magnifier", "investigate": "magnifier", "study": "magnifier", "desert": "sun", "sand": "sun",
}
SETTING_ICONS = {"sea": ["wave", "ship", "anchor"], "desert": ["sun", "pyramid", "coin"], "arctic": ["mountain", "drop", "star"], "mountain": ["mountain", "tree", "flag"],
                 "forest": ["tree", "plant", "sun"], "castle": ["castle", "crown", "shield"], "city": ["house", "people", "clock"], "interior": ["flask", "book", "bulb"],
                 "battle": ["sword", "shield", "flag"], "space": ["rocket", "star", "globe"], "farm": ["plant", "sun", "house"], "sky": ["plane", "cloud", "globe"],
                 "industry": ["factory", "gear", "train"], "underground": ["key", "coin", "bulb"], "landscape": ["tree", "house", "sun"]}
GENERIC = ["star", "bulb", "gear", "book", "globe", "key", "clock", "heart", "flag", "magnifier"]


def blob(cv, shapes, fill, ow):
    for pass_ in (0, 1):
        for sh in shapes:
            col = INK if pass_ == 0 else fill
            e = ow if pass_ == 0 else 0
            if sh[0] == "e":
                cv.ell(sh[1], sh[2], sh[3] + e, sh[4] + e, col)
            elif sh[0] == "r":
                cv.rect(sh[1] - e, sh[2] - e, sh[3] + e, sh[4] + e, col, r=sh[5] + e)
            else:
                P = sh[1]
                cv.poly(P, col)
                if pass_ == 0:
                    cv.line(P + [P[0]], INK, 2 * ow)


def star_pts(cx, cy, R, r, n=5, rot=-math.pi / 2):
    return [(cx + (R if i % 2 == 0 else r) * math.cos(rot + i * math.pi / n), cy + (R if i % 2 == 0 else r) * math.sin(rot + i * math.pi / n)) for i in range(2 * n)]


# ---- icons: each draws in a 100-unit box centred at (x, y) with unit u ----
def i_sun(cv, x, y, u, c):
    for k in range(8):
        a = k * math.pi / 4
        cv.line([(x + math.cos(a) * 26 * u, y + math.sin(a) * 26 * u), (x + math.cos(a) * 42 * u, y + math.sin(a) * 42 * u)], INK, 5 * u)
        cv.line([(x + math.cos(a) * 27 * u, y + math.sin(a) * 27 * u), (x + math.cos(a) * 40 * u, y + math.sin(a) * 40 * u)], YEL, 2.6 * u)
    cv.ell(x, y, 22 * u, 22 * u, YEL, INK, 2.6 * u)


def i_moon(cv, x, y, u, c):
    cv.ell(x, y, 30 * u, 30 * u, YEL, INK, 2.6 * u)
    cv.ell(x + 14 * u, y - 8 * u, 25 * u, 25 * u, c["bg"], INK, 2.6 * u)
    cv.ell(x + 16 * u, y - 9 * u, 23 * u, 23 * u, c["bg"])
    cv.poly(star_pts(x + 30 * u, y - 26 * u, 8 * u, 3.4 * u), YEL, INK, 1.4 * u)


def i_star(cv, x, y, u, c):
    cv.poly(star_pts(x, y + 2 * u, 40 * u, 17 * u), YEL, INK, 3 * u)


def i_cloud(cv, x, y, u, c):
    blob(cv, [("e", x - 16 * u, y + 4 * u, 20 * u, 18 * u), ("e", x + 8 * u, y - 8 * u, 24 * u, 22 * u), ("e", x + 26 * u, y + 8 * u, 18 * u, 15 * u), ("r", x - 30 * u, y + 6 * u, x + 38 * u, y + 24 * u, 9 * u)], (236, 244, 252), 2.8 * u)


def i_drop(cv, x, y, u, c):
    P = spline([(x, y - 40 * u), (x + 26 * u, y + 6 * u), (x + 18 * u, y + 32 * u), (x, y + 38 * u), (x - 18 * u, y + 32 * u), (x - 26 * u, y + 6 * u)], 6, True)
    cv.poly(P, BLUE, INK, 3 * u)
    cv.ell(x - 8 * u, y + 12 * u, 5 * u, 9 * u, (200, 230, 250))


def i_fire(cv, x, y, u, c):
    cv.poly(spline([(x, y - 42 * u), (x + 22 * u, y - 8 * u), (x + 30 * u, y + 20 * u), (x + 12 * u, y + 40 * u), (x - 14 * u, y + 40 * u), (x - 30 * u, y + 18 * u), (x - 18 * u, y - 10 * u), (x - 6 * u, y - 18 * u)], 5, True), ORG, INK, 3 * u)
    cv.poly(spline([(x + 2 * u, y - 4 * u), (x + 14 * u, y + 20 * u), (x + 4 * u, y + 34 * u), (x - 10 * u, y + 28 * u), (x - 12 * u, y + 12 * u)], 5, True), YEL)


def i_bolt(cv, x, y, u, c):
    cv.poly([(x + 8 * u, y - 44 * u), (x - 24 * u, y + 4 * u), (x - 2 * u, y + 4 * u), (x - 10 * u, y + 44 * u), (x + 26 * u, y - 8 * u), (x + 2 * u, y - 8 * u)], YEL, INK, 3 * u)


def i_tree(cv, x, y, u, c):
    cv.rect(x - 6 * u, y + 6 * u, x + 6 * u, y + 42 * u, BROWN, INK, 2.6 * u)
    blob(cv, [("e", x, y - 20 * u, 26 * u, 24 * u), ("e", x - 20 * u, y - 2 * u, 20 * u, 18 * u), ("e", x + 20 * u, y - 2 * u, 20 * u, 18 * u)], GREEN, 2.8 * u)


def i_mountain(cv, x, y, u, c):
    cv.poly([(x - 46 * u, y + 34 * u), (x - 12 * u, y - 36 * u), (x + 14 * u, y + 2 * u), (x + 24 * u, y - 14 * u), (x + 48 * u, y + 34 * u)], GREY, INK, 3 * u)
    cv.poly([(x - 12 * u, y - 36 * u), (x - 24 * u, y - 14 * u), (x - 14 * u, y - 18 * u), (x - 8 * u, y - 10 * u), (x, y - 18 * u)], WHITE, INK, 1.8 * u)


def i_wave(cv, x, y, u, c):
    for k, col in enumerate((BLUE, (90, 180, 230), BLUE)):
        yy = y - 22 * u + k * 22 * u
        pts = [(x - 42 * u + t * 84 * u / 20, yy + math.sin(t / 20 * math.pi * 3) * 8 * u) for t in range(21)]
        cv.line(pts, INK, 9 * u)
        cv.line(pts, col, 5 * u)


def i_ship(cv, x, y, u, c):
    cv.poly([(x - 44 * u, y + 4 * u), (x + 44 * u, y + 4 * u), (x + 30 * u, y + 30 * u), (x - 34 * u, y + 30 * u)], (60, 70, 96), INK, 3 * u)
    cv.rect(x - 28 * u, y - 18 * u, x + 22 * u, y + 4 * u, WHITE, INK, 2.6 * u)
    for k in range(3):
        cv.ell(x - 18 * u + k * 16 * u, y - 7 * u, 3 * u, 3 * u, BLUE)
    cv.rect(x - 8 * u, y - 38 * u, x + 8 * u, y - 18 * u, RED, INK, 2.6 * u)
    cv.line([(x - 10 * u, y - 44 * u), (x - 4 * u, y - 52 * u)], GREY, 4 * u)


def i_train(cv, x, y, u, c):
    cv.rect(x - 42 * u, y - 14 * u, x + 20 * u, y + 20 * u, (70, 78, 90), INK, 2.8 * u, r=8 * u)
    cv.rect(x + 12 * u, y - 34 * u, x + 42 * u, y + 20 * u, RED, INK, 2.8 * u)
    cv.rect(x - 34 * u, y - 34 * u, x - 22 * u, y - 14 * u, (50, 50, 56), INK, 2.4 * u)
    for dx in (-26, 0, 28):
        cv.ell(x + dx * u, y + 24 * u, 9 * u, 9 * u, YEL, INK, 2.6 * u)


def i_car(cv, x, y, u, c):
    cv.poly(spline([(x - 44 * u, y + 14 * u), (x - 40 * u, y - 4 * u), (x - 18 * u, y - 8 * u), (x - 8 * u, y - 28 * u), (x + 20 * u, y - 28 * u), (x + 30 * u, y - 8 * u), (x + 44 * u, y - 2 * u), (x + 46 * u, y + 14 * u)], 5, True), c["main"], INK, 3 * u)
    cv.poly([(x - 4 * u, y - 24 * u), (x + 16 * u, y - 24 * u), (x + 24 * u, y - 8 * u), (x - 12 * u, y - 8 * u)], (200, 230, 250), INK, 2 * u)
    for dx in (-26, 28):
        cv.ell(x + dx * u, y + 16 * u, 10 * u, 10 * u, (50, 50, 56), INK, 2.6 * u)


def i_plane(cv, x, y, u, c):
    cv.poly(spline([(x - 44 * u, y), (x - 20 * u, y - 10 * u), (x + 36 * u, y - 8 * u), (x + 46 * u, y), (x + 36 * u, y + 8 * u), (x - 20 * u, y + 10 * u)], 5, True), (236, 240, 246), INK, 3 * u)
    cv.poly([(x - 6 * u, y + 4 * u), (x + 14 * u, y + 40 * u), (x + 26 * u, y + 40 * u), (x + 16 * u, y + 4 * u)], BLUE, INK, 2.6 * u)
    cv.poly([(x - 6 * u, y - 4 * u), (x + 12 * u, y - 38 * u), (x + 24 * u, y - 38 * u), (x + 16 * u, y - 4 * u)], BLUE, INK, 2.6 * u)
    cv.poly([(x - 40 * u, y - 2 * u), (x - 46 * u, y - 22 * u), (x - 30 * u, y - 4 * u)], RED, INK, 2.2 * u)


def i_rocket(cv, x, y, u, c):
    cv.poly([(x - 12 * u, y + 8 * u), (x - 32 * u, y + 34 * u), (x - 12 * u, y + 26 * u)], RED, INK, 2.8 * u)
    cv.poly([(x + 12 * u, y + 8 * u), (x + 32 * u, y + 34 * u), (x + 12 * u, y + 26 * u)], RED, INK, 2.8 * u)
    cv.poly(spline([(x - 14 * u, y + 30 * u), (x - 16 * u, y - 16 * u), (x, y - 46 * u), (x + 16 * u, y - 16 * u), (x + 14 * u, y + 30 * u)], 6), (240, 244, 250), INK, 3 * u)
    cv.ell(x, y - 8 * u, 8 * u, 8 * u, BLUE, INK, 2.4 * u)
    cv.poly([(x - 8 * u, y + 32 * u), (x + 8 * u, y + 32 * u), (x, y + 48 * u)], ORG, INK, 2 * u)


def i_house(cv, x, y, u, c):
    cv.rect(x - 30 * u, y - 6 * u, x + 30 * u, y + 36 * u, (240, 214, 170), INK, 3 * u)
    cv.poly([(x - 38 * u, y - 4 * u), (x + 38 * u, y - 4 * u), (x, y - 38 * u)], RED, INK, 3 * u)
    cv.rect(x - 7 * u, y + 12 * u, x + 7 * u, y + 36 * u, BROWN, INK, 2.4 * u)
    cv.rect(x + 12 * u, y + 6 * u, x + 24 * u, y + 18 * u, (190, 226, 250), INK, 2 * u)


def i_castle(cv, x, y, u, c):
    cv.rect(x - 30 * u, y - 14 * u, x + 30 * u, y + 38 * u, (176, 170, 160), INK, 3 * u)
    for dx in (-30, 20):
        cv.rect(x + dx * u, y - 32 * u, x + (dx + 12) * u, y - 14 * u, (176, 170, 160), INK, 2.4 * u)
    for dx in (-44, 32):
        cv.rect(x + dx * u, y - 28 * u, x + (dx + 14) * u, y + 38 * u, (160, 154, 146), INK, 2.8 * u)
        cv.poly([(x + (dx - 4) * u, y - 28 * u), (x + (dx + 18) * u, y - 28 * u), (x + (dx + 7) * u, y - 46 * u)], RED, INK, 2.4 * u)
    cv.ell(x, y + 18 * u, 10 * u, 12 * u, (60, 44, 36))
    cv.rect(x - 10 * u, y + 18 * u, x + 10 * u, y + 38 * u, (60, 44, 36))


def i_pyramid(cv, x, y, u, c):
    cv.poly([(x - 46 * u, y + 34 * u), (x, y - 36 * u), (x + 12 * u, y + 34 * u)], (240, 206, 130), INK, 3 * u)
    cv.poly([(x, y - 36 * u), (x + 46 * u, y + 34 * u), (x + 12 * u, y + 34 * u)], (200, 160, 90), INK, 3 * u)
    cv.ell(x + 34 * u, y - 28 * u, 9 * u, 9 * u, YEL, INK, 2 * u)


def i_tower(cv, x, y, u, c):
    cv.rect(x - 14 * u, y - 26 * u, x + 14 * u, y + 40 * u, (176, 170, 160), INK, 3 * u)
    cv.poly([(x - 22 * u, y - 26 * u), (x + 22 * u, y - 26 * u), (x, y - 50 * u)], RED, INK, 3 * u)
    cv.rect(x - 4 * u, y - 10 * u, x + 4 * u, y + 2 * u, YEL)
    cv.ell(x, y + 40 * u, 4 * u, 0.1, INK)


def i_crown(cv, x, y, u, c):
    cv.poly([(x - 40 * u, y + 28 * u), (x - 44 * u, y - 24 * u), (x - 20 * u, y - 2 * u), (x, y - 34 * u), (x + 20 * u, y - 2 * u), (x + 44 * u, y - 24 * u), (x + 40 * u, y + 28 * u)], YEL, INK, 3 * u)
    cv.rect(x - 40 * u, y + 20 * u, x + 40 * u, y + 32 * u, ORG, INK, 2.6 * u)
    for dx, col in ((-22, RED), (0, BLUE), (22, GREEN)):
        cv.ell(x + dx * u, y + 8 * u, 5 * u, 5 * u, col, INK, 1.6 * u)


def i_sword(cv, x, y, u, c):
    cv.poly([(x + 34 * u, y - 40 * u), (x + 42 * u, y - 32 * u), (x - 4 * u, y + 14 * u), (x - 12 * u, y + 6 * u)], (214, 220, 228), INK, 3 * u)
    cv.line([(x - 18 * u, y - 2 * u), (x + 8 * u, y + 24 * u)], BROWN, 8 * u)
    cv.line([(x - 12 * u, y + 20 * u), (x - 36 * u, y + 40 * u)], INK, 9 * u)
    cv.line([(x - 12 * u, y + 20 * u), (x - 36 * u, y + 40 * u)], BROWN, 5 * u)


def i_shield(cv, x, y, u, c):
    cv.poly(spline([(x - 34 * u, y - 34 * u), (x + 34 * u, y - 34 * u), (x + 34 * u, y + 4 * u), (x, y + 42 * u), (x - 34 * u, y + 4 * u)], 5, True), BLUE, INK, 3.2 * u)
    cv.rect(x - 5 * u, y - 30 * u, x + 5 * u, y + 24 * u, YEL)
    cv.rect(x - 28 * u, y - 10 * u, x + 28 * u, y, YEL)


def i_coin(cv, x, y, u, c):
    cv.ell(x, y, 34 * u, 34 * u, YEL, INK, 3 * u)
    cv.ell(x, y, 24 * u, 24 * u, ORG, INK, 1.8 * u)
    DF.draw(cv, "1", x, y, 28 * u, YEL, lw=4 * u)


def i_book(cv, x, y, u, c):
    cv.poly([(x - 44 * u, y - 26 * u), (x, y - 18 * u), (x, y + 38 * u), (x - 44 * u, y + 30 * u)], c["main"], INK, 3 * u)
    cv.poly([(x + 44 * u, y - 26 * u), (x, y - 18 * u), (x, y + 38 * u), (x + 44 * u, y + 30 * u)], mix(c["main"], WHITE, .35), INK, 3 * u)
    for k in range(3):
        cv.line([(x + 8 * u, y - 8 * u + k * 12 * u), (x + 36 * u, y - 14 * u + k * 12 * u)], INK, 2 * u)


def i_scroll(cv, x, y, u, c):
    cv.rect(x - 28 * u, y - 34 * u, x + 28 * u, y + 34 * u, (246, 232, 196), INK, 3 * u)
    for yy in (-34, 34):
        cv.rect(x - 34 * u, y + yy * u - 6 * u, x + 34 * u, y + yy * u + 6 * u, (214, 180, 120), INK, 2.6 * u, r=6 * u)
    for k in range(4):
        cv.line([(x - 18 * u, y - 18 * u + k * 12 * u), (x + 18 * u, y - 18 * u + k * 12 * u)], INK, 2.2 * u)


def i_key(cv, x, y, u, c):
    cv.ell(x - 20 * u, y - 10 * u, 18 * u, 18 * u, YEL, INK, 3 * u)
    cv.ell(x - 20 * u, y - 10 * u, 6 * u, 6 * u, c["bg"], INK, 2 * u)
    cv.line([(x - 6 * u, y + 2 * u), (x + 40 * u, y + 34 * u)], INK, 10 * u)
    cv.line([(x - 6 * u, y + 2 * u), (x + 40 * u, y + 34 * u)], YEL, 5.4 * u)
    cv.line([(x + 24 * u, y + 24 * u), (x + 18 * u, y + 34 * u)], YEL, 5 * u)


def i_bulb(cv, x, y, u, c):
    for k in range(7):
        a = -math.pi + (k + .5) * math.pi / 7
        cv.line([(x + math.cos(a) * 36 * u, y - 8 * u + math.sin(a) * 36 * u), (x + math.cos(a) * 46 * u, y - 8 * u + math.sin(a) * 46 * u)], INK, 3.4 * u)
    cv.ell(x, y - 8 * u, 26 * u, 26 * u, YEL, INK, 3 * u)
    cv.rect(x - 12 * u, y + 14 * u, x + 12 * u, y + 34 * u, GREY, INK, 2.6 * u, r=4 * u)
    cv.line([(x - 6 * u, y + 2 * u), (x, y + 12 * u), (x + 6 * u, y + 2 * u)], ORG, 3 * u)


def i_gear(cv, x, y, u, c):
    P = []
    for k in range(16):
        a = k * math.pi / 8
        R = 40 * u if k % 2 == 0 else 31 * u
        for da in (-.12, .12):
            P.append((x + math.cos(a + da) * R, y + math.sin(a + da) * R))
    cv.poly(P, GREY, INK, 3 * u)
    cv.ell(x, y, 13 * u, 13 * u, c["bg"], INK, 3 * u)


def i_clock(cv, x, y, u, c):
    cv.ell(x, y, 38 * u, 38 * u, WHITE, INK, 4 * u)
    for k in range(12):
        a = k * math.pi / 6
        cv.line([(x + math.cos(a) * 31 * u, y + math.sin(a) * 31 * u), (x + math.cos(a) * 35 * u, y + math.sin(a) * 35 * u)], INK, 2 * u)
    cv.line([(x, y), (x, y - 24 * u)], INK, 4 * u)
    cv.line([(x, y), (x + 16 * u, y + 8 * u)], RED, 4 * u)


def i_globe(cv, x, y, u, c):
    cv.ell(x, y, 38 * u, 38 * u, BLUE, INK, 3.2 * u)
    cv.poly(spline([(x - 22 * u, y - 14 * u), (x - 6 * u, y - 24 * u), (x + 2 * u, y - 8 * u), (x - 10 * u, y + 6 * u), (x - 24 * u, y)], 4, True), GREEN)
    cv.poly(spline([(x + 12 * u, y + 8 * u), (x + 28 * u, y + 2 * u), (x + 26 * u, y + 22 * u), (x + 14 * u, y + 26 * u)], 4, True), GREEN)
    cv.ell(x, y, 16 * u, 38 * u, None, INK, 1.6 * u)


def i_heart(cv, x, y, u, c):
    blob(cv, [("e", x - 14 * u, y - 10 * u, 18 * u, 18 * u), ("e", x + 14 * u, y - 10 * u, 18 * u, 18 * u), ("p", [(x - 30 * u, y - 2 * u), (x + 30 * u, y - 2 * u), (x, y + 38 * u)])], RED, 2.8 * u)


def i_skull(cv, x, y, u, c):
    blob(cv, [("e", x, y - 8 * u, 32 * u, 28 * u), ("r", x - 18 * u, y + 8 * u, x + 18 * u, y + 36 * u, 6 * u)], (244, 242, 232), 2.8 * u)
    for dx in (-13, 13):
        cv.ell(x + dx * u, y - 6 * u, 8 * u, 9 * u, INK)
    cv.poly([(x, y + 4 * u), (x - 4 * u, y + 12 * u), (x + 4 * u, y + 12 * u)], INK)
    for dx in (-9, 0, 9):
        cv.line([(x + dx * u, y + 22 * u), (x + dx * u, y + 34 * u)], INK, 2 * u)


def i_flask(cv, x, y, u, c):
    cv.poly([(x - 8 * u, y - 40 * u), (x + 8 * u, y - 40 * u), (x + 8 * u, y - 14 * u), (x + 34 * u, y + 30 * u), (x + 28 * u, y + 40 * u), (x - 28 * u, y + 40 * u), (x - 34 * u, y + 30 * u), (x - 8 * u, y - 14 * u)], (226, 240, 250), INK, 3 * u)
    cv.poly([(x - 20 * u, y + 12 * u), (x + 20 * u, y + 12 * u), (x + 32 * u, y + 32 * u), (x + 26 * u, y + 38 * u), (x - 26 * u, y + 38 * u), (x - 32 * u, y + 32 * u)], c["main"])
    cv.ell(x - 6 * u, y + 24 * u, 4 * u, 4 * u, WHITE)
    cv.rect(x - 11 * u, y - 44 * u, x + 11 * u, y - 38 * u, BROWN, INK, 2 * u)


def i_flag(cv, x, y, u, c):
    cv.line([(x - 28 * u, y + 42 * u), (x - 28 * u, y - 40 * u)], INK, 5 * u)
    cv.poly(spline([(x - 28 * u, y - 38 * u), (x, y - 44 * u), (x + 30 * u, y - 34 * u), (x + 30 * u, y - 4 * u), (x, y - 12 * u), (x - 28 * u, y - 6 * u)], 5, True), c["main"], INK, 3 * u)


def i_anchor(cv, x, y, u, c):
    cv.ell(x, y - 32 * u, 8 * u, 8 * u, None, INK, 4 * u)
    cv.line([(x, y - 24 * u), (x, y + 34 * u)], INK, 5 * u)
    cv.line([(x - 14 * u, y - 10 * u), (x + 14 * u, y - 10 * u)], INK, 5 * u)
    cv.line(spline([(x - 36 * u, y + 8 * u), (x - 28 * u, y + 32 * u), (x, y + 40 * u), (x + 28 * u, y + 32 * u), (x + 36 * u, y + 8 * u)], 6), INK, 5 * u)


def i_plant(cv, x, y, u, c):
    cv.line(spline([(x, y + 38 * u), (x + 4 * u, y), (x, y - 26 * u)], 6), INK, 7 * u)
    cv.line(spline([(x, y + 38 * u), (x + 4 * u, y), (x, y - 26 * u)], 6), GREEN, 3.6 * u)
    cv.poly(spline([(x, y - 2 * u), (x - 34 * u, y - 14 * u), (x - 30 * u, y - 36 * u), (x - 4 * u, y - 18 * u)], 4, True), GREEN, INK, 2.6 * u)
    cv.poly(spline([(x + 2 * u, y - 18 * u), (x + 34 * u, y - 30 * u), (x + 34 * u, y - 50 * u + 12 * u), (x + 4 * u, y - 4 * u)], 4, True), (90, 200, 110), INK, 2.6 * u)


def i_people(cv, x, y, u, c):
    for dx, col in ((-18, c["main"]), (18, c["alt"])):
        cv.ell(x + dx * u, y - 22 * u, 11 * u, 11 * u, (244, 212, 178), INK, 2.6 * u)
        cv.poly([(x + (dx - 16) * u, y + 34 * u), (x + (dx - 12) * u, y - 8 * u), (x + (dx + 12) * u, y - 8 * u), (x + (dx + 16) * u, y + 34 * u)], col, INK, 2.8 * u)


def i_bomb(cv, x, y, u, c):
    cv.ell(x - 4 * u, y + 8 * u, 28 * u, 28 * u, (50, 52, 60), INK, 3 * u)
    cv.ell(x - 14 * u, y - 2 * u, 7 * u, 5 * u, (130, 134, 146))
    cv.line(spline([(x + 12 * u, y - 14 * u), (x + 26 * u, y - 30 * u), (x + 38 * u, y - 28 * u)], 5), BROWN, 4 * u)
    cv.poly(star_pts(x + 40 * u, y - 32 * u, 10 * u, 4 * u, 6), YEL, ORG, 1.6 * u)


def i_factory(cv, x, y, u, c):
    cv.rect(x - 38 * u, y - 4 * u, x + 38 * u, y + 38 * u, (200, 120, 96), INK, 3 * u)
    cv.poly([(x - 38 * u, y - 4 * u), (x - 38 * u, y - 22 * u), (x - 14 * u, y - 4 * u), (x - 14 * u, y - 22 * u), (x + 10 * u, y - 4 * u)], (200, 120, 96), INK, 2.6 * u)
    cv.rect(x + 18 * u, y - 40 * u, x + 32 * u, y - 4 * u, (150, 90, 76), INK, 2.6 * u)
    for k in range(3):
        cv.rect(x - 28 * u + k * 22 * u, y + 10 * u, x - 14 * u + k * 22 * u, y + 24 * u, YEL, INK, 1.8 * u)
    blob(cv, [("e", x + 30 * u, y - 48 * u, 10 * u, 7 * u), ("e", x + 40 * u, y - 52 * u, 8 * u, 6 * u)], (214, 218, 224), 1.8 * u)


def i_bridge(cv, x, y, u, c):
    cv.line(spline([(x - 44 * u, y + 6 * u), (x, y - 34 * u), (x + 44 * u, y + 6 * u)], 8), INK, 6 * u)
    cv.line(spline([(x - 44 * u, y + 6 * u), (x, y - 34 * u), (x + 44 * u, y + 6 * u)], 8), c["main"], 3 * u)
    cv.rect(x - 48 * u, y + 6 * u, x + 48 * u, y + 16 * u, BROWN, INK, 2.6 * u)
    for dx in (-30, -15, 0, 15, 30):
        cv.line([(x + dx * u, y + 6 * u), (x + dx * u, y - 26 * u * (1 - abs(dx) / 48) - 4 * u)], INK, 2 * u)
    for dx in (-36, 36):
        cv.rect(x + dx * u - 5 * u, y + 16 * u, x + dx * u + 5 * u, y + 40 * u, GREY, INK, 2.4 * u)


def i_magnifier(cv, x, y, u, c):
    cv.ell(x - 8 * u, y - 8 * u, 26 * u, 26 * u, (210, 236, 250), INK, 4.4 * u)
    cv.line([(x + 12 * u, y + 12 * u), (x + 40 * u, y + 40 * u)], INK, 11 * u)
    cv.line([(x + 12 * u, y + 12 * u), (x + 40 * u, y + 40 * u)], BROWN, 6 * u)
    cv.ell(x - 16 * u, y - 16 * u, 6 * u, 4 * u, WHITE)


ICONS = {n[2:]: f for n, f in globals().items() if n.startswith("i_")}


def pick_icons(I, labels, n):
    out, used = [], set()
    for w in labels:
        lw_ = w.lower()
        if any(ch.isdigit() for ch in w) and "clock" not in used:
            out.append("clock")
            used.add("clock")
            continue
        for k, v in LEXICON.items():
            if lw_.startswith(k) and v not in used:
                out.append(v)
                used.add(v)
                break
        else:
            out.append(None)
    pool = [x for x in SETTING_ICONS[I.setting] + [("moon" if I.tod == "night" else "sun")] + GENERIC if True]
    k = 0
    for i in range(len(out)):
        if out[i] is None:
            while pool[k % len(pool)] in used:
                k += 1
            out[i] = pool[k % len(pool)]
            used.add(out[i])
    while len(out) < n:
        while pool[k % len(pool)] in used:
            k += 1
        out.append(pool[k % len(pool)])
        used.add(out[-1])
    return out[:n]


def pick_labels(text, title, I, n):
    import re
    from .storyparse import STOP
    c, seen = [], set()
    for m in re.finditer(r"\d[\d,.:]*\d|\d|[A-Za-z][A-Za-z'-]{3,}", text):
        w = m.group(0)
        k = w.lower()
        cl = DF.clean(w)
        if k in STOP or k in seen or not cl or len(cl) > 13:
            continue
        seen.add(k)
        sc = (4 if w[0].isdigit() else 3 if (w[0].isupper() and m.start() > 0) else 0) + (3 if any(k.startswith(x) for x in LEXICON) else 0)
        sc += -2 if k.endswith("ed") else -1 if k.endswith("ing") else 0
        c.append((sc + min(len(k), 9) / 9, m.start(), cl))
    best = sorted(c, key=lambda t: -t[0])[:n + 1]
    head = best[0][2] if best else None
    rest = [w for _, _, w in sorted(best[1:], key=lambda t: t[1])]
    pad = [DF.clean(x) for x in (title.split() + [I.setting, I.era] + ([I.weather] if I.weather != "clear" else [])) if DF.clean(x)]
    out = ([head] if head else []) + rest
    for w in pad:
        if len(out) >= n + 1:
            break
        if w and w not in out and len(w) <= 13:
            out.append(w)
    return out[:n + 1]


def ribbon(cv, x, y, w, h, col, text, rng):
    cv.poly([(x - w / 2 - 10, y - h / 2 + 8), (x - w / 2 + 12, y - h / 2 + 8), (x - w / 2 + 12, y + h / 2 + 8), (x - w / 2 - 10, y + h / 2 + 8), (x - w / 2 + 2, y + 8)], mix(col, (0, 0, 0), .25), INK, 2.4)
    cv.poly([(x + w / 2 + 10, y - h / 2 + 8), (x + w / 2 - 12, y - h / 2 + 8), (x + w / 2 - 12, y + h / 2 + 8), (x + w / 2 + 10, y + h / 2 + 8), (x + w / 2 - 2, y + 8)], mix(col, (0, 0, 0), .25), INK, 2.4)
    cv.rect(x - w / 2, y - h / 2, x + w / 2, y + h / 2, col, INK, 3)
    hh = DF.fit(text, w - 26, h * .56, 12)
    DF.draw(cv, text, x + 2, y + 3, hh, INK, lw=max(2.6, hh * .2), rng=rng)
    DF.draw(cv, text, x, y, hh, WHITE, lw=max(2.2, hh * .16), rng=rng)


def burst(cv, x, y, R, col, text, rng):
    n = 14
    P = [(x + (R if i % 2 == 0 else R * .76) * math.cos(i * math.pi / n), y + (R if i % 2 == 0 else R * .76) * math.sin(i * math.pi / n)) for i in range(2 * n)]
    cv.poly(P, col, INK, 2.6)
    hh = DF.fit(text, R * 1.35, R * .62, 10)
    DF.draw(cv, text, x, y, hh, INK, lw=max(2, hh * .17), rng=rng)


def arrow(cv, x, y1, y2):
    cv.line([(x, y1), (x - 6, (y1 + y2) / 2), (x, y2 - 6)], INK, 3)
    cv.poly([(x - 8, y2 - 8), (x + 8, y2 - 8), (x, y2 + 4)], INK)


def border(cv, th, rng):
    st = th["border"]
    if st == 0:
        for t in np.arange(10, PW - 10, 11):
            cv.ell(float(t), 12, 1.8, 1.8, INK)
            cv.ell(float(t), PH - 12, 1.8, 1.8, INK)
        for t in np.arange(10, PH - 10, 11):
            cv.ell(12, float(t), 1.8, 1.8, INK)
            cv.ell(PW - 12, float(t), 1.8, 1.8, INK)
    elif st == 1:
        cv.rect(8, 8, PW - 8, PH - 8, None, INK, 3, r=14)
        cv.rect(15, 15, PW - 15, PH - 15, None, INK, 1.5, r=10)
    else:
        for side in range(4):
            pts = []
            for t in range(0, 41):
                f = t / 40
                a = 12 + math.sin(f * math.pi * 14) * 2.4
                pts.append([(10 + f * (PW - 20), a), (PW - a, 10 + f * (PH - 20)), (10 + f * (PW - 20), PH - a), (a, 10 + f * (PH - 20))][side])
            cv.line(pts, INK, 2.6)


def card(cv, x, y, w, h, th):
    cv.rect(x + 3, y + 4, x + w + 3, y + h + 4, (0, 0, 0, 40), r=14)
    cv.rect(x, y, x + w, y + h, WHITE, INK, 3, r=14)


def sticker(cv, x, y, kind, col, rng):
    if kind == 0:
        cv.poly(star_pts(x, y, 9, 4, 4), col, INK, 1.6)
    elif kind == 1:
        cv.line(spline([(x - 12, y), (x - 6, y - 5), (x, y), (x + 6, y + 5), (x + 12, y)], 5), col, 3)
    else:
        cv.ell(x, y, 5, 5, col, INK, 1.6)


def render_panel(text, title, theme, layout, info=None, out=(640, 1440)):
    I = info or analyze(text, title)
    rng = np.random.default_rng(I.seed ^ 0xA11CE)
    th = theme
    cv = Canvas(PW, PH, PS, th["paper"] + (255,))
    for _ in range(26):
        sticker(cv, float(rng.uniform(26, PW - 26)), float(rng.uniform(40, PH - 40)), int(rng.integers(0, 3)), mix(th["paper"], INK, .12), rng)
    border(cv, th, rng)
    rc = th["ribbons"]
    labels = pick_labels(text, title, I, 4)
    head, rest = labels[0], labels[1:]
    cvc = {"bg": WHITE, "main": rc[0], "alt": rc[1]}
    ribbon(cv, PW / 2, 56, 262, 54, rc[0], head, rng)
    nums = [w for w in labels if any(ch.isdigit() for ch in w)]
    icons = pick_icons(I, rest, 4)
    n = {"steps": 3, "hero": 3, "grid": 4, "timeline": 3}[layout]
    if layout == "steps":
        ys = [112, 274, 436]
        for i in range(3):
            y = ys[i] + float(rng.uniform(-2, 2))
            card(cv, 28, y, 264, 144, th)
            cv.ell(52, y + 24, 16, 16, rc[i % 3], INK, 2.6)
            DF.draw(cv, str(i + 1), 52, y + 24, 16, WHITE, lw=3)
            ICONS[icons[i]](cv, 160, y + 62, 1.05, {"bg": WHITE, "main": rc[i % 3], "alt": rc[(i + 1) % 3]})
            hh = DF.fit(rest[i], 236, 30, 12)
            DF.draw(cv, rest[i], 160, y + 120, hh, INK, lw=max(2.2, hh * .15), rng=rng)
            if i < 2:
                arrow(cv, 160, y + 148, ys[i + 1] - 2)
        by = 650
    elif layout == "hero":
        cv.ell(160, 250, 112, 112, WHITE, INK, 3.4)
        cv.ell(160, 250, 124, 124, None, INK, 1.6)
        ICONS[icons[0]](cv, 160, 250, 2.05, cvc)
        for i in range(3):
            y = 424 + i * 66 + float(rng.uniform(-2, 2))
            rot = float(rng.uniform(-1.6, 1.6))
            cv.rect(40, y, 280, y + 52, WHITE, INK, 3, r=14)
            cv.ell(64, y + 26, 15, 15, rc[i % 3], INK, 2.4)
            DF.draw(cv, str(i + 1), 64, y + 26, 15, WHITE, lw=3)
            hh = DF.fit(rest[i], 190, 26, 11)
            DF.draw(cv, rest[i], 176, y + 27, hh, INK, lw=max(2, hh * .15), rng=rng)
            _ = rot
        by = 654
    elif layout == "grid":
        for i in range(4):
            cx0, cy0 = 26 + (i % 2) * 140, 112 + (i // 2) * 232
            card(cv, cx0, cy0, 128, 214, th)
            cv.ell(cx0 + 22, cy0 + 22, 14, 14, rc[i % 3], INK, 2.4)
            DF.draw(cv, str(i + 1), cx0 + 22, cy0 + 22, 14, WHITE, lw=2.8)
            ICONS[icons[i]](cv, cx0 + 64, cy0 + 98, .95, {"bg": WHITE, "main": rc[i % 3], "alt": rc[(i + 1) % 3]})
            hh = DF.fit(rest[i % len(rest)] if i < len(rest) else labels[i], 112, 24, 10)
            DF.draw(cv, rest[i] if i < len(rest) else labels[i], cx0 + 64, cy0 + 178, hh, INK, lw=max(2, hh * .15), rng=rng)
        by = 640
    else:
        cv.line([(70, 126), (70, 600)], INK, 4)
        for i in range(3):
            y = 170 + i * 150
            cv.ell(70, y, 38, 38, WHITE, INK, 3.4)
            ICONS[icons[i]](cv, 70, y, .62, {"bg": WHITE, "main": rc[i % 3], "alt": rc[(i + 1) % 3]})
            cv.rect(118, y - 34, 296, y + 34, WHITE, INK, 3, r=12)
            cv.poly([(118, y - 8), (106, y), (118, y + 8)], WHITE, INK, 2.4)
            cv.ell(138, y - 14, 11, 11, rc[i % 3], INK, 2)
            DF.draw(cv, str(i + 1), 138, y - 14, 11, WHITE, lw=2.4)
            hh = DF.fit(rest[i], 160, 24, 10)
            DF.draw(cv, rest[i], 207, y + 10, hh, INK, lw=max(2, hh * .15), rng=rng)
        by = 650
    note = nums[0] if nums else None
    if note:
        burst(cv, PW / 2, by + 18, 40, th["accent"], note, rng)
    else:
        for k in range(5):
            sticker(cv, 60 + k * 50, by + 18, k % 3, [rc[0], rc[1], rc[2]][k % 3], rng)
    img = cv.rgb().resize(out, Image.LANCZOS)
    a = np.asarray(img, dtype=np.float32)
    h, w, _ = a.shape
    g = rng.normal(0, 1, (h, w)).astype(np.float32)
    a += np.asarray(Image.fromarray(np.clip(g * 40 + 128, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(.8)), dtype=np.float32)[..., None] * .06 - 7.6
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
