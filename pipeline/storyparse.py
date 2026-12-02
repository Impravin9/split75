"""Script analysis for the procedural art engine: setting, time of day, weather, era, props, people, keywords."""
from __future__ import annotations

import hashlib
import re
from types import SimpleNamespace

import numpy as np

LEX = {
    "sea": "sea ocean ship ships boat boats sail sails sailing voyage atlantic pacific waves harbor harbour port captain navy vessel liner titanic submarine island fleet sailor sailors shore coast whale pirate pirates cruise",
    "desert": "desert sand sands pyramid pyramids egypt egyptian pharaoh pharaohs camel dune dunes sahara nile sphinx oasis arabia caravan",
    "arctic": "ice snow arctic antarctic polar frozen glacier iceberg icebergs blizzard winter tundra eskimo expedition",
    "mountain": "mountain mountains peak peaks everest alps climb climbing summit volcano cliff himalaya canyon valley",
    "forest": "forest forests jungle woods amazon rainforest hunt hunting tribe wilderness trees",
    "castle": "castle castles king queen knight knights medieval kingdom throne crusade crusades siege empire emperor palace noble lord royal dynasty",
    "city": "city cities street streets london paris york market town crowd skyscraper traffic urban metropolis rome athens capital citizens",
    "interior": "room house home lab laboratory shop apothecary school hospital office kitchen inside doctor pharmacy library clinic bottle bottles medicine potion drug drugs chemist scientist experiment invented inventor",
    "battle": "war battle army soldier soldiers troops invasion cannon weapon weapons bomb attack rebel revolution conquest fought fighting massacre warrior warriors",
    "space": "space moon rocket planet planets galaxy astronaut orbit mars satellite nasa universe cosmos telescope comet",
    "farm": "farm farms field fields village harvest crop crops wheat peasant rural farmer agriculture grain barn cattle",
    "sky": "flight plane airplane aircraft pilot wings aviation airport balloon flying wright",
    "industry": "factory factories engine engines steam machine machines industrial coal railway train locomotive mill iron steel invention piston motor power",
    "underground": "cave caves mine mines tunnel underground cellar dungeon miner miners treasure",
}
TOD = {
    "night": "night midnight moon moonlight dark darkness stars nightfall",
    "dusk": "evening sunset dusk twilight",
    "dawn": "dawn sunrise morning daybreak",
}
WEATHER = {
    "storm": "storm thunder lightning hurricane tempest typhoon",
    "rain": "rain rainy flood monsoon",
    "snow": "snow blizzard snowfall frozen",
    "fog": "fog mist smoke haze plague",
    "fire": "fire flames burning burned blaze explosion exploded inferno",
}
PROPS = {
    "ship": "ship ships liner titanic vessel boat boats", "train": "train locomotive railway railroad", "plane": "plane airplane aircraft",
    "castle": "castle fortress palace", "pyramid": "pyramid pyramids", "iceberg": "iceberg icebergs", "windmill": "windmill",
    "rocket": "rocket spaceship", "factory": "factory factories mill", "flag": "flag flags banner", "tower": "tower towers",
}
ROLES = {
    "royal": "king queen emperor empress pharaoh prince princess monarch sultan", "soldier": "knight knights soldier soldiers army warrior warriors troops general",
    "priest": "monk monks priest pope bishop saint", "sailor": "captain sailor sailors pirate pirates crew navy admiral",
    "scholar": "doctor scientist physician alchemist apothecary chemist professor inventor philosopher", "worker": "worker workers miner miners farmer peasant labourer laborer",
    "merchant": "merchant trader traders banker", "crowd": "crowd people passengers villagers citizens mob population",
}
FEMALE = set("she her woman women queen girl mother lady princess empress".split())
STOP = set("""the a an and or but of to in on at for with from by is are was were be been it its this that these those as he she they we you his her their our
your not no so if then than into over under after before while when which who what why how also very just about up out had has have there here them him one two three
said made called became started began first later years year time would could many more most some such only over like even much still back down through during among every
other another because between both each same another being since until upon within without across against around young great old new big small large long short little last next""".split())


def _words(t):
    return re.findall(r"[a-z]+", t.lower())


def _score(words, lex, w=1.0):
    s = {}
    for k, v in lex.items():
        vs = set(v.split())
        s[k] = sum(w for x in words if x in vs or x.rstrip("s") in vs)
    return s


def keywords(text, n=4):
    c, seen = [], set()
    for m in re.finditer(r"\d[\d,.:]*\d|\d|[A-Za-z][A-Za-z'-]{3,}", text or ""):
        w = m.group(0)
        k = w.lower()
        if k in STOP or k in seen:
            continue
        seen.add(k)
        sc = (4 if w[0].isdigit() else 3 if (w[0].isupper() and m.start() > 0) else 0) + min(len(w), 9) / 9
        c.append((-sc, m.start(), w))
    return [w for _, _, w in sorted(sorted(c)[:n], key=lambda x: x[1])]


def analyze(text, title="", salt=0):
    seed = (int(hashlib.sha1((title + "|" + text).encode("utf-8")).hexdigest()[:8], 16) + salt * 2654435761) % (2 ** 32)
    rng = np.random.default_rng(seed)
    wt, wh = _words(text), _words(title)
    sc = _score(wt, LEX)
    for k, v in _score(wh, LEX, 0.5).items():
        sc[k] += v
    order = list(LEX)
    best = max(order, key=lambda k: (sc[k], -order.index(k)))
    setting = best if sc[best] > 0 else ["landscape", "farm", "mountain", "city", "forest", "sea"][int(rng.integers(0, 6))]
    low = " ".join(wt)
    ts = _score(wt, TOD)
    tod_explicit = max(ts.values()) > 0
    if tod_explicit:
        tod = max(ts, key=ts.get)
    else:
        tod = ["day", "day", "day", "dusk", "dawn"][int(rng.integers(0, 5))]
    if setting == "space":
        tod, tod_explicit = "night", True
    ws = _score(wt, WEATHER)
    weather = max(ws, key=ws.get) if max(ws.values()) > 0 else "clear"
    if setting == "arctic" and weather == "clear":
        weather = "snow" if rng.random() < .5 else "clear"
    if setting == "battle" and weather == "clear":
        weather = "fire"
    yrs = [(int(a), bool(b)) for a, b in re.findall(r"\b(\d{1,4})\s?(BC|BCE)?\b", text) if len(a) >= 3 or b]
    year = None
    for y, bc in yrs:
        if bc or 300 <= y <= 2100:
            year = -y if bc else y
            break
    ancient = any(x in wt for x in "pharaoh egypt rome roman greek caesar ancient pyramid pyramids".split())
    if year is not None and year < 500 or ancient:
        era = "ancient"
    elif setting == "castle" or (year is not None and year < 1500) or any(x in wt for x in "knight medieval crusade".split()):
        era = "medieval"
    elif year is not None and 1750 <= year < 1920 or any(x in wt for x in "steam victorian".split()):
        era = "victorian"
    elif year is not None and year >= 1920:
        era = "modern"
    else:
        era = "classic"
    ps = _score(wt, PROPS)
    props = {k for k, v in ps.items() if v > 0}
    rs = _score(wt, ROLES)
    roles = [k for k, v in sorted(rs.items(), key=lambda kv: -kv[1]) if v > 0][:3]
    female = bool(set(wt) & FEMALE)
    people = roles or ["citizen"]
    if "crowd" in people:
        people = [r for r in people if r != "crowd"] or ["citizen"]
    big_crowd = "crowd" in roles or setting in ("battle", "city") or any(x in wt for x in "army troops soldiers passengers villagers".split())
    return SimpleNamespace(text=text, title=title, seed=seed, rng=rng, setting=setting, tod=tod, weather=weather, era=era, year=year,
                           tod_explicit=tod_explicit, props=props, people=people[:2], female=female, crowd=big_crowd, words=wt)
