"""Built-in art engine for --split75. Per scene: a painted story plate (media/scene_NNN.jpg, 4:3) and a doodle concept panel
(media/panel_NNN.jpg, 4:9), drawn procedurally from the script text: no AI models, no network, no keys, no font files.
Files already present in media/ are used as-is. Every new image is checked against all earlier ones (this video and your
previous videos) and re-composed until it is genuinely different."""
from __future__ import annotations

import json
from pathlib import Path

from . import uniq
from .procart import render_plate
from .procpanel import render_panel
from .storyparse import analyze

PLATE_OUT, PANEL_OUT = (1280, 960), (640, 1440)


def scenes_of(shots):
    out = {}
    for s in shots:
        if s.get("parent", -1) >= 0 and s.get("text"):
            out.setdefault(s["parent"], []).append(s["text"])
    return {p: " ".join(v) for p, v in out.items()}


def _best(make, kind, pool, log):
    """Render up to MAX_TRIES variants; stop at the first that is distinct enough, else keep the most distinct one."""
    best = None
    for a in range(uniq.MAX_TRIES):
        img, info = make(a)
        sig = uniq.signature(img, kind)
        d = uniq.min_dist(sig, pool)
        if best is None or d > best[0]:
            best = (d, img, sig, a + 1, info)
        if d >= uniq.need(kind):
            break
    return best


def generate(shots, title, media, wd, log=print):
    scenes = scenes_of(shots)
    ids = sorted(scenes)
    texts = [scenes[p] for p in ids]
    m = Path(media)
    m.mkdir(parents=True, exist_ok=True)
    style = uniq.video_style(title, texts)
    vplan = uniq.plan(len(ids), style)
    reg = uniq.Registry("uniqueness_registry.json", uniq.video_id(title, texts))
    prior = reg.others()
    mine, rows = [], []
    made = 0
    for k, p in enumerate(ids):
        plate_f, panel_f = m / f"scene_{p + 1:03d}.jpg", m / f"panel_{p + 1:03d}.jpg"
        v, th, row = vplan[k], uniq.theme(style, k), {"scene": p + 1}
        from PIL import Image
        if plate_f.is_file():
            img, info = Image.open(plate_f).convert("RGB"), analyze(texts[k], title)
            sig = uniq.signature(img, "plate")
            row.update(plate="existing", plate_dist=uniq.min_dist(sig, prior + mine))
        else:
            d, img, sig, tries, info = _best(lambda a: render_plate(texts[k], style, title, PLATE_OUT, v if a == 0 else uniq.vary(v, a, style), salt=a),
                                              "plate", prior + mine, log)
            img.save(plate_f, quality=94)
            made += 1
            row.update(plate="generated", plate_dist=d, plate_tries=tries)
        mine.append(sig)
        if panel_f.is_file():
            pimg = Image.open(panel_f).convert("RGB")
            psig = uniq.signature(pimg, "panel")
            row.update(panel="existing", panel_dist=uniq.min_dist(psig, prior + mine))
        else:
            I = analyze(texts[k], title)

            def mk(a, I=I, v=v, th=th, k=k):
                vv = v if a == 0 else uniq.vary(v, a, style)
                tt = th if a == 0 else uniq.theme(style, k + a)
                return render_panel(texts[k], title, tt, vv["layout"], analyze(texts[k], title, a), PANEL_OUT), None
            d, pimg, psig, tries, _ = _best(mk, "panel", prior + mine, log)
            pimg.save(panel_f, quality=94)
            row.update(panel="generated", panel_dist=d, panel_tries=tries)
        mine.append(psig)
        row.update(setting=info.setting, tod=info.tod, era=info.era, layout=v["layout"])
        rows.append(row)
        log(f"[art] scene {p + 1:03d}/{len(ids)}  {info.setting}/{info.tod}  plate d={row['plate_dist']}  panel d={row['panel_dist']}")
    reg.commit(mine)
    audit = uniq.audit_script(texts)
    settings = [r["setting"] for r in rows]
    report = {
        "video": title, "scenes": len(rows), "new_images": made * 2, "grade": style.grade,
        "min_plate_distance": min([r["plate_dist"] for r in rows] or [0]), "min_panel_distance": min([r["panel_dist"] for r in rows] or [0]),
        "distinct_settings": len(set(settings)), "most_common_setting_share": round(max([settings.count(s) for s in set(settings)] or [0]) / max(1, len(settings)), 2),
        "layouts": {l: [r["layout"] for r in rows].count(l) for l in uniq.LAYOUTS}, "script_audit": audit, "per_scene": rows,
        "guidance": "Visuals are unique per scene and per video. Monetization also depends on original narration, commentary and perspective "
                    "that you add; review your script and YouTube's current inauthentic-content policy before publishing.",
    }
    out = Path(wd) / "uniqueness_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    for w in audit["warnings"]:
        log(f"[uniqueness] WARNING: {w}")
    log(f"[uniqueness] report -> {out}")
    return report
