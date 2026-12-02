"""75/25 layout helpers (--split75): media normalisation for user-supplied art and shot flagging."""
from __future__ import annotations

import re
from pathlib import Path

_STYLE = ("hand-painted illustrated storybook scene, rich detail, warm earthy palette, dramatic lighting, "
          "period-accurate costumes and architecture, 4:3 landscape (960x720), no text, no watermark, no borders")


def normalize_media(media, log=print):
    """Convert scene_NNN.png/.jpeg/.webp to scene_NNN.jpg (the director only looks for .jpg)."""
    m = Path(media)
    if not m.is_dir():
        return 0
    from PIL import Image
    n = 0
    for p in sorted(m.iterdir()):
        if re.fullmatch(r"scene_\d{3}", p.stem) and p.suffix.lower() in (".png", ".jpeg", ".webp"):
            dst = p.with_suffix(".jpg")
            if not dst.exists():
                Image.open(p).convert("RGB").save(dst, quality=95)
                n += 1
    if n:
        log(f"[split75] converted {n} art file(s) to .jpg")
    return n


def apply(shots, media="media", ai_panel=False):
    """Flag story shots for the split layout; attach plate/panel files (absolute paths: render.js runs in another cwd)."""
    m = Path(media)
    out = []
    for s in shots:
        d = dict(s)
        if d.get("kind", "story") == "story" and d.get("seg") is not None:
            d["split75"] = True
            n = d["parent"] + 1
            f = m / f"scene_{n:03d}.jpg"
            d["plate"] = str(f.resolve()) if f.is_file() else None
            g = m / f"panel_{n:03d}.jpg"
            d["panel"] = str(g.resolve()) if ai_panel and g.is_file() else None
        out.append(d)
    return out
