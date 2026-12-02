# Built-in art engine (--split75)

    python cinema.py myscript.txt out.mp4 --split75 --captions

No AI models, no network calls, no API keys, no font files. Per scene the engine draws a painted story plate (left 75%)
and a doodle concept panel (right 25%) from the script text, writes them to media/scene_NNN.jpg and media/panel_NNN.jpg,
and the browser renderer composes them. Files already in media/ are used as-is (delete one to regenerate it).

Uniqueness (YouTube "inauthentic content" hygiene), see pipeline/uniq.py:
* per-video style bible: colour grade, brush density, paper, ribbon palette, border style differ between videos
* per-scene variety plan: composition, side, zoom, lighting, panel layout (4 layouts) differ between consecutive scenes
* duplicate guard: perceptual hashes of every plate/panel are compared with earlier scenes and with your previous videos
  (uniqueness_registry.json in the folder you run from); near-duplicates are re-composed automatically
* script audit: repeated sentences / phrases / openings are reported
* <workdir>/uniqueness_report.json summarises all of it

Original narration, commentary and perspective are still yours to add; visuals alone cannot make a video eligible.
