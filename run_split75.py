#!/usr/bin/env python3
"""Standalone 75/25 video builder for this folder's existing procedural art engine.

Run from the project folder:
  python run_split75.py
  python run_split75.py --silent
"""
from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    candidates = [
        Path(r"C:\SharedSoftware\FFmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ]
    for p in candidates:
        if p.is_file():
            return str(p)
    raise RuntimeError("FFmpeg not found. Add ffmpeg.exe to PATH or install it.")


def run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, cwd=ROOT)


def probe_duration(ffmpeg: str, media: Path) -> float:
    ffprobe = str(Path(ffmpeg).with_name("ffprobe.exe"))
    if not Path(ffprobe).exists():
        ffprobe = shutil.which("ffprobe") or ""
    if not ffprobe:
        raise RuntimeError("ffprobe.exe is required beside ffmpeg.exe.")
    out = subprocess.check_output(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(media)],
        text=True
    ).strip()
    return float(out)


def split_script(path: Path, target_words: int = 85) -> tuple[str, list[str]]:
    raw = path.read_text(encoding="utf-8-sig")
    lines = [x.strip() for x in raw.splitlines()]
    title = path.stem.replace("_", " ").title()
    if lines and lines[0].startswith("#"):
        title = lines.pop(0).lstrip("#").strip()
    paragraphs = [x for x in lines if x and not x.startswith("#")]
    scenes: list[str] = []
    buf: list[str] = []
    count = 0
    for para in paragraphs:
        words = para.split()
        if buf and count + len(words) > target_words:
            scenes.append(" ".join(buf))
            buf, count = [], 0
        buf.append(para)
        count += len(words)
    if buf:
        scenes.append(" ".join(buf))
    return title, scenes


async def make_voice(text: str, target: Path, voice: str) -> bool:
    try:
        import edge_tts
        await edge_tts.Communicate(text, voice=voice, rate="+0%").save(str(target))
        return target.is_file() and target.stat().st_size > 1000
    except Exception as exc:
        print(f"[voice] Edge TTS unavailable; continuing without narration: {exc}")
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--script", default="myscript.txt")
    ap.add_argument("--output", default="output/final_video.mp4")
    ap.add_argument("--silent", action="store_true")
    ap.add_argument("--voice", default="en-US-AndrewMultilingualNeural")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--scene-words", type=int, default=85)
    ap.add_argument("--max-scenes", type=int)
    args = ap.parse_args()

    ffmpeg = find_ffmpeg()
    script_path = (ROOT / args.script).resolve()
    output = (ROOT / args.output).resolve()
    if not script_path.is_file():
        raise FileNotFoundError(f"Script not found: {script_path}")
    title, scenes = split_script(script_path, args.scene_words)
    if args.max_scenes:
        scenes = scenes[:args.max_scenes]
    if not scenes:
        raise RuntimeError("No usable story text was found.")

    out_dir = output.parent
    work = out_dir / "_split75_work"
    media = work / "media"
    clips = work / "clips"
    media.mkdir(parents=True, exist_ok=True)
    clips.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    # Use the existing local art engine: one scene plate + one explainer panel per scene.
    from pipeline import artgen
    shots = [
        {"parent": i, "seg": 0, "kind": "story", "text": text}
        for i, text in enumerate(scenes)
    ]
    print(f"[1/5] Generating original procedural artwork for {len(scenes)} scenes...")
    artgen.generate(shots, title, str(media), work, print)

    # Build exact 75% story / 25% concept-panel frames at 1280x720.
    frames = work / "frames"
    frames.mkdir(exist_ok=True)
    for i in range(len(scenes)):
        plate = Image.open(media / f"scene_{i+1:03d}.jpg").convert("RGB")
        panel = Image.open(media / f"panel_{i+1:03d}.jpg").convert("RGB")
        plate = plate.resize((960, 720), Image.Resampling.LANCZOS)
        panel = panel.resize((320, 720), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (1280, 720), (20, 20, 24))
        canvas.paste(plate, (0, 0))
        canvas.paste(panel, (960, 0))
        canvas.save(frames / f"frame_{i+1:03d}.jpg", quality=94)

    voice_file = work / "narration.mp3"
    has_voice = False
    if not args.silent:
        print("[2/5] Creating narration (internet connection required by Edge TTS)...")
        has_voice = asyncio.run(make_voice("\n\n".join(scenes), voice_file, args.voice))

    total_duration = probe_duration(ffmpeg, voice_file) if has_voice else max(4.0, len(scenes) * 4.0)
    weights = [max(1, len(s.split())) for s in scenes]
    weight_sum = sum(weights)
    durations = [total_duration * w / weight_sum for w in weights]
    print(f"[3/5] Rendering {len(scenes)} animated scene clips at {args.fps} fps...")
    for i, duration in enumerate(durations):
        src = frames / f"frame_{i+1:03d}.jpg"
        dst = clips / f"clip_{i+1:03d}.mp4"
        zoom = "min(zoom+0.0007,1.045)"
        vf = (
            f"zoompan=z='{zoom}':x='iw/2-(iw/zoom/2)':"
            f"y='ih/2-(ih/zoom/2)':d=1:s=1280x720:fps={args.fps},"
            "format=yuv420p"
        )
        run([
            ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
            "-loop", "1", "-framerate", str(args.fps), "-i", str(src),
            "-vf", vf, "-t", f"{duration:.4f}", "-r", str(args.fps),
            "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            str(dst)
        ])
        print(f"  scene {i+1}/{len(scenes)} complete")

    print("[4/5] Joining scenes and audio...")
    concat = work / "clips.txt"
    concat.write_text(
        "".join(f"file '{(clips / f'clip_{i+1:03d}.mp4').as_posix()}'\n"
                for i in range(len(scenes))),
        encoding="utf-8"
    )
    silent_video = work / "video_silent.mp4"
    run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
         "-f", "concat", "-safe", "0", "-i", str(concat),
         "-c", "copy", str(silent_video)])

    if has_voice:
        run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(silent_video), "-i", str(voice_file),
             "-map", "0:v:0", "-map", "1:a:0",
             "-c:v", "copy", "-c:a", "aac", "-b:a", "160k",
             "-shortest", "-movflags", "+faststart", str(output)])
    else:
        run([ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
             "-i", str(silent_video), "-c:v", "copy",
             "-movflags", "+faststart", str(output)])

    print("[5/5] Complete.")
    print(f"VIDEO: {output}")
    print(f"SCENES: {len(scenes)}")
    print(f"LAYOUT: 960px story plate (75%) + 320px explainer panel (25%)")
    print(f"SIZE: 1280x720 | FPS: {args.fps}")
    print(f"NARRATION: {'Edge TTS' if has_voice else 'off'}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[SPLIT75 ERROR] {exc}", file=sys.stderr)
        raise SystemExit(1)
