r"""One-command launcher for the local Split75 video pipeline.

Run:
    python C:\Users\Pravin\Documents\split75
    python C:\Users\Pravin\Documents\split75 C:\path\to\myscript.txt
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_ENGINE_CANDIDATES = [
    Path(r"C:\Users\Pravin\Documents\spec_engine_files_publish"),
    Path(r"C:\Users\Pravin\Documents\spec_engine_files"),
    ROOT.parent / "spec_engine_files_publish",
    ROOT.parent / "spec_engine_files",
]


def find_engine() -> Path:
    configured = os.environ.get("SPLIT75_ENGINE_HOME")
    candidates = ([Path(configured).expanduser()] if configured else []) + DEFAULT_ENGINE_CANDIDATES
    for candidate in candidates:
        if (candidate / "cinema.py").is_file() and (candidate / "pipeline" / "split75.py").is_file():
            return candidate.resolve()
    tried = "\n".join(f"  - {p}" for p in candidates)
    raise FileNotFoundError(
        "Could not locate the prepared AI Cinema Engine.\n"
        "Expected cinema.py and pipeline\\split75.py in one of:\n" + tried +
        "\nSet SPLIT75_ENGINE_HOME to the folder containing cinema.py."
    )


def find_script(value: str | None, engine: Path) -> Path:
    if value:
        supplied = Path(value).expanduser()
        candidates = [supplied] if supplied.is_absolute() else [Path.cwd() / supplied, ROOT / supplied, engine / supplied]
        for candidate in candidates:
            if candidate.is_file():
                return candidate.resolve()
        raise FileNotFoundError(f"Script file not found: {value}")

    preferred = [ROOT / "myscript.txt", engine / "myscript.txt",
                 ROOT / "myscript2.txt", engine / "myscript2.txt"]
    for candidate in preferred:
        if candidate.is_file():
            return candidate.resolve()

    candidates = []
    for folder in (ROOT, engine):
        candidates.extend(p for p in folder.glob("*.txt")
                          if p.name.lower() not in {"readme.txt", "requirements.txt"})
    candidates = sorted(set(p.resolve() for p in candidates), key=lambda p: p.stat().st_mtime, reverse=True)
    if len(candidates) == 1:
        return candidates[0]
    if candidates:
        listing = "\n".join(f"  - {p}" for p in candidates[:12])
        raise FileNotFoundError(
            "More than one script was found. Pass the intended script path after the folder command:\n" + listing
        )
    raise FileNotFoundError(
        "No .txt script found. Put myscript.txt in the split75 folder or pass a script path."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate a video with 75% original AI story art and 25% full-frame concept scenes.")
    parser.add_argument("script", nargs="?", help="Narration .txt file (auto-detected when omitted)")
    parser.add_argument("output", nargs="?", help="Output MP4 path (default: split75\\output_split75.mp4)")
    parser.add_argument("--steps", type=int, default=12, help="OpenVINO image steps (4-30; higher is slower)")
    parser.add_argument("--resolution", choices=("preview", "720p", "1080p"), default="720p")
    parser.add_argument("--device", choices=("CPU", "GPU"), default="CPU")
    parser.add_argument("--max-scenes", type=int, default=None, help="Optional short test; omit for the full script")
    args = parser.parse_args()

    if not 4 <= args.steps <= 30:
        parser.error("--steps must be between 4 and 30")

    try:
        engine = find_engine()
        script = find_script(args.script, engine)
    except FileNotFoundError as exc:
        print(f"[split75] SETUP ERROR: {exc}", file=sys.stderr)
        return 2

    output = Path(args.output).expanduser() if args.output else ROOT / "output_split75.mp4"
    if not output.is_absolute():
        output = (Path.cwd() / output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable, str(engine / "cinema.py"),
        str(script), str(output),
        "--style", "cinematic",
        "--look", "cinematic",
        "--renderer", "pillow",
        "--split75",
        "--split75-steps", str(args.steps),
        "--cinematic-res", args.resolution,
    ]
    if args.device == "GPU":
        command.extend(["--neural-device", "GPU"])
    if args.max_scenes:
        command.extend(["--max-scenes", str(args.max_scenes)])

    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    model_cache = engine / "models" / "huggingface"
    if model_cache.is_dir():
        env.setdefault("HF_HOME", str(model_cache))

    print(f"[split75] Engine : {engine}", flush=True)
    print(f"[split75] Script : {script}", flush=True)
    print(f"[split75] Output : {output}", flush=True)
    print(f"[split75] Model  : local Hugging Face/OpenVINO cache (offline)", flush=True)
    print(f"[split75] Mix    : 75% full-frame AI story art / 25% full-frame concept scenes", flush=True)
    print("[split75] Starting renderer...", flush=True)
    return subprocess.run(command, cwd=engine, env=env).returncode


if __name__ == "__main__":
    raise SystemExit(main())
