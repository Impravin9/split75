# Split75 — one-command local video launcher

This repository is the lightweight entry point for the local Split75 pipeline. It reuses the prepared engine and model cache in the sibling folder:

`C:\Users\Pravin\Documents\spec_engine_files_publish`

It does not copy multi-gigabyte model files into Git.

## Run

Open PowerShell and run:

```powershell
python C:\Users\Pravin\Documents\split75
```

The launcher auto-detects `myscript.txt` in this folder or in the engine folder and writes:

`C:\Users\Pravin\Documents\split75\output_split75.mp4`

If your script has another name:

```powershell
python C:\Users\Pravin\Documents\split75 C:\path\to\your_script.txt
```

Optional short test:

```powershell
python C:\Users\Pravin\Documents\split75 C:\path\to\your_script.txt --max-scenes 1 --steps 4 --resolution preview
```

Full render defaults: local OpenVINO Stable Diffusion on CPU, 12 steps, 720p output. The launcher sets Hugging Face offline mode so the pipeline cannot silently download another model. It reuses the model cache already stored by the engine.

## What 75/25 means

- Approximately 75% of scenes are independent, original, full-frame AI-generated story illustrations.
- Approximately 25% are full-frame explanatory concept scenes.
- The ratio is distributed across the video. There is no sidebar or split-screen inside each image.

## Reused engine requirements

- Python packages from `requirements-cinematic.txt` and `requirements-neural.txt`
- Local OpenVINO Stable Diffusion model snapshot under `models/huggingface`
- FFmpeg accessible to the engine

The launcher locates the engine and reuses its files; it does not reinstall packages or modify your Windows Python environment. If the engine folder is elsewhere, set `SPLIT75_ENGINE_HOME` to the directory containing `cinema.py`.

## Local verification

GitHub can store and update this launcher, but cannot directly inspect your local Windows folders. The first local run verifies that the existing Python environment, model snapshot and FFmpeg installation are visible to the same Python interpreter.
