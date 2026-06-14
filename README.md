# Gemma Realtime VLM Detection

Realtime video understanding with Gemma vision models through Ollama. The demo samples frames from a webcam or video file, sends them to a Gemma VLM, parses a strict JSON response, and overlays alert/action text back onto the live OpenCV preview.

This repo is designed as a clean showcase project: small enough to read quickly, but structured like something you can extend for action recognition, object alerts, safety monitoring, or custom visual inspection workflows.

## Features

- Webcam or video-file input
- Ollama-backed Gemma vision inference
- JSON-only prompting for predictable downstream parsing
- Prompt presets for action, object, and weapon-alert demos
- Configurable frame sampling rate, output resolution, model options, and output video saving
- Lightweight package layout with a CLI entrypoint

## Project Structure

```text
.
├── video_inference.py              # Backward-compatible demo entrypoint
├── src/gemma_realtime_vlm/
│   ├── cli.py                      # Command-line interface
│   ├── config.py                   # Defaults, prompts, dataclasses
│   ├── inference.py                # Ollama/Gemma request + JSON parsing
│   ├── overlay.py                  # OpenCV drawing helpers
│   └── video.py                    # Capture loop and output writer
├── prompts/                        # Editable prompt examples
├── examples/                       # Place local demo videos here
├── output/                         # Generated annotated videos
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Requirements

- Python 3.10+
- Ollama running locally
- A Gemma vision model available in Ollama, for example `gemma4:e2b`
- A webcam or a local video file

Install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .
```

Pull your model if needed:

```powershell
ollama pull gemma4:e2b
```

## Quick Start

Run realtime inference from your webcam:

```powershell
python video_inference.py --source 0 --model gemma4:e2b
```

Run on a video file and save the annotated result:

```powershell
python video_inference.py --source examples/demo.mp4 --save-output --output output/demo_annotated.mp4
```

Use the weapon-alert preset:

```powershell
python video_inference.py --source 0 --prompt-preset weapon
```

Use a custom prompt file:

```powershell
python video_inference.py --source 0 --prompt-file prompts/action_detection.txt
```

After editable install, you can also run:

```powershell
gemma-vlm-demo --source 0
```

## Useful Options

```text
--source          Camera index or video path. Default: 0
--model           Ollama model name. Default: gemma4:e2b
--prompt-preset   action, object, or weapon
--prompt-file     Load prompt text from a file
--skip-rate       Analyze every N frames. Default: 30
--hold-frames     Keep alert banner visible for N frames. Default: 60
--native-size     Keep the original source resolution
--save-output     Save annotated video to disk
--no-display      Run without an OpenCV preview window
```

## Prompt Contract

Prompts are expected to make the model return this JSON shape:

```json
{"is_alert": true, "detected": "short summary", "conf": 0.0}
```

The app is intentionally prompt-driven. For example, the action preset always marks `is_alert` as true so every sampled frame produces a visible action summary. The object and weapon presets only raise an alert when the target is present.

## Notes

This is a realtime VLM classification and alert overlay demo, not a bounding-box object detector. If you need boxes, pair this with a detector such as YOLO and use Gemma for higher-level reasoning over cropped regions or selected frames.

Generated videos and large local media files are ignored by default so the repository stays lightweight.
