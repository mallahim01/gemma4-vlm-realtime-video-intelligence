from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from .config import AppConfig, OllamaConfig, PROMPT_PRESETS, PromptConfig, VideoConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run realtime Gemma VLM inference on a webcam or video file."
    )
    parser.add_argument("--source", default="0", help="Camera index or video path. Default: 0")
    parser.add_argument("--model", default="gemma4:e2b", help="Ollama model name.")
    parser.add_argument("--ollama-url", default="http://localhost:11434", help="Ollama base URL.")
    parser.add_argument("--timeout", type=int, default=180, help="Model request timeout in seconds.")
    parser.add_argument("--think", action="store_true", help="Enable Ollama thinking output when supported.")
    parser.add_argument(
        "--prompt-preset",
        choices=sorted(PROMPT_PRESETS),
        default="action",
        help="Built-in prompt preset.",
    )
    parser.add_argument("--prompt", help="Inline prompt to send for each sampled frame.")
    parser.add_argument("--prompt-file", type=Path, help="Path to a text file prompt.")
    parser.add_argument("--system-prompt", help="Override the system prompt.")
    parser.add_argument("--skip-rate", type=int, default=30, help="Analyze every N frames.")
    parser.add_argument("--hold-frames", type=int, default=60, help="Frames to keep alert banner visible.")
    parser.add_argument("--width", type=int, default=1280, help="Output frame width.")
    parser.add_argument("--height", type=int, default=720, help="Output frame height.")
    parser.add_argument("--native-size", action="store_true", help="Keep source frame size.")
    parser.add_argument("--no-display", action="store_true", help="Run without an OpenCV preview window.")
    parser.add_argument("--save-output", action="store_true", help="Save annotated video.")
    parser.add_argument("--output", type=Path, default=Path("output/annotated.mp4"), help="Output video path.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Ollama temperature.")
    parser.add_argument("--top-p", type=float, default=0.9, help="Ollama top_p.")
    parser.add_argument("--num-predict", type=int, default=96, help="Maximum generated tokens.")
    parser.add_argument("--num-ctx", type=int, default=4096, help="Ollama context window.")
    return parser


def build_config(args: argparse.Namespace) -> AppConfig:
    prompt = _load_prompt(args)
    width = None if args.native_size else args.width
    height = None if args.native_size else args.height

    return AppConfig(
        ollama=OllamaConfig(
            model=args.model,
            base_url=args.ollama_url,
            timeout_s=args.timeout,
            think=args.think,
            options={
                "temperature": args.temperature,
                "top_p": args.top_p,
                "num_predict": args.num_predict,
                "num_ctx": args.num_ctx,
            },
        ),
        video=VideoConfig(
            source=args.source,
            skip_rate=args.skip_rate,
            hold_frames=args.hold_frames,
            width=width,
            height=height,
            display=not args.no_display,
            save_output=args.save_output,
            output_path=args.output,
        ),
        prompt=PromptConfig(
            user_prompt=prompt,
            system_prompt=args.system_prompt or PromptConfig().system_prompt,
        ),
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    config = build_config(args)

    try:
        from .video import run_video_inference

        run_video_inference(config)
    except KeyboardInterrupt:
        pass


def _load_prompt(args: argparse.Namespace) -> str:
    if args.prompt:
        return args.prompt
    if args.prompt_file:
        return args.prompt_file.read_text(encoding="utf-8").strip()
    return PROMPT_PRESETS[args.prompt_preset]
