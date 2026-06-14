from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


DEFAULT_MODEL_NAME = "gemma4:e2b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"

SYSTEM_PROMPT = (
    "You are a strict video frame analyzer. "
    "Return only valid JSON using the exact schema. "
    "Keep the response shortest."
)

ACTION_DETECTION_PROMPT = (
    "Inspect the provided image(s) and respond only with JSON. "
    "Identify what the person is doing in the image(s). "
    "Use this exact schema: {\"is_alert\": true/false, \"detected\": \"short summary\", \"conf\": 0.0}. "
    "Always set is_alert to true. "
    "Return a short summary of the person's action in the detected field."
)

OBJECT_ALERT_PROMPT = (
    "Inspect this video frame and respond only with JSON. "
    "Detect whether there is any target object in the frame. "
    "Use this exact schema: {\"is_alert\": true/false, \"detected\": \"short summary\", \"conf\": 0.0}. "
    "If no target object is present, set is_alert to false, detected to an empty string, and conf to 0.0. "
    "If a target object is present, set is_alert to true and summarize it briefly."
)

WEAPON_ALERT_PROMPT = (
    "Inspect this video frame and respond only with JSON. "
    "Detect whether there is any gun object in the frame. "
    "Use this exact schema: {\"is_alert\": true/false, \"detected\": \"short summary\", \"conf\": 0.0}. "
    "If no gun is present, set is_alert to false, detected to an empty string, and conf to 0.0. "
    "If a gun is present, set is_alert to true and summarize it briefly."
)

PROMPT_PRESETS = {
    "action": ACTION_DETECTION_PROMPT,
    "object": OBJECT_ALERT_PROMPT,
    "weapon": WEAPON_ALERT_PROMPT,
}


@dataclass(frozen=True)
class OllamaConfig:
    model: str = DEFAULT_MODEL_NAME
    base_url: str = DEFAULT_OLLAMA_BASE_URL
    timeout_s: int = 180
    think: bool = False
    options: dict[str, float | int] = field(
        default_factory=lambda: {
            "temperature": 0.0,
            "top_p": 0.9,
            "num_predict": 96,
            "num_ctx": 4096,
        }
    )


@dataclass(frozen=True)
class VideoConfig:
    source: str = "0"
    skip_rate: int = 30
    hold_frames: int = 60
    width: int | None = 1280
    height: int | None = 720
    display: bool = True
    save_output: bool = False
    output_path: Path = Path("output/annotated.mp4")


@dataclass(frozen=True)
class PromptConfig:
    user_prompt: str = ACTION_DETECTION_PROMPT
    system_prompt: str = SYSTEM_PROMPT


@dataclass(frozen=True)
class AppConfig:
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    prompt: PromptConfig = field(default_factory=PromptConfig)
