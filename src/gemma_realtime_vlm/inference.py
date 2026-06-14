from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass
from typing import Any

import cv2
import requests

from .config import OllamaConfig, PromptConfig


@dataclass(frozen=True)
class InferenceMetrics:
    latency_s: float
    thinking_preview: str
    raw_response: dict[str, Any]


class GemmaVisionClient:
    def __init__(self, ollama: OllamaConfig, prompt: PromptConfig) -> None:
        self.ollama = ollama
        self.prompt = prompt

    def analyze_frame(self, frame_bgr: object) -> tuple[dict[str, Any], InferenceMetrics]:
        payload = self._build_payload(frame_bgr)
        start_time = time.perf_counter()
        response = requests.post(
            f"{self.ollama.base_url.rstrip('/')}/api/chat",
            json=payload,
            timeout=self.ollama.timeout_s,
        )
        elapsed_s = time.perf_counter() - start_time
        response.raise_for_status()

        response_data = response.json()
        message = response_data.get("message", {})
        content = message.get("content", "")
        thinking = message.get("thinking", "")

        metrics = InferenceMetrics(
            latency_s=round(elapsed_s, 3),
            thinking_preview=thinking[:250],
            raw_response=response_data,
        )
        return _parse_model_json(content), metrics

    def _build_payload(self, frame_bgr: object) -> dict[str, Any]:
        return {
            "model": self.ollama.model,
            "stream": False,
            "format": "json",
            "think": self.ollama.think,
            "options": self.ollama.options,
            "messages": [
                {
                    "role": "system",
                    "content": self.prompt.system_prompt,
                },
                {
                    "role": "user",
                    "content": self.prompt.user_prompt,
                    "images": [_encode_frame(frame_bgr)],
                },
            ],
        }


def _encode_frame(frame_bgr: object) -> str:
    success, buffer = cv2.imencode(".jpg", frame_bgr)
    if not success:
        raise ValueError("Could not encode frame as JPEG")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


def _parse_model_json(content: str) -> dict[str, Any]:
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        parsed = {"is_alert": False, "detected": "", "conf": 0.0, "raw_content": content}

    if not isinstance(parsed, dict):
        parsed = {"is_alert": False, "detected": "", "conf": 0.0, "raw_content": content}

    parsed.setdefault("is_alert", False)
    parsed.setdefault("detected", "")
    parsed.setdefault("conf", 0.0)
    return parsed
