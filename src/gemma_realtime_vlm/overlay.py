from __future__ import annotations

from typing import Any

import cv2


def draw_banner(frame_bgr: object, alert_data: dict[str, Any], latency_s: float) -> None:
    height, width = frame_bgr.shape[:2]
    banner_height = max(24, int(height * 0.06))
    cv2.rectangle(frame_bgr, (0, 0), (width, banner_height), (0, 0, 255), thickness=-1)

    font_scale = max(0.35, (height / 720) * 0.5)
    thickness = max(1, int(font_scale * 2))
    text = f"ALERT: {alert_data.get('detected', '')} | {latency_s:.2f}s"
    y = max(18, int(banner_height * 0.6))
    cv2.putText(
        frame_bgr,
        text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_idle_status(frame_bgr: object, latency_s: float) -> None:
    height = frame_bgr.shape[0]
    cv2.putText(
        frame_bgr,
        f"no alert | latency={latency_s:.2f}s",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.35, (height / 720) * 0.45),
        (0, 255, 0),
        max(1, int((height / 720) * 1.5)),
        cv2.LINE_AA,
    )


def draw_frame_status(frame_bgr: object, frame_index: int, skip_rate: int, model_name: str) -> None:
    height = frame_bgr.shape[0]
    font_scale = max(0.3, (height / 720) * 0.45)
    thickness = max(1, int(font_scale * 2))
    status_text = f"frame={frame_index}  skip_rate={skip_rate}  model={model_name}"
    y = height - max(10, int(16 * (height / 720)))
    cv2.putText(
        frame_bgr,
        status_text,
        (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )
