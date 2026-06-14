from __future__ import annotations

from typing import Any

import cv2

from .config import AppConfig
from .inference import GemmaVisionClient, InferenceMetrics
from .overlay import draw_banner, draw_frame_status, draw_idle_status


WINDOW_NAME = "Gemma Realtime VLM Inference"


def run_video_inference(config: AppConfig) -> None:
    capture = _open_capture(config.video.source)
    client = GemmaVisionClient(config.ollama, config.prompt)

    frame_index = 0
    last_alert_data: dict[str, Any] = {"is_alert": False, "detected": "", "conf": 0.0}
    last_metrics = InferenceMetrics(latency_s=0.0, thinking_preview="", raw_response={})
    alert_hold_counter = 0
    writer = None

    try:
        while True:
            success, frame_bgr = capture.read()
            if not success:
                break

            frame_bgr = _resize_frame(frame_bgr, config.video.width, config.video.height)

            if config.video.save_output and writer is None:
                config.video.output_path.parent.mkdir(parents=True, exist_ok=True)
                fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(
                    str(config.video.output_path),
                    fourcc,
                    float(fps),
                    (frame_bgr.shape[1], frame_bgr.shape[0]),
                )

            if frame_index % max(config.video.skip_rate, 1) == 0:
                parsed, metrics = client.analyze_frame(frame_bgr)
                last_metrics = metrics
                if bool(parsed.get("is_alert", False)):
                    last_alert_data = parsed
                    alert_hold_counter = max(1, int(config.video.hold_frames))

            if alert_hold_counter > 0:
                draw_banner(frame_bgr, last_alert_data, last_metrics.latency_s)
                alert_hold_counter -= 1
            else:
                draw_idle_status(frame_bgr, last_metrics.latency_s)

            draw_frame_status(
                frame_bgr,
                frame_index=frame_index,
                skip_rate=config.video.skip_rate,
                model_name=config.ollama.model,
            )

            if config.video.display:
                cv2.imshow(WINDOW_NAME, frame_bgr)

            if config.video.save_output and writer is not None:
                writer.write(frame_bgr)

            if config.video.display:
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break

            frame_index += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if config.video.display:
            cv2.destroyAllWindows()


def _open_capture(source: str) -> cv2.VideoCapture:
    capture_source: int | str = int(source) if source.isdigit() else source
    capture = cv2.VideoCapture(capture_source)
    if not capture.isOpened():
        raise ValueError(f"Could not open video source: {source}")
    return capture


def _resize_frame(frame_bgr: object, width: int | None, height: int | None) -> object:
    if width is None or height is None:
        return frame_bgr
    return cv2.resize(frame_bgr, (width, height))
