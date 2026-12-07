"""Marked optional blocks shared by every prompt resource in the package."""

from __future__ import annotations

CAMERA_VISION_START = "<!-- camera-vision:start -->"
CAMERA_VISION_END = "<!-- camera-vision:end -->"


def apply_camera_vision(text: str, *, camera_vision: bool) -> str:
    """Retain or strip the camera-vision prompt block based on image support, always removing the
    delimiter markers."""

    start = text.find(CAMERA_VISION_START)
    end = text.find(CAMERA_VISION_END)
    if start < 0 or end < 0:
        return text
    if camera_vision:
        return (
            text.replace(CAMERA_VISION_START + "\n", "")
            .replace("\n" + CAMERA_VISION_END, "")
            .replace(CAMERA_VISION_END, "")
        )
    tail = end + len(CAMERA_VISION_END)
    return (text[:start].rstrip("\n") + "\n\n" + text[tail:].lstrip("\n")).strip()


__all__ = ["CAMERA_VISION_END", "CAMERA_VISION_START", "apply_camera_vision"]
