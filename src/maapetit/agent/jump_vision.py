"""Shared OpenCV jump-prompt detector for 《星布谷地》(Petit Planet).

Kept in a registration-free module so both 3D beacon navigation
(`navigation/beacon_nav.py`) and resident assist (`daily/exploration.py`)
share the exact same detection logic without re-running `@agent_action`.
"""
from __future__ import annotations

import cv2
import numpy as np

from maapetit.agent.img_types import Frame
from maapetit.agent.game_view import hud_roi, scale_bottom_anchored_roi


# Normalized 1280x720 ROI around the right-side yellow circular `[␣]` jump prompt.
# Keep a margin around the prompt so component checks can reject scene colors touching
# the search area's edges.
JUMP_PROMPT_ROI = (1140, 390, 140, 170)


def has_jump_prompt(
    frame: Frame, *, vertical_scale: float = 1.0, horizontal_scale: float = 1.0,
) -> bool:
    """Detect right-side bright yellow circular `[␣]` obstacle-jump prompt."""
    roi = scale_bottom_anchored_roi(JUMP_PROMPT_ROI, vertical_scale)
    rx, ry, rw, rh = hud_roi(roi, horizontal_scale)
    if frame.ndim != 3 or frame.shape[0] < ry + rh or frame.shape[1] < rx + rw:
        return False
    hsv = cv2.cvtColor(frame[ry : ry + rh, rx : rx + rw], cv2.COLOR_BGR2HSV)
    yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 32)
              & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 170)).astype(np.uint8)
    # Fill small holes from the keycap glyph and antialiasing, then look for the
    # compact yellow disk itself instead of treating any yellow-rich ROI as a prompt.
    kernel_w = max(3, round(5 * max(0.1, horizontal_scale)))
    kernel_h = max(3, round(5 * max(0.1, vertical_scale)))
    yellow = cv2.morphologyEx(
        yellow, cv2.MORPH_CLOSE, np.ones((kernel_h, kernel_w), dtype=np.uint8), iterations=1,
    )
    contours, _ = cv2.findContours(yellow, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    scale_x = max(0.1, horizontal_scale)
    scale_y = max(0.1, vertical_scale)
    for contour in contours:
        # Measure in reference-sized coordinates so the same physical prompt keeps
        # its bounds and circularity under independent horizontal/vertical squeezing.
        canonical = np.rint(
            contour.astype(np.float32) / np.array([[[scale_x, scale_y]]], dtype=np.float32)
        ).astype(np.int32)
        area = cv2.contourArea(canonical)
        if not 900 <= area <= 3300:
            continue
        x, y, width, height = cv2.boundingRect(canonical)
        canonical_rw = rw / scale_x
        canonical_rh = rh / scale_y
        if (
            x < 6 or y < 6
            or x + width > canonical_rw - 6
            or y + height > canonical_rh - 6
        ):
            continue
        center_x = x + width / 2
        center_y = y + height / 2
        if (
            not 0.20 * canonical_rw <= center_x <= 0.80 * canonical_rw
            or not 0.42 * canonical_rh <= center_y <= 0.85 * canonical_rh
        ):
            continue
        if not 34 <= width <= 72:
            continue
        if not 34 <= height <= 72:
            continue
        if min(width, height) / max(width, height) < 0.72:
            continue
        perimeter = cv2.arcLength(contour, True)
        circularity = 4.0 * np.pi * area / (perimeter * perimeter) if perimeter else 0.0
        if circularity >= 0.58 and area / (width * height) >= 0.48:
            return True
    return False
