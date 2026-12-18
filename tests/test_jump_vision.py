"""Offline geometry checks for the resident and navigation jump-prompt detector."""
from __future__ import annotations

import cv2
import numpy as np

from maapetit.agent.game_view import DisplayProfile, hud_x, require_game_frame
from maapetit.agent.jump_vision import has_jump_prompt


YELLOW = (51, 191, 242)
SCENE = (46, 92, 117)


def _frame() -> np.ndarray:
    return np.full((720, 1280, 3), SCENE, dtype=np.uint8)


def _add_prompt(frame: np.ndarray) -> None:
    cv2.circle(frame, (1220, 502), 27, YELLOW, -1, lineType=cv2.LINE_AA)
    # A dark keycap and light space glyph mimic the prompt's internal detail.
    cv2.rectangle(frame, (1208, 490), (1232, 514), (32, 32, 32), -1)
    cv2.line(frame, (1212, 507), (1228, 507), (235, 235, 235), 2)


def _yellow_scene_with_old_ratio(target_ratio: float) -> np.ndarray:
    """Build a non-edge, notched yellow scene in the former ratio-only ROI."""
    frame = _frame()
    x0, y0, width, height = 1170, 420, 100, 110
    mask = np.zeros((height, width), dtype=np.uint8)
    # A broad, asymmetric block remains far from the ROI edges and has no prompt-like
    # compact circular component. Remove a notch, then tune its area to the target.
    block_width = 78
    left, top = 11, 10
    notch_area = 30 * 11
    block_height = round((width * height * target_ratio + notch_area) / block_width)
    mask[top:top + block_height, left:left + block_width] = 1
    mask[top + block_height // 3:top + block_height // 3 + 11, left:left + 30] = 0
    actual_ratio = float(mask.mean())
    if abs(actual_ratio - target_ratio) > 0.025:
        raise AssertionError(f"scene ratio {actual_ratio:.3f} misses target {target_ratio:.2f}")
    frame[y0:y0 + height, x0:x0 + width][mask.astype(bool)] = YELLOW
    return frame


def test_detects_round_prompt_in_16x9_and_normalized_16x10() -> None:
    frame = _frame()
    _add_prompt(frame)
    assert has_jump_prompt(frame)

    capture = cv2.warpAffine(
        frame, np.float32([[2, 0, 0], [0, 2, 160]]), (2560, 1600),
        borderMode=cv2.BORDER_REPLICATE,
    )
    viewport = require_game_frame(capture, DisplayProfile.FULLSCREEN)
    normalized = viewport.normalize(capture)
    assert normalized.shape[:2] == (720, 1280)
    assert has_jump_prompt(normalized, vertical_scale=viewport.vertical_scale)


def test_rejects_solid_yellow_wall_touching_roi_edges() -> None:
    frame = _frame()
    frame[390:560, 1150:1290] = YELLOW
    assert not has_jump_prompt(frame)


def test_rejects_irregular_yellow_scenes_that_old_ratio_logic_accepted() -> None:
    for target_ratio in (0.29, 0.47, 0.58):
        frame = _yellow_scene_with_old_ratio(target_ratio)
        roi = frame[420:530, 1170:1270]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        yellow = ((hsv[:, :, 0] >= 18) & (hsv[:, :, 0] <= 32)
                  & (hsv[:, :, 1] >= 130) & (hsv[:, :, 2] >= 170))
        old_ratio = float(np.mean(yellow))
        old_logic = 0.15 <= old_ratio <= 0.72
        assert old_logic
        assert not has_jump_prompt(frame)


def test_detects_prompt_radius_boundaries_and_scaled_prompts() -> None:
    for radius in (19, 30):
        frame = _frame()
        cv2.circle(frame, (1220, 502), radius, YELLOW, -1, lineType=cv2.LINE_AA)
        cv2.rectangle(frame, (1212, 494), (1228, 510), (32, 32, 32), -1)
        assert has_jump_prompt(frame), f"radius {radius} at 1x"

        for scale_x, scale_y in ((0.7, 1.0), (1.0, 0.7), (0.67, 1.0), (1.0, 0.67)):
            center_x = hud_x(1220, scale_x)
            center_y = round(720 + (502 - 720) * scale_y)
            scaled = cv2.warpAffine(
                frame,
                np.float32([[scale_x, 0, center_x - 1220 * scale_x],
                            [0, scale_y, center_y - 502 * scale_y]]),
                (1280, 720), borderMode=cv2.BORDER_REPLICATE,
            )
            assert has_jump_prompt(
                scaled, horizontal_scale=scale_x, vertical_scale=scale_y,
            ), f"radius {radius} at {scale_x}x/{scale_y}y"


def test_prompt_connected_to_solid_yellow_background_is_rejected() -> None:
    frame = _frame()
    frame[390:560, 1140:1280] = YELLOW
    _add_prompt(frame)
    # A prompt connected to the scene becomes one oversized component. This is a known
    # limitation until a reliable ring/keycap cue is available from real captures.
    assert not has_jump_prompt(frame)


def test_rejects_textured_yellow_grass_and_flower_clusters() -> None:
    grass = _frame()
    grass[390:560, 1150:1290] = YELLOW
    for y in range(394, 560, 9):
        cv2.line(grass, (1150, y), (1289, y + 4), SCENE, 2)
    assert not has_jump_prompt(grass)

    flowers = _frame()
    for y in range(397, 558, 17):
        for x in range(1156 + (y % 3) * 5, 1287, 17):
            cv2.circle(flowers, (x, y), 4, YELLOW, -1)
    assert not has_jump_prompt(flowers)
