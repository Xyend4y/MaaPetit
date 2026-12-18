"""Offline geometry checks for the resident and navigation jump-prompt detector."""
from __future__ import annotations

import cv2
import numpy as np

from maapetit.agent.game_view import DisplayProfile, require_game_frame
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
