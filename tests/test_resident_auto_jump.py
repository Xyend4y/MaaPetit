"""Offline regression coverage for the resident auto-jump chat-box latch.

Without a latch, `run_assist` re-presses Space on every ~0.55s cooldown tick for as long as
the right-side yellow jump prompt stays visible, even when the player has opened the chat box
and the prompt never actually causes a jump (the character isn't moving). This spams Space into
the chat input. The fix presses once per continuously-visible prompt, and only re-arms when the
prompt clears for 2 *consecutive, uninterrupted* evaluations or the side scenery actually scrolls
for 2 consecutive sampling windows spaced >=0.3s apart; any interruption (unfocused, minimized,
stopped, dialogue-guarded, a skipped capture, or a blocking feature like rhythm/footprints)
resets both counters rather than letting pre/post-interruption evaluations combine, and an
"unknown" motion sample (e.g. every sampled strip facing open water) is treated as calm, not as
motion. Given the current `AUTO_JUMP_MOTION_STRIPS` sampling region and the synthetic frames used
below, a one-off chat-panel open/fade-in inside that region, or changes confined to the
jump-prompt ROI/center/bottom HUD, register as at most 1 motion sample, never 2 consecutive ones.
"""
from __future__ import annotations

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from maapetit.agent.daily import exploration as exp_mod
from maapetit.agent.game_keys import GameKeys
from maapetit.agent.jump_vision import JUMP_PROMPT_ROI
from maapetit.agent.navigation import beacon_nav

SPACE = 32

# Fake-clock epoch: must be > the 0.55s dialogue-seen guard so a start at t=0 doesn't look like
# "a dialogue bubble just closed 0 seconds ago". The old "4 seconds -> 7 presses" framing from an
# earlier draft of this suite was an artifact of starting the fake clock at 0.0; it was never a
# real-game number and must not be cited as one.
START = 10.0

_STRIPS = exp_mod.AUTO_JUMP_MOTION_STRIPS


def _flat_frame(color: tuple[int, int, int] = (60, 60, 60)) -> np.ndarray:
    return np.full((720, 1280, 3), color, dtype=np.uint8)


def _strip_frame(step: int) -> np.ndarray:
    """Flat frame with both motion-sampling strips set to a step-specific shade.

    Successive distinct `step` values differ enough (mean abs diff well over the 2.2 threshold)
    to register as motion; the same `step` repeated produces identical frames (no motion).
    """
    frame = _flat_frame()
    shade = min(255, 60 + 50 * step)
    for row, col in _STRIPS:
        frame[row, col] = (shade, shade, shade)
    return frame


def _inside_strip_patch_variant_frame(step: int) -> np.ndarray:
    """Like `_inside_strip_patch_frame` but with a monotonically shifting shade per `step`, so
    consecutive distinct samples never coincidentally match each other (unlike a simple on/off
    toggle, whose period can alias against the ~0.3s sampling interval and compare equal)."""
    frame = _flat_frame()
    row, col = _STRIPS[0]
    shade = min(255, 60 + 50 * step)
    frame[row, col][:100, :100] = (shade, shade, shade)
    return frame


def _inside_strip_patch_frame(active: bool) -> np.ndarray:
    """Frame with a patch inside the left motion strip, toggled on/off once.

    The patch is 100x100 inside the 280x390 left strip of AUTO_JUMP_MOTION_STRIPS: averaged
    against the untouched right strip (scene_motion's score is the mean across both), that's
    ~6.41, comfortably over AUTO_JUMP_MOTION_THRESHOLD (2.2). An earlier 40x60 patch here
    averaged only ~1.54 -- *below* threshold -- so flipping it never actually produced a
    qualifying motion sample, and the "single sample doesn't re-arm" case it was meant to
    cover went untested.
    """
    frame = _flat_frame()
    if active:
        row, col = _STRIPS[0]
        frame[row, col][:100, :100] = (200, 200, 200)
    return frame


def _center_bottom_flicker_frame(variant: int) -> np.ndarray:
    """Base frame with only a center/bottom patch (stand-in for chat/input UI) changed.

    The patch sits at x=500..800 (inside the 450..830 gap between the two motion strips) and
    y=640..720 (below both strips' y<520 band), so it never overlaps the sampled regions.
    """
    frame = _flat_frame()
    frame[640:720, 500:800] = (200, 200, 200) if variant % 2 == 0 else (90, 40, 220)
    return frame


_OCEAN_BGR = (200, 120, 20)  # hue~103/sat~229/val~200: inside beacon_nav._ocean_mask's window.
_OCEAN_BGR_ALT = (230, 140, 30)  # still ocean; mean channel diff from _OCEAN_BGR is ~20.
_OCEAN_BGR_ALT2 = (180, 110, 15)  # still ocean; distinct again from _OCEAN_BGR_ALT.


def _all_sea_strip_frame(color: tuple[int, int, int] = _OCEAN_BGR) -> np.ndarray:
    """Non-ocean flat frame with both auto-jump motion-sampling strips filled with an ocean
    color (stand-in for a camera angle facing open water with wave shimmer)."""
    frame = _flat_frame()
    for row, col in _STRIPS:
        frame[row, col] = color
    return frame


def _legacy_default_scene_motion(prev: np.ndarray, curr: np.ndarray) -> float:
    """Independent reference implementation of beacon_nav's pre-refactor default-strip
    scene_motion formula (used to prove backward compatibility without self-comparison)."""
    scores: list[float] = []
    for row, col in beacon_nav._DEFAULT_MOTION_STRIPS:
        p_crop, c_crop = prev[row, col], curr[row, col]
        diff = cv2.absdiff(p_crop, c_crop).mean(axis=2)
        non_ocean = ~beacon_nav._ocean_mask(c_crop)
        if int(np.count_nonzero(non_ocean)) >= 3000:
            scores.append(float(np.mean(diff[non_ocean])))
        else:
            scores.append(float(np.mean(diff)))
    return float(sum(scores) / len(scores)) if scores else 99.0


def _jump_roi_flicker_frame(variant: int) -> np.ndarray:
    """Base frame with only the jump-prompt ROI itself animating (outside both motion strips)."""
    frame = _flat_frame()
    x, y, w, h = JUMP_PROMPT_ROI
    frame[y : y + h, x : x + w] = (210, 190, 40) if variant % 2 == 0 else (40, 190, 210)
    return frame


def _make_exp() -> exp_mod.Exploration:
    with patch.object(exp_mod.Runtime, "__init__", return_value=None):
        exp = exp_mod.Exploration(None)
    exp.context = SimpleNamespace(tasker=SimpleNamespace(stopping=False))
    exp.controller = Mock()
    exp.controller.post_click_key.return_value.wait.return_value.succeeded = True
    exp.game_keys = GameKeys()
    exp.frame_viewport = None
    exp._detector = SimpleNamespace(ready=True, detect=lambda *a, **kw: None)
    exp._feature_enabled = lambda name, _default: name == "MaaPetit_Assist_AutoJump"
    exp._choice_mode = lambda: "first"
    exp._choice_blacklist_config = lambda: (True, (), ())
    exp.log = Mock()
    return exp


def _run_case(
    exp,
    *,
    prompt_fn,
    frame_fn,
    duration: float = 4.0,
    foreground_fn=None,
    minimized_fn=None,
    capture_requires_foreground: bool = False,
    detect_fn=None,
    stopped_fn=None,
    click_mouse_fn=None,
) -> None:
    """Drive `run_assist` on a fake clock for `duration` simulated seconds past `START`.

    `prompt_fn(t)`/`frame_fn(t)`/`foreground_fn(t)`/`minimized_fn(t)`/`detect_fn(t)` are sampled
    on the fake monotonic clock `t`, which only advances inside `_assist_pause` (the loop's
    idle-wait path) — mirroring how `tests/test_resident_sprint.py` drives the same loop without
    real sleeps.

    `stopped_fn(t, nth_access_at_t)`, if given, backs `self.stopped`. `nth_access_at_t` counts
    accesses to `self.stopped` since `t` last changed (1 for the first access this tick, 2 for
    the next, ...): with only auto_jump enabled, a tick where auto_jump is actually due reads
    `self.stopped` twice at the same `t` (the loop's own `while not self.stopped` check, then
    again inside the auto_jump guard), while an idle tick reads it only once -- so
    `nth_access_at_t >= 2` identifies "we're past the loop's own check and now evaluating
    auto_jump itself" regardless of exact scheduler timing.
    """
    clock = Mock()
    state = {"t": START}
    clock.monotonic.side_effect = lambda: state["t"]

    def wait(seconds: float) -> bool:
        state["t"] += seconds
        return state["t"] < START + duration

    exp._assist_pause = wait
    exp._capture_assist = Mock(side_effect=lambda: frame_fn(state["t"]))

    fg_fn = foreground_fn or (lambda _t: True)
    min_fn = minimized_fn or (lambda _t: False)
    exp._foreground_input = lambda: SimpleNamespace(
        capture_requires_foreground=capture_requires_foreground,
        window_alive=lambda: True,
        minimized=lambda: min_fn(state["t"]),
        foreground=lambda: fg_fn(state["t"]),
        click_mouse=lambda code, seconds=0.04: (
            click_mouse_fn(code, seconds) if click_mouse_fn is not None else True
        ),
        release=lambda: None,
    )

    def fake_has_jump_prompt(frame, **kwargs) -> bool:
        return prompt_fn(state["t"])

    if detect_fn is not None:
        exp._detector.detect = Mock(side_effect=lambda *a, **kw: detect_fn(state["t"]))

    if stopped_fn is not None:
        access_state = {"t": None, "n": 0}

        class _StoppingTasker:
            @property
            def stopping(self_) -> bool:
                if access_state["t"] != state["t"]:
                    access_state["t"] = state["t"]
                    access_state["n"] = 0
                access_state["n"] += 1
                return stopped_fn(state["t"], access_state["n"])

        exp.context = SimpleNamespace(tasker=_StoppingTasker())

    with (
        patch.object(exp_mod, "active_session", return_value=None),
        patch.object(exp_mod, "wall_time", clock),
        patch("maapetit.agent.jump_vision.has_jump_prompt", side_effect=fake_has_jump_prompt),
    ):
        exp.run_assist()


class TestResidentAutoJumpLatch(unittest.TestCase):
    def test_persistent_prompt_static_scene_presses_once(self) -> None:
        static = _flat_frame()
        exp = _make_exp()
        _run_case(exp, prompt_fn=lambda t: True, frame_fn=lambda t: static)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)
        exp.controller.post_click_key.assert_called_with(SPACE)

    def test_prompt_missing_two_ticks_then_reappears_presses_again(self) -> None:
        exp = _make_exp()
        static = _flat_frame()

        def prompt_fn(t: float) -> bool:
            elapsed = t - START
            if elapsed < 1.0:
                return True
            if elapsed < 2.0:
                return False
            return True

        _run_case(exp, prompt_fn=prompt_fn, frame_fn=lambda t: static)
        self.assertEqual(exp.controller.post_click_key.call_count, 2)

    def test_single_miss_then_true_still_one_press(self) -> None:
        """A single False evaluation (detector flicker) must not clear the latch by itself."""
        exp = _make_exp()
        static = _flat_frame()
        calls = {"n": 0}

        def prompt_fn(t: float) -> bool:
            calls["n"] += 1
            # 1st evaluation: True (initial press). 2nd evaluation (post-press): a lone miss.
            # 3rd onward: True again. Only 2 *consecutive* misses are allowed to clear the latch.
            return calls["n"] != 2

        _run_case(exp, prompt_fn=prompt_fn, frame_fn=lambda t: static, duration=2.0)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_two_consecutive_motion_samples_rearm(self) -> None:
        """Both left and right motion strips changing continuously re-arm on two >=2.2 samples
        spaced >=0.3s apart (2 presses total) -- contrast with the one-off panel-open case."""
        exp = _make_exp()
        static = _flat_frame()

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return static
            step = int((elapsed - 0.5) // 0.3) + 1
            return _strip_frame(step)

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.2)
        self.assertEqual(exp.controller.post_click_key.call_count, 2)

    def test_single_motion_sample_does_not_rearm(self) -> None:
        """One motion sample followed by a steady (unchanging) frame must not re-arm."""
        exp = _make_exp()
        static = _flat_frame()
        moved_once = _strip_frame(1)

        def frame_fn(t: float) -> np.ndarray:
            return moved_once if (t - START) >= 0.5 else static

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.2)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_center_bottom_flicker_only_does_not_rearm(self) -> None:
        """Continuous center/bottom (chat/input) changes outside both strips never register."""
        exp = _make_exp()
        calls = {"n": 0}

        def frame_fn(t: float) -> np.ndarray:
            calls["n"] += 1
            return _center_bottom_flicker_frame(calls["n"])

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_jump_prompt_roi_flicker_only_does_not_rearm(self) -> None:
        """Animation confined to the jump-prompt ROI itself never registers as scene motion."""
        exp = _make_exp()
        calls = {"n": 0}

        def frame_fn(t: float) -> np.ndarray:
            calls["n"] += 1
            return _jump_roi_flicker_frame(calls["n"])

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_foreground_lost_then_regained_still_one_press(self) -> None:
        """Losing foreground (and thus capture) for a while must not cost an extra press on return."""
        exp = _make_exp()
        static = _flat_frame()

        def foreground_fn(t: float) -> bool:
            elapsed = t - START
            return not (0.5 <= elapsed < 1.5)

        _run_case(
            exp,
            prompt_fn=lambda t: True,
            frame_fn=lambda t: static,
            foreground_fn=foreground_fn,
            duration=2.5,
        )
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_capture_failure_then_recovery_still_one_press(self) -> None:
        """A stretch of failed captures (`_capture_assist` -> None) must not cost an extra press."""
        exp = _make_exp()
        static = _flat_frame()

        def frame_fn(t: float) -> np.ndarray | None:
            elapsed = t - START
            return None if 0.5 <= elapsed < 1.5 else static

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=2.5)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_minimized_then_restored_still_one_press(self) -> None:
        """Minimizing the window for a while must not cost an extra press once restored."""
        exp = _make_exp()
        static = _flat_frame()

        def minimized_fn(t: float) -> bool:
            elapsed = t - START
            return 0.5 <= elapsed < 1.5

        _run_case(
            exp,
            prompt_fn=lambda t: True,
            frame_fn=lambda t: static,
            minimized_fn=minimized_fn,
            duration=2.5,
        )
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_no_prompt_never_presses(self) -> None:
        exp = _make_exp()
        static = _flat_frame()
        _run_case(exp, prompt_fn=lambda t: False, frame_fn=lambda t: static)
        exp.controller.post_click_key.assert_not_called()

    def test_mouse_jump_binding_latches_persistent_prompt(self) -> None:
        """A mouse jump binding uses adapter.click_mouse instead of post_click_key and obeys
        the same one-press latch."""
        exp = _make_exp()
        exp.game_keys = GameKeys(values={"jump": "MouseLeft"})
        static = _flat_frame()
        clicks: list[tuple[int, float]] = []

        def click_mouse_fn(code: int, seconds: float) -> bool:
            clicks.append((code, seconds))
            return True

        _run_case(
            exp,
            prompt_fn=lambda t: True,
            frame_fn=lambda t: static,
            click_mouse_fn=click_mouse_fn,
        )
        exp.controller.post_click_key.assert_not_called()
        self.assertEqual(clicks, [(0, 0.04)])

    def test_retries_after_a_failed_press(self) -> None:
        """A failed key send must not latch; the next tick retries until it succeeds."""
        exp = _make_exp()
        static = _flat_frame()
        outcomes = iter([False, True])
        wait_mock = Mock()
        wait_mock.succeeded = False

        def post_click_key(_code):
            wait_mock.succeeded = next(outcomes, True)
            return SimpleNamespace(wait=lambda: wait_mock)

        exp.controller.post_click_key = Mock(side_effect=post_click_key)
        _run_case(exp, prompt_fn=lambda t: True, frame_fn=lambda t: static, duration=0.5)
        self.assertEqual(exp.controller.post_click_key.call_count, 2)

    def test_dialogue_guard_resets_motion_baseline_and_preserves_latch(self) -> None:
        """A waiting dialogue bubble guards auto_jump off via `dialogue_active_now` /
        `last_dialogue_seen_at`, and the guard's `_reset_jump_motion_baseline()` must drop a
        pre-guard anchor/streak: a fresh post-guard frame that differs from the pre-guard one
        for the first time must re-anchor instead of completing a stale 2-sample motion streak."""
        exp = _make_exp()
        exp._feature_enabled = lambda name, _default: name in (
            "MaaPetit_Assist_AutoJump",
            "MaaPetit_Assist_Dialogue",
        )
        a = _flat_frame()
        b = _strip_frame(1)
        c = _strip_frame(2)
        state = {"prompt_calls": 0, "pending_guard": False, "guard_fired": False}

        def prompt_fn(_t: float) -> bool:
            state["prompt_calls"] += 1
            if state["prompt_calls"] == 2:
                # Call 2 is the first post-press sample: frame a -> b gives streak=1. Arm the
                # dialogue bubble for the next tick so the guard clears that streak/anchor.
                state["pending_guard"] = True
            return True

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return a
            if elapsed < 1.15:
                return b
            return c

        def detect_fn(_t: float):
            if state["pending_guard"] and not state["guard_fired"]:
                state["pending_guard"] = False
                state["guard_fired"] = True
                return SimpleNamespace(kind="waiting")
            return None

        _run_case(
            exp,
            prompt_fn=prompt_fn,
            frame_fn=frame_fn,
            detect_fn=detect_fn,
            duration=1.3,
        )
        self.assertTrue(state["guard_fired"])
        self.assertGreaterEqual(state["prompt_calls"], 3)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_stopped_mid_tick_resets_baseline_without_press(self) -> None:
        """`self.stopped` flipping true *within* a tick (after the loop's own `while not
        self.stopped` check already passed) must reset the baseline (not just skip the press):
        a pre-stop streak=1 must not combine with a post-stop changing frame to unlock."""
        exp = _make_exp()
        flat = _flat_frame()
        b = _strip_frame(1)
        c = _strip_frame(2)
        state = {"triggered": False}

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return flat
            if elapsed < 0.65:
                return b
            return c

        def stopped_fn(t: float, nth_access: int) -> bool:
            elapsed = t - START
            # First access is the loop's own guard (False); second access is auto_jump's guard
            # inside the same tick -> report stopped once, without stopping the loop next tick.
            if 0.6 <= elapsed < 0.7 and nth_access == 2:
                state["triggered"] = True
                return True
            return False

        _run_case(
            exp,
            prompt_fn=lambda t: True,
            frame_fn=frame_fn,
            stopped_fn=stopped_fn,
            duration=1.0,
        )
        self.assertTrue(state["triggered"])
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_stale_motion_baseline_cleared_by_idle_defocus(self) -> None:
        """A brief foreground loss on an *idle* tick (no feature due, so the old skip-capture
        reset never ran) must still clear the baseline. Otherwise the pre-defocus anchor would
        pair with a later changed frame and count as 2 fresh consecutive motion samples."""
        exp = _make_exp()
        flat = _flat_frame()
        b = _strip_frame(1)
        c = _strip_frame(2)

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return flat
            if elapsed < 0.8:
                return b
            return c

        def foreground_fn(t: float) -> bool:
            elapsed = t - START
            # The only idle tick before the cooldown expires is ~0.12s; a due tick at 0.6s+ is
            # covered by the regular skip-capture path, so this specifically hits the idle clear.
            return not (0.10 <= elapsed < 0.20)

        _run_case(
            exp,
            prompt_fn=lambda t: True,
            frame_fn=frame_fn,
            foreground_fn=foreground_fn,
            duration=1.0,
        )
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_stale_motion_baseline_cleared_by_rhythm_continue(self) -> None:
        """The rhythm session path skips auto_jump's evaluation via `continue` for the whole
        minigame and must drop the pre-session anchor/streak: a streak=1 collected before the
        block must not pair with the first post-session frame to re-arm."""
        exp = _make_exp()
        exp._feature_enabled = lambda name, _default: name in (
            "MaaPetit_Assist_AutoJump",
            "MaaPetit_Assist_Rhythm",
        )
        flat = _flat_frame()
        b = _strip_frame(1)
        c = _strip_frame(2)
        state = {"sessions": 0}

        class _FakeRhythmVision:
            def __init__(self, **_kwargs) -> None:
                self.ready = True

            def detect_banner(self, _frame):
                return (
                    SimpleNamespace(phase="round")
                    if exp_mod.wall_time.monotonic() - START >= 0.6
                    else None
                )

        def _fake_session(*_args, sleep_fn, **_kwargs):
            state["sessions"] += 1
            sleep_fn(0.8)
            return SimpleNamespace(rounds=0, notes_played=0, outcome="completed", avg_bar_sec=0.0)

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return flat
            if elapsed < 0.6:
                return b
            return c

        with (
            patch("maapetit.agent.rhythm_vision.RhythmVision", _FakeRhythmVision),
            patch("maapetit.agent.rhythm_vision.run_rhythm_session", side_effect=_fake_session),
        ):
            _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=2.2)
        self.assertEqual(state["sessions"], 1)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def test_stale_motion_baseline_cleared_by_footprints_continue(self) -> None:
        """The footprints claim path skips auto_jump's evaluation via `continue` after a
        blocking claim run and must drop the pre-claim anchor/streak, not only the later
        feature checks."""
        exp = _make_exp()
        exp._feature_enabled = lambda name, _default: name in (
            "MaaPetit_Assist_AutoJump",
            "MaaPetit_Assist_Footprints",
        )
        exp._load_tool_tab_template = lambda: None
        exp._is_tab_hud_visible = lambda _frame: False
        exp.find_text = lambda *a, **k: "足迹手册"
        flat = _flat_frame()
        b = _strip_frame(1)
        c = _strip_frame(2)
        state = {"claims": 0}

        class _FakeCollectionVision:
            def __init__(self, **_kwargs) -> None:
                self.ready = True
                self.badge_template = object()

            def scan_gift_badges(self, _frame):
                return [(1, 1)]

            def has_footprints_cue(self, _frame, **_kwargs) -> bool:
                return exp_mod.wall_time.monotonic() - START >= 0.6

            def header_signature(self, _frame, _roi):
                return None

            def sig_changed(self, _prev, _curr) -> bool:
                return True

        def _fake_claim(*_args, sleep_fn, **_kwargs):
            state["claims"] += 1
            sleep_fn(0.8)
            return (1, 0)

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.6:
                return flat
            if elapsed < 1.4:
                return b
            return c

        with (
            patch("maapetit.agent.claim_assist.CollectionAssistVision", _FakeCollectionVision),
            patch("maapetit.agent.claim_assist.claim_footprints_current_page", side_effect=_fake_claim),
        ):
            _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=2.5)
        self.assertEqual(state["claims"], 1)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)

    def _assert_missing_streak_reset_across_interruption(self, kind: str) -> None:
        exp = _make_exp()
        if kind == "dialogue_guard":
            exp._feature_enabled = lambda name, _default: name in (
                "MaaPetit_Assist_AutoJump",
                "MaaPetit_Assist_Dialogue",
            )
        static = _flat_frame()
        state = {"prompt_calls": 0, "pending": False, "fired": False}

        def prompt_fn(_t: float) -> bool:
            state["prompt_calls"] += 1
            n = state["prompt_calls"]
            if n == 2:
                state["pending"] = True
            # Calls: 1 True(press) -> 2 False(miss#1, pre) -> [interruption] -> 3 False(miss#1,
            # post: must NOT combine with #2) -> 4 True(must stay latched) -> 5,6 False,False
            # (2 consecutive post-recovery misses -> unlock) -> 7+ True(press again).
            return n not in (2, 3, 5, 6)

        def consume_trigger() -> bool:
            if state["pending"] and not state["fired"]:
                state["pending"] = False
                state["fired"] = True
                return True
            return False

        def frame_fn(_t: float) -> np.ndarray | None:
            if kind == "capture_failure" and consume_trigger():
                return None
            return static

        def foreground_fn(_t: float) -> bool:
            if kind == "foreground" and consume_trigger():
                return False
            return True

        def minimized_fn(_t: float) -> bool:
            if kind == "minimized" and consume_trigger():
                return True
            return False

        def detect_fn(_t: float):
            if kind == "dialogue_guard" and consume_trigger():
                return SimpleNamespace(kind="waiting")
            return None

        _run_case(
            exp,
            prompt_fn=prompt_fn,
            frame_fn=frame_fn,
            foreground_fn=foreground_fn if kind == "foreground" else None,
            minimized_fn=minimized_fn if kind == "minimized" else None,
            detect_fn=detect_fn if kind == "dialogue_guard" else None,
            duration=2.0,
        )
        self.assertTrue(state["fired"], kind)
        self.assertGreaterEqual(state["prompt_calls"], 7, kind)
        self.assertEqual(exp.controller.post_click_key.call_count, 2, kind)

    def test_missing_streak_not_accumulated_across_interruption(self) -> None:
        """One miss before an interruption + one miss after it must not combine into "2
        consecutive misses"; a later pair of uninterrupted misses must still unlock. Covers
        foreground loss, minimize, capture failure, and dialogue guard."""
        for kind in ("foreground", "minimized", "capture_failure", "dialogue_guard"):
            with self.subTest(kind=kind):
                self._assert_missing_streak_reset_across_interruption(kind)

    def test_chat_panel_single_open_inside_strip_does_not_rearm(self) -> None:
        """A one-off panel open/fade-in inside the strip that then holds steady must not re-arm.
        Also proves the synthetic transition genuinely crosses the motion threshold once (not
        the earlier ~1.54 dud) and that later steady windows produce a calm 0.0 sample."""
        exp = _make_exp()
        scores: list[float] = []

        def spy_scene_motion(prev, curr, *, strips):
            value = beacon_nav.scene_motion(prev, curr, strips=strips)
            scores.append(value)
            return value

        def frame_fn(t: float) -> np.ndarray:
            return _inside_strip_patch_frame((t - START) >= 0.5)

        with patch.object(exp_mod, "scene_motion", side_effect=spy_scene_motion):
            _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.3)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)
        qualifying = [s for s in scores if s >= exp_mod.AUTO_JUMP_MOTION_THRESHOLD]
        self.assertEqual(len(qualifying), 1, scores)
        self.assertTrue(any(s == 0.0 for s in scores), scores)

    def test_steady_sample_resets_motion_streak_before_next_single_spike(self) -> None:
        """Open the panel (1 qualifying sample, streak=1), hold it steady long enough for a calm
        sample to reset the streak, then close it once (another isolated qualifying sample).
        Without the steady reset the second spike would be streak=2 and re-arm; it must not."""
        exp = _make_exp()
        scores: list[float] = []

        def spy_scene_motion(prev, curr, *, strips):
            value = beacon_nav.scene_motion(prev, curr, strips=strips)
            scores.append(value)
            return value

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            return _inside_strip_patch_frame(0.5 <= elapsed < 1.05)

        with patch.object(exp_mod, "scene_motion", side_effect=spy_scene_motion):
            _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.35)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)
        qualifying = [s for s in scores if s >= exp_mod.AUTO_JUMP_MOTION_THRESHOLD]
        self.assertEqual(len(qualifying), 2, scores)
        self.assertTrue(any(s == 0.0 for s in scores), scores)

    def test_inside_strip_patch_continuous_change_rearms(self) -> None:
        """Contrast with `test_chat_panel_single_open_inside_strip_does_not_rearm`: the same
        patch area, if it keeps changing on every sampling window instead of just once, does
        cross the 2-consecutive-sample bar and re-arms. This is the detection boundary the
        single-open case sits just inside of."""
        exp = _make_exp()
        static = _flat_frame()

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return static
            step = int((elapsed - 0.5) // 0.3) + 1
            return _inside_strip_patch_variant_frame(step)

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.2)
        self.assertEqual(exp.controller.post_click_key.call_count, 2)

    def test_both_strips_continuous_animation_rearms(self) -> None:
        """Contrast with the one-off panel open: continuous animation across both the left and
        right motion strips must re-arm."""
        exp = _make_exp()
        static = _flat_frame()

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.5:
                return static
            step = int((elapsed - 0.5) // 0.3) + 1
            return _strip_frame(step)

        _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.2)
        self.assertEqual(exp.controller.post_click_key.call_count, 2)

    def test_all_sea_strips_shimmer_does_not_rearm(self) -> None:
        """Both motion strips facing open water, with wave-shimmer changes large enough to
        have crossed the threshold under the old whole-crop fallback, must not re-arm:
        `scene_motion` reports them as "unknown" (99.0), and auto_jump treats unknown as no
        motion instead of counting 2 qualifying samples."""
        exp = _make_exp()
        observed: list[float] = []
        real_scene_motion = beacon_nav.scene_motion

        def spy_scene_motion(prev, curr, *, strips):
            value = real_scene_motion(prev, curr, strips=strips)
            observed.append(value)
            return value

        def frame_fn(t: float) -> np.ndarray:
            elapsed = t - START
            if elapsed < 0.75:
                color = _OCEAN_BGR
            elif elapsed < 1.05:
                color = _OCEAN_BGR_ALT
            else:
                color = _OCEAN_BGR_ALT2
            return _all_sea_strip_frame(color)

        # Under the old whole-crop fallback the A->B and B->C strip diffs would both qualify.
        prev_f = _all_sea_strip_frame(_OCEAN_BGR)
        next_f = _all_sea_strip_frame(_OCEAN_BGR_ALT)
        fallback = float(np.mean([
            float(cv2.absdiff(prev_f[row, col], next_f[row, col]).mean())
            for row, col in _STRIPS
        ]))
        self.assertGreaterEqual(fallback, exp_mod.AUTO_JUMP_MOTION_THRESHOLD)
        self.assertEqual(
            real_scene_motion(prev_f, next_f, strips=_STRIPS),
            exp_mod.AUTO_JUMP_MOTION_UNKNOWN_SENTINEL,
        )

        with patch.object(exp_mod, "scene_motion", side_effect=spy_scene_motion):
            _run_case(exp, prompt_fn=lambda t: True, frame_fn=frame_fn, duration=1.5)
        self.assertEqual(exp.controller.post_click_key.call_count, 1)
        self.assertTrue(observed)
        self.assertTrue(
            all(v == exp_mod.AUTO_JUMP_MOTION_UNKNOWN_SENTINEL for v in observed),
            observed,
        )


class TestSceneMotionBoundaries(unittest.TestCase):
    """Direct coverage of `scene_motion`'s documented 99.0 fail-open sentinel boundaries."""

    _OCEAN_BGR = _OCEAN_BGR
    _OCEAN_BGR_ALT = _OCEAN_BGR_ALT
    _OCEAN_BGR_ALT2 = _OCEAN_BGR_ALT2

    def test_prev_none_returns_sentinel(self) -> None:
        curr = _flat_frame()
        self.assertIsNone(beacon_nav.scene_motion_sample(None, curr))
        self.assertEqual(beacon_nav.scene_motion(None, curr), 99.0)

    def test_shape_mismatch_returns_sentinel(self) -> None:
        prev = np.full((720, 1280, 3), 60, dtype=np.uint8)
        curr = np.full((600, 1280, 3), 60, dtype=np.uint8)
        self.assertIsNone(beacon_nav.scene_motion_sample(prev, curr))
        self.assertEqual(beacon_nav.scene_motion(prev, curr), 99.0)

    def test_empty_strips_returns_sentinel(self) -> None:
        prev = _flat_frame()
        curr = _strip_frame(1)
        self.assertIsNone(beacon_nav.scene_motion_sample(prev, curr, strips=()))
        self.assertEqual(beacon_nav.scene_motion(prev, curr, strips=()), 99.0)

    def test_default_strips_match_legacy_behavior(self) -> None:
        """Default-strip results (including the ocean-pixel exclusion) match an independent
        reference copy of the old default formula -- not just the thin `_scene_motion` wrapper
        that delegates back to `scene_motion`."""
        prev = _flat_frame()
        curr = _flat_frame()
        for row, col in beacon_nav._DEFAULT_MOTION_STRIPS:
            prev[row, col][:120, :120] = (30, 30, 30)
            curr[row, col][:120, :120] = (150, 150, 150)
            # Add some ocean pixels inside both crops: the >=3000 non-ocean gate still passes,
            # so the score must come from the non-ocean mask exactly like the old formula.
            prev[row, col][:20, 200:260] = self._OCEAN_BGR
            curr[row, col][:20, 200:260] = self._OCEAN_BGR_ALT
        expected = _legacy_default_scene_motion(prev, curr)
        self.assertAlmostEqual(beacon_nav.scene_motion(prev, curr), expected)
        self.assertAlmostEqual(beacon_nav.scene_motion_sample(prev, curr), expected)
        self.assertAlmostEqual(beacon_nav._scene_motion(prev, curr), expected)

    def test_real_motion_below_sentinel(self) -> None:
        prev = _flat_frame()
        curr = _flat_frame((95, 95, 95))
        motion = beacon_nav.scene_motion(prev, curr)
        self.assertGreaterEqual(motion, 2.2)
        self.assertLess(motion, 99.0)

    def test_all_ocean_strips_fall_back_to_sentinel(self) -> None:
        """Every sampled strip being ocean-dominated must read as "unknown" (99.0), not as a
        possibly noisy whole-crop diff that wave shimmer alone could push past typical motion
        thresholds."""
        prev = _flat_frame()
        curr = _flat_frame()
        for row, col in beacon_nav._DEFAULT_MOTION_STRIPS:
            prev[row, col] = self._OCEAN_BGR
            curr[row, col] = self._OCEAN_BGR_ALT
        # Confirm the old fallback would have been a >=2.2 "motion" value, so the sentinel is
        # doing real work rather than just agreeing with an already-calm frame pair.
        self.assertGreaterEqual(
            _legacy_default_scene_motion(prev, curr),
            exp_mod.AUTO_JUMP_MOTION_THRESHOLD,
        )
        self.assertIsNone(beacon_nav.scene_motion_sample(prev, curr))
        self.assertEqual(beacon_nav.scene_motion(prev, curr), 99.0)
        self.assertEqual(beacon_nav._scene_motion(prev, curr), 99.0)

    def test_mixed_ocean_and_scenery_strip_still_returns_real_value(self) -> None:
        """Zero-regression check: when only *one* of several strips is ocean-dominated, the
        existing per-strip whole-crop fallback for that strip is unchanged -- only the
        all-ocean case (above) is new."""
        prev = _flat_frame()
        curr = _flat_frame()
        ocean_row, ocean_col = slice(0, 50), slice(0, 50)
        # >=3000px so the scenery strip actually clears the non-ocean sample-size gate itself
        # (a strip below that gate falls back to a whole-crop mean too, which would make this
        # case indistinguishable from the all-ocean one below).
        scenery_row, scenery_col = slice(0, 60), slice(100, 160)
        prev[ocean_row, ocean_col] = self._OCEAN_BGR
        curr[ocean_row, ocean_col] = self._OCEAN_BGR
        curr[scenery_row, scenery_col] = (200, 200, 200)
        strips = ((ocean_row, ocean_col), (scenery_row, scenery_col))
        motion = beacon_nav.scene_motion(prev, curr, strips=strips)
        self.assertIsNotNone(beacon_nav.scene_motion_sample(prev, curr, strips=strips))
        self.assertLess(motion, 99.0)
        # Ocean strip diff 0 + scenery strip diff 140/... averaged: 70.0
        self.assertAlmostEqual(motion, 70.0)


if __name__ == "__main__":
    unittest.main()
