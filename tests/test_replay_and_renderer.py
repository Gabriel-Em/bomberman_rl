"""Comprehensive verification suite for Replay & Telemetry Recorder and Pygame Visualizer.

Mandatory tests:
1. Headless Surface Rendering Test: SDL_VIDEODRIVER="dummy", 100 ticks with synthetic telemetry.
2. Replay Bit-Exact Roundtrip & Scrubber Sync: 200-tick episode saved to a temporary .npz,
   seeking to tick 0, 105, 199 with exact state, bomb timer, and progress ratio checks.
"""

from __future__ import annotations
import math
import os
import tempfile
import pytest
import numpy as np

# Set headless SDL dummy driver before importing pygame
os.environ["SDL_VIDEODRIVER"] = "dummy"
import pygame

from bomberman_rl.engine.config import (
    GRID_SIZE,
    MAX_TICKS,
    TICK_RATE,
    MoveAction,
    BombAction,
    TileType,
    PowerUpType,
)
from bomberman_rl.engine.state import GameState, PlayerState, BombState
from bomberman_rl.engine.physics import BombermanPhysics
from bomberman_rl.rl.rewards import RewardTracker, PlayerRewardLog
from bomberman_rl.replays.recorder import (
    ReplayRecorder,
    ReplayEpisode,
    GameEvent,
    REWARD_COMPONENT_NAMES,
    find_latest_replay,
    list_replays,
)
from bomberman_rl.visualizer.renderer import (
    Renderer,
    BrickParticle,
    COLOR_P0_CYAN,
    COLOR_P1_RED,
)
from bomberman_rl.visualizer.play_interactive import (
    HeuristicAgent,
    HumanInputLatch,
    advance_tick_budget,
    run_interactive,
)


class TestHeadlessSurfaceRendering:
    """Test 1: Headless surface rendering with overlays, sparklines, and animations."""

    def test_headless_rendering_100_ticks(self) -> None:
        """Run Pygame renderer for 100 ticks with synthetic policy/critic telemetry."""
        renderer = Renderer(headless=True)
        assert renderer.screen.get_width() == 1280
        assert renderer.screen.get_height() == 760

        state = GameState.create_initial(seed=123)
        prev_state = state.clone()

        # Add mock bomb and powerup for visual coverage
        state.bombs.append(
            BombState(
                id=99,
                owner_id=0,
                r=1.5,
                c=2.5,
                timer=15,  # <= 20 to test orange/red fuse spark
                blast_radius=3,
                velocity_r=0.25,  # moving bomb directional arrow
                velocity_c=0.0,
            )
        )
        state.powerups[0, 2] = PowerUpType.MAX_BLAST
        state.powerups[2, 0] = PowerUpType.SPEED_UP
        state.flame_timer[4, 4] = 8

        # Give Player 0 active shield
        state.players[0].shield_timer = 50

        # Run 100 ticks
        for t in range(100):
            state.tick = t

            # Toggle overlays across ticks to test all render paths
            renderer.overlay_danger = (t % 3 == 0)
            renderer.overlay_safe_space = (t % 3 == 1)
            renderer.overlay_policy_arrow = (t % 3 == 2)

            # Synthetic telemetry
            v0 = float(math.sin(t * 0.1))
            v1 = float(math.cos(t * 0.1))

            p0_probs = np.array([0.1, 0.4, 0.1, 0.2, 0.2, 0.8, 0.2, 0.0, 0.0, 0.0], dtype=np.float32)
            p1_probs = np.array([0.2, 0.1, 0.5, 0.1, 0.1, 0.9, 0.1, 0.0, 0.0, 0.0], dtype=np.float32)

            telemetry = {
                "tick": t,
                "actions": {
                    "player_0": (int(MoveAction.UP), int(BombAction.NOOP)),
                    "player_1": (int(MoveAction.DOWN), int(BombAction.NOOP)),
                },
                "action_probs_p0": p0_probs,
                "action_probs_p1": p1_probs,
                "value_p0": v0,
                "value_p1": v1,
                "rewards_p0": {"brick_destruction": 0.015, "total": 0.015},
                "rewards_p1": {"total": 0.0},
                "cumulative_rewards_p0": {"brick_destruction": 0.045, "total": 0.045},
                "cumulative_rewards_p1": {"total": 0.0},
            }

            # Spawn particles occasionally
            if t % 20 == 0:
                renderer.spawn_brick_crumble(3, 3)

            # Render frame
            renderer.render_frame(
                state=state,
                prev_state=prev_state,
                telemetry=telemetry,
                events=[],
                interp_alpha=0.5,
                total_ticks=100,
            )

        # Assert sparkline rolling window populated
        assert len(renderer.v_history_p0) == 100
        assert len(renderer.v_history_p1) == 100


class TestReplayBitExactRoundtripAndScrubberSync:
    """Test 2: Replay Bit-Exact Roundtrip and Scrubber Synchronization."""

    def test_replay_200_ticks_roundtrip_and_sync(self, tmp_path) -> None:
        """Record 200 ticks to a temporary .npz, reload, seek 0, 105, 199."""
        replay_filepath = str(tmp_path / "test_match.npz")

        # 1. Simulate 200 ticks and record
        state = GameState.create_initial(seed=42)
        reward_tracker = RewardTracker()
        reward_tracker.reset(state)
        recorder = ReplayRecorder(metadata={"seed": 42, "match_type": "verification"})

        agent0 = HeuristicAgent(0)
        agent1 = HeuristicAgent(1)

        recorded_states: list[GameState] = []

        for tick in range(200):
            recorded_states.append(state.clone())

            danger_map = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
            p0_act, p0_probs, v0 = agent0.compute_action_and_telemetry(state, danger_map)
            p1_act, p1_probs, v1 = agent1.compute_action_and_telemetry(state, danger_map)

            state_before = state.clone()
            BombermanPhysics.step(state, [p0_act, p1_act])

            p0_alive = state.players[0].alive
            p1_alive = state.players[1].alive
            terminated = (not p0_alive or not p1_alive)

            step_rew, step_telemetry = reward_tracker.step(
                state_before=state_before,
                actions=[p0_act, p1_act],
                state_after=state,
                terminated=terminated,
                truncated=False,
            )

            recorder.record_frame(
                state=state_before,  # record pre-step state corresponding to this tick index
                actions=(p0_act, p1_act),
                action_probs_p0=p0_probs,
                action_probs_p1=p1_probs,
                value_p0=v0,
                value_p1=v1,
                rewards_p0=step_telemetry["player_0"],
                rewards_p1=step_telemetry["player_1"],
            )

            if terminated:
                # If game terminated early, keep recording till 200 frames for exact test length
                pass

        assert len(recorder) == 200
        recorder.save(replay_filepath)
        assert os.path.isfile(replay_filepath)

        # 2. Reload episode from disk
        episode = ReplayEpisode.load(replay_filepath)
        assert len(episode) == 200

        # 3. Seek to tick 0, 105, and 199 and verify bit-exact fidelity & scrubber sync
        test_ticks = [0, 105, 199]
        for t in test_ticks:
            reconstructed_state = episode.get_state(t)
            orig_state = recorded_states[t]

            # A. Board state bit-exact check
            assert np.array_equal(reconstructed_state.grid, orig_state.grid), f"Grid mismatch at tick {t}"
            assert np.array_equal(reconstructed_state.powerups, orig_state.powerups), f"Powerups mismatch at tick {t}"
            assert np.array_equal(reconstructed_state.flame_timer, orig_state.flame_timer), f"Flame timer mismatch at tick {t}"

            # B. Bomb timers bit-exact check
            assert len(reconstructed_state.bombs) == len(orig_state.bombs), f"Bomb count mismatch at tick {t}"
            for b_rec, b_orig in zip(reconstructed_state.bombs, orig_state.bombs):
                assert b_rec.id == b_orig.id
                assert b_rec.timer == b_orig.timer, f"Bomb timer mismatch at tick {t}: {b_rec.timer} != {b_orig.timer}"
                assert abs(b_rec.r - b_orig.r) < 1e-5
                assert abs(b_rec.c - b_orig.c) < 1e-5

            # C. Player positions bit-exact check
            for pid in (0, 1):
                p_rec = reconstructed_state.players[pid]
                p_orig = orig_state.players[pid]
                assert abs(p_rec.r - p_orig.r) < 1e-5
                assert abs(p_rec.c - p_orig.c) < 1e-5
                assert p_rec.alive == p_orig.alive
                assert p_rec.shield_timer == p_orig.shield_timer

            # D. Timeline progress ratio strictly matches tick / total_ticks to 1e-6 precision
            expected_ratio = float(t) / 200.0
            actual_ratio = episode.get_progress_ratio(t)
            assert abs(actual_ratio - expected_ratio) < 1e-6, (
                f"Progress ratio mismatch at tick {t}: actual {actual_ratio} != expected {expected_ratio}"
            )


class TestReplayAndScrubberDetails:
    """Additional unit tests for scrubber invariants, edge cases, and telemetry."""

    def test_single_tick_episode_progress_ratio(self) -> None:
        rec = ReplayRecorder()
        state = GameState.create_initial()
        rec.record_frame(state)
        ep = rec.to_episode()
        assert len(ep) == 1
        assert ep.get_progress_ratio(0) == 0.0

    def test_empty_episode_safety(self) -> None:
        rec = ReplayRecorder()
        ep = rec.to_episode()
        assert len(ep) == 0
        assert ep.get_progress_ratio(0) == 0.0
        s = ep.get_state(0)
        assert isinstance(s, GameState)
        assert ep.get_telemetry(0) == {}

    def test_out_of_bounds_tick_clamping(self) -> None:
        rec = ReplayRecorder()
        state = GameState.create_initial()
        rec.record_frame(state)
        rec.record_frame(state)
        ep = rec.to_episode()
        # Should clamp gracefully
        s_neg = ep.get_state(-10)
        s_high = ep.get_state(999)
        assert isinstance(s_neg, GameState)
        assert isinstance(s_high, GameState)

    def test_event_markers_recording_and_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "events_test.npz")
            rec = ReplayRecorder()
            s = GameState.create_initial()
            ev1 = GameEvent(tick=10, event_type="wall_breach", description="Wall breached by P0", player_id=0)
            ev2 = GameEvent(tick=45, event_type="player_death", description="P1 eliminated", player_id=1)

            rec.record_frame(s, events=[ev1])
            rec.record_frame(s, events=[ev2])
            rec.save(path)

            ep = ReplayEpisode.load(path)
            assert len(ep.events) == 2
            assert ep.events[0].tick == 10
            assert ep.events[0].event_type == "wall_breach"
            assert ep.events[1].tick == 45
            assert ep.events[1].event_type == "player_death"

    def test_brick_events_attributed_to_bomb_owner(self) -> None:
        rec = ReplayRecorder()
        s0 = GameState.create_initial()
        s0.grid[1, 1] = TileType.BRICK
        s0.grid[1, 3] = TileType.BRICK
        s0.grid[3, 1] = TileType.BRICK
        rec.record_frame(s0)
        s1 = s0.clone()
        s1.tick = 1
        s1.grid[1, 1] = TileType.EMPTY
        s1.grid[1, 3] = TileType.EMPTY
        s1.grid[3, 1] = TileType.EMPTY
        s1.flame_owner_mask[1, 1] = 1  # P0 flame
        s1.flame_owner_mask[1, 3] = 2  # P1 flame
        s1.flame_owner_mask[3, 1] = 2  # P1 flame
        rec.record_frame(s1)
        bricks = {e.player_id: e for e in rec.events if e.event_type == "brick_destroyed"}
        assert set(bricks) == {0, 1}
        assert bricks[0].data["count"] == 1
        assert bricks[1].data["count"] == 2
        assert "P0" in bricks[0].description and "P1" in bricks[1].description

    def test_event_marker_colors_distinguish_players(self) -> None:
        renderer = Renderer(headless=True)
        cyan = renderer.event_marker_color(GameEvent(tick=1, event_type="brick_destroyed", description="x", player_id=0))
        red = renderer.event_marker_color(GameEvent(tick=1, event_type="brick_destroyed", description="x", player_id=1))
        pu0 = renderer.event_marker_color(GameEvent(tick=1, event_type="powerup_pickup", description="x", player_id=0))
        pu1 = renderer.event_marker_color(GameEvent(tick=1, event_type="powerup_pickup", description="x", player_id=1))
        neutral = renderer.event_marker_color(GameEvent(tick=1, event_type="brick_destroyed", description="x"))
        assert cyan == pu0 and red == pu1
        assert cyan != red
        assert neutral not in (cyan, red)

    def test_event_marker_shapes_distinguish_types(self) -> None:
        renderer = Renderer(headless=True)
        shapes = {
            renderer.event_marker_shape(t)
            for t in ("brick_destroyed", "powerup_pickup", "shield_activated", "player_death")
        }
        assert len(shapes) == 4

    def test_telemetry_panel_hidden_by_default_and_toggle_key(self) -> None:
        renderer = Renderer(headless=True)
        assert renderer.show_telemetry is False
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        renderer.handle_input()
        assert renderer.show_telemetry is True
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_t))
        renderer.handle_input()
        assert renderer.show_telemetry is False

    def test_telemetry_panel_drawn_only_when_enabled(self) -> None:
        renderer = Renderer(headless=True)
        state = GameState.create_initial()
        renderer.render_frame(state)
        off = pygame.image.tostring(renderer.screen, "RGB")
        renderer.show_telemetry = True
        renderer.render_frame(state)
        on = pygame.image.tostring(renderer.screen, "RGB")
        assert off != on

    def test_inventory_visible_in_right_panel_while_telemetry_hidden(self) -> None:
        renderer = Renderer(headless=True)
        assert renderer.show_telemetry is False
        panel = pygame.Rect(renderer.ARENA_SIZE, 0, renderer.WINDOW_WIDTH - renderer.ARENA_SIZE, renderer.ARENA_SIZE)

        def panel_pixels(state: GameState) -> bytes:
            renderer.render_right_panel(renderer.screen, state, None)
            return pygame.image.tostring(renderer.screen.subsurface(panel), "RGB")

        base = GameState.create_initial()
        baseline = panel_pixels(base)
        for pid in (0, 1):
            for attr, value in (("max_bombs", 5), ("speed", 3.5), ("can_kick", True), ("bomb_pass", True), ("shield_timer", 40)):
                state = GameState.create_initial()
                setattr(state.players[pid], attr, value)
                assert panel_pixels(state) != baseline, f"P{pid} {attr} not shown"

    def test_hidden_panel_omits_action_probability_detail(self) -> None:
        renderer = Renderer(headless=True)
        state = GameState.create_initial()
        telem_a = {"action_probs_p0": [1, 0, 0, 0, 0, 1, 0], "actions": {"player_0": (0, 0)}}
        telem_b = {"action_probs_p0": [0, 0, 0, 0, 1, 0, 1], "actions": {"player_0": (4, 1)}}
        renderer.render_right_panel(renderer.screen, state, telem_a)
        a = pygame.image.tostring(renderer.screen, "RGB")
        renderer.render_right_panel(renderer.screen, state, telem_b)
        b = pygame.image.tostring(renderer.screen, "RGB")
        assert a == b

    def test_particle_lifespan_and_gravity(self) -> None:
        p = BrickParticle(x=10.0, y=10.0, vx=1.0, vy=-2.0, size=4.0, color=(180, 80, 60), lifetime=10)
        for frame in range(10):
            alive = p.update()
            if frame < 9:
                assert alive is True
            else:
                assert alive is False
        assert p.age == 10
        assert p.x > 10.0  # moved forward

    def test_renderer_keyboard_and_scrubber_interaction(self) -> None:
        renderer = Renderer(headless=True)
        # Test speed toggling
        initial_speed = renderer.playback_speed
        renderer.speed_idx = min(len(renderer.speed_multipliers) - 1, renderer.speed_idx + 1)
        assert renderer.playback_speed > initial_speed

        # Test pause toggling
        assert renderer.paused is False
        renderer.paused = True
        assert renderer.paused is True

    def test_play_interactive_headless_dry_run(self) -> None:
        """Verify play_interactive CLI runs in headless mode without exceptions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            rec_path = os.path.join(tmpdir, "dry_run.npz")
            # Run 5 ticks agent vs agent
            run_interactive(
                mode="agent_vs_agent",
                record_path=rec_path,
                seed=42,
                headless=True,
                max_ticks=5,
            )
            assert os.path.isfile(rec_path)
            # Replay the generated file for 5 ticks
            run_interactive(
                mode="replay",
                replay_path=rec_path,
                headless=True,
            )


class TestReplayAutoDiscovery:
    """Executable specifications for replay auto-discovery and wrapper convenience."""

    def test_find_latest_replay_empty_or_nonexistent_directory(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            assert find_latest_replay(tmpdir) is None
            assert list_replays(tmpdir) == []

        nonexistent = "/path/to/nonexistent/replays/dir"
        assert find_latest_replay(nonexistent) is None
        assert list_replays(nonexistent) == []

    def test_find_latest_replay_multiple_files_returns_newest(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = os.path.join(tmpdir, "replay_1.npz")
            f2 = os.path.join(tmpdir, "replay_2.npz")
            f3 = os.path.join(tmpdir, "replay_3.npz")

            rec = ReplayRecorder()
            s = GameState.create_initial()
            rec.record_frame(s)

            rec.save(f1)
            rec.save(f2)
            rec.save(f3)

            # Explicitly set mtimes: f2 is oldest, f1 is middle, f3 is newest
            os.utime(f2, (1000, 1000))
            os.utime(f1, (2000, 2000))
            os.utime(f3, (3000, 3000))

            latest = find_latest_replay(tmpdir)
            assert latest == os.path.abspath(f3)

            replays = list_replays(tmpdir)
            assert replays == [os.path.abspath(f3), os.path.abspath(f1), os.path.abspath(f2)]

    def test_find_latest_replay_ignores_non_npz(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with open(os.path.join(tmpdir, ".gitkeep"), "w") as f:
                f.write("")
            with open(os.path.join(tmpdir, "notes.txt"), "w") as f:
                f.write("text file")
            with open(os.path.join(tmpdir, "checkpoint.pt"), "w") as f:
                f.write("weights")

            assert find_latest_replay(tmpdir) is None
            assert list_replays(tmpdir) == []

    def test_run_interactive_auto_discovers_latest_replay(self) -> None:
        """When replay_path is None, run_interactive resolves the latest replay from replays_dir."""
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = os.path.join(tmpdir, "match_1.npz")
            f2 = os.path.join(tmpdir, "match_2.npz")

            rec = ReplayRecorder()
            s = GameState.create_initial()
            rec.record_frame(s)
            rec.save(f1)

            rec2 = ReplayRecorder()
            rec2.record_frame(s)
            rec2.record_frame(s)
            rec2.save(f2)

            os.utime(f1, (1000, 1000))
            os.utime(f2, (2000, 2000))

            # Should auto-discover f2 and run headless without error
            run_interactive(
                mode="replay",
                replay_path=None,
                replays_dir=tmpdir,
                headless=True,
            )

    def test_replay_cli_empty_dir_returns_error(self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
        import replay
        with tempfile.TemporaryDirectory() as tmpdir:
            monkeypatch.setattr(
                "sys.argv",
                ["replay.py", "--replays-dir", tmpdir, "--headless"],
            )
            exit_code = replay.main()
            assert exit_code == 1
            captured = capsys.readouterr()
            assert "Error: No replay files (.npz) found" in captured.err

    def test_replay_cli_plays_latest_and_handles_list(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
    ) -> None:
        import replay
        with tempfile.TemporaryDirectory() as tmpdir:
            f1 = os.path.join(tmpdir, "match_old.npz")
            f2 = os.path.join(tmpdir, "match_new.npz")

            rec = ReplayRecorder()
            s = GameState.create_initial()
            rec.record_frame(s)
            rec.save(f1)
            rec.save(f2)

            os.utime(f1, (1000, 1000))
            os.utime(f2, (2000, 2000))

            # Test --list
            monkeypatch.setattr(
                "sys.argv",
                ["replay.py", "--replays-dir", tmpdir, "--list"],
            )
            code_list = replay.main()
            assert code_list == 0
            list_out = capsys.readouterr().out
            assert "match_new.npz (latest)" in list_out
            assert "match_old.npz" in list_out

            # Test default run (headless)
            monkeypatch.setattr(
                "sys.argv",
                ["replay.py", "--replays-dir", tmpdir, "--headless"],
            )
            code_run = replay.main()
            assert code_run == 0
            run_out = capsys.readouterr().out
            assert "Playing latest replay:" in run_out
            assert "match_new.npz" in run_out


class TestCursorAndPlayerVisuals:
    """Verification for in-game cursor drawing and player body appearance."""

    def test_player_rendering_has_eyes_and_no_p0_p1_text_labels(self) -> None:
        """Verify that P0/P1 text badges are removed from player bodies while eyes remain."""
        renderer = Renderer(headless=True)
        surf_p0 = pygame.Surface((100, 100))
        surf_p0.fill((0, 0, 0))
        p0 = PlayerState(id=0, r=0.5, c=0.5)
        renderer._draw_player(surf_p0, 50, 50, p0, 0)

        # Eyes are preserved (pupil color (20, 30, 40))
        assert surf_p0.get_at((46, 46))[:3] == (20, 30, 40)
        assert surf_p0.get_at((51, 46))[:3] == (20, 30, 40)

        # Lower body center at (50, 58) must be solid player base color, without text badge blit
        assert surf_p0.get_at((50, 58))[:3] == COLOR_P0_CYAN

        surf_p1 = pygame.Surface((100, 100))
        surf_p1.fill((0, 0, 0))
        p1 = PlayerState(id=1, r=0.5, c=0.5)
        renderer._draw_player(surf_p1, 50, 50, p1, 0)
        assert surf_p1.get_at((46, 46))[:3] == (20, 30, 40)
        assert surf_p1.get_at((50, 58))[:3] == COLOR_P1_RED

    def test_in_game_custom_cursor_rendering(self) -> None:
        """Verify that custom software cursor is drawn on the surface with tip and body colors."""
        renderer = Renderer(headless=True)
        surf = pygame.Surface((100, 100))
        surf.fill((0, 0, 0))

        # Draw cursor at (20, 20)
        renderer._draw_cursor(surf, 20, 20)

        # Tip outline at (20, 20)
        assert surf.get_at((20, 20))[:3] == (15, 18, 24)
        # Inside body at (21, 23) must be bright white pointer fill
        assert surf.get_at((21, 23))[:3] == (250, 252, 255)
        # Outside cursor untouched
        assert surf.get_at((5, 5))[:3] == (0, 0, 0)

    def test_render_cursor_bounds_clamping(self) -> None:
        """Verify render_cursor does not crash or draw outside valid window bounds."""
        renderer = Renderer(headless=True)
        surf = pygame.Surface((1280, 760))
        # Should not raise any error even when called headless or out of bounds
        renderer.render_cursor(surf)


class TestReplaySparklineAndPlaybackControls:
    """Executable specifications for sparkline pause stability and 5-second replay seek jumps."""

    def test_sparkline_does_not_advance_when_paused_or_same_tick(self) -> None:
        """Verify that multiple render passes at the same tick (such as when paused) do not scroll sparkline."""
        renderer = Renderer(headless=True)
        renderer.paused = True
        state = GameState.create_initial(seed=1)
        state.tick = 42
        telemetry = {"value_p0": 0.5, "value_p1": -0.5}

        # Render 20 frames while paused at tick 42
        for _ in range(20):
            renderer.render_frame(state=state, telemetry=telemetry)

        # Sparkline must only have recorded 1 entry for tick 42, not 20 entries
        assert len(renderer.v_history_p0) == 1
        assert len(renderer.v_history_p1) == 1
        assert renderer.v_history_p0[0] == 0.5

    def test_unpaused_left_right_arrow_keys_jump_5_seconds(self) -> None:
        """Verify LEFT and RIGHT arrow keys jump 5 seconds (5 * TICK_RATE) when unpaused, and 1 tick when paused."""
        renderer = Renderer(headless=True)

        # 1. Unpaused: LEFT/RIGHT should jump 5 seconds
        renderer.paused = False
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT))
        inp = renderer.handle_input()
        assert inp["step"] == -5 * TICK_RATE

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        inp = renderer.handle_input()
        assert inp["step"] == 5 * TICK_RATE

        # 2. Paused: LEFT/RIGHT should step 1 frame
        renderer.paused = True
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_LEFT))
        inp = renderer.handle_input()
        assert inp["step"] == -1

        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_RIGHT))
        inp = renderer.handle_input()
        assert inp["step"] == 1

    def test_replay_telemetry_provides_value_history_for_seeking(self) -> None:
        """Verify ReplayEpisode provides value_history in telemetry and accurately populates sparkline on seek."""
        rec = ReplayRecorder()
        state = GameState.create_initial()
        for t in range(50):
            state.tick = t
            rec.record_frame(state=state, value_p0=float(t) * 0.01, value_p1=-float(t) * 0.01)
        ep = rec.to_episode()

        # Telemetry at tick 30 must provide history up to tick 30
        telem30 = ep.get_telemetry(30)
        assert "value_history_p0" in telem30
        assert len(telem30["value_history_p0"]) == 31
        assert abs(telem30["value_history_p0"][-1] - 0.30) < 1e-5

        renderer = Renderer(headless=True)
        renderer.render_right_panel(renderer.screen, ep.get_state(30), telem30)
        assert len(renderer.v_history_p0) == 31
        assert abs(renderer.v_history_p0[-1] - 0.30) < 1e-5

    def test_human_vs_agent_space_places_bomb_without_pausing(self) -> None:
        """Verify that in human_vs_agent mode, pressing SPACE places a bomb and does NOT toggle pause."""
        renderer = Renderer(headless=True, mode="human_vs_agent")
        assert renderer.paused is False

        # Post SPACE key press
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        inp = renderer.handle_input()

        # In human_vs_agent mode, SPACE must place a bomb and must NOT toggle pause
        assert inp["toggle_pause"] is False
        assert renderer.paused is False
        assert inp["human_action"][1] == BombAction.PLACE_BOMB

        # Pressing 'P' toggles pause in human_vs_agent mode
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        inp_p = renderer.handle_input()
        assert inp_p["toggle_pause"] is True
        assert renderer.paused is True

        # Pressing 'P' again unpauses
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        inp_p2 = renderer.handle_input()
        assert inp_p2["toggle_pause"] is True
        assert renderer.paused is False

    def test_non_human_mode_space_toggles_pause(self) -> None:
        """Verify that in agent_vs_agent / replay modes, SPACE still toggles pause."""
        renderer = Renderer(headless=True, mode="agent_vs_agent")
        assert renderer.paused is False

        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        inp = renderer.handle_input()
        assert inp["toggle_pause"] is True
        assert renderer.paused is True

        # P also toggles pause in agent_vs_agent mode
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_p))
        inp_p = renderer.handle_input()
        assert inp_p["toggle_pause"] is True
        assert renderer.paused is False

    def test_human_vs_agent_movement_and_alternative_bomb_keys(self) -> None:
        """Verify WASD movement keys, alternative bomb keys (B, RETURN), and K_PAUSE."""
        renderer = Renderer(headless=True, mode="human_vs_agent")

        # Movement keys WASD
        for key, expected_move in [
            (pygame.K_w, MoveAction.UP),
            (pygame.K_s, MoveAction.DOWN),
            (pygame.K_a, MoveAction.LEFT),
            (pygame.K_d, MoveAction.RIGHT),
        ]:
            pygame.event.clear()
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            inp = renderer.handle_input()
            assert inp["human_action"][0] == expected_move
            assert inp["toggle_pause"] is False

        # Alternative bomb keys: B and RETURN
        for key in [pygame.K_b, pygame.K_RETURN]:
            pygame.event.clear()
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            inp = renderer.handle_input()
            assert inp["human_action"][1] == BombAction.PLACE_BOMB
            assert inp["toggle_pause"] is False
            assert renderer.paused is False

        # K_PAUSE key support
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_PAUSE))
        inp = renderer.handle_input()
        assert inp["toggle_pause"] is True
        assert renderer.paused is True

    def test_mode_override_in_handle_input_and_render_panel(self) -> None:
        """Verify explicit mode argument to handle_input and render_frame across modes."""
        renderer = Renderer(headless=True, mode="agent_vs_agent")

        # Overriding mode in handle_input to human_vs_agent prevents SPACE from pausing
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_SPACE))
        inp = renderer.handle_input(mode="human_vs_agent")
        assert inp["toggle_pause"] is False
        assert renderer.paused is False
        assert inp["human_action"][1] == BombAction.PLACE_BOMB

        # Render bottom panel in human_vs_agent mode and agent_vs_agent mode
        state = GameState.create_initial(seed=42)
        renderer.mode = "human_vs_agent"
        renderer.render_frame(state=state)

        renderer.mode = "agent_vs_agent"
        renderer.render_frame(state=state)

    def test_human_vs_agent_interactive_headless_simulation(self) -> None:
        """Verify run_interactive in human_vs_agent mode executes ticks without pausing unexpectedly."""
        # Run 5 ticks human vs agent headless
        run_interactive(
            mode="human_vs_agent",
            seed=42,
            headless=True,
            max_ticks=5,
        )








class TestHumanPlayInputAndTiming:
    """Human-vs-agent controls must be independent of playback controls and survive the 60fps/20Hz mismatch."""

    def test_human_arrow_keys_move_without_changing_playback_speed(self) -> None:
        renderer = Renderer(headless=True, mode="human_vs_agent")
        start_idx = renderer.speed_idx
        for key, expected in [(pygame.K_UP, MoveAction.UP), (pygame.K_DOWN, MoveAction.DOWN)]:
            for _ in range(5):
                pygame.event.clear()
                pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
                inp = renderer.handle_input()
                assert inp["human_action"][0] == expected
                assert inp["speed_change"] == 0
        assert renderer.speed_idx == start_idx
        assert renderer.playback_speed == 1.0

    def test_human_left_right_do_not_request_replay_seek_steps(self) -> None:
        renderer = Renderer(headless=True, mode="human_vs_agent")
        for key in (pygame.K_LEFT, pygame.K_RIGHT):
            pygame.event.clear()
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
            assert renderer.handle_input()["step"] == 0

    def test_non_human_arrow_up_down_still_change_speed(self) -> None:
        renderer = Renderer(headless=True, mode="agent_vs_agent")
        pygame.event.clear()
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        renderer.handle_input()
        assert renderer.playback_speed == 2.0

    def test_latch_keeps_tap_until_consumed(self) -> None:
        latch = HumanInputLatch()
        latch.update((MoveAction.NOOP, BombAction.PLACE_BOMB))
        latch.update((MoveAction.NOOP, BombAction.NOOP))  # later frame with no key
        assert latch.consume() == (MoveAction.NOOP, BombAction.PLACE_BOMB)
        assert latch.consume() == (MoveAction.NOOP, BombAction.NOOP)

    def test_latch_latest_move_wins_and_bomb_is_or(self) -> None:
        latch = HumanInputLatch()
        latch.update((MoveAction.LEFT, BombAction.NOOP))
        latch.update((MoveAction.RIGHT, BombAction.PLACE_BOMB))
        latch.update((MoveAction.NOOP, BombAction.NOOP))
        assert latch.consume() == (MoveAction.RIGHT, BombAction.PLACE_BOMB)

    def test_latch_empty_consume_is_noop(self) -> None:
        assert HumanInputLatch().consume() == (MoveAction.NOOP, BombAction.NOOP)

    def test_tick_budget_normal_frame(self) -> None:
        n, rem = advance_tick_budget(0.0, 1 / 60, 1.0)
        assert n == 0 and abs(rem - 1 / 3) < 1e-9
        n, rem = advance_tick_budget(0.9, 1 / 60, 1.0)
        assert n == 1 and abs(rem - (0.9 + 1 / 3 - 1.0)) < 1e-9

    def test_tick_budget_caps_catchup_after_frame_hitch(self) -> None:
        # A 1-second stall would be 20 ticks; must be capped and leftover discarded.
        n, rem = advance_tick_budget(0.0, 1.0, 1.0)
        assert n == 3
        assert 0.0 <= rem < 1.0

    def test_tick_budget_zero_and_negative_dt(self) -> None:
        assert advance_tick_budget(0.25, 0.0, 1.0) == (0, 0.25)
        n, rem = advance_tick_budget(0.25, -1.0, 1.0)
        assert n == 0 and rem == 0.25

    def test_set_playback_speed_snaps_to_nearest_supported(self) -> None:
        renderer = Renderer(headless=True)
        renderer.set_playback_speed(4.0)
        assert renderer.playback_speed == 4.0
        renderer.set_playback_speed(0.3)
        assert renderer.playback_speed == 0.25
        renderer.set_playback_speed(100.0)
        assert renderer.playback_speed == 4.0


def test_recorder_component_names_match_reward_pipeline() -> None:
    """The recorder's reward columns are exactly the reward pipeline's components, in order."""
    from bomberman_rl.rl.rewards import REWARD_COMPONENTS
    assert REWARD_COMPONENT_NAMES == list(REWARD_COMPONENTS)
    assert REWARD_COMPONENT_NAMES[-1] == "total"


def test_loader_accepts_legacy_reward_width(tmp_path) -> None:
    """A replay saved with 7 reward columns loads into the current width with 'total' preserved."""
    recorder = ReplayRecorder(metadata={"seed": 3})
    state = GameState.create_initial(seed=3)
    T = 10
    for _ in range(T):
        recorder.record_frame(
            state=state,
            actions=[(0, 0), (0, 0)],
            action_probs_p0=None,
            action_probs_p1=None,
            value_p0=0.0,
            value_p1=0.0,
            rewards_p0=None,
            rewards_p1=None,
        )
    path = str(tmp_path / "ep.npz")
    recorder.save(path)

    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    legacy = np.zeros((T, 7), dtype=np.float32)
    legacy[:, -1] = np.arange(T, dtype=np.float32)
    for key in ("rewards_p0", "rewards_p1", "cumulative_rewards_p0", "cumulative_rewards_p1"):
        arrays[key] = legacy.copy()
    legacy_path = str(tmp_path / "legacy.npz")
    np.savez_compressed(legacy_path, **arrays)

    ep = ReplayEpisode.load(legacy_path)
    width = len(REWARD_COMPONENT_NAMES)
    for arr in (ep.rewards_p0, ep.rewards_p1, ep.cumulative_rewards_p0, ep.cumulative_rewards_p1):
        assert arr.shape == (T, width)
        np.testing.assert_array_equal(arr[:, -1], np.arange(T, dtype=np.float32))
        assert not arr[:, :-1].any()


def test_current_width_replays_load_unchanged(tmp_path) -> None:
    """A replay already at the current reward width round-trips without column remapping."""
    recorder = ReplayRecorder(metadata={"seed": 4})
    state = GameState.create_initial(seed=4)
    for k in range(5):
        recorder.record_frame(
            state=state,
            actions=[(0, 0), (0, 0)],
            action_probs_p0=None,
            action_probs_p1=None,
            value_p0=0.0,
            value_p1=0.0,
            rewards_p0={"brick_destruction": 0.02 * k, "total": 0.02 * k},
            rewards_p1=None,
        )
    path = str(tmp_path / "ep.npz")
    recorder.save(path)
    ep = ReplayEpisode.load(path)
    assert ep.rewards_p0.shape[1] == len(REWARD_COMPONENT_NAMES)
    idx = REWARD_COMPONENT_NAMES.index("brick_destruction")
    np.testing.assert_allclose(ep.rewards_p0[:, idx], [0.0, 0.02, 0.04, 0.06, 0.08], atol=1e-6)


def test_tracked_legacy_fixture_loads() -> None:
    """The checked-in old-format fixture replay loads at the current reward width."""
    path = os.path.join(os.path.dirname(__file__), "fixtures", "test_match.npz")
    ep = ReplayEpisode.load(path)
    assert len(ep) == 200
    assert ep.rewards_p0.shape[1] == len(REWARD_COMPONENT_NAMES)
    assert ep.cumulative_rewards_p1.shape[1] == len(REWARD_COMPONENT_NAMES)


def test_replay_title_includes_generation_and_score():
    from bomberman_rl.visualizer.play_interactive import build_replay_title

    assert (
        build_replay_title("replays/gen_0012_score_34.5.npz", {"generation": 12})
        == "Bomberman MARL - REPLAY | Match (Gen) 12 | Score 34.5"
    )
    assert (
        build_replay_title("replays/gen_0007_sample_win_p0.npz", {})
        == "Bomberman MARL - REPLAY | Match (Gen) 7 | Sample: win_p0"
    )
    assert build_replay_title("x.npz", {}) == "Bomberman MARL - REPLAY"


def test_policy_arrows_follow_recorded_probabilities():
    import os
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import numpy as np
    from bomberman_rl.engine.state import GameState
    from bomberman_rl.visualizer.renderer import Renderer, COLOR_P0_CYAN

    r = Renderer(headless=True)
    state = GameState.create_initial(1)
    p = state.players[0]
    cx = int((p.c + 1.0) * r.TILE_SIZE) + r.TILE_SIZE // 2
    cy = int((p.r + 1.0) * r.TILE_SIZE) + r.TILE_SIZE // 2

    def render(probs):
        surf = r.screen.copy()
        surf.fill((0, 0, 0))
        r._render_policy_arrows(surf, state, {"action_probs_p0": np.array(probs + [0.5, 0.5])})
        return surf

    right = render([0.0, 0.0, 0.0, 0.0, 1.0])
    left = render([0.0, 0.0, 0.0, 1.0, 0.0])
    assert tuple(right.get_at((cx + 20, cy)))[:3] == COLOR_P0_CYAN[:3]
    assert tuple(right.get_at((cx - 20, cy)))[:3] == (0, 0, 0)
    assert tuple(left.get_at((cx - 20, cy)))[:3] == COLOR_P0_CYAN[:3]
    # No telemetry -> nothing drawn
    blank = r.screen.copy(); blank.fill((0, 0, 0))
    r._render_policy_arrows(blank, state, None)
    assert tuple(blank.get_at((cx + 20, cy)))[:3] == (0, 0, 0)
