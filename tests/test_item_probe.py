"""Item approach probe: adjacency extraction, ego-frame mapping, type swap, statistics, persistence and CLI."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from bomberman_rl.engine.config import MoveAction, PowerUpType
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.observation import CH_POWERUP_BASE, SPATIAL_CHANNELS, ObservationBuilder
from bomberman_rl.training.evaluation import _policy_actions
from bomberman_rl.training.item_probe import (
    ItemRecord,
    adjacent_items,
    cluster_stat,
    collect_item_records,
    load_records,
    paired_policy_difference,
    records_at_decision,
    save_records,
    swap_powerup_channels,
    type_swap_probe,
)
from bomberman_rl.training.network import ActorCriticNetwork
from bomberman_rl.training.vec_env import BombermanMatchEnv

UP, DOWN, LEFT, RIGHT = (int(MoveAction.UP), int(MoveAction.DOWN), int(MoveAction.LEFT), int(MoveAction.RIGHT))
NOOP = int(MoveAction.NOOP)
KICK = int(PowerUpType.KICK)
BOMB_PASS = int(PowerUpType.BOMB_PASS)
BLAST_UP = int(PowerUpType.BLAST_UP)

# Hand-solved channel index of each swapped type: CH_POWERUP_BASE (10) + type - 1.
CHANNEL_OF = {
    "BLAST_UP": 10, "BOMB_UP": 11, "SPEED_UP": 12, "BLAST_DOWN": 13, "BOMB_DOWN": 14,
    "KICK": 15, "BOMB_PASS": 16, "SHIELD": 17, "MAX_BLAST": 18,
}


def _state(p0: tuple[int, int] = (3, 3), p1: tuple[int, int] = (7, 7), items: dict | None = None) -> GameState:
    state = GameState.create_initial(seed=0)
    for pid, tile in ((0, p0), (1, p1)):
        state.players[pid].r = tile[0] + 0.5
        state.players[pid].c = tile[1] + 0.5
    for tile, ptype in (items or {}).items():
        state.powerups[tile] = ptype
    return state


def _mask(*illegal: int) -> np.ndarray:
    mask = np.ones(5, dtype=bool)
    for move in illegal:
        mask[move] = False
    return mask


# ----------------------------------------------------------------------------------------------------------
# 1. adjacency extraction
# ----------------------------------------------------------------------------------------------------------


def test_adjacent_items_seat0_and_seat1() -> None:
    """Contract: ``adjacent_items`` lists ``(ego_move, type, world_tile)`` for every orthogonal neighbour tile that
    holds a power-up and whose ego move is legal in the seat's own (ego-frame) mask, in world order UP, DOWN, LEFT,
    RIGHT; seat 1's ego move is the 180-degree rotation of the world direction; a dead seat has none."""
    # Seat 0 at (3,3), KICK at (3,4): RIGHT.
    state = _state(items={(3, 4): KICK})
    assert adjacent_items(state, 0, _mask()) == [(RIGHT, KICK, (3, 4))]
    # The same with RIGHT masked.
    assert adjacent_items(state, 0, _mask(RIGHT)) == []
    # Diagonal item.
    assert adjacent_items(_state(items={(4, 4): KICK}), 0, _mask()) == []
    # Two adjacent items: world order UP before RIGHT.
    state = _state(items={(3, 4): KICK, (2, 3): BOMB_PASS})
    assert adjacent_items(state, 0, _mask()) == [(UP, BOMB_PASS, (2, 3)), (RIGHT, KICK, (3, 4))]
    # Only the unmasked one of two survives.
    assert adjacent_items(state, 0, _mask(UP)) == [(RIGHT, KICK, (3, 4))]
    # An item on the player's own tile is not adjacent.
    assert adjacent_items(_state(items={(3, 3): KICK}), 0, _mask()) == []

    # Seat 1 at (5,5), BOMB_PASS at world (4,5) (world UP): the ego move is DOWN.
    state = _state(p1=(5, 5), items={(4, 5): BOMB_PASS})
    assert adjacent_items(state, 1, _mask()) == [(DOWN, BOMB_PASS, (4, 5))]
    # The mask is read in the ego frame: masking ego DOWN removes it, masking world UP (= ego UP) does not.
    assert adjacent_items(state, 1, _mask(DOWN)) == []
    assert adjacent_items(state, 1, _mask(UP)) == [(DOWN, BOMB_PASS, (4, 5))]
    # Seat 1, item to its world LEFT: ego RIGHT.
    state = _state(p1=(5, 5), items={(5, 4): KICK})
    assert adjacent_items(state, 1, _mask()) == [(RIGHT, KICK, (5, 4))]
    # Seat 1 sees its own neighbours, not seat 0's.
    state = _state(p0=(3, 3), p1=(5, 5), items={(3, 4): KICK})
    assert adjacent_items(state, 1, _mask()) == []

    # Dead seats have no items.
    state = _state(items={(3, 4): KICK})
    state.players[0].alive = False
    assert adjacent_items(state, 0, _mask()) == []
    state = _state(p1=(5, 5), items={(4, 5): BOMB_PASS})
    state.players[1].alive = False
    assert adjacent_items(state, 1, _mask()) == []


def test_adjacent_items_grid_edges_do_not_wrap() -> None:
    """Contract: neighbours outside the 9x9 grid do not exist; negative indices must not wrap around."""
    state = _state(p0=(0, 3), items={(8, 3): KICK})
    assert adjacent_items(state, 0, _mask()) == []
    state = _state(p0=(3, 0), items={(3, 8): KICK})
    assert adjacent_items(state, 0, _mask()) == []
    state = _state(p0=(0, 0), items={(0, 1): KICK, (1, 0): BOMB_PASS})
    assert adjacent_items(state, 0, _mask()) == [(DOWN, BOMB_PASS, (1, 0)), (RIGHT, KICK, (0, 1))]
    state = _state(p1=(8, 8), items={(7, 8): KICK, (8, 7): BOMB_PASS})
    # World UP -> ego DOWN, world LEFT -> ego RIGHT.
    assert adjacent_items(state, 1, _mask()) == [(DOWN, KICK, (7, 8)), (RIGHT, BOMB_PASS, (8, 7))]
    state = _state(p1=(8, 8), items={(0, 8): KICK, (8, 0): KICK})
    assert adjacent_items(state, 1, _mask()) == []


# ----------------------------------------------------------------------------------------------------------
# synthetic records for the swap tests
# ----------------------------------------------------------------------------------------------------------

TILE = (3, 4)


def _record(
    match: int,
    ego_move: int = RIGHT,
    seat: int = 0,
    ptype: int = KICK,
    can_kick: bool = False,
    bomb_pass: bool = False,
    blast_radius: int = 1,
    move_mask: np.ndarray | None = None,
    tile: tuple[int, int] = TILE,
) -> ItemRecord:
    spatial = np.zeros((SPATIAL_CHANNELS, 9, 9), dtype=np.float32)
    spatial[CH_POWERUP_BASE + ptype - 1, tile[0], tile[1]] = 1.0
    return ItemRecord(
        match=match, tick=8 * match, seat=seat, ego_move=ego_move, ptype=ptype, ego_tile=tile,
        can_kick=can_kick, bomb_pass=bomb_pass, blast_radius=blast_radius, max_bombs=1, speed=0.1,
        spatial=spatial, scalars=np.zeros(19, dtype=np.float32), critic=np.zeros(4, dtype=np.float32),
        move_mask=_mask() if move_mask is None else move_mask, bomb_mask=np.array([True, False]),
    )


class _StubPolicy(ActorCriticNetwork):
    """Movement logits are 0 except RIGHT = sum over types of weight * spatial[power-up channel of type, 3, 4]
    plus ``bit_weight`` times the first privileged bit."""

    def __init__(self, weights: dict[int, float], bit_weight: float = 0.0) -> None:
        super().__init__()
        self.weights = dict(weights)
        self.bit_weight = bit_weight

    def forward(self, spatial, scalars, bits=None):  # type: ignore[override]
        batch = spatial.shape[0]
        move = torch.zeros(batch, 5)
        for ptype, weight in self.weights.items():
            move[:, RIGHT] = move[:, RIGHT] + weight * spatial[:, CH_POWERUP_BASE + ptype - 1, 3, 4]
        if bits is not None:
            move[:, RIGHT] = move[:, RIGHT] + self.bit_weight * bits[:, 0]
        return move, torch.zeros(batch, 2), torch.zeros(batch)


# ----------------------------------------------------------------------------------------------------------
# 2. swap geometry and aliasing
# ----------------------------------------------------------------------------------------------------------


def test_type_swap_touches_only_item_channels() -> None:
    """Contract: a swapped tensor differs from the original only in the nine power-up channels at the ego tile; that
    block is one-hot for a type and all zero for NONE; neither the input tensor nor a record is modified; a seat-1
    record's ego tile is the 180-degree-rotated world tile, on which the real observation holds the item."""
    rng = np.random.default_rng(0)
    spatial = (rng.random((3, SPATIAL_CHANNELS, 9, 9)) + 0.5).astype(np.float32)  # no zeros anywhere
    tiles = np.array([[3, 4], [0, 0], [8, 8]])
    original = spatial.copy()
    for variant, channel in [("NONE", None)] + sorted(CHANNEL_OF.items()):
        out = swap_powerup_channels(spatial, tiles, variant)
        assert out is not spatial
        assert np.array_equal(spatial, original)
        for k, (r, c) in enumerate(tiles):
            keep = np.ones((SPATIAL_CHANNELS, 9, 9), dtype=bool)
            keep[10:19, r, c] = False
            assert np.array_equal(out[k][keep], original[k][keep])
            block = out[k, 10:19, r, c]
            expected = np.zeros(9, dtype=np.float32)
            if channel is not None:
                expected[channel - 10] = 1.0
            assert np.array_equal(block, expected)

    # Seat 1 at world (5,5), BOMB_PASS at world (4,5): ego tile (4,3), taken from the real observation.
    state = _state(p0=(1, 1), p1=(5, 5), items={(4, 5): BOMB_PASS})
    obs_0, obs_1 = ObservationBuilder().build_both(state)
    obs_1["critic"] = np.zeros(4, dtype=np.float32)
    (rec,) = records_at_decision(0, state, 1, obs_1, {"move_mask": _mask(), "bomb_mask": np.array([True, True])})
    assert (rec.seat, rec.ego_move, rec.ptype, rec.ego_tile) == (1, DOWN, BOMB_PASS, (4, 3))
    assert obs_1["spatial"][CH_POWERUP_BASE + BOMB_PASS - 1, 4, 3] == 1.0
    assert obs_1["spatial"][CH_POWERUP_BASE:CH_POWERUP_BASE + 9].sum() == 1.0
    # Seat 0 at world (3,3), KICK at world (3,4): identity mapping.
    state = _state(items={(3, 4): KICK})
    obs_0, _ = ObservationBuilder().build_both(state)
    obs_0["critic"] = np.zeros(4, dtype=np.float32)
    (rec0,) = records_at_decision(7, state, 0, obs_0, {"move_mask": _mask(), "bomb_mask": np.array([True, True])})
    assert (rec0.match, rec0.tick, rec0.seat, rec0.ego_tile) == (7, state.tick, 0, (3, 4))
    # The record arrays are copies: mutating the observation afterwards does not change them.
    snapshot = rec0.spatial.copy()
    obs_0["spatial"][:] = -1.0
    assert np.array_equal(rec0.spatial, snapshot)

    # Probing leaves the records untouched.
    records = [_record(0), _record(1, ego_move=LEFT)]
    before = [r.spatial.copy() for r in records]
    type_swap_probe(_StubPolicy({KICK: math.log(3.0)}), records)
    for rec_, snap in zip(records, before):
        assert np.array_equal(rec_.spatial, snap)


# ----------------------------------------------------------------------------------------------------------
# 3. probe literals
# ----------------------------------------------------------------------------------------------------------

LN3 = math.log(3.0)


def test_type_swap_probe_stub_literals() -> None:
    """Contract: with RIGHT's logit a * KICK-channel, a = ln 3 and five legal moves, P_KICK(RIGHT) = 3/7 and
    P_NONE(RIGHT) = 1/5, so the delta is 8/35; with UP and DOWN masked they are 3/5 and 1/3. The probability read is
    that of the record's own ego move, under the record's mask."""
    policy = _StubPolicy({KICK: LN3})
    records = [_record(0), _record(1), _record(2)]
    res = type_swap_probe(policy, records)
    assert res["p"]["KICK"] == pytest.approx(3 / 7, abs=1e-6)
    assert res["p"]["NONE"] == pytest.approx(1 / 5, abs=1e-6)
    mean, se, n, m = res["delta"]["KICK"]
    assert (mean, n, m) == (pytest.approx(8 / 35, abs=1e-6), 3, 3)
    assert se == pytest.approx(0.0, abs=1e-6)
    assert res["delta"]["BLAST_UP"][0] == pytest.approx(0.0, abs=1e-7)
    assert set(res["delta"]) == set(CHANNEL_OF)

    masked = [_record(i, move_mask=_mask(UP, DOWN)) for i in range(2)]
    res = type_swap_probe(policy, masked)
    assert res["p"]["KICK"] == pytest.approx(3 / 5, abs=1e-6)
    assert res["p"]["NONE"] == pytest.approx(1 / 3, abs=1e-6)
    assert res["delta"]["KICK"][0] == pytest.approx(3 / 5 - 1 / 3, abs=1e-6)

    # The record's own move is read: LEFT has P_KICK = 1/7, P_NONE = 1/5, delta -2/35.
    # Matches: RIGHT 8/35 and LEFT -2/35 -> mean 3/35, SE = (10/35) / 2 = 1/7.
    mixed = [_record(0, ego_move=RIGHT), _record(1, ego_move=LEFT)]
    mean, se, n, m = type_swap_probe(policy, mixed)["delta"]["KICK"]
    assert mean == pytest.approx(3 / 35, abs=1e-6)
    assert se == pytest.approx(1 / 7, abs=1e-6)
    assert (n, m) == (2, 2)

    # A swap overwrites the original type: a record that holds BLAST_UP is evaluated as NONE and as KICK.
    held = [_record(0, ptype=BLAST_UP), _record(1, ptype=BLAST_UP)]
    res = type_swap_probe(_StubPolicy({KICK: LN3, BLAST_UP: math.log(100.0)}), held)
    assert res["p"]["NONE"] == pytest.approx(1 / 5, abs=1e-6)
    assert res["p"]["KICK"] == pytest.approx(3 / 7, abs=1e-6)
    assert res["p"]["BLAST_UP"] == pytest.approx(100 / 104, abs=1e-6)


def test_type_swap_probe_uses_recorded_critic_bits() -> None:
    """Contract: the probe feeds each record's own critic bits to the policy. With RIGHT's logit ln 3 * bit0, a record
    whose first bit is set has P_NONE(RIGHT) = 3/7 and one whose bit is clear has 1/5; the type swap changes neither."""
    policy = _StubPolicy({}, bit_weight=LN3)
    flagged = _record(0)
    flagged.critic = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    clear = _record(1)
    res = type_swap_probe(policy, [flagged, clear])
    assert res["p"]["NONE"] == pytest.approx((3 / 7 + 1 / 5) / 2, abs=1e-6)
    assert res["p"]["KICK"] == pytest.approx((3 / 7 + 1 / 5) / 2, abs=1e-6)
    assert res["delta"]["KICK"][0] == pytest.approx(0.0, abs=1e-7)


def test_type_swap_probe_empty_and_does_not_change_training_mode() -> None:
    """Contract: an empty record list gives NaN statistics with n = m = 0; the policy's train/eval mode is restored."""
    policy = _StubPolicy({KICK: LN3})
    policy.train()
    res = type_swap_probe(policy, [])
    mean, se, n, m = res["delta"]["KICK"]
    assert math.isnan(mean) and math.isnan(se) and (n, m) == (0, 0)
    assert policy.training
    type_swap_probe(policy, [_record(0)])
    assert policy.training
    policy.eval()
    type_swap_probe(policy, [_record(0)])
    assert not policy.training


# ----------------------------------------------------------------------------------------------------------
# 4. cluster statistic and eligibility filters
# ----------------------------------------------------------------------------------------------------------


def test_cluster_statistics_literals() -> None:
    """Contract: values are averaged within each match first, then over matches; SE = sd(match means, ddof 1) /
    sqrt(m); matches without records do not exist; m = 1 gives SE NaN; the eligibility filters drop records that
    already hold the stat (kick, pass) or whose blast radius is not 1."""
    # Match A {0.1, 0.3} -> 0.2, match B {0.5} -> 0.5: mean 0.35 (record mean would be 0.3), SE 0.15.
    mean, se, n, m = cluster_stat(np.array([0.1, 0.3, 0.5]), np.array([4, 4, 9]))
    assert mean == pytest.approx(0.35, abs=1e-12)
    assert se == pytest.approx(0.15, abs=1e-12)
    assert (n, m) == (3, 2)
    # Input order does not matter.
    mean, se, n, m = cluster_stat(np.array([0.5, 0.1, 0.3]), np.array([9, 4, 4]))
    assert (mean, se) == (pytest.approx(0.35, abs=1e-12), pytest.approx(0.15, abs=1e-12))
    # Three matches {1}, {2, 2, 2, 2}, {6}: means 1, 2, 6 -> mean 3, sd = sqrt(7), SE = sqrt(7/3).
    mean, se, n, m = cluster_stat(np.array([1.0, 2, 2, 2, 2, 6]), np.array([0, 1, 1, 1, 1, 2]))
    assert mean == pytest.approx(3.0, abs=1e-12)
    assert se == pytest.approx(math.sqrt(7 / 3), abs=1e-12)
    assert (n, m) == (6, 3)
    # One match: SE is NaN.
    mean, se, n, m = cluster_stat(np.array([0.2, 0.4]), np.array([5, 5]))
    assert mean == pytest.approx(0.3, abs=1e-12) and math.isnan(se) and (n, m) == (2, 1)
    # Single record.
    mean, se, n, m = cluster_stat(np.array([0.7]), np.array([3]))
    assert mean == pytest.approx(0.7, abs=1e-12) and math.isnan(se) and (n, m) == (1, 1)
    # Empty.
    mean, se, n, m = cluster_stat(np.array([]), np.array([], dtype=int))
    assert math.isnan(mean) and math.isnan(se) and (n, m) == (0, 0)

    # Weights: KICK 3, BOMB_PASS 2, BLAST_UP 6 on RIGHT with five legal moves: P = w / (4 + w), NONE = 1/5.
    #   deltas: KICK 8/35, BOMB_PASS 1/3 - 1/5 = 2/15, BLAST_UP 3/5 - 1/5 = 2/5.
    # With UP and DOWN masked: P = w / (2 + w), NONE = 1/3: KICK 4/15, BOMB_PASS 1/6, BLAST_UP 5/12.
    policy = _StubPolicy({KICK: math.log(3.0), BOMB_PASS: math.log(2.0), BLAST_UP: math.log(6.0)})
    r0 = _record(0)
    r1 = _record(1, can_kick=True, bomb_pass=True, blast_radius=2, move_mask=_mask(UP, DOWN))
    r2 = _record(2, can_kick=True)
    res = type_swap_probe(policy, [r0, r1, r2])
    # Unfiltered KICK: matches 8/35, 4/15, 8/35.
    assert res["delta"]["KICK"][0] == pytest.approx((8 / 35 + 4 / 15 + 8 / 35) / 3, abs=1e-6)
    # Eligible KICK: only r0 (r1, r2 hold a kick).
    mean, se, n, m = res["delta_eligible"]["KICK"]
    assert (mean, n, m) == (pytest.approx(8 / 35, abs=1e-6), 1, 1) and math.isnan(se)
    # Eligible BOMB_PASS: r0 and r2 (r1 holds the pass), both 2/15.
    mean, se, n, m = res["delta_eligible"]["BOMB_PASS"]
    assert (mean, n, m) == (pytest.approx(2 / 15, abs=1e-6), 2, 2) and se == pytest.approx(0.0, abs=1e-6)
    # Eligible BLAST_UP: radius 1 only, r0 and r2 (r1 has radius 2), both 2/5.
    mean, se, n, m = res["delta_eligible"]["BLAST_UP"]
    assert (mean, n, m) == (pytest.approx(2 / 5, abs=1e-6), 2, 2) and se == pytest.approx(0.0, abs=1e-6)
    # Rewarded eligible, per record: r0 (8/35 + 2/15) / 2 = 19/105, r1 none, r2 pass only 2/15 = 14/105.
    # Matches 0 and 2: mean 33/210 = 11/70, SE = (5/105) / 2 = 1/42.
    mean, se, n, m = res["delta_rewarded_eligible"]
    assert mean == pytest.approx(11 / 70, abs=1e-6)
    assert se == pytest.approx(1 / 42, abs=1e-6)
    assert (n, m) == (2, 2)
    # Eligible lists exist only for the three typed groups.
    assert set(res["delta_eligible"]) == {"KICK", "BOMB_PASS", "BLAST_UP"}


# ----------------------------------------------------------------------------------------------------------
# 5. paired difference
# ----------------------------------------------------------------------------------------------------------


def test_paired_policy_difference_identity() -> None:
    """Contract: a policy paired with itself has delta 0 and SE 0 in every group; a = ln 3 against a = 0 gives the
    literal 8/35 for KICK, and the reverse pairing the negative."""
    records = [_record(0), _record(1), _record(2)]
    same = _StubPolicy({KICK: LN3})
    res = paired_policy_difference(same, same, records)
    for variant in CHANNEL_OF:
        mean, se, n, m = res["delta"][variant]
        assert (mean, se, n, m) == (0.0, 0.0, 3, 3)
    for name, stat in res["delta_eligible"].items():
        assert stat[0] == 0.0 and stat[1] == 0.0
    assert res["delta_rewarded_eligible"][0] == 0.0 and res["delta_rewarded_eligible"][1] == 0.0

    flat = _StubPolicy({})
    res = paired_policy_difference(same, flat, records)
    mean, se, n, m = res["delta"]["KICK"]
    assert mean == pytest.approx(8 / 35, abs=1e-6) and se == pytest.approx(0.0, abs=1e-6) and (n, m) == (3, 3)
    assert res["delta"]["BOMB_PASS"][0] == pytest.approx(0.0, abs=1e-7)
    assert res["delta_eligible"]["KICK"][0] == pytest.approx(8 / 35, abs=1e-6)
    assert res["delta_rewarded_eligible"][0] == pytest.approx(4 / 35, abs=1e-6)  # (8/35 + 0) / 2 per record
    res = paired_policy_difference(flat, same, records)
    assert res["delta"]["KICK"][0] == pytest.approx(-8 / 35, abs=1e-6)


# ----------------------------------------------------------------------------------------------------------
# 6. collection, determinism, persistence
# ----------------------------------------------------------------------------------------------------------

COLLECT_MATCHES = 4
COLLECT_TICKS = 600


def _collection_policy() -> ActorCriticNetwork:
    torch.manual_seed(123)
    policy = ActorCriticNetwork()
    policy.eval()
    return policy


def _replay_decisions(policy: ActorCriticNetwork, num_matches: int, seed: int, max_ticks: int):
    """Independent replay of the collection loop: yields (match, state clone, obs per seat, masks per seat)."""
    envs = [
        BombermanMatchEnv(
            seed=seed + i, escape_guidance_prob=0.0, max_episode_ticks=max_ticks, opponent_mix=(1.0, 0.0, 0.0),
            audit_deaths=False, sudden_death_start=2400, double_ko_tiebreak=True,
        )
        for i in range(num_matches)
    ]
    obs = [[None] * num_matches for _ in range(2)]
    masks = [[None] * num_matches for _ in range(2)]
    done = [False] * num_matches
    for i, env in enumerate(envs):
        obs[0][i], masks[0][i], obs[1][i], masks[1][i], _ = env.reset(seed=seed + i)
    out = []
    with torch.no_grad():
        torch.manual_seed(seed)
        for _ in range(max_ticks + 1):
            active = [i for i in range(num_matches) if not done[i]]
            if not active:
                break
            for i in active:
                out.append((
                    i,
                    envs[i].env.state.clone(),
                    [{k: v.copy() for k, v in obs[s][i].items()} for s in (0, 1)],
                    [{k: v.copy() for k, v in masks[s][i].items()} for s in (0, 1)],
                ))
            acts_0 = _policy_actions(policy, obs[0], masks[0], active)
            acts_1 = _policy_actions(policy, obs[1], masks[1], active)
            for pos, i in enumerate(active):
                a0 = (int(acts_0[pos, 0]), int(acts_0[pos, 1]))
                a1 = (int(acts_1[pos, 0]), int(acts_1[pos, 1]))
                o0, _, term, trunc, _, m0, o1, m1 = envs[i].step(a0, a1)
                if term or trunc:
                    done[i] = True
                else:
                    obs[0][i], masks[0][i], obs[1][i], masks[1][i] = o0, m0, o1, m1
    return out


def _assert_records_equal(a: list[ItemRecord], b: list[ItemRecord]) -> None:
    assert len(a) == len(b)
    for x, y in zip(a, b):
        for field in ("match", "tick", "seat", "ego_move", "ptype", "can_kick", "bomb_pass", "blast_radius", "max_bombs"):
            assert getattr(x, field) == getattr(y, field), field
        assert tuple(x.ego_tile) == tuple(y.ego_tile)
        assert np.float64(x.speed).tobytes() == np.float64(y.speed).tobytes()
        for field in ("spatial", "scalars", "critic", "move_mask", "bomb_mask"):
            ax, ay = getattr(x, field), getattr(y, field)
            assert ax.dtype == ay.dtype and ax.shape == ay.shape, field
            assert ax.tobytes() == ay.tobytes(), field


def test_collect_item_records_deterministic_and_roundtrip(tmp_path) -> None:
    """Contract: collection is seed-deterministic; ``save_records`` / ``load_records`` round-trip bit for bit (also
    for an empty list); every record is an adjacent-item decision of its own seat, the set of records equals the set
    of adjacent items over an independent replay of the same matches, and its arrays equal the observation."""
    policy = _collection_policy()
    first = collect_item_records(policy, COLLECT_MATCHES, seed=40, max_episode_ticks=COLLECT_TICKS)
    second = collect_item_records(_collection_policy(), COLLECT_MATCHES, seed=40, max_episode_ticks=COLLECT_TICKS)
    assert len(first) > 0
    _assert_records_equal(first, second)

    path = tmp_path / "records.npz"
    save_records(str(path), first)
    _assert_records_equal(first, load_records(str(path)))
    save_records(str(tmp_path / "empty.npz"), [])
    assert load_records(str(tmp_path / "empty.npz")) == []

    # Independent replay.
    expected = []
    by_key: dict[tuple[int, int, int], list[ItemRecord]] = {}
    for rec in first:
        by_key.setdefault((rec.match, rec.tick, rec.seat), []).append(rec)
    for match, state, obs, masks in _replay_decisions(policy, COLLECT_MATCHES, 40, COLLECT_TICKS):
        for seat in (0, 1):
            items = adjacent_items(state, seat, masks[seat]["move_mask"])
            recs = by_key.pop((match, state.tick, seat), [])
            assert len(recs) == len(items)
            for (ego_move, ptype, world_tile), rec in zip(items, recs):
                expected.append(rec)
                assert (rec.ego_move, rec.ptype) == (ego_move, ptype)
                player = state.players[seat]
                assert rec.ego_tile == (world_tile if seat == 0 else (8 - world_tile[0], 8 - world_tile[1]))
                assert (rec.can_kick, rec.bomb_pass) == (player.can_kick, player.bomb_pass)
                assert (rec.blast_radius, rec.max_bombs) == (player.blast_radius, player.max_bombs)
                assert rec.speed == player.speed
                assert np.array_equal(rec.spatial, obs[seat]["spatial"])
                assert np.array_equal(rec.scalars, obs[seat]["scalars"])
                assert np.array_equal(rec.critic, obs[seat]["critic"])
                assert np.array_equal(rec.move_mask, masks[seat]["move_mask"])
                assert np.array_equal(rec.bomb_mask, masks[seat]["bomb_mask"])
                assert rec.spatial[CH_POWERUP_BASE + ptype - 1, rec.ego_tile[0], rec.ego_tile[1]] == 1.0
    assert not by_key, "records exist at decisions the replay does not have"
    assert len(expected) == len(first)


def test_collect_item_records_validates_arguments() -> None:
    """Contract: a non-positive match count is rejected, as in ``evaluate_policy``."""
    with pytest.raises(ValueError):
        collect_item_records(_collection_policy(), 0, seed=0)
    with pytest.raises(ValueError):
        collect_item_records(_collection_policy(), -1, seed=0)


# ----------------------------------------------------------------------------------------------------------
# 7. CLI
# ----------------------------------------------------------------------------------------------------------


def test_probe_items_cli(tmp_path, capsys) -> None:
    """Contract: ``--collect-with`` collects, saves and probes; ``--states`` with ``--checkpoint`` (and optionally
    ``--compare``) loads and probes; ``--json-out`` writes ``{"args", "results"}``; a missing file exits non-zero."""
    import probe_items

    torch.manual_seed(1)
    ckpt_a = tmp_path / "a.pt"
    ckpt_b = tmp_path / "b.pt"
    torch.save(ActorCriticNetwork().state_dict(), ckpt_a)
    torch.manual_seed(2)
    torch.save(ActorCriticNetwork().state_dict(), ckpt_b)

    states = tmp_path / "states.npz"
    out1 = tmp_path / "collect.json"
    argv = [
        "--collect-with", str(ckpt_a), "--matches", str(COLLECT_MATCHES), "--seed", "40",
        "--max-ticks", str(COLLECT_TICKS), "--save-states", str(states), "--json-out", str(out1),
    ]
    assert probe_items.main(argv) == 0
    saved = load_records(str(states))
    payload = json.loads(out1.read_text())
    assert set(payload) == {"args", "results"}
    assert payload["args"]["matches"] == COLLECT_MATCHES
    assert payload["results"]["n_records"] == len(saved) > 0
    assert "delta" in payload["results"]["probe"]

    out2 = tmp_path / "compare.json"
    assert probe_items.main(["--states", str(states), "--checkpoint", str(ckpt_a), "--compare", str(ckpt_b),
                             "--json-out", str(out2)]) == 0
    payload = json.loads(out2.read_text())
    assert set(payload) == {"args", "results"}
    results = payload["results"]
    assert results["n_records"] == len(saved)
    assert set(results) >= {"probe", "probe_b", "paired"}
    assert set(results["paired"]["delta"]) == set(CHANNEL_OF)

    # The same checkpoint against itself pairs to exactly zero.
    out3 = tmp_path / "self.json"
    assert probe_items.main(["--states", str(states), "--checkpoint", str(ckpt_a), "--compare", str(ckpt_a),
                             "--json-out", str(out3)]) == 0
    paired = json.loads(out3.read_text())["results"]["paired"]
    assert all(stat[0] == 0.0 for stat in paired["delta"].values())

    # Missing inputs exit non-zero.
    assert probe_items.main(["--states", str(tmp_path / "nope.npz"), "--checkpoint", str(ckpt_a)]) != 0
    assert probe_items.main(["--states", str(states), "--checkpoint", str(tmp_path / "nope.pt")]) != 0
    assert probe_items.main(["--collect-with", str(tmp_path / "nope.pt"), "--matches", "1"]) != 0
    assert "error" in capsys.readouterr().err

    # Neither a collection nor a states file, or states without a checkpoint: argument error.
    with pytest.raises(SystemExit) as exc:
        probe_items.main([])
    assert exc.value.code != 0
    with pytest.raises(SystemExit) as exc:
        probe_items.main(["--states", str(states)])
    assert exc.value.code != 0
