"""Offline probe of how a policy's move toward an adjacent power-up depends on the power-up's type.

Decisions at which a power-up lies on an orthogonally adjacent tile (and the move onto it is legal) are collected
from self-play matches as ``ItemRecord`` snapshots. The probe then rewrites the nine power-up channels at the item's
tile in each snapshot (to nothing, or to each type in turn), reads the policy's masked move probability of the move
onto that tile, and reports the paired difference to the nothing-variant, clustered by match.

Nothing here is used by training or evaluation. Every forward pass is batched over all records.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from bomberman_rl.engine.config import GRID_SIZE, MAX_TICKS, MoveAction, PowerUpType
from bomberman_rl.engine.state import GameState
from bomberman_rl.rl.observation import CH_POWERUP_BASE, SCALAR_DIM, SPATIAL_CHANNELS, flip_action_to_ego
from bomberman_rl.training.evaluation import _policy_actions
from bomberman_rl.training.network import ActorCriticNetwork
from bomberman_rl.training.vec_env import BombermanMatchEnv

NUM_POWERUP_CHANNELS = 9
TYPE_NAMES: tuple[str, ...] = tuple(t.name for t in PowerUpType if t != PowerUpType.NONE)
VARIANTS: tuple[str, ...] = ("NONE",) + TYPE_NAMES
ELIGIBLE_TYPES: tuple[str, ...] = ("KICK", "BOMB_PASS", "BLAST_UP")

# World directions in the order ``adjacent_items`` reports them: (world move, row offset, column offset).
_WORLD_DIRECTIONS: tuple[tuple[int, int, int], ...] = (
    (int(MoveAction.UP), -1, 0),
    (int(MoveAction.DOWN), 1, 0),
    (int(MoveAction.LEFT), 0, -1),
    (int(MoveAction.RIGHT), 0, 1),
)

_INT_FIELDS = ("match", "tick", "seat", "ego_move", "ptype", "blast_radius", "max_bombs")
_ARRAY_FIELDS = ("spatial", "scalars", "critic", "move_mask", "bomb_mask")
_EMPTY_ARRAYS: dict[str, tuple[tuple[int, ...], Any]] = {
    "spatial": ((0, SPATIAL_CHANNELS, GRID_SIZE, GRID_SIZE), np.float32),
    "scalars": ((0, SCALAR_DIM), np.float32),
    "critic": ((0, 4), np.float32),
    "move_mask": ((0, 5), np.bool_),
    "bomb_mask": ((0, 2), np.bool_),
}


@dataclass
class ItemRecord:
    """One decision of one seat with a power-up on an adjacent tile whose move is legal.

    ``ego_move`` is the move onto the item in the seat's ego frame and ``ego_tile`` the item's (row, column) in
    the seat's spatial tensor. The arrays are copies taken at the decision."""

    match: int
    tick: int
    seat: int
    ego_move: int
    ptype: int
    ego_tile: tuple[int, int]
    can_kick: bool
    bomb_pass: bool
    blast_radius: int
    max_bombs: int
    speed: float
    spatial: np.ndarray
    scalars: np.ndarray
    critic: np.ndarray
    move_mask: np.ndarray
    bomb_mask: np.ndarray


def adjacent_items(
    state: GameState, seat: int, move_mask: np.ndarray
) -> list[tuple[int, int, tuple[int, int]]]:
    """``(ego_move, power-up type, world tile)`` for each orthogonal neighbour of the seat's tile that holds a
    power-up and whose ego move is legal in ``move_mask`` (the seat's own mask, in its ego frame).

    Entries follow the world direction order UP, DOWN, LEFT, RIGHT. A dead seat has none."""
    player = state.players[seat]
    if not player.alive:
        return []
    row, col = player.tile
    items: list[tuple[int, int, tuple[int, int]]] = []
    for world_move, d_row, d_col in _WORLD_DIRECTIONS:
        r, c = row + d_row, col + d_col
        if not (0 <= r < GRID_SIZE and 0 <= c < GRID_SIZE):
            continue
        ptype = int(state.powerups[r, c])
        if ptype == int(PowerUpType.NONE):
            continue
        ego_move = flip_action_to_ego((world_move, 0), seat)[0]
        if move_mask[ego_move]:
            items.append((ego_move, ptype, (r, c)))
    return items


def records_at_decision(
    match: int,
    state: GameState,
    seat: int,
    obs: dict[str, np.ndarray],
    masks: dict[str, np.ndarray],
) -> list[ItemRecord]:
    """One ``ItemRecord`` per adjacent item of ``seat`` at this decision; ``obs`` and ``masks`` are the seat's own
    observation (with its ``critic`` bits) and action masks. The arrays are copied."""
    items = adjacent_items(state, seat, masks["move_mask"])
    if not items:
        return []
    player = state.players[seat]
    records = []
    for ego_move, ptype, (r, c) in items:
        ego_tile = (r, c) if seat == 0 else (GRID_SIZE - 1 - r, GRID_SIZE - 1 - c)
        records.append(
            ItemRecord(
                match=match,
                tick=int(state.tick),
                seat=seat,
                ego_move=int(ego_move),
                ptype=int(ptype),
                ego_tile=ego_tile,
                can_kick=bool(player.can_kick),
                bomb_pass=bool(player.bomb_pass),
                blast_radius=int(player.blast_radius),
                max_bombs=int(player.max_bombs),
                speed=float(player.speed),
                spatial=np.array(obs["spatial"], copy=True),
                scalars=np.array(obs["scalars"], copy=True),
                critic=np.array(obs["critic"], copy=True),
                move_mask=np.array(masks["move_mask"], copy=True),
                bomb_mask=np.array(masks["bomb_mask"], copy=True),
            )
        )
    return records


def collect_item_records(
    policy: ActorCriticNetwork,
    num_matches: int,
    seed: int,
    sudden_death_start: int | None = 2400,
    double_ko_tiebreak: bool = True,
    max_episode_ticks: int = MAX_TICKS,
) -> list[ItemRecord]:
    """Play ``num_matches`` self-play matches with ``policy`` on both seats and record every adjacent-item decision
    of both seats.

    Matches are constructed, reset, seeded and sampled as ``evaluate_policy(..., opponent="self")`` does: match ``i``
    uses ``seed + i`` and the torch generator is seeded once with ``seed``. The policy's training mode and the global
    torch random state are restored on return."""
    if num_matches <= 0:
        raise ValueError("num_matches must be positive")
    envs = [
        BombermanMatchEnv(
            seed=seed + i,
            escape_guidance_prob=0.0,
            max_episode_ticks=max_episode_ticks,
            opponent_mix=(1.0, 0.0, 0.0),
            audit_deaths=False,
            sudden_death_start=sudden_death_start,
            double_ko_tiebreak=double_ko_tiebreak,
        )
        for i in range(num_matches)
    ]
    obs: list[list[Any]] = [[None] * num_matches, [None] * num_matches]
    masks: list[list[Any]] = [[None] * num_matches, [None] * num_matches]
    done = [False] * num_matches
    for i, env in enumerate(envs):
        obs[0][i], masks[0][i], obs[1][i], masks[1][i], _ = env.reset(seed=seed + i)

    records: list[ItemRecord] = []
    was_training = policy.training
    policy.eval()
    device = next(policy.parameters()).device
    cuda_devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=cuda_devices), torch.no_grad():
            torch.manual_seed(seed)
            for _ in range(max_episode_ticks + 1):
                active = [i for i in range(num_matches) if not done[i]]
                if not active:
                    break
                for i in active:
                    state = envs[i].env.state
                    for seat in (0, 1):
                        records.extend(records_at_decision(i, state, seat, obs[seat][i], masks[seat][i]))
                acts_0 = _policy_actions(policy, obs[0], masks[0], active)
                acts_1 = _policy_actions(policy, obs[1], masks[1], active)
                for pos, i in enumerate(active):
                    a0 = (int(acts_0[pos, 0]), int(acts_0[pos, 1]))
                    a1 = (int(acts_1[pos, 0]), int(acts_1[pos, 1]))
                    o0, _, terminated, truncated, _, m0, o1, m1 = envs[i].step(a0, a1)
                    if terminated or truncated:
                        done[i] = True
                    else:
                        obs[0][i], masks[0][i], obs[1][i], masks[1][i] = o0, m0, o1, m1
    finally:
        policy.train(was_training)
    return records


def save_records(path: str, records: list[ItemRecord]) -> None:
    """Write ``records`` to one ``.npz`` file (any record count, including none); ``load_records`` restores them
    bit for bit."""
    data: dict[str, np.ndarray] = {}
    for name in _INT_FIELDS:
        data[name] = np.array([getattr(r, name) for r in records], dtype=np.int64)
    data["ego_tile"] = np.array([r.ego_tile for r in records], dtype=np.int64).reshape(-1, 2)
    data["can_kick"] = np.array([r.can_kick for r in records], dtype=np.bool_)
    data["bomb_pass"] = np.array([r.bomb_pass for r in records], dtype=np.bool_)
    data["speed"] = np.array([r.speed for r in records], dtype=np.float64)
    for name in _ARRAY_FIELDS:
        if records:
            data[name] = np.stack([getattr(r, name) for r in records])
        else:
            shape, dtype = _EMPTY_ARRAYS[name]
            data[name] = np.zeros(shape, dtype=dtype)
    with open(path, "wb") as fh:
        np.savez(fh, **data)


def load_records(path: str) -> list[ItemRecord]:
    """Read the records written by ``save_records``."""
    with np.load(path, allow_pickle=False) as npz:
        data = {key: npz[key] for key in npz.files}
    count = len(data["match"])
    return [
        ItemRecord(
            **{name: int(data[name][k]) for name in _INT_FIELDS},
            ego_tile=(int(data["ego_tile"][k, 0]), int(data["ego_tile"][k, 1])),
            can_kick=bool(data["can_kick"][k]),
            bomb_pass=bool(data["bomb_pass"][k]),
            speed=float(data["speed"][k]),
            **{name: data[name][k].copy() for name in _ARRAY_FIELDS},
        )
        for k in range(count)
    ]


def cluster_stat(values: np.ndarray, matches: np.ndarray) -> tuple[float, float, int, int]:
    """``(mean, se, n, m)`` of per-record ``values`` clustered by match.

    Values are averaged within each match, then the ``m`` match means are averaged;
    ``se = sd(match means, ddof=1) / sqrt(m)``, NaN when ``m < 2``. ``n`` is the number of records. With no
    records every statistic but the counts is NaN."""
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0, 0
    _, inverse = np.unique(np.asarray(matches), return_inverse=True)
    inverse = inverse.reshape(-1)
    sums = np.bincount(inverse, weights=np.asarray(values, dtype=np.float64))
    counts = np.bincount(inverse)
    match_means = sums / counts
    m = len(match_means)
    se = float(np.std(match_means, ddof=1) / np.sqrt(m)) if m >= 2 else float("nan")
    return float(match_means.mean()), se, n, m


def swap_powerup_channels(spatial: np.ndarray, ego_tiles: np.ndarray, variant: str) -> np.ndarray:
    """A copy of ``spatial`` ``[N, C, H, W]`` whose nine power-up channels at each row's ego tile are zeroed and,
    for a type ``variant`` (a ``PowerUpType`` name), set to one-hot on that type; ``"NONE"`` leaves them zero.
    ``spatial`` is not modified."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    out = spatial.copy()
    rows = np.asarray(ego_tiles)[:, 0]
    cols = np.asarray(ego_tiles)[:, 1]
    index = np.arange(len(out))
    out[index, CH_POWERUP_BASE : CH_POWERUP_BASE + NUM_POWERUP_CHANNELS, rows, cols] = 0.0
    if variant != "NONE":
        out[index, CH_POWERUP_BASE + int(PowerUpType[variant]) - 1, rows, cols] = 1.0
    return out


def _variant_probabilities(policy: ActorCriticNetwork, records: list[ItemRecord]) -> dict[str, np.ndarray]:
    """Per variant, the probability of each record's ego move under the policy's masked move distribution, with the
    recorded masks and critic bits. The records are stacked once and each variant is one forward pass."""
    spatial = np.stack([r.spatial for r in records])
    scalars = np.stack([r.scalars for r in records])
    move_mask = np.stack([r.move_mask for r in records])
    bomb_mask = np.stack([r.bomb_mask for r in records])
    critic = np.stack([r.critic for r in records])
    tiles = np.array([r.ego_tile for r in records], dtype=np.intp)
    moves = np.array([r.ego_move for r in records], dtype=np.intp)
    rows = np.arange(len(records))
    out: dict[str, np.ndarray] = {}
    was_training = policy.training
    policy.eval()
    try:
        with torch.no_grad():
            for variant in VARIANTS:
                swapped = swap_powerup_channels(spatial, tiles, variant)
                _, _, _, probs = policy.get_action(
                    swapped, scalars, move_mask, bomb_mask, deterministic=True, bits=critic
                )
                out[variant] = probs["move"].cpu().numpy().astype(np.float64)[rows, moves]
    finally:
        policy.train(was_training)
    return out


def _deltas(probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: probs[name] - probs["NONE"] for name in TYPE_NAMES}


def _summarize(
    values: dict[str, np.ndarray], deltas: dict[str, np.ndarray], records: list[ItemRecord]
) -> dict[str, Any]:
    """Cluster the per-record ``values`` (per variant) and ``deltas`` (per type), overall and on the eligible
    subsets: KICK on records that do not hold a kick, BOMB_PASS on records without bomb pass, BLAST_UP on records
    with blast radius 1; the rewarded group is the per-record mean of the eligible KICK and BOMB_PASS deltas over the
    records eligible for at least one of them."""
    matches = np.array([r.match for r in records], dtype=np.int64)
    can_kick = np.array([r.can_kick for r in records], dtype=bool)
    bomb_pass = np.array([r.bomb_pass for r in records], dtype=bool)
    radius = np.array([r.blast_radius for r in records], dtype=np.int64)
    eligible = {"KICK": ~can_kick, "BOMB_PASS": ~bomb_pass, "BLAST_UP": radius == 1}

    kick_ok, pass_ok = eligible["KICK"], eligible["BOMB_PASS"]
    count = kick_ok.astype(np.int64) + pass_ok.astype(np.int64)
    rewarded = (kick_ok * deltas["KICK"] + pass_ok * deltas["BOMB_PASS"]) / np.maximum(count, 1)
    chosen = count > 0

    return {
        "n_records": len(records),
        "n_matches": int(len(np.unique(matches))),
        "p": {name: cluster_stat(arr, matches)[0] for name, arr in values.items()},
        "delta": {name: cluster_stat(deltas[name], matches) for name in TYPE_NAMES},
        "delta_eligible": {
            name: cluster_stat(deltas[name][eligible[name]], matches[eligible[name]]) for name in ELIGIBLE_TYPES
        },
        "delta_rewarded_eligible": cluster_stat(rewarded[chosen], matches[chosen]),
    }


def type_swap_probe(policy: ActorCriticNetwork, records: list[ItemRecord]) -> dict[str, Any]:
    """Probability of each record's ego move under every power-up variant (``NONE`` and the nine types), and the
    paired difference to ``NONE``.

    Returns ``p[variant]`` (match-clustered mean probability), ``delta[type] = (mean, se, n, m)`` for
    ``P_type - P_NONE``, ``delta_eligible`` for KICK (``can_kick`` False), BOMB_PASS (``bomb_pass`` False) and
    BLAST_UP (``blast_radius == 1``), and ``delta_rewarded_eligible``, the per-record mean of the eligible KICK and
    BOMB_PASS deltas pooled as one sample. ``se`` is the cluster standard error over matches (see ``cluster_stat``)."""
    if not records:
        probs = {name: np.zeros(0) for name in VARIANTS}
    else:
        probs = _variant_probabilities(policy, records)
    return _summarize(probs, _deltas(probs), records)


def paired_policy_difference(
    policy_a: ActorCriticNetwork, policy_b: ActorCriticNetwork, records: list[ItemRecord]
) -> dict[str, Any]:
    """The structure of ``type_swap_probe`` on the per-record difference of ``policy_a`` and ``policy_b``:
    ``delta`` is ``delta_a - delta_b`` per record and ``p[variant]`` is ``P_a - P_b`` (match-clustered mean)."""
    if not records:
        zeros = {name: np.zeros(0) for name in VARIANTS}
        return _summarize(zeros, _deltas(zeros), records)
    probs_a = _variant_probabilities(policy_a, records)
    probs_b = _variant_probabilities(policy_b, records)
    deltas_a, deltas_b = _deltas(probs_a), _deltas(probs_b)
    values = {name: probs_a[name] - probs_b[name] for name in VARIANTS}
    deltas = {name: deltas_a[name] - deltas_b[name] for name in TYPE_NAMES}
    return _summarize(values, deltas, records)
