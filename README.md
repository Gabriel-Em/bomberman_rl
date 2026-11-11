# Bomberman RL

A high-performance, deterministic 1v1 Multi-Agent Reinforcement Learning (MARL) Bomberman simulation platform featuring multi-process self-play Proximal Policy Optimization (PPO), real-time Pygame telemetry visualization, and frame-accurate forensic replay analysis.

---

## Table of Contents

- [Features](#features)
- [Architecture & Package Layout](#architecture--package-layout)
- [Installation & Environment Setup](#installation--environment-setup)
- [Training](#training)
  - [Quickstart Training](#quickstart-training)
  - [Command-Line Arguments](#command-line-arguments)
  - [Self-Play & Checkpointing Workflow](#self-play--checkpointing-workflow)
  - [Reward Function](#reward-function)
  - [Action Masks & Escape Guidance](#action-masks--escape-guidance)
  - [Evaluating a Policy](#evaluating-a-policy)
  - [Archiving Training Runs](#archiving-training-runs)
- [Interactive Visualizer & Replay Player](#interactive-visualizer--replay-player)
  - [Viewing Replays](#viewing-replays)
  - [Live Agent vs Agent](#live-agent-vs-agent)
  - [Human vs Agent](#human-vs-agent)
  - [Interactive Controls & Shortcuts](#interactive-controls--shortcuts)
  - [Visualizer CLI Arguments](#visualizer-cli-arguments)
- [Testing & Verification](#testing--verification)

---

## Features

- **Headless Deterministic Engine:** Pure NumPy/Python 9x9 grid simulation with continuous sub-tile movement, blast raycasting, chain explosions with initiator credit, and power-ups (bomb count, blast range, speed, kick, bomb pass, shield).
- **MARL Vectorized Training:** High-throughput `AsyncVectorEnv` and `SyncVectorEnv` supporting batched CPU multi-process game environments.
- **Self-Play PPO:** Actor-Critic network with residual convolutional spatial encoders, ego-centric rotation invariants, and opponent snapshot pool sampling to mitigate non-stationarity and policy cycling.
- **Real-Time Telemetry & Replay HUD:** 1280x760 60 FPS Pygame telemetry visualizer featuring arena rendering, value function $V(s)$ sparklines, policy distribution bar charts, danger heatmaps, reachable safe-space overlays, and interactive frame scrubbing.
- **Bit-Exact Replay Recording:** Serialized `.npz` replay episodes storing bit-exact game state transitions, action distributions, critic values, and reward telemetry for forensic debugging.

---

## Architecture & Package Layout

```
bomberman_rl/
├── engine/               # Core deterministic game simulation
│   ├── config.py         # Grid dimensions, tick rates, tile types, actions, constants
│   ├── env.py            # Gymnasium-compatible 1v1 Bomberman environment
│   ├── physics.py        # Raycasting, explosions, collision detection
│   └── state.py          # Dataclasses: GameState, PlayerState, BombState
├── rl/                   # Reinforcement learning representations
│   ├── action_filter.py  # In-place suicidal bomb filtering and invalid action masking
│   ├── observation.py    # Spatial tensor feature builder and BFS danger maps
│   └── rewards.py        # Zero-sum terminal outcome, brick subsidy, stat PBRS, per-component telemetry
├── training/             # PPO self-play pipeline & vectorization
│   ├── archive.py        # Snapshot & replay archival and compression utilities
│   ├── diagnostics.py    # Per-match outcome telemetry (kills, suicides, timeouts) and aggregation
│   ├── evaluation.py     # Batched policy evaluation under training-identical masks
│   ├── network.py        # Actor-Critic CNN architecture with dual action heads
│   ├── ppo_trainer.py    # Multi-generation self-play PPO trainer
│   └── vec_env.py        # Async multi-process and synchronous vector environments
├── replays/              # Trajectory serialization and inspection
│   └── recorder.py       # ReplayRecorder & ReplayEpisode npz loader/saver
└── visualizer/           # Pygame HUD and playback interface
    ├── play_interactive.py # Unified CLI for human play, bot matches, and replay inspection
    └── renderer.py       # 1280x760 rendering loop, overlays, and scrubber UI
train.py                  # CLI training entrypoint
archive.py                # Standalone CLI training archival utility
replay.py                 # Fast CLI replay runner (plays latest replay by default)
evaluate.py               # CLI policy evaluation (win/loss/draw, kill, suicide, timeout rates)
tests/                    # Test suite covering engine, physics, RL, and replays
```

---

## Installation & Environment Setup

### Requirements
- Python 3.10+ (tested with Python 3.12)
- PyTorch >= 2.0.0
- Gymnasium >= 0.29.0
- NumPy >= 1.24.0
- Pygame >= 2.5.0
- Pytest >= 7.0.0

### Setup

```bash
# Clone repository
git clone https://github.com/your-username/bomberman_rl.git
cd bomberman_rl

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## Training

The training pipeline uses multi-process vectorized self-play PPO. The learning agent samples opponents from a historical snapshot pool of previous generations to ensure robust strategy evaluation.

### Quickstart Training

Start self-play training with 8 parallel environments:

```bash
python train.py --num-envs 8 --total-generations 500
```

Resume training from the latest checkpoint:

```bash
python train.py --resume latest --total-generations 500
```

Resume training from a specific checkpoint:

```bash
python train.py --resume checkpoints/checkpoint_gen_0150.pt --total-generations 500
```

Run training on GPU with custom rollout lengths:

```bash
python train.py --device cuda --num-envs 16 --rollout-steps 256 --total-generations 1000
```

Run synchronous in-process training (useful for debugging without multiprocessing):

```bash
python train.py --sync --num-envs 4
```

### Command-Line Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--total-generations` | `int` | `500` | Total self-play generations to run. |
| `--num-envs` | `int` | `8` | Number of parallel game environments on CPU workers. |
| `--rollout-steps` | `int` | `128` | Decision steps collected per environment per generation (each decision spans up to 8 physics ticks). |
| `--lr` | `float` | `3e-4` | Learning rate for Adam optimizer. |
| `--num-epochs` | `int` | `4` | PPO optimization epochs per generation. |
| `--minibatch-size` | `int` | `64` | Minibatch size for gradient descent steps. |
| `--checkpoint-dir` | `str` | `./checkpoints` | Target directory for saving model weight snapshots (`.pt`). |
| `--replays-dir` | `str` | `./replays` | Target directory for automated showcase replays (`.npz`). |
| `--showcase-interval` | `int` | `10` | Frequency (generations) between automated match recordings. |
| `--resume` | `str` | `None` | Resume training from checkpoint file path or `'latest'`. When omitted, unarchived training data from stopped runs is removed to start clean. |
| `--archive-first` | flag | `False` | Automatically archive previous checkpoints and replays to `./archives` before training. |
| `--device` | `str` | `cuda`/`cpu` | Compute device (`cpu` or `cuda`). Auto-detects CUDA when available. |
| `--sync` | flag | `False` | Run synchronous vector env instead of asynchronous multi-process. |
| `--seed` | `int` | `42` | Global random seed for reproducible initialization. |

### Self-Play & Checkpointing Workflow

1. **Snapshot Checkpointing:** At the end of each generation, agent weights are serialized to `--checkpoint-dir` (`checkpoint_gen_XXXX.pt`).
2. **Opponent Sampling:** At every episode reset each environment draws its opponent from the league mix: 70% the current policy, 20% a past checkpoint (the latest policy when none exists), 10% the heuristic baseline. The mix is configurable through the `opponent_mix` argument of `PPOTrainer`, `SyncVectorEnv` and `AsyncVectorEnv` as `(latest, checkpoint, heuristic)` probabilities.
3. **Replays:** Each generation saves the episode with the highest interest score as `gen_XXXX_score_<score>.npz`, and one finished episode drawn uniformly at random as `gen_XXXX_sample_<end_reason>.npz`. The uniform sample is an unbiased view of typical play. The newest 100 replays are retained. Replays record the actions both seats actually played on every physics tick (20 fps, one frame per tick), including the heuristic opponent's and any move the flame guard replaced with `NOOP`.
4. **Generation Summary:** Every generation prints `Kills | Suicides | Timeouts | Bricks/match | Len | Escape | Reversal` computed over all episodes that finished during the rollout. `Escape` is the own-bomb escape rate, `1 - suicides / bombs placed` (both seats pooled), and `Reversal` is the move-reversal rate, the share of chosen moves that are the opposite of the previous chosen move (UP/DOWN or LEFT/RIGHT). A kill is a death on a flame tile carrying the opponent's owner bit (chain reactions credit their initiator); a suicide is a death caused only by the player's own flames.

### Reward Function

For player `i` on each transition `(s, a, s')`:

```
r_i = R_term_i + R_brick_i + F_i
```

- **`R_term` (zero-sum outcome):** paid only on the terminal transition. `+1` to the survivor, `-1` to the eliminated player regardless of whose flame caused the elimination, `0` for a double KO or the `MAX_TICKS` draw.
- **`R_brick`:** `0.02` per brick destroyed by a flame carrying player `i`'s owner bit. The total subsidy over a full map is below the win reward.
- **`F` (stat shaping):** potential-based, `F = gamma * Phi(s') - Phi(s)` with `Phi = 0` on terminal transitions, where `Phi` rewards blast radius, bomb count, speed, kick, bomb pass and shield. Discounted shaping telescopes, so it does not change the optimal policy.

Episodes shortened by `max_episode_ticks` are bootstrapped with `gamma^elapsed_ticks * V(final state)` (`elapsed_ticks` is the length of the final decision); the genuine `MAX_TICKS` limit is a zero-reward draw.

### Decision Interval

Each environment step is one *decision*: the chosen ego action is held for up to `k = DECISION_INTERVAL_TICKS = 8` physics ticks (`decision_interval` argument of `BombermanMatchEnv`, `SyncVectorEnv`, `AsyncVectorEnv` and `PPOTrainer`). At base speed one decision moves a player one tile.

- **Bomb placement** happens on the first tick of the decision only; the move repeats on every tick.
- **Placement hold:** a policy-controlled seat whose bomb action is `PLACE_BOMB` does not move: its move is `NOOP` for the whole decision, so the placer ends the decision on its own bomb tile, which is the precondition of the placement-safety mask. The network enforces this by drawing the bomb action first and the move from the distribution conditioned on it (a placing row can only choose `NOOP`), and the environment enforces it for every caller. `PLACE_BOMB` is legal only where `NOOP` is a legal move, so a seat whose `NOOP` is masked (escape guidance) cannot place. The heuristic opponent is exempt.
- **Flame guard:** on every tick a policy-controlled player's held move is replaced with `NOOP` if it would put the player's centre on a burning tile it is not already standing on. Shielded players are exempt. The heuristic opponent is not held: it chooses a fresh action every tick.
- **Early end:** a decision stops as soon as the episode ends, so only the last decision of an episode can be shorter than `k` ticks (`info["elapsed_ticks"]`).
- **Discounting:** `gamma` is per tick. The reward of a decision is `sum_j gamma^j * r_j` over its ticks, and GAE discounts decisions with `gamma^k` (`PPOTrainer.decision_gamma`). Stat shaping still telescopes. Episodes shortened by `max_episode_ticks` are bootstrapped with `gamma^elapsed_ticks * V(final state)`.
- **Telemetry:** `info["frames"]` lists the pre-tick state, the executed ego actions and the per-tick reward components of every tick, and `step_rewards_p0` / `step_rewards_p1` are the undiscounted component sums over the decision. Checkpoint opponents act once per decision.

### Action Masks & Escape Guidance

Masks are applied to the policy logits during both rollout and update:

- **Permanent masks:** moves that step into a flame tile or are blocked are masked (skipped while shielded). Bomb placement is masked when the bomb capacity is reached, a bomb or flame already occupies the tile, or the placement would leave the placing player without an escape.
- **Escape guidance (annealed):** when the player stands in a bomb's blast zone, then with probability `p` standing still and moves that do not lead toward the nearest escape tile are also masked. `p` is a pure function of the generation index: `0.5` at generation 0, decreasing linearly to `0.0` at generation 100 and staying at `0.0` afterwards. Evaluation runs with `p = 0`.

### Commitment-Safe Pruning

Because a decision holds its action for `k` ticks, a single choice can be impossible to take back. After the masks above are computed, every policy-controlled seat gets a second, decision-level pass (`prune_committed_fatal_actions`) that removes each legal action that is **fatal**: under the model below, either the player dies during the `k` ticks of the decision, or at the end of the decision no *timed escape* exists from its position. Reset and every step return the pruned masks, so rollout, PPO update and evaluation see identical masks. The heuristic seat keeps the unpruned masks.

Model:

- Bombs explode at the chain-aware ticks of the danger map (`explosion_ticks_from_danger`). `PLACE_BOMB` adds the placer's new bomb with a full fuse at its tile and recomputes the danger map; the placer then holds position for the decision.
- The opponent is inert: it places no bombs, kicks nothing and does not move.
- The player executes its move for `k` ticks on a clone, applying the per-tick flame guard, and dies if its floor tile is burning and it has no shield.
- A timed escape (`has_timed_escape`) is a 4-connected path over empty tiles (bomb tiles only with bomb-pass) to a tile with no pending blast, no flame and no bomb, on which every tile, the start tile included, is left no later than the tick it starts burning. Crossing a tile takes `1 / (speed * 0.05)` ticks and leaving the start tile takes the exact distance to its boundary along the first step. A tie (leaving on the explosion tick) counts as left in time, so borderline actions are kept.
- A shielded player whose shield covers the decision is not pruned. Pruning is skipped for moves when no tile within `ceil(k * speed * 0.05) + 1` of the player has danger or flame, and for `PLACE_BOMB` when no other bomb or flame exists.
- If every legal move is fatal the decision is *doomed* and the masks are left unchanged. A pruned `NOOP` also removes `PLACE_BOMB`, because placing includes the hold.

`own_bomb_escape_rate` therefore measures the integrity of this filter plus traps set by the opponent's new bombs and kicks, which the model does not foresee. `pruned_decision_rate` and `doomed_decision_rate` (evaluation keys, pooled over policy seats) report the share of decisions at which at least one action was removed and the share that were doomed.

### Evaluating a Policy

`evaluate.py` plays full matches with the same masks as training (escape guidance `0`) and reports unbiased outcome statistics:

```bash
python evaluate.py --checkpoint latest --opponent heuristic --matches 32 --seed 0
python evaluate.py --checkpoint checkpoints/checkpoint_gen_0100.pt --opponent self
python evaluate.py --checkpoint latest --opponent checkpoints/checkpoint_gen_0050.pt
python evaluate.py --checkpoint latest --opponent self --greedy
```

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--checkpoint` | `latest` | Checkpoint file, or `latest` for the newest in `--checkpoint-dir`. |
| `--opponent` | `heuristic` | `self`, `heuristic`, or a checkpoint file path. |
| `--matches` | `32` | Number of matches (advanced in lockstep with one batched forward pass per seat per decision step). |
| `--seed` | `0` | Evaluation seed; the same seed reproduces the same results. |
| `--checkpoint-dir` | `./checkpoints` | Directory searched for `latest`. |
| `--max-ticks` | engine `MAX_TICKS` | Episode tick limit. |
| `--device` | `cpu` | Compute device. |
| `--greedy` | off | Both policy seats play their argmax action instead of sampling. |
| `--greedy-move` | off | Both policy seats play their argmax move but sample the bomb action, so rare placements still occur. Exclusive with `--greedy`. |

Reported keys: `p0_win`, `p0_loss`, `draw`, `kill_rate`, `suicide_rate_any`, `timeout_rate`, `mean_ticks`, `mean_bricks`, `mean_tiles_visited_p0`, `mean_min_distance`, `own_bomb_escape_rate` and `move_reversal_rate` (defined as in the generation summary, over all matches; `0.0` when there are no bombs or moves), `mean_bombs_placed` (bombs placed per match, both seats pooled), `suicide_never_safe_per_bomb` and `suicide_reentry_per_bomb`, plus `pruned_decision_rate` and `doomed_decision_rate` (see Commitment-Safe Pruning). The two suicide keys split the suicides per bomb placed: `reentry` means the victim had stood on a blast-free tile since its latest own placement, `never_safe` means it had not. They sum to `1 - own_bomb_escape_rate` (both `0.0` when no bomb was placed). `move_reversal_rate` is informational: back-and-forth pacing on safe tiles is a legitimate way to wait, and in corridors a uniform walk already reverses about half the time. With `--opponent self`, `p0_suicide_share` (player 0's share of all suicides, `0.0` when there are none) is also reported. Comparing sampled and `--greedy` runs shows how much of the behavior comes from policy entropy rather than from the learned means. Full `--greedy` cannot show rare placements (the bomb head is a per-decision Bernoulli, so its argmax never places while P(place) < 0.5); `--greedy-move` is the diagnostic for the move head. The same function is available as `bomberman_rl.training.evaluation.evaluate_policy`.

### Archiving Training Runs

To archive checkpoints and generated replays without committing large binary files to Git, run the archive utility:

```bash
# Archive all current checkpoints and replays into a timestamped compressed bundle
python archive.py
```

This:
1. Moves all generated `.pt` models and `.npz` replays into a timestamped folder in `./archives/archive_YYYYMMDD_HHMMSS/`.
2. Creates a compressed `archive_YYYYMMDD_HHMMSS.tar.gz` archive.
3. Keeps the `.gitkeep` placeholders intact in `./replays` and `./checkpoints`.
4. Leaves the archive directory untracked by Git (enforced via `.gitignore`).

You can also archive automatically before starting a new training session:

```bash
python train.py --archive-first --num-envs 8 --total-generations 500
```

Or archive programmatically from Python:

```python
from bomberman_rl.training import archive_training_data

result = archive_training_data(
    checkpoint_dir="./checkpoints",
    replays_dir="./replays",
    archive_dir="./archives",
)
print(f"Archived {result['files_count']} files to {result['archive_tar']}")
```

---

## Interactive Visualizer & Replay Player

The visualizer provides a 1280x760 telemetry dashboard with live arena rendering, policy probability bars, $V(s)$ value critic history, and timeline scrubbing.

### Viewing Replays

To instantly play the most recent replay in `./replays/` without specifying arguments:

```bash
python replay.py
```

List all recorded replays with timestamps and file sizes:

```bash
python replay.py --list
```

Or view a specific replay trajectory:

```bash
python replay.py ./tests/fixtures/test_match.npz
```

You can also use the full module interface with custom options:

```bash
python -m bomberman_rl.visualizer.play_interactive --mode replay --replay ./tests/fixtures/test_match.npz
```

### Live Agent vs Agent

Run a live simulation between heuristic agents with real-time telemetry:

```bash
python -m bomberman_rl.visualizer.play_interactive --mode agent_vs_agent
```

Record the live match directly to an `.npz` file for later review:

```bash
python -m bomberman_rl.visualizer.play_interactive --mode agent_vs_agent --record ./replays/my_match.npz
```

### Human vs Agent

Play interactively against an agent:

```bash
python -m bomberman_rl.visualizer.play_interactive --mode human_vs_agent
```

### Interactive Controls & Shortcuts

#### Movement & Combat (Human Mode)
- `W` / `Up Arrow`: Move Up
- `S` / `Down Arrow`: Move Down
- `A` / `Left Arrow`: Move Left
- `D` / `Right Arrow`: Move Right
- `Space`: Place Bomb

#### Playback & Forensic Controls
- `Space`: Pause / Resume playback
- `Left Arrow` (when paused): Step backward 1 tick
- `Right Arrow` (when paused): Step forward 1 tick
- `Up Arrow`: Increase playback speed (0.25x -> 0.5x -> 1.0x -> 2.0x -> 4.0x)
- `Down Arrow`: Decrease playback speed
- `Mouse Click / Drag` on bottom timeline: Seek directly to any match tick
- `Esc`: Exit player

#### Diagnostic Overlays
- `1`: Toggle Danger Heatmap (danger radius & blast projection overlay)
- `2`: Toggle Reachable Safe Space (BFS flood-fill connectivity)
- `3`: Toggle Policy Direction Arrow (visual indicator of predicted move)
- `4`: Clear all diagnostic overlays

### Visualizer CLI Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--mode` | `choice` | `agent_vs_agent` | Playback mode: `replay`, `agent_vs_agent`, or `human_vs_agent`. |
| `--replay` | `str` | `None` | Path to `.npz` replay file to load (required in `replay` mode). |
| `--record` | `str` | `None` | Path to export recorded match trajectory. |
| `--speed` | `float` | `1.0` | Initial playback speed multiplier. |
| `--seed` | `int` | `42` | Random seed for procedural arena generation. |
| `--max_ticks` | `int` | `800` | Maximum match duration before timeout. |
| `--headless` | flag | `False` | Run in headless mode without opening a Pygame display. |

---

## Testing & Verification

The test suite covers physics edge cases, observation tensor correctness, reward shaping invariants, replay bit-exact roundtrips, and multi-process training rollouts.

Run the full test suite:

```bash
pytest
```

Run specific test modules:

```bash
# Engine physics and edge cases
pytest tests/test_engine_edge_cases.py

# Observation features, danger maps, and reward calculation
pytest tests/test_rl_observations_and_rewards.py

# Replay serialization, bit-exact roundtrip, and renderer HUD
pytest tests/test_replay_and_renderer.py

# Multi-process vectorization, network forward pass, and PPO training loop
pytest tests/test_training_pipeline.py
```
