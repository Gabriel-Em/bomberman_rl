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
  - [Sudden Death](#sudden-death)
  - [Double-KO Tie-Break](#double-ko-tie-break)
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
│   └── rewards.py        # Zero-sum terminal outcome, brick subsidy, stat shaping (PBRS or stat gain), per-component telemetry
├── training/             # PPO self-play pipeline & vectorization
│   ├── archive.py        # Snapshot & replay archival and compression utilities
│   ├── calibration.py    # Closed-form calibration of the critic's privileged-bit weights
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
| `--lr-final` | `float` | `None` | Let the learning rate of actor and critic fall linearly from `--lr` at generation 0 to this value at the last generation of `--total-generations`. Constant without it. |
| `--num-epochs` | `int` | `4` | PPO optimization epochs per generation. |
| `--minibatch-size` | `int` | `64` | Minibatch size for gradient descent steps. |
| `--gae-lambda` | `float` | `0.95` | Lambda of the generalized advantage estimator; lower values trade variance for bias. |
| `--checkpoint-dir` | `str` | `./checkpoints` | Target directory for saving model weight snapshots (`.pt`). |
| `--replays-dir` | `str` | `./replays` | Target directory for automated showcase replays (`.npz`). |
| `--showcase-interval` | `int` | `10` | Frequency (generations) between automated match recordings. |
| `--resume` | `str` | `None` | Resume training from checkpoint file path or `'latest'`. Without `--resume`, starting in non-empty checkpoint/replay folders stops with an error unless `--archive-first` or `--reset-checkpoints` is passed. |
| `--archive-first` | flag | `False` | Automatically archive previous checkpoints and replays to `./archives` before training. |
| `--reset-checkpoints` | flag | `False` | Explicitly delete existing checkpoints and replays and start fresh from Gen 0. |
| `--device` | `str` | `cuda`/`cpu` | Compute device (`cpu` or `cuda`). Auto-detects CUDA when available. |
| `--critic-calibration-generations` | `int` | `0` | Number of initial generations that freeze the actor and the whole critic while the privileged-bit weights are calibrated in closed form. |
| `--critic-warmup-generations` | `int` | `0` | Number of critic-only generations that follow the calibration generations; the actor stays frozen. |
| `--critic-epochs` | `int` | `--num-epochs` | PPO epochs per generation in which the critic is updated (1 to `--num-epochs`). The actor always takes `--num-epochs` epochs. |
| `--sync` | flag | `False` | Run synchronous vector env instead of asynchronous multi-process. |
| `--sudden-death-start` | `int` | `2400` | Tick of the first sudden-death fill event of every match (`-1` disables sudden death). See Sudden Death. |
| `--double-ko-tiebreak` | `{on,off}` | `on` | Resolve same-tick double eliminations by self-elimination then upgrade level. See Double-KO Tie-Break. |
| `--init-from` | `str` | `None` | Start a fresh run at generation 0 from the actor and critic in this folder, with empty optimizers. Not with `--resume`. |
| `--escape-guidance` | `{on,off}` | `on` | Force escape moves on part of the endangered decisions, annealed from 50% at generation 0 to none at generation 100. Use `off` with `--init-from` a policy that already escapes by itself. |
| `--ladder-every` | `int` | `0` | Play the current policy against `rule_bot` and `--ladder-opponents` after every N-th generation (`--ladder-seeds` boards, both seats). Results go to `ladder.jsonl`; the best generation is kept as `best_checkpoint.pt`. 0 disables. |
| `--fixed-opponents` | `str...` | none | Policy checkpoint files that play the whole checkpoint share of `--opponent-mix`, drawn uniformly, in place of the run's own 20 most recent checkpoints. |
| `--stat-reward` | `{gain,pbrs}` | `gain` | Stat shaping of the reward. `gain` pays the first step of each stat without discount or terminal payback; `pbrs` is the potential-based shaping. See Reward Function. |
| `--seed` | `int` | `42` | Global random seed. `train.py` seeds PyTorch and NumPy via `seed_everything(seed)`, and each environment derives the match seeds of every generation from `(seed, env_idx, generation)` via `np.random.SeedSequence` (independent of `--num-workers`), so a resumed run plays new boards. A resumed run does not continue the random stream of the previous run. |

### Self-Play & Checkpointing Workflow

1. **Snapshot Checkpointing & Decoupled Critic:** At the end of each generation, agent weights are serialized to `--checkpoint-dir` (`checkpoint_gen_XXXX.pt`). Training uses a decoupled asymmetric critic (`CriticNetwork`) with its own architecture, taking spatial representations, standard scalars, and 4 privileged ego-oriented critic bits (`self_doomed`, `opp_doomed`, `self_kill_op`, `opp_kill_op`). The critic is saved as `critic_gen_XXXX.pt` and `critic_latest.pt`. Resuming without a critic warm-starts from the actor (`critic_from_actor`) with zero-initialized privileged input weights.
   The critic value is `V = critic_head(h) + bit_head(bits)`, where `bit_head` is a bias-free `Linear(4, 1)` on the four privileged bits, initialised to zero and stored in the critic state dict (`bit_head.weight`). A `critic_latest.pt` without that key is ignored and the critic is rebuilt from the actor.

   **Critic phases** (relative to the generation `s` at which the run starts; `C` = `--critic-calibration-generations`, `W` = `--critic-warmup-generations`):

   | Generation `g` | Actor updated | Critic updated | Calibration |
   |---|---|---|---|
   | `s <= g < s + C` | no | no (no optimizer step) | accumulating |
   | `s + C <= g < s + C + W` | no | yes | off |
   | `g >= s + C + W` | yes | yes | off |

   During the calibration generations the rollout runs with the actor and critic frozen. For every learning sample whose episode ends inside the buffer and that has at least one privileged bit set, the trainer accumulates the normal-equation statistics of the residual `R - V` against the bits, where `R` is the undiscounted-trace (`lambda = 1`) return under the training reward and `V` the rollout value. After the rollout of generation `s + C - 1`, `bit_head.weight += (A + I)^-1 y` with `A = sum x x^T` and `y = sum x (R - V)`, and `<checkpoint-dir>/calibration.json` records `generation`, `weights`, `increment`, `counts` and `residual_std`. The increment is measured against the current `bit_head`, so repeating the calibration on an already calibrated critic adds approximately zero. Resume with `--critic-calibration-generations 0` once a run has been calibrated.

   **Actor bit input:** the actor receives the same four privileged bits of its own seat. They enter through `bit_proj`, a bias-free `Linear(4, 64)` whose output is added to the scalar branch's activations before fusion. `bit_proj` is zero-initialised, so with untouched weights (or `bits=None`) the logits and values equal those of a bit-free actor. The bits reach the actor wherever it acts: the rollout (learning seats, checkpoint opponents and the fallback seat, each with its own bits), the PPO update, the showcase match, and `evaluate.py`. A checkpoint without `bit_proj.weight` loads with that weight at zero; every other missing or unexpected key still raises.

   **Update regime:** `--gae-lambda 0.8 --num-epochs 2 --minibatch-size 256` shortens the PPO update (fewer epochs over larger minibatches) and shortens the advantage horizon; with `--critic-epochs` unset the critic takes `--num-epochs` epochs.

   **Resume:** a resume that loads `critic_latest.pt` keeps `critic_head` and `bit_head` exactly as saved. The actor's `optimizer_latest.pt` is loaded only when its parameter layout matches the current actor; otherwise one line is printed and the actor starts with empty Adam state. `optimizer_latest.pt` is written in the current layout every generation, so the next resume loads it. A resumed run does not continue the random stream of the run before it; each start writes its own non-overwritten `run_settings_*.json` file next to the checkpoints.

   `metrics.jsonl` reports `critic_phase_code` (0 calibration, 1 warm-up, 2 joint), `critic_updated`, and the four weights `bit_w_self_doomed`, `bit_w_opp_doomed`, `bit_w_self_kill_op`, `bit_w_opp_kill_op` at the end of each generation; the weights are the read-out for drift of the calibrated values during joint training. It also reports the placement statistics `n_self_kill_op` (learning samples with the self kill-op bit set), `place_given_self_kill_op` (share of them that place a bomb; `null` without any) and `place_base_rate` (share of all learning samples that place a bomb). The printed critic line shows the same three values.
2. **Opponent Sampling:** At every episode reset each environment draws its opponent from the league mix: 70% the current policy, 20% a past checkpoint (the latest policy when none exists), 10% the heuristic baseline. The mix is configurable through the `opponent_mix` argument of `PPOTrainer`, `SyncVectorEnv` and `AsyncVectorEnv` as `(latest, checkpoint, heuristic)` probabilities.
3. **Replays:** Each generation saves the episode with the highest interest score as `gen_XXXX_score_<score>.npz`, and one finished episode drawn uniformly at random as `gen_XXXX_sample_<end_reason>.npz`. The uniform sample is an unbiased view of typical play. The newest 100 replays are retained. Replays record the actions both seats actually played on every physics tick (20 fps, one frame per tick), including the heuristic opponent's and any move the flame guard replaced with `NOOP`.
4. **Generation Summary & Metrics Logging:** Every generation appends complete numeric diagnostics to `<checkpoint-dir>/metrics.jsonl` and prints training metrics. The primary critic-health metrics are `ev_decisive_tail` (explained variance restricted to transitions within 8 decisions of a decisive win/loss outcome) and `v_doomed_mean` (mean value prediction under doomed states). Global `explained_variance` over all transitions is heavily dominated by dense shaping rewards rather than game outcome signals. Printed summaries report `Kills | Suicides | Timeouts | Bricks/match | Len | Escape | Reversal` once per generation, together with the critic phase and `bit_w_*`.

### Reward Function

For player `i` on each transition `(s, a, s')`:

```
r_i = R_term_i + R_brick_i + F_i
```

- **`R_term` (zero-sum outcome):** paid only on the terminal transition. `+1` to the winner, `-1` to the loser regardless of whose flame caused the elimination, and `0` for a `MAX_TICKS` draw or an unresolved double KO. With `--double-ko-tiebreak on`, same-tick double eliminations are resolved by the [Double-KO Tie-Break](#double-ko-tie-break) rule.
- **`R_brick`:** `0.02` per brick destroyed by a flame carrying player `i`'s owner bit. The total subsidy over a full map is below the win reward.
- **`F` (stat shaping):** selected by `--stat-reward` (`RewardTracker(stat_reward=...)`; the library default is `"pbrs"`, `train.py` defaults to `gain`). The two modes are exclusive: each pays only its own component, `pbrs_stats` or `stat_gain`.
  - **`pbrs`:** `F = gamma * Phi(s') - Phi(s)` with `Phi = 0` on terminal transitions, where `Phi` rewards blast radius, bomb count, speed, kick, bomb pass and shield. Discounted shaping telescopes, so it does not change the optimal policy. The same property lets a critic cancel it: `Phi` is a function of observed stats, so the shaped value is `V - Phi` and the advantages are unchanged, whatever the weights.
  - **`gain`:** `F = Phi_g(s') - Phi_g(s)` on every transition, the terminal one included, with no `gamma` and no terminal zeroing. The capped potential `Phi_g` counts only the first step of each stat: `Phi_g = w_blast * min(blast_radius - 1, 1) + w_bombs * min(max_bombs - 1, 1) + w_speed * min(speed_steps, 1) + w_kick * can_kick + w_pass * bomb_pass`, with `speed_steps = (speed - BASE_PLAYER_SPEED) / SPEED_UP_INCREMENT` and every `min` floored at 0. Shield is not part of `Phi_g`. The weights are the module constants `GAIN_WEIGHT_BLAST = 0.05`, `GAIN_WEIGHT_BOMBS = 0.0`, `GAIN_WEIGHT_SPEED = 0.0`, `GAIN_WEIGHT_KICK = 0.12` and `GAIN_WEIGHT_PASS = 0.10` in `bomberman_rl/rl/rewards.py`; importing the module raises `ValueError` unless they are finite, non-negative and sum to at most `0.5`. A pickup pays its weight once (`MAX_BLAST` from radius 1 pays `w_blast`, not seven times), a further step pays 0, and a debuff that actually lowers a stat pays the weight back (a debuff against a clamped stat pays 0). Over a match the payments of a seat sum to `Phi_g(s_T) - Phi_g(s_0)`, so the total is bounded by the sum of the weights and cannot be farmed by cycling pickups.

    The gain mode is **not potential-based**: with no `gamma` factor and no terminal payback, the payments do not telescope under the learner's discount, so the value function cannot absorb them and the policy sees a real reward for acquiring stats. It changes the objective on purpose (like the brick subsidy), whereas the `pbrs` mode leaves it unchanged. Within a decision each tick's reward is discounted by `gamma^j` as for every other component. An upgrade applied by `BombermanMatchEnv.apply_upgrades` is never paid in either mode.

Episodes shortened by `max_episode_ticks` are bootstrapped with `gamma^elapsed_ticks * V(final state)` (`elapsed_ticks` is the length of the final decision); the genuine `MAX_TICKS` limit is a zero-reward draw.

### Decision Interval

Each environment step is one *decision*: the chosen ego action is held for up to `k = DECISION_INTERVAL_TICKS = 8` physics ticks (`decision_interval` argument of `BombermanMatchEnv`, `SyncVectorEnv`, `AsyncVectorEnv` and `PPOTrainer`). At base speed one decision moves a player one tile.

- **Bomb placement** happens on the first tick of the decision only; the move repeats on every tick.
- **Placement hold:** a policy-controlled seat whose bomb action is `PLACE_BOMB` does not move: its move is `NOOP` for the whole decision, so the placer ends the decision on its own bomb tile, which is the precondition of the placement-safety mask. The network enforces this by drawing the bomb action first and the move from the distribution conditioned on it (a placing row can only choose `NOOP`), and the environment enforces it for every caller. `PLACE_BOMB` is legal only where `NOOP` is a legal move, so a seat whose `NOOP` is masked (escape guidance) cannot place. The heuristic opponent is exempt.
- **Flame guard:** on every tick a policy-controlled player's held move is replaced with `NOOP` if it would put the player's centre on a burning tile it is not already standing on. Shielded players are exempt. The heuristic opponent is not held: it chooses a fresh action every tick.
- **Early end:** a decision stops as soon as the episode ends, so only the last decision of an episode can be shorter than `k` ticks (`info["elapsed_ticks"]`).
- **Discounting:** `gamma` is per tick. The reward of a decision is `sum_j gamma^j * r_j` over its ticks, and GAE discounts decisions with `gamma^k` (`PPOTrainer.decision_gamma`). In `pbrs` mode stat shaping still telescopes. Episodes shortened by `max_episode_ticks` are bootstrapped with `gamma^elapsed_ticks * V(final state)`.
- **Telemetry:** `info["frames"]` lists the pre-tick state, the executed ego actions and the per-tick reward components of every tick, and `step_rewards_p0` / `step_rewards_p1` are the undiscounted component sums over the decision. Checkpoint opponents act once per decision.

### Action Masks & Escape Guidance

Masks are applied to the policy logits during both rollout and update:

- **Permanent masks:** moves that step into a flame tile or are blocked are masked (skipped while shielded). Bomb placement is masked when the bomb capacity is reached, a bomb or flame already occupies the tile, or the placement would leave the placing player without an escape.
- **Escape guidance (annealed):** when the player stands in a bomb's blast zone, then with probability `p` standing still and moves that do not lead toward the nearest escape tile are also masked. `p` is a pure function of the generation index: `0.5` at generation 0, decreasing linearly to `0.0` at generation 100 and staying at `0.0` afterwards. Evaluation runs with `p = 0`.

### Sudden Death

After a start tick the board fills up on a fixed schedule, so that every match ends decisively before `MAX_TICKS` instead of timing out when both players avoid each other. `--sudden-death-start` (`train.py` and `evaluate.py`, default `2400`, `-1` for off) sets the start tick; the library default is off (`GameState.sudden_death_start = None`), and with it off the engine is unchanged.

- **Schedule.** Event `i` happens `30 * i` ticks after the start and there are 33 events. Events 0 to 31 each fill a pair of tiles `{(r, c), (8 - r, 8 - c)}` and event 32 fills the centre `(4, 4)`. The first tile of each pair walks the outer ring clockwise from `(0, 0)` along the top row and down the right column, then the next ring in, skipping pillars (rings: 16, 6, 8 and 2 pairs). Every one of the 65 non-pillar tiles is filled exactly once, the last one at start + 960 (tick 3360 for the default start). `FILL_EVENTS` and `FILL_TICK_OFFSET` in `engine/config.py` hold the schedule.
- **A fill.** A tile with fill tick `f` is a pillar in the state whose `tick` equals `f` (the physics step that takes `tick` from `f - 1` to `f` fills it), so `f - tick` counts down like a bomb fuse. The fill is applied after movement and power-up collection and before the explosions of the step. A brick on the tile is removed without a power-up drop, a power-up and the flame on it are removed, a bomb on or overlapping it detonates in that step with its owner's bit and its own radius (chains as usual), and a player whose centre is on it dies whatever its shield. A player that only overlaps the tile stays alive and is blocked by the pillar like by any other.
- **Attribution.** A fill death carries no flame owner bit: it is neither a kill nor a suicide. The terminal reward is unchanged (the survivor gets +1, the eliminated player -1, two deaths in one tick give 0 / 0). `MatchStats.p{0,1}_fill_death` mark it, and the metrics `fill_death_rate`, `p0_win_by_fill` and `p0_loss_by_fill` count it (`metrics.jsonl` and `evaluate.py`).
- **Observation and filter.** `compute_danger_map` encodes a tile that is filled within `BOMB_TIMER` ticks like a bomb that explodes then (`max(1 - n / 60, 1 / 60)` for `n` ticks left, combined with bomb danger by maximum), and a bomb standing on such a tile explodes at the fill if that is earlier than its fuse. The observation, the heuristic, the action masks, the critic bits and the death audit read the fill through this one function; there is no extra channel and checkpoints stay compatible. The commitment-safe pruning (`commitment_rows`) puts the fill tick of every tile filled within `FILL_HORIZON = 120` ticks into its rows: a filled tile is lethal from its tick on, like a burnt one, and nothing can cross it afterwards. A tile is a refuge at a decision boundary only when no blast, flame or fill touches it for more than `BOMB_TIMER` ticks after the boundary, so entering a pocket whose exits fill before the pocket itself is pruned like entering a bomb pocket. While a fill is pending the searches do not rely on a shield (it does not protect against the fill).
- **Evaluations with and without sudden death are not comparable.** Use `--sudden-death-start -1` to reproduce results of runs without it.

### Double-KO Tie-Break

When both players are eliminated on the same physics tick, a `0` outcome that a player can reach on purpose (for example by mutually walking into a fill tile or trading into a stalemate) is an equilibrium attractor. To break that symmetry and reward survival discipline and map control, `--double-ko-tiebreak {on,off}` (`train.py` and `evaluate.py`, default `on`; library default `False` on `GameState.double_ko_tiebreak`, `BombermanEnv`, `BombermanMatchEnv`, vector environments, `evaluate_policy`, and `PPOTrainer`) enables a two-clause tie-break on same-tick double eliminations (`bomberman_rl/engine/rules.py`):

1. **Self-elimination loses.** A player is self-eliminated if it died to sudden-death fill or died to a flame whose `flame_owner_mask` at the moment of death does not carry the opponent's bit (a mixed-owner flame carrying both bits counts as killed by the opponent). If exactly one player is self-eliminated, the other player wins (`tiebreak = 1`).
2. **Higher upgrade level wins.** Otherwise (either both self-eliminated or neither self-eliminated), the player with the higher upgrade level `U` wins (`tiebreak = 2`), where:
   ```
   U = (max_bombs - 1) + (blast_radius - 1) + round((speed - BASE_PLAYER_SPEED) / SPEED_UP_INCREMENT) + int(can_kick) + int(bomb_pass)
   ```
   Shield is excluded from `U`. Stats are evaluated on the state after that tick's power-up collection.
3. **Draw.** If both players are still tied on `U`, the match ends in a `0 / 0` draw (`tiebreak = 0`).

With `--double-ko-tiebreak off`, every same-tick double elimination ends as a `0 / 0` draw. **Evaluations are comparable across this rule only with `--double-ko-tiebreak off`.**

Metrics and replay labels:
- `metrics.jsonl` records `double_ko_rate` (share of matches ending in a same-tick double elimination, resolved or not), `tiebreak_rate` (`tiebreak > 0`), `tiebreak_self_elim_rate` (`tiebreak == 1`), and learner-seat `buff_pickup_share` and `debuff_pickup_share`. `draw_rate` remains the share of matches with no winner. `double_ko_true_trade_rate` is the share of all matches that end in a double elimination in which each player's flame owner mask holds exactly the opponent's bit (no own bit, no fill death); divide it by `double_ko_rate` for the share of double KOs that are genuine trades. `costly_debuffs` counts player 0's debuff pickups that lowered a stat (`BLAST_DOWN` at radius 1 and `BOMB_DOWN` at one bomb do not), and `stat_gain_per_seat_match` is the mean `stat_gain` component per policy seat per match (both seats, or seat 0 alone against the heuristic); it is `0.0` in `pbrs` mode. The generation summary line prints them as `StatGain/seat | TrueTrade | CostlyDebuffs`.
- Replay `end_reason` metadata labels resolved double KOs as `tiebreak_p0` or `tiebreak_p1`, unresolved double KOs as `double_ko`, single-player eliminations as `win_p0` or `win_p1`, and tick-limit truncations as `time_limit`.

### Commitment-Safe Pruning

Because a decision holds its action for `k` ticks, a single choice can be impossible to take back. After the masks above are computed, every policy-controlled seat gets a second, decision-level pass (`prune_committed_fatal_actions`) that removes each legal action that is **fatal**: under the model below, either the player dies during the `k` ticks of the decision, or at the end of the decision no *decision-consistent escape* exists from its position. Reset and every step return the pruned masks, so rollout, PPO update and evaluation see identical masks. The heuristic seat keeps the unpruned masks.

Model:

- Bombs explode at the chain-aware ticks of the danger map (`explosion_ticks_from_danger`); newly ignited bomb blasts and sudden-death fills remain lethal for the rest of the lookahead. `PLACE_BOMB` adds the placer's new bomb with a full fuse at its tile and recomputes the ticks; the placer then holds position for the decision. A placement is checked whether or not other bombs exist.
- **Flame lifetime:** tiles that are already burning at decision start (`flame_timer = f > 0`) carry both the active flame's end (`flame_end = f`) and the **next-threat tick** (`next_threat`, computed with `commitment_rows` without the active-flame override). A burning tile is lethal only during ticks `1..f` and from `next_threat` onwards; the per-tick flame guard holds moves onto it iff the tick is at most `f` (or `>= next_threat`), and the tile counts as a refuge at boundary `t` once `t >= f` and `next_threat - t > BOMB_TIMER`. When no tile is burning, pruning skips building these tables.
- The opponent is inert: it places no bombs, kicks nothing and does not move.
- **Rolling bombs** (`commitment_rows`): a bomb with a velocity explodes at an unknown tile of its path, from its current tile to the tile where it stops (border, wall, brick, another bomb or a player, both players inert) or where its fuse ends. Its blast is the union of the blasts from every tile of the path, each tile taking the earliest tick. For the player's own collisions the bomb counts as already resting on the last tile of its path.
- **Kicks:** a move of a kick-capable player that pushes a bomb is simulated with the engine (`BombermanPhysics.step` on a clone, opponent standing still, flame guard); the rolling-bomb rule is then applied to the resulting state. Kick-capable players cannot walk through stationary bombs even with bomb-pass.
- The player executes its move for `k` ticks on a clone, applying the per-tick flame guard, and dies if its floor tile is burning and the shield does not cover the tick. A shield of `S` ticks covers the first `S` ticks of the lookahead; a shielded player is pruned like any other, and is exempt only when `S` is at least the latest explosion tick plus the flame duration (and, for `PLACE_BOMB`, at least the same figure for the placed bomb).
- A **decision-consistent escape** (`_decision_escape`) is a sequence of whole decisions, each one move (standing still included) held for `k` ticks under the flame guard, after which the player stands alive, at a decision boundary, on a tile with no pending blast, no flame and no bomb. The player never places a bomb in the sequence and a move that would push a bomb is not available. Follow-up decisions are searched depth-first with a memo keyed on the position, the tick and the player's stats; the memo is shared by all actions of a decision. Power-ups that change speed, kick, bomb-pass or the shield and that lie on the way are collected as in the engine.
- The continuous-time timed escape (`has_timed_escape`: a 4-connected path to a tile with no pending blast, no flame and no bomb, on which every tile is left no later than the tick it starts burning, crossing a tile in `1 / (speed * 0.05)` ticks) is a necessary condition. An action without one is fatal without a search. A tie (leaving on the explosion tick) counts as left in time, so borderline actions are kept.
- Pruning is skipped for moves when no tile within `ceil(k * speed * 0.05) + 1` of the player has danger or flame, and for `PLACE_BOMB` when it is not legal.
- If every legal move is fatal the decision is *doomed* and the masks are left unchanged. A pruned `NOOP` also removes `PLACE_BOMB`, because placing includes the hold.

`own_bomb_escape_rate` mixes filter defects with deaths that the opponent's new bombs and kicks cause (an opponent bomb can block the corridor so that the victim's own flame kills it), so it is not an integrity metric. `pruned_decision_rate` and `doomed_decision_rate` (evaluation keys, pooled over policy seats) report the share of decisions at which at least one action was removed and the share that were doomed.

**Death audit.** `evaluate_policy` runs every match with `BombermanMatchEnv(audit_deaths=True)`. For each policy seat the environment keeps a clone of the state and the executed action of the seat's latest non-doomed decision. When the seat dies, `bomberman_rl.rl.lookahead.inert_opponent_survives` replays that decision with the engine against an opponent that never acts: if the action was already fatal, the death is **unforced** (the filter kept an action that could not be survived), otherwise it is **forced** (the opponent's bombs or kicks decided it). A death with no saved decision counts as unforced. Training never enables the audit.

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
| `--sudden-death-start` | `2400` | Tick of the first sudden-death fill event (`-1` disables sudden death). Results with and without sudden death are not comparable. |
| `--double-ko-tiebreak` | `on` | Resolve same-tick double eliminations by self-elimination then upgrade level (`on` or `off`). Evaluations are comparable across this rule only with `--double-ko-tiebreak off`. |
| `--device` | `cpu` | Compute device. |
| `--greedy` | off | Both policy seats play their argmax action instead of sampling. |
| `--greedy-move` | off | Both policy seats play their argmax move but sample the bomb action, so rare placements still occur. Exclusive with `--greedy`. |

Reported keys: `p0_win`, `p0_loss`, `draw`, `kill_rate`, `suicide_rate_any`, `timeout_rate`, `mean_ticks`, `mean_bricks`, `mean_tiles_visited_p0`, `mean_min_distance`, `own_bomb_escape_rate` and `move_reversal_rate` (defined as in the generation summary, over all matches; `0.0` when there are no bombs or moves), `mean_bombs_placed` (bombs placed per match, both seats pooled), `suicide_never_safe_per_bomb` and `suicide_reentry_per_bomb`, `mean_tile_distance` (mean Manhattan tile distance between players at player 0 decisions), `close_share` (share of player 0 decisions with tile distance <= 3), `kill_op_per_match` (player 0 decisions per match where placement would doom the opponent), `kill_op_taken` (share of kill opportunities where player 0 placed a bomb), plus `pruned_decision_rate`, `doomed_decision_rate`, `unforced_death_rate` and `forced_death_rate` (see Commitment-Safe Pruning), and `fill_death_rate` (share of matches in which a player died to the fill), `p0_win_by_fill` (share player 0 won because player 1 died to it) and `p0_loss_by_fill` (share player 0 lost by dying to it) (see Sudden Death), plus `double_ko` (share of matches ending in a same-tick double elimination, resolved or not), `double_ko_true_trade_rate` (share of matches that end in a double elimination in which each player's flame owner mask holds exactly the opponent's bit), `p0_costly_debuff_per_match` (player 0 debuff pickups per match that lowered a stat), `p0_win_by_tiebreak` and `p0_loss_by_tiebreak` (see Double-KO Tie-Break), `both_alive_late` (share of matches with both players alive at tick `sudden_death_start + FILL_LAST_OFFSET - 60`, `0.0` when sudden death is off), and pooled power-up shares `p0_buff_pickup_share`, `p0_debuff_pickup_share`, `p0_kick_pickup_share`, and `p0_powerup_burn_share` (`0.0` when the denominator is `0`). The two death keys are policy-seat deaths per match (both seats against a policy, player 0 alone against the heuristic); `unforced_death_rate` is the filter-integrity metric, and it stays below `0.02` when the filter is faithful to the engine. The two suicide keys split the suicides per bomb placed: `reentry` means the victim had stood on a blast-free tile since its latest own placement, `never_safe` means it had not. They sum to `1 - own_bomb_escape_rate` (both `0.0` when no bomb was placed). `move_reversal_rate` is informational: back-and-forth pacing on safe tiles is a legitimate way to wait, and in corridors a uniform walk already reverses about half the time. With `--opponent self`, `p0_suicide_share` (player 0's share of all suicides, `0.0` when there are none) is also reported. Comparing sampled and `--greedy` runs shows how much of the behavior comes from policy entropy rather than from the learned means. Full `--greedy` cannot show rare placements (the bomb head is a per-decision Bernoulli, so its argmax never places while P(place) < 0.5); `--greedy-move` is the diagnostic for the move head. The same function is available as `bomberman_rl.training.evaluation.evaluate_policy`.

**Player-0 upgrade boost.** `--p0-boost kick,blast` (comma list of `kick`, `pass`, `blast`, `bomb`, `speed`; default none) gives player 0 one power-up of each named type, with the engine's stat caps, once per match at the first decision with tick `>= --boost-tick` (default `0`) at which player 0 is alive. The boost is not paid as shaping reward, and the observations, action masks and critic bits of both seats at that decision already reflect it. With a boost, the results also hold `boost_applied_rate` (share of matches in which it was applied; a player 0 that is dead or a match that ends before the tick lowers it). `--json-out PATH` writes the results and the arguments as JSON (`{"args": ..., "results": ...}`). In Python: `evaluate_policy(..., p0_boost=("kick", "blast"), boost_tick=1200)`. Without `--p0-boost` nothing changes. Example: `python evaluate.py --opponent heuristic --matches 64 --p0-boost kick,blast --boost-tick 1200 --json-out /tmp/boost.json`.

**Power-up approach probe.** `probe_items.py` measures how much a policy's move onto an orthogonally adjacent power-up depends on the power-up's type, without touching training or evaluation. `--collect-with CKPT --matches N --seed S --save-states PATH` plays self-play matches (sampled, sudden death `2400`, tie-break on, masks as in `evaluate.py`) and keeps both seats' decisions at which an adjacent item can be stepped onto; `--states PATH --checkpoint CKPT [--compare CKPT_B]` rewrites the nine power-up channels at the item's tile of every saved observation (to nothing, then to each type) and reports `P(type) - P(nothing)` of the masked move probability, with match-clustered standard errors, overall and on the records where the stat is still missing (kick, pass, blast radius 1). `--compare` adds the per-record paired difference of the two policies on the same states. `--json-out PATH` writes `{"args": ..., "results": ...}`. Example: `python probe_items.py --collect-with checkpoints/checkpoint_gen_1154.pt --matches 48 --seed 5000 --save-states /tmp/states.npz --json-out /tmp/probe.json`.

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
