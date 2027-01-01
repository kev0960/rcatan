# PPO

## Start training from JSON

Run these commands from `python/`. Edit [configs/multi_graph.json](configs/multi_graph.json)
to set up a run. The example uses two external opponents and a validation
baseline. Point the three paths at your own checkpoints if needed.

```sh
uv run --no-sync python -m train --config configs/multi_graph.json
```

Review the resolved plan, including the output directory, iteration range
and opponent schedules. Enter `y` or `yes` to start. Pressing Enter or
answering `n` cancels before model allocation or writes to the run. Closed
stdin stops the launch. For an unattended run, explicitly pass `--yes` on
the command line. A JSON file cannot approve its own launch.

Missing settings inherit the resumed run's values where applicable, then
trainer defaults. Command-line overrides take precedence over the file.
For instance, to test 50 iterations without opponents or compilation, run

```sh
uv run --no-sync python -m train --config configs/multi_graph.json --iterations 50 --no-mixed-play --no-compile
```

Use the sections below or put individual settings at the top level.
All paths are relative to the working directory. Unknown and duplicate keys
are errors. Use JSON booleans and numbers. Each launch saves its effective
settings in `checkpoints/<run>/config.json` and the checkpoints. That record
also contains run metadata. Keep the smaller experiment file for editing.
A resume can use the saved settings without the original experiment file.

| Section | Settings |
|---|---|
| `run` | `iterations`, `resume`, `init_from`, `compile`, `seed` |
| `model` | `network`, `actor_layers`, `hidden_size`, `actor_head`, `global_features`, `critic_network`, `critic_hidden_size`, `critic_privileged`, `direct_offers` |
| `ppo` | `batch_size`, `num_steps`, `mini_batch_size`, `micro_batch_size`, `actor_passes`, `critic_passes`, `advantage`, `gae_lambda`, `discount_factor`, `clip_epsilon`, `max_grad_norm`, `entropy_coef`, `trade_proposal_entropy_coef`, `belief_loss_coef`, `winner_loss_coef`, `vp_reward_fade` |
| `optimizer` | `actor_lr`, `actor_lr_min`, `lr_decay`, `lr_decay_to`, `critic_lr_scale`, `actor_weight_decay`, `critic_weight_decay` |
| `trading` | `staged_trading`, `learn_trading`, `joint` |
| `validation` | `validate_every`, `validate_matches_random`, `validate_matches_checkpoint`, `snapshot_every`, `baseline_checkpoint` |
| `mixed_play` | Independent [history and external pools](#mixed-player-self-play) or `false` |

- On resume, `iterations` means **additional** iterations. Omit it to finish
  the saved schedule. The initial `actor_lr` in a file only applies to a new
  run. An explicit `--resume` takes precedence over the file's `init_from`.
- `vp_reward_fade` accepts an array like `[450, 1500]`, the string
  `"450:1500"` or `"off"`. Staged trading uses arrays of the same arguments
  as the flags, for example `"learn_trading": [500, "1e-4:6e-5"]`.
- `snapshot_every` must be a multiple of `validate_every`. Use
  `"baseline_checkpoint": null` to disable the baseline even if
  `CATAN_BASELINE_CHECKPOINT` is set.
- An explicit `seed` seeds PyTorch, the training engine and the opponent
  schedules. Validation keeps its own fixed boards.

## Network code

Actors and critics live in separate packages. Neither imports the other.
Code both sides build on is in `shared`, and each network still has its own
weights.

| File in `train/` | Selected by | Architecture |
| --- | --- | --- |
| `actor/road_graph_actor.py` | `network: graph` | Graph attention along roads, one head per kind of action |
| `actor/action_token_transformer_actor.py` | `network: graph` with a `transformer` head | Learned action tokens attend over the board |
| `actor/entity_graph_actor.py` | `network: multi_graph` | Nodes, roads, tiles, players and resources exchange messages (`actor/entity_graph_encoder.py`), then one head per kind of action |
| `critic/road_graph_critic.py` | `critic_network: graph` | Road graph encoder, pooled to one value |
| `critic/road_graph_player_critic.py` | `critic_network: multi_graph` | Road graph encoder plus attention across the four seats |
| `critic/player_hl_gauss_critic.py` | `critic_network: player_hl` | Per-seat features, a board summary for each seat and table-wide features, with no graph encoder. Value as a distribution (`critic/hl_gauss.py`) |
| `shared/flat_mlp.py` | `network` or `critic_network: ff` | Feed-forward over the flat state |

The rest of `shared/` holds the state and action indices
(`state_action_layout.py`), the per-seat features (`player_features.py`), the
road graph encoder and its convolution (`road_graph_encoder.py`,
`road_graph_conv.py`) and `rms_norm.py`. `build_actor` in `actor/build.py` and
`build_critic` in `critic/build.py` pick the network, and each file lists the
options a run can choose.

## Command-line options

You can still run with the defaults using

```sh
uv run python -m train
```

To prevent building the rust library every time, use the `--no-sync` flag.

Pick the actor and critic network with `--network` (default `graph`):

- `graph`: graph attention over the board's 54 intersections and 72 roads
  (`train/actor/road_graph_actor.py`, `train/critic/road_graph_critic.py`)
- `ff`: feed-forward over the flat state vector (`train/shared/flat_mlp.py`)

```sh
uv run python -m train --network ff
```

Checkpoints record which network they were trained with, so the server and
validation load either kind.

`--actor-layers` sets how many attention layers the graph actor has
(default 3; the critic always has 3). Each convolution passes local messages
one road further across the board.

```sh
uv run python -m train --actor-layers 6
```

Global fusion (pooling the board into every node after each convolution,
2026-11-03) was removed on 2026-11-05: it didn't beat the plain encoder.
Checkpoints trained with it no longer load; the others do.

Since 2026-12-04 a player can play a dev card before rolling (the BeforeRoll
phase and the RollDice action, index 300). The state grew from 2031 to 2033
floats and the action space from 300 to 301. Older actors still load for
play and comparison: they read only the floats they were trained on, and
`load_actor` wraps them in `RollFirstActor`, which always rolls first,
exactly as they played before. They can't be resumed for training.

The next 52 floats bring the state to 2085 floats (177 global features).
The first 15 give each opponent's expected production per roll for each
resource, starting with the next player. Each unblocked tile contributes
the number of cards it produces times the probability of rolling its number,
before bank limits. The current player keeps the full breakdown by resource
and dice number. The other 37 cover the bank, development deck, pieces left
and robber tile (see `crates/engine/src/encoding.rs`).

The next 21 floats describe the trade phase, offer, proposer and acceptances.
The final float is the turn owner's remaining offer allowance divided by three.
It falls when the player initiates a trade. If nobody accepts or the proposer
chooses nobody, the engine masks those terms until a trade succeeds or a
non-trade action occurs. Only a new turn restores the allowance.

Training uses 2107 floats (199 global features). A privileged critic receives
its 33 private features after the public state. Actors trained on 2106 floats
still work for play and comparison. Start a new run to train with the allowance.
For older 301-action actors, `load_actor` uses `NoTradeActor`, which never
initiates a trade and rejects incoming offers.

`--direct-offers` makes a trade offer one decision. It is on for new runs
since 2026-12-18. Before that the policy played InitiateTrade, the engine
moved the same player to the propose phase, and the network ran again to
pick the offer. Nothing happens between those two steps, and in self-play
the second look was 17% of all decisions. Now the engine lists the legal
offers in the main phase (`Engine.get_action_mask(direct_offers=True)`) and
the policy picks among "build, end turn, ..., this offer" in one step.

The policy is still two-level: the InitiateTrade logit scores trading as a
single option, and a softmax over the legal offers splits that probability
(`fold_offers` in `train/ppo.py`, which also says why). An untrained policy
therefore trades as often as before, and the trade metrics count each offer
as the two decisions it replaces, so they compare with older runs.

Matches, validation, the server and the browser client still play the
two-step route. `load_actor` wraps a direct-offer actor in
`DirectOfferActor`, which makes it play that route with the same policy.
A resume keeps the run's setting; `--no-direct-offers` trains a new run on
the two-step route.

`--critic-hidden-size` sets the width of the graph critic's encoder and
value head. The default is 128. Choose a positive multiple of 4 so the
four attention heads have equal width. The actor stays at 128. A resume
restores the architecture from the checkpoint.

```sh
uv run python -m train --actor-head entity-trade-shared --critic-hidden-size 192
```

`--actor-head` picks how the graph actor produces its 628 action logits.

- `entity-trade-shared` is the default for new graph runs. The general action
  head and trade evaluator share a 128-wide hidden layer. The evaluator
  also receives the acting player's current hand, cards given, cards received
  and projected hand. For a response, it reverses the proposer's terms.
  Separate outputs score proposals and accept/reject decisions. The general
  head still handles initiation and partner selection. The engine masks the
  320 proposal slots to affordable 1:1, 1:2 and 2:1 offers.
- `entity-trade-split` gives trading its own 128-wide projection of the board
  summary and public features. It handles initiation, proposals, responses
  and partner selection. Staged trading selects this head automatically.
- `entity-trade` keeps the earlier proposal-only scorer. It reads the board
  summary directly and leaves responses to the general head. Resuming one of
  these runs keeps this architecture.
- `entity-robber`: a road is scored from its two end nodes, a settlement or
  city from its node, a robber move from the six corner nodes of its tile,
  and everything else from a pooled summary of the board (`GraphActor` with
  `Engine.tile_nodes()`).
- `entity`: the same, except the robber moves also come from the pooled
  summary. Every graph run up to 2026-11-06 (e.g. 20261102-230211,
  20261103-115058) used it, and checkpoints that don't record a head load as
  `entity`.
- `transformer`: a 2-layer transformer lets the 54 node, 72 road and one
  global token attend to each other. Then 628 learned action tokens go
  through 2 cross-attention layers: they read the board tokens but not each
  other. Each logit is read from its action token, so each action learns
  where on the board to look (`train/actor/action_token_transformer_actor.py`). On the GPU
  the transformers run in bfloat16. It's several times slower to train than
  `entity`. Checkpoints from before 2026-11-05 (with action self-attention)
  no longer load.
- `transformer-wired`: the same, but each action token starts from the board
  tokens it acts on instead of only a learned vector: a road from its road
  token and its two end nodes, a settlement or city from its node, a robber
  move from its tile's six corners, and everything else from the global
  token. The attention still reads the whole board; the action just doesn't
  have to learn where its own spot is first.

```sh
uv run python -m train --actor-head transformer \
    --mini-batch-size 4096 --micro-batch-size 1024
```

`--mini-batch-size` is the samples per optimizer step (default 1024).
`--micro-batch-size` splits each minibatch into smaller forward/backward
passes whose gradients are added up before the step (gradient
accumulation), so a big minibatch fits in GPU memory. Both are recorded in
`config.json`.

`--max-grad-norm` (default 2.0; 0.5 in 20261105-222120, where it clipped
every step) scales the actor's and the critic's
gradients down to that total norm before each optimizer step when they are
above it, so no single update can be huge; 0 turns it off. Runs from before
2026-11-05 had none. The train log records the norms before clipping
(`actor_grad_norm`, `actor_grad_norm_max`, `critic_grad_norm`,
`critic_grad_norm_max`) and the share of actor steps clipped
(`actor_grad_clipped`).

Checkpoints and `config.json` record `actor_head`; older checkpoints are
`entity`. Resuming keeps the saved head. The critic is always `GraphCritic`.

The actor and critic run through `torch.compile` by default, which roughly
halves the time per iteration for the graph network. The first iteration is
slower while it compiles. Turn it off with `--no-compile`, for example when
debugging or stepping through the model:

```sh
uv run python -m train --no-compile
```

PPO discounts rewards by 0.996 per completed turn. Each `EndTurn` advances
time for all four players. A trade, a discard or any other action within a
turn adds no discount. If three turns pass between a player's decisions,
the next value gets a factor of `0.996 ** 3`. Each reward in between gets
the discount for the turns elapsed when it was earned.

New and resumed runs record `"discount_unit": "turn"` in `config.json`.
Older runs without this field discounted per decision. Resuming one keeps
the checkpoint weights and switches to turn-based discounting.

Choose how advantages and the critic's targets are computed with
`--advantage` (default `gae`).

- `gae` uses generalized advantage estimation. `--gae-lambda` (default
  `0.95`) also applies per completed turn. At `0` the trace stops at a
  turn boundary. At `1` it gives Monte Carlo returns for complete games.
  Unfinished games bootstrap from the critic at the rollout cutoff.
- `mc` uses Monte Carlo discounted returns to the end of the game or buffer.

```sh
uv run python -m train --advantage gae --gae-lambda 0.9
uv run python -m train --advantage mc
```

The training log has two explained-variance columns (1 = the critic predicts
perfectly, 0 = no better than always predicting the average, below 0 = worse):

- `explained_var`: against the critic's own targets. With GAE those are built
  partly from the critic's values, so this flatters the critic. Compare it
  only between runs that use the same setting.
- `explained_var_mc`: against the Monte Carlo returns, which the critic can't
  influence. Use this one to compare runs. In `mc` mode the two are equal.

### Mixed-player self-play

The [example experiment](configs/multi_graph.json) keeps the live actor's
batch at 128. Each opponent pool gets a fixed set of tables and a separate
frozen forward pass. These are the planned assignments after each transition.

| Iterations | Pure tables | History tables | External tables |
|---|---:|---:|---:|
| 1–500 | 128 | 0 | 0 |
| 501–1,000 | 112 | 16 | 0 |
| 1,001 onward | 81 | 16 | 31 |

Each pool independently sets `after` (completed iterations), `interval`
(iterations between draws) and `fraction` (target share of all **learner
decisions**). Fractions must add up to less than one. Omit either pool to
use just the other. Use `"mixed_play": false` or `--no-mixed-play` to turn
both off. Providing a new `mixed_play` object replaces the saved pool plan.

- **History** samples this run's numbered actors. Every `refresh_every`
  iterations the reference point advances. A draw picks a fraction of that
  point from `progress`, then uses the closest earlier saved actor. For
  example, at iteration 1,000, `[0.5, 0.7, 0.9]` targets 500, 700 and 900.
  Supply matching relative `weights` to favor particular ages. Without any
  eligible snapshots these tables stay pure until a later draw.
- **External** uses the `opponents` array of actor checkpoint paths, including
  models from different architectures. By default each shuffled cycle visits
  every checkpoint once. Optional `weights` switch to weighted random draws
  with replacement. The learner needs direct offers. Opponents can use direct
  offers or predate trading.

At each mixed table a random seat belongs to the frozen actor for the whole
game. When a pool rotates, its outgoing games finish with the old policy.
Tables that finish early play pure games while waiting. The other pool
continues independently. The trainer accounts for all moves in the returns
and uses only live decisions for advantage normalization and optimization.

Check `mixed_learner_fraction`, `history_learner_fraction`,
`external_learner_fraction`, `learner_steps` and `frozen_steps` in the training
CSV. Trading patterns, rounding and game boundaries affect actual shares.
Trade and game diagnostics cover all seats.

The older `--mixed-play` and `--mix-*` flags still select a single combined
pool, alternating between history and external checkpoints. Its overall
share appears in `mixed_learner_fraction`. Use the JSON sections for
independent schedules.

### Resuming training

Continue an earlier run with `--resume`, giving a run name under
`checkpoints/` or a run directory. `--iterations` sets how many more
iterations to train. Without it, a resume finishes what the run had planned
(for example, the last 50 of a 300-iteration run that stopped at 250):

```sh
uv run python -m train --resume 20261101-125508 --iterations 100
```

By default, every 500th iteration also keeps the full training state as
`train_iter_N.pt` (about 9 MB), since `train_latest.pt` only holds the newest
one. Give a snapshot to `--resume` to go back to that iteration:

```sh
uv run python -m train --resume 20261218-161303/train_iter_2000.pt --iterations 500
```

Training continues in the same run, so the run's later checkpoints and
snapshots are overwritten as it reaches them. To branch off without touching
the run, start a new one with `--init-from` and the snapshot instead; that
keeps the weights but starts the optimizers and iteration count fresh.

The run keeps its checkpoint directory, so the 50%/75% self-play checks
still find its earlier checkpoints, and iteration numbers carry on from where
it stopped. Logs go to new files ending in `-from<iter>`. Every validation
(and the end of training) saves `train_latest.pt` with the actor, critic and
optimizer state, and resuming restores all of it. Runs from before
`train_latest.pt` existed only restore the actor from their newest
`actor_iter_N.pt`. Their critic starts from scratch, so the first iterations
learn from noisy advantages. The network comes from the checkpoint, and
`--network` must match it if given. `--advantage` and `--gae-lambda` can
change between invocations.

On a rented machine, run `pull_runs.sh` at home to copy its `checkpoints/`
and `logs/` here every 5 minutes, so a run survives losing the instance:

```sh
./pull_runs.sh root@HOST PORT
```

The instance needs `rsync` too, which many Vast.ai images lack
(`apt-get update && apt-get install -y rsync`).

Start a new run from another model's weights with `--init-from`, giving a
run name under `checkpoints/`, a run directory or a checkpoint file:

```sh
uv run python -m train --init-from 20261213-092119 --actor-lr 3e-5
```

A trading game takes over three times the decisions of a game without
trades, so a trading run started from scratch gets about a third of the
board-play practice per iteration. Starting from a model that never trades
keeps its board play and leaves only trading to learn.

- Everything the model has is copied. Global features it never read get zero
  weights, so the new actor and critic start out computing what it did.
- A model from before trading has no `InitiateTrade` logit. It starts 2 below
  `EndTurn`'s, so the actor trades about 1/7 as often as it would end its
  turn. The trade head and partner selection start fresh.
- A run uses its `train_latest.pt`, which holds the critic. An actor file
  leaves the critic fresh, and the first iterations learn from noisy
  advantages.
- `--actor-layers` defaults to the model's. Optimizers and the iteration
  count start fresh, and `config.json` records the checkpoint as `init_from`.

`--actor-lr` sets the learning rate a new run starts at. The copied weights
finished their own run at 3e-5; starting them at 1e-4 can undo what they
learned.

### Staged trading

To teach a pretrained board policy to trade, start a new run with

```sh
uv run python -m train --init-from 20261213-092119 --staged-trading
```

The default schedule lasts 1,500 iterations. The trading rate decays
linearly within each stage, reaching 3e-5 at the end of the run. The board
rate stays at 3e-5 once the board unfreezes.

| Stage | Iterations in the log | Board LR | Trading LR |
| --- | ---: | ---: | ---: |
| 1. Learn trading | 1–500 | Frozen | 1e-4 → 6e-5 |
| 2. Joint | 501–1,500 | 3e-5 | 6e-5 → 3e-5 |

During stage 1, the graph encoder and all 301 original action scores stay
fixed. The trading branch starts with a copy of the board projection and
can learn to read new trade features immediately. The critic trains in
every stage at the trading rate times `--critic-lr-scale`. Adam keeps its
state across stages. `--actor-weight-decay` uses each active group's own
rate and skips frozen weights. Staged runs default to win/loss rewards only
(`--vp-reward-fade 0:0`). Use `--vp-reward-fade off` for full VP shaping.

Each stage flag takes a length. Optionally append the trading rate for
`--learn-trading`, or the board and trading rates in that order for
`--joint`. A single rate stays constant. `START:END` decays linearly
from the first to the last iteration of that stage. For example,

```sh
uv run python -m train --init-from 20261213-092119 \
  --learn-trading 300 1e-4:5e-5 \
  --joint 800 3e-5 5e-5:3e-5
```

Either stage flag enables staged training. Omitted stages keep their defaults.
Set a stage length to zero to skip it. For example, `--learn-trading 0`
starts joint training immediately. Use `--joint 0` to train
only trading and the critic. The single-rate flags `--actor-lr`,
`--actor-lr-min`, `--lr-decay` and `--lr-decay-to` are incompatible with stages.

`--iterations` runs just that many additional iterations, leaving the stage
boundaries intact. `--resume RUN` picks up at the next iteration and runs
the remaining stages by default. Stage overrides on resume use absolute
lengths from the start of the run. Extra iterations after the plan keep
the last active stage's final rates. The checkpoint and `config.json`
record `trade_stages`. The numeric training log records `trade_stage` (1 or 2),
`actor_lr` (board), `trade_lr` and `critic_lr`.

### Single learning rate

Without staging, the actor's learning rate is 1e-4 by default and stays there. The critic's
is always `--critic-lr-scale` times the actor's (default 1, the same rate), and
follows the same schedule. With `--lr-decay linear` it falls linearly over
`--iterations` to `--actor-lr-min` (default 3e-5), so late updates make
smaller, less noisy changes to a nearly trained policy:

```sh
uv run python -m train --lr-decay linear --iterations 300
```

To reach the minimum at iteration 1,000 and hold it for 500 more iterations,
use `--lr-decay linear --lr-decay-to 1000 --iterations 1500`.

`--trade-proposal-entropy-coef 0.002` changes the entropy bonus only when
the player chooses offer terms. The default coefficient is 0.01 for every
decision. PPO averages the weighted bonuses over all decisions in the
minibatch. Logged entropy remains unweighted. A resume restores both the
coefficient and the decay endpoint unless you override them.

The training log's `actor_lr` and `critic_lr` columns show the rates used each
iteration. `config.json` records the schedule: `actor_lr_start`, and for a
linear decay `actor_lr_end` and the iterations it spans (`lr_decay_from` to
`lr_decay_to`).

A resume reads the run's `config.json` and keeps its `--lr-decay`,
`--actor-lr-min` and `--critic-lr-scale` unless you pass them (runs from
before `--critic-lr-scale` used 1). The rate is computed from the schedule
for the iteration it resumes at, so an interrupted run continues exactly as
planned. It keeps the run's `--batch-size`, `--mini-batch-size`,
`--micro-batch-size`, `--max-grad-norm`, `--actor-passes`,
`--critic-passes`, `--advantage` and `--gae-lambda` the same way, so a resume
trains as the run did; a flag you pass overrides the saved value, and
`config.json` records the change under `resumes`. (Before 2026-12-06 these
fell back to the defaults on a resume.) Iterations past the schedule's end stay at `--actor-lr-min`, and a
new `--actor-lr-min` moves the end of the decay. Switching to linear on a
resume starts a new decay from where the run stopped. To continue a finished
run at a fixed 3e-5:

```sh
uv run python -m train --resume 20261102-230211 --iterations 200 \
  --actor-lr-min 3e-5
```

The reward is +0.1 per VP gained (or -0.1 per VP lost), and on the move
that ends the game +1 for the winner and -1 for everyone else.
`--vp-reward-fade START:END` fades the VP part out over training: the full
+0.1 until iteration START, falling linearly to nothing at END, after which
only winning or losing counts. The VP reward helps early, when a random
policy almost never wins, but late in training it can reward VP that doesn't
lead to a win. The win reward is never scaled.

```sh
uv run python -m train --vp-reward-fade 150:450 --iterations 600
```

`config.json` records `vp_reward_fade`, and the training log's
`vp_reward_scale` column shows the share each iteration used. A resume keeps
the run's fade unless you pass `--vp-reward-fade` (`off` turns it off). The
returns and the critic's values shrink as the VP reward fades, so
`return_mean` and `value_mean` aren't comparable with runs without it.

The critic is privileged by default (`--critic-privileged`, added
2026-12-05). Along with the state, it sees what the actor can't: each
opponent's true resource counts, dev cards by type (VP cards included) and
full VPs (`Engine.state_with_privileged`, 33 floats). The critic only shapes
the advantages during training, so the policy still plays from public
information. It keeps the card estimates too: a critic of the hidden state
alone can bias the policy gradient. A resume keeps the run's setting, and
runs from before it had a plain critic. Changing it on a resume keeps the
actor and starts the critic fresh. Compare `explained_var_mc` with earlier
runs to see whether the extra information helped the critic.

`--actor-weight-decay D` (default 0, off) shrinks the actor's weight
matrices after every step by `1 - lr * D`, as AdamW does; biases and
LayerNorm parameters are left alone. As the policy sharpens its weights keep
growing (about 30% over a 900-iteration run), and decay holds that back. It
runs outside Adam, so checkpoints load with or without it, and a resume keeps
the run's value. The training log's `actor_weight_norm` column tracks the
weights.

Each iteration collects `--batch-size` games in parallel (default 64) for
3,000 steps by default, then trains the actor for `--actor-passes` passes over that data
(default 4) and the critic for `--critic-passes` (default 2 for graph, 4 for
ff, at most `--actor-passes`). Collecting more games with fewer passes keeps
the number of updates per iteration the same but uses each sample fewer
times, which leaves the critic less room to memorize the buffer's games:

```sh
uv run python -m train --batch-size 128 --actor-passes 2 --critic-passes 1
```

The buffer lives on the GPU: 64 games use about 6 GB for the graph network,
128 about twice that.

Each run's settings are in `checkpoints/<timestamp>/config.json`: network,
layers, advantage, passes, batch size, learning rate and decay, baseline, the
git commit (and whether it had uncommitted changes), and total iterations.
Logs are just `logs/train-<timestamp>.csv` and
`logs/validation-<timestamp>.csv`. Resuming updates `config.json` to the new
settings and adds an entry to its `resumes` list. Every checkpoint also
carries the config under `"config"`:

```python
import torch
torch.load("checkpoints/<timestamp>/actor_latest.pt", weights_only=True)["config"]
```

### Trade and exploration metrics

The training CSV and dashboard report the sampled policy before each update.
The existing `entropy` column and PPO entropy bonus still use the distribution
during optimization.

- `normalized_entropy` averages `H / log(number of legal actions)` over
  decisions with at least two choices. A uniform policy scores 1 and a
  deterministic policy scores 0. Raw entropy (nats) and normalized entropy
  are also broken down by decision. `trade_initiation` includes every state
  where offering is legal, even if the player builds or ends the turn.
  The other groups are proposal, response, partner selection and all
  remaining decisions.
- `trade_initiation_rate` measures how often players start a trade when they
  can. `trade_acceptance_rate` counts accepts among eligible responses.
  `trade_completion_rate` counts completed exchanges among offers resolved
  in the rollout, including offers automatically rejected by everyone.
- `trade_offers_per_turn` and `trade_completions_per_turn` divide broadcasts
  and completed exchanges by the number of EndTurn actions.
- `trade_steps_fraction` includes initiation through partner selection.
  `non_trade_steps` counts all other actions in the update.
  `trade_proposal_entropy_share` is the fraction of total rollout entropy
  contributed by choosing offer terms.

An empty group or zero denominator logs 0.

To also play a checkpoint from another run during validation (for example,
the feed-forward baseline while training the graph network), set
`CATAN_BASELINE_CHECKPOINT`. It plays 2 trained seats vs 2 baseline seats
(parity 50%), logged as `*_vs_baseline_2v2`. Runs before 2026-11-07 played
1 vs 3 instead (parity 25%) and log `*_vs_baseline`:

```sh
CATAN_BASELINE_CHECKPOINT=checkpoints/<timestamp>/actor_latest.pt \
  uv run python -m train --network graph
```

Compare two trained actors head to head. Each argument is a run name under
`checkpoints/`, a run directory, or an actor `.pt` file (a run uses its
`actor_latest.pt`). Without arguments it plays the newest graph run against
the newest feed-forward run.

```sh
uv run python -m train.compare 20261101-125508 20261101-123034
uv run python -m train.compare 20261101-125508 checkpoints/20261101-123034/actor_iter_100.pt --matches 1000
```

It plays 1 A vs 3 B and 1 B vs 3 A (parity 25%), then 2 A vs 2 B (parity
50%), and prints each win rate with a 95% confidence interval.

Rate trained actors on one global Elo scale, from 4-player free-for-all
games (4 different networks at each table). The participants are listed in
`elo/networks.txt`, one run name or actor `.pt` per line.

Each network is the focus of 100 tables (`--tables`). A table is that
network and 3 others picked at random, playing 100 games (`--games`). The
seating rotates from game to game, so each network plays every seat equally
often. Every network plays at least 10,000 games as the focus, plus the
tables where it was picked as an opponent. The ratings are a Plackett-Luce
fit of who won each game (Bradley-Terry extended to 4 players), on the Elo
scale with 20261031-083317 anchored at 1000.

```sh
uv run --no-sync python -m train.elo
```

To give one new network more games, add it to `elo/networks.txt` and use
`--focus` with its run name. This schedules 200 tables of 100 games each
for the four-layer actor. Every new game includes it and three opponents
from the full pool. The script refits **all** Elo ratings using the saved
results and the new games.

```sh
uv run --no-sync python -m train.elo --focus 20261213-092119 --tables 200
```

`--tables` is a target total. If the actor already has 100 tables as the
focus, this command plays 100 more. Without `--focus`, the target applies
to every listed network.

- Results are stored in `elo/tables.csv` and never replayed. To rate a new
  run, add it to `elo/networks.txt` and run the same command: it plays only
  the new run's 100 tables, then refits the whole table into
  `elo/ratings.csv`. Older ratings can move a little each time.
- A table is played again if one of its checkpoint files has changed, so
  rate a run after it finishes, not while it's still training.
- Keep `--games` the same across runs. Tables played with a different count
  aren't reused.
- Tables are played 50 at a time in one engine batch (`--batch`). The
  `tables` bar shows overall progress. The `games` bar shows the current
  batch (50 tables x 100 games = 5000 games) and starts over for each batch.
  A full run over 33 networks (3300 tables) takes about 45 minutes.
- An interrupted run keeps every batch it finished. Run it again to carry on.

Benchmark a trained actor against [catanatron](https://github.com/bcollazo/catanatron)'s
bots, in catanatron's engine (`bench/catanatron/`). Install it once (the
`bench` dependency group, pinned to a GitHub commit; the PyPI release lacks
the search bots):

```sh
uv pip install "catanatron @ git+https://github.com/bcollazo/catanatron.git@ecf931181b9a65bb4116a2153fb78c16f1438e00"
uv run --no-sync python -m bench.catanatron 20261107-155220 --opponent AB:2 --games 200
```

`--opponent` is a catanatron player spec for the other seats: `R` (random),
`W` (weighted random), `VP`, `F` (greedy on a hand-tuned evaluation), `AB:2`
(alpha-beta search on it, the strongest and slowest: about 10 s per game),
`M:100` (MCTS). `--seats 2` plays 2 vs 2 (parity 50%; default 1 vs 3, parity
25%). Games run on the CPU in `--workers` processes.

The bot rebuilds our engine's state vector from the catanatron game
(`encode.py`, checked against the Rust encoder by `test_encode.py`), with the
board matched to our node, road and tile ids (`board_map.py`), and plays the
legal catanatron action our actor scores highest. Moves the two engines split
differently (robber + steal, year of plenty, monopoly) are picked one step at
a time as in our engine. The card estimates come from our engine's estimator,
fed the hand changes a real player could see. Before the roll it weighs
rolling against playing a dev card first, as in our engine (actors from
before RollDice always roll first), and it rejects player trades.

Running the tests.

```sh
uv run python -m pytest
```

Profile a training run with samply.

```sh
samply record uv run --no-sync python -m train
```

Time the engine, the state and mask encoding, the conversion to tensors and the
sampling, stage by stage. It runs the real rollout step with the network
stubbed out, and takes a few seconds:

```sh
uv run --no-sync python -m bench.encoding
samply record uv run --no-sync python -m bench.encoding   # down to Rust functions
```

The GPU stages (upload, sampling) are slower and noisier while something else
uses the GPU. `cargo bench -p rcatan -- encode` splits the Rust side further
(see `crates/engine/README.md`).

For a CUDA timeline, run NVIDIA Nsight Systems (`nsys`) from the `python/`
directory. The first command uses the newest run with both `config.json`
and `train_latest.pt`. The second selects a run and captures more steps.

```sh
./bench/nsight/capture.sh
./bench/nsight/capture.sh 20261223-024713 --steps 3000
```

The script warms up outside the capture, reloads the checkpoint, then records
one rollout (64 steps per game by default) and one PPO update in memory.
It leaves training logs and checkpoints untouched. Open the report under
`logs/nsight/` with the printed `nsys-ui` command. Expand the NVTX rows to
see the rollout, actor and critic passes, and optimizer steps. Each
`rollout.step` contains `engine.state`, `engine.action_mask`, `actor.inference`
and `engine.step`; the gaps between them are tensor conversion and sampling.

Running the game server (API on port 8000, on all interfaces). Override with
`HOST` / `PORT`; `HOST=127.0.0.1` keeps it to this machine.

```sh
uv run python -m server
```

Then, in another terminal, run the web UI from `web/` and open
http://localhost:5173, or `http://<tailscale-ip-or-name>:5173` from another
device. Vite listens on all interfaces and proxies `/games`, `/checkpoints`
and `/training` to port 8000 on this machine.

```sh
cd ../web
pnpm dev
```

The server loads bots from `checkpoints/<timestamp>/actor_latest.pt`
(written by `python -m train`), relative to the directory it starts in. Each
run shows up in the UI's "bot:" selector; "latest" picks the newest one. If no
checkpoint loads, for example one trained on an older state-vector size, it
falls back to a random bot.

- `CATAN_CHECKPOINT_DIR`: checkpoint root (default `checkpoints`)
- `CATAN_ACTOR_CHECKPOINT`: pin a specific checkpoint file as the default bot

