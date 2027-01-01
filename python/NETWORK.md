# History of network improvements

One subsection per training run, newest first in each section. For each run:
what it tested, what changed from the run before, and how it came out.

## Transformer based

Actor head `--actor-head transformer` (`train/actor/action_token_transformer_actor.py`): the
graph encoder turns the state into node, road and global tokens, a board
transformer mixes them, and 300 learned action tokens (one per action) read
the board through cross-attention. Each action's logit comes from its own
token. Nothing tells an action token which part of the board it is about; it
has to learn where to look.

Common to all transformer runs:

- GAE with lambda 0.95, discount 0.996.
- Graph encoder with 3 layers, `GraphCritic` as the critic (the same as the
  entity runs).
- 128 games x 3000 steps per iteration, 2 actor passes, 1 critic pass.
- Linear learning-rate decay from 1e-4 to 3e-5 over 600 iterations.
- Baseline: 20261102-230211, except 194817 (20261107-155220, played 2 vs 2).

### 20261107-194817: wired action tokens (`transformer-wired`)

- **Tests:** whether the transformer catches up with the graph network when
  each action token doesn't have to learn where on the board it acts.
- **Changes from 075928:**
  - `--actor-head transformer-wired`: each action token starts as its learned
    vector plus the board tokens it acts on (a fixed 300 x 127 source
    matrix). A road gets its road token and its two end nodes, a settlement
    or city its node, a robber move its tile's six corners, and everything
    else the global token. The attention still reads the whole board.
  - The wired `action_emb` starts at std 1.0.
  - The state has the card estimates (2031 floats), as in 155220.
  - Baseline: the fully trained 155220, the best graph run, played 2 vs 2
    (parity 50%) instead of 1 vs 3.
  - Minibatch 4096 (2 micro-batches of 2048), gradient clipping at 2.0.
- **Result:**
  - vs baseline (2 vs 2): 9.0% average over iterations 1-50, 30.0% over
    101-150, 40.8% over 201-250, 49.3% over 401-450 and 52.8% over 501-600.
    It flattened only in the last 100 iterations. The earlier transformers
    flattened around iteration 400.
  - Entropy fell steadily: 0.36, 0.32, 0.28, 0.26 and 0.24 by 100-iteration
    block, lower than the graph runs. KL went from 0.006 to 0.003 as the
    learning rate decayed. Explained variance was about 0.63.
  - Stopped by accident at iteration 160 and resumed with no break in the
    curves.
  - About 8 h 15 min, against 3 h 19 min for 155220 (about 2.5x slower).
- **Head-to-head vs 155220** (`train.compare`, 5000 games per matchup):
  - 1 194817 vs 3 155220: 24.3% ± 1.2% (parity 25%).
  - 1 155220 vs 3 194817: 24.5% ± 1.2% (parity 25%).
  - 2 vs 2: 50.0% ± 1.4% (parity 50%).
  - Unlike every earlier pair, neither policy loses when it is alone at the
    table.
- **Verdict:** the first transformer to match the best graph run, but no
  better, at 2.5x the training time. `entity-robber` stays the default. Two
  different architectures ending at the same strength suggest the training
  setup (self-play, reward, 600 iterations), not the network, is now the
  limit.

### 20261106-075928: larger pos_emb init, looser gradient clipping

- **Tests:** whether the transformer learns faster per sample when its
  board tokens are easy to tell apart, while still learning (not
  hand-wiring) which board token each action should read.
- **Changes from 222120:**
  - `pos_emb` starts at std 1.0 instead of 0.02. The node tokens come out of a
    LayerNorm at about std 1, so at 0.02 the position was about 2% of each
    token, and empty nodes or roads looked almost the same to the attention.
  - `--max-grad-norm` 2.0 instead of 0.5. At 0.5 every step from iteration
    51 on was clipped, so the clip no longer singled out outliers.
- **Watch:** vs baseline before iteration 100 (222120: 2.9%, 115058: 8.0%),
  `actor_grad_clipped` well below 100%, and entropy not dropping below
  115058's.

### 20261105-222120: smaller transformer, 4096 minibatch, gradient clipping

- **Tests:** whether a cheaper, more stable transformer can match the
  entity head (115058).
- **Changes from 230947:**
  - Action reader is cross-attention only: no 300 x 300 self-attention among
    action tokens.
  - FFN width 2x hidden (256) instead of 4x (512).
  - The two transformers run in bfloat16 autocast on the GPU. The graph
    encoder and the readout stay in float32.
  - 4096 minibatch through gradient accumulation (2 micro-batches of 2048),
    so about 188 actor steps per iteration instead of about 750.
  - Gradient-norm clipping at 0.5, with the norms logged.
  - 0.82M actor parameters instead of 1.22M (`GraphActor`: 0.32M).
- **Result:**
  - No KL spikes (max 0.0085). Clipping capped several outlier steps: the
    largest was 35x the iteration's mean norm (iteration 41), others 16-17x
    (iterations 234, 537).
  - The mean actor gradient norm grew from 0.05 to about 0.95, so from
    iteration 51 every step was clipped.
  - vs baseline: 16.3% average over iterations 501-600, against 21.7% for 115058. It caught up early (2.9% vs 8.0% at iterations 1-100) and then
    flattened after about iteration 400.
  - Entropy ended lower than 115058's (0.23 vs 0.29) despite playing worse:
    it committed early rather than running out of capacity.
  - 7 h 51 min, against 3 h 35 min for 115058.
- **Verdict:** stable, but still behind the entity head. Led to 075928.

### 20261105-210942: first 4096-minibatch run (stopped at iteration 81)

- **Tests:** the smaller transformer with a 4096 minibatch, before gradient
  clipping existed.
- **Result:** a KL spike of 0.050 at iteration 46 (usual: 0.005-0.007). This
  run is why clipping was added. Stopped and restarted as 222120.

### 20261104-230947: first transformer (stopped at iteration 534)

- **Tests:** whether learned action tokens with attention over the whole
  board beat the entity head's per-action readouts.
- **Setup:**
  - A full `nn.TransformerDecoder`, with self-attention among the action
    tokens and a 512-wide FFN.
  - Minibatch 1024, no gradient clipping.
- **Result:**
  - About 6x slower per iteration than 115058.
  - 14 KL spikes above 0.015 (up to 0.064).
  - vs baseline: 11.0% at the end, against 7.5-22% for 115058 over the same
    iterations.
- **Verdict:** too slow and unstable. Its checkpoints no longer load into the
  current `TransformerActor`.

## Graph based

`--network graph` gives the actor and critic separate graph encoders over 54
intersections and 72 roads. Both default to three layers of four attention
heads each. The default `entity-trade-shared` actor scores a road from its two
endpoints, a settlement or city from its node and a robber move from the six
corners of its tile. A pooled board summary feeds a 128-wide hidden layer
shared by the general action head and the trade evaluator. The evaluator
combines that representation with 20 resource counts from the acting
player's perspective (current hand, payment, receipt and projected hand).
It produces a 128-wide embedding with separate proposal and response outputs.

### 20261224-223904 — AdaLN graph, stopped at iteration 1,060

**The actor struggled to expand and rarely closed a trade.** Against the
fixed baseline (`20261218-161303`, iteration 4,000), its rolling 2v2 win rate
went from 6.30% at iteration 300 to 6.85% at 1,050, the last completed
validation. All 1,060 training rows were finite.

**Global Elo at iteration 1,060.** In the [December 25 ratings](elo/ratings.csv),
the final actor ranked **29th of 39 at 1,385.2 Elo** (95% margin ±13.9
relative to the anchor). The December 18 baseline rated 1,639.2 in the
same fit. AdaLN won 2,439 of 20,000 four-player games (12.20%) across
[200 tables](elo/tables.csv) with rotating seats. At 155 of those tables,
all three opponents came from runs trained before player trading was
available. The 2v2 checks below used opponents that could trade.

This run used `--network graph --global-conditioning adaln --actor-layers 3`
with the shared trade head. Both actor and critic projected local node features
and global features separately. The AdaLN encoder (since removed, see
`git show 8ec2abe:python/train/network_graph.py`) used the global embedding to
shift, scale and gate each message-passing block and added a SwiGLU
feed-forward block at each node. The December 21 graph concatenated globals
onto each node at input and had four actor layers.

The gap persisted at both equal iteration count and similar elapsed time.
Each win rate below averages the ten 200-game checks ending at the indicated
iteration against the December 18 baseline. Checks reuse seeds and change
the evaluated checkpoint. Parity is 50%.

| Run | Actor parameters | Hours to 1,050 | Win rate at 1,050 | Iteration near 8.3 h | Win rate then |
|---|---:|---:|---:|---:|---:|
| `20261224-223904` graph, AdaLN | 1,055,986 | 8.35 | 6.85% | 1,050 | 6.85% |
| `20261221-202008` graph, concat | 482,418 | 7.64 | 31.40% | 1,140 | 30.80% |
| `20261223-024713` multi-graph | 3,225,250 | 25.07 | 52.25% | 340 | 38.95% |

**AdaLN vs the December 21 graph, both at iteration 1,050.** Each actor
played two independent seats on the same 768 fresh boards per condition,
128 per seat assignment. Play was greedy except where indicated. Bank trades
stayed legal. The 95% intervals use paired differences across boards and
exclude retraining variation.

| Change from ordinary play | AdaLN wins | Win rate | Change in percentage points (95% interval) |
|---|---:|---:|---:|
| None | 115 | 14.97% | — |
| Dec 21 chooses opening settlements and roads for all seats | 123 | 16.02% | +1.04 (−2.40 to +4.49) |
| Disable player trades for all seats | 191 | 24.87% | +9.90 (+6.12 to +13.67) |
| AdaLN makes no offers | 74 | 9.64% | −5.34 (−8.30 to −2.37) |
| AdaLN rejects all incoming offers | 125 | 16.28% | +1.30 (−2.07 to +4.67) |
| AdaLN samples offer terms from its policy | 114 | 14.84% | −0.13 (−3.39 to +3.13) |
| AdaLN picks its best legal one-for-one offer when available | 133 | 17.32% | +2.34 (−1.08 to +5.77) |

- **Trading.** In ordinary play, AdaLN gave one card and asked for two in
  99.3% of its 79,339 offers. It completed 2.46% of its offers vs 20.46% for
  Dec 21. Requiring one-for-one terms raised completed offers per seat from
  1.27 to 8.41 without a clear win-rate gain.
- **Expansion.** With player trades off, AdaLN saw 0.87 decisions per seat per
  game where it could build a settlement after setup, vs 1.89 for Dec 21.
  Both built immediately over 99% of the time. AdaLN built 4.63 roads per
  seat vs 6.42. When at least one road choice would connect a new site
  satisfying the distance rule, AdaLN chose such a road 62.4% of the time vs
  75.0% for Dec 21.

The engine also changed during these experiments. Replaying 38,400 random
legal moves with direct offers and 38,400 with two-step offers on the
December 23 and 24 builds gave identical public and privileged states,
player IDs, legal actions, rewards and game outcomes on those trajectories.

**Why AdaLN underperformed (and why local-node dilution was not the main bottleneck).**
AdaLN was introduced to fix "global dilution" in `GraphEncoder` (concatenating
199 globals onto 30 local node features makes the 54 nodes start at 0.884
pairwise cosine similarity with a 0.29 local-to-global input std ratio).
Diagnosing both this run and the two earlier AdaLN v1 runs (`20261224-195342`
and `20261224-202821`, without SwiGLU, `1 + gate_delta` or post-norm
`out_proj`) points to three separate problems—and shows that input dilution
was mostly an initialization effect rather than `GraphEncoder`'s real limit:

- **Input dilution was not the bottleneck.** In `20261224-195342`, AdaLN v1
  led Dec 21 at iteration 10 (60.8% over 600 2v2 games), when both models
  were still near initialization, then fell behind by iterations 60–70
  (29.2% / 25.2%). With matched proposal entropy (0.002) and actor weight
  decay (0.01), `20261224-202821` (579,698 actor / 462,721 critic params, no
  critic memorization) still trailed at iteration 250 (43.1% vs Dec 21 and
  40.6% vs Dec 18 over 288 fresh 2v2 games). In Dec 21 `concat`, the
  local-to-global input std ratio adapted from 0.29 to 0.48–0.52 while
  retaining stronger building/road sensitivity than AdaLN; even
  `multi_graph` settles at 0.67–0.80 node cosine similarity at iterations
  500–900 while beating Dec 18. Removing concat dilution moved iter-100
  baseline win rate by 0 points (4.0–4.5% across `concat`, AdaLN v1 and
  AdaLN v2), whereas `multi_graph` reached 24.5% by iteration 50 and 32.0%
  by iteration 100—indicating that `GraphEncoder`'s real limits are lack of
  long-range global entity attention, lack of player/resource/tile entity
  structure and weaker trade/road inductive biases, not concat dilution.
  Without separate entity tokens, forcing all 199 heterogeneous globals
  through a single 128-dim multiplicative bottleneck also created cross-talk
  (swapping public globals shifted `223904@1050`'s relative road logits by
  4.89 vs 3.58 for swapping the board, and swapping static tiles perturbed
  trade proposals 5.4x more than in Dec 21: 0.81 vs 0.15).
- **Critic memorization and VP/global blindness (v2).** Adding per-node
  SwiGLU, `ffn_adalns` and `out_proj` tripled `GraphCritic` from 298,241
  (`concat`) to 939,009 parameters with no critic weight decay (extending
  the overfitting already seen in `20261212-230558` at 590,977 params).
  Within its single pass per rollout, `critic_loss` dropped from initial MSE
  ~0.10 to 0.013–0.016 (ratio 0.13–0.16, vs 0.35–0.47 in `concat` and
  0.38–0.43 in AdaLN v1), and logged `explained_var_mc` fell to 0.12–0.13
  across iterations 101–300 (vs 0.19–0.21 in `concat` and 0.20–0.22 in
  AdaLN v1). On held-out completed games played by `223904@1050`, Dec 21's
  iter-1,000 `concat` critic predicted `223904`'s own returns better than
  `223904@1050`'s critic (`ev_mc` 0.126 vs 0.087, corr 0.390 vs 0.321), and
  on Dec 18 games `223904@1050` degraded to `ev_mc` 0.012 (down from 0.052
  at iter 500, vs 0.089 for Dec 21). Feature-swap ablations on 32 mid-game
  states showed `223904`'s critic was dominated by static tile layouts
  (`diff_std` 0.328 at iter 1,050; 0.376 at iter 500) while changing only
  0.042 (0.028 at iter 500) when swapping VPs—3.5x–5x less VP-sensitive than
  `concat` (0.146 in Dec 21, 0.139 in Dec 18) and 2.5x–3x less sensitive to
  public globals and privileged opponent features.
- **Unbounded gates and post-`out_norm` FiLM amplification (v2).** Open
  `1 + gate_delta` residual gates reached `[−3.57, +3.97]`, growing the
  layer-2 residual stream to `std` 5.15–7.78, while `out_proj` `scale` after
  `out_norm` reached `[−2.96, +3.91]`. Downstream heads assume normalized
  node embeddings: `h_u * h_v` in `road_head` scales quadratically with
  `1 + scale` and spiked to `max 205.9` (`std 4.87`, vs `max 46.0` /
  `std 2.40` in Dec 21), and negative `1 + scale` flips `h.amax(dim=1)`
  inside `_pool`. In the training logs, `actor_weight_norm` grew 55%
  (40.9 → 63.1, vs 42.4 → 52.0 in Dec 21) and `approx_kl` / `clip_frac` rose
  as the learning rate decayed (0.0040 → 0.0074 and 3.3% → 7.1%, opposite
  the downward trend in `concat`).

**Next test.** Keep `GraphEncoder` on its concat encoder—AdaLN was removed
from `network_graph.py` (now `train/shared/road_graph_encoder.py`) on 2026-12-27 (and `20261224-223904` removed from the
Elo pool), so those checkpoints no longer load. To close the gap with
`multi_graph` without paying its full compute cost, test smaller `multi_graph`
configs (`--actor-layers 3 --hidden-size 96` below) or port its structural
pieces—explicit build-unlock trade features, entity heads and cheap global
board-context attention—rather than AdaLN + SwiGLU over flat globals.

### 20261223-024713 — Multi-graph, stopped at iteration 1,286

The [multi-graph actor](train/actor/entity_graph_actor.py) used four layers of
width 128. It updated road embeddings, modeled tiles, players and resources
as separate entities, scored exchanges with a bilateral trade head and
learned to predict hidden opponent cards and scores during training.
These changes were tested together.

The ten-check average against the December 18 actor first reached 50% after
14.3 hours (iteration 590), compared with 23.9 hours for the December 21 graph
(iteration 3,320). The lead narrowed later. At about 28.8 hours the averages
were 52.45% at multi-graph iteration 1,220 and 50.15% at graph iteration 4,000.

At iteration 1,270, multi-graph won 1,266 of 2,400 fresh 2v2 games against
December 18 (52.75%, 95% Wilson interval 50.75–54.74%). It won 59.50% with
alternating seats and 49.38% with adjacent seats. Against its own iteration
900 it won 1,164 of 2,400 games (48.50%, 46.50–50.50%). The extra 8.2 hours
produced no clear head-to-head gain.

**Next test.** Try `--network multi_graph --actor-layers 3 --hidden-size 96`.
This reduces the actor from 3,225,250 to 1,553,434 parameters. Compare at
equal elapsed time to see whether it keeps the early lead.

### 20261212-230558 — Wider privileged critic

**Keep 20261206-215919 as the baseline.** Widening the critic from 128 to
192 increased its parameter count from 279,297 to 590,977. Training took
8 h 48 min, up from 7 h 42 min (+14%). The actor stayed at width 128 with
125 public globals. The critic also saw the same 33 private features.
Both runs used three layers, four heads, GAE lambda 0.95 and 1,500 iterations.

| Metric | 215919 (128) | 230558 (192) |
|---|---:|---:|
| Critic loss, last 100 iterations | 0.0884 | 0.0844 |
| `explained_var_mc`, last 100 iterations | 0.2531 | 0.2426 |
| MC explained variance on the same 754,948 positions | 0.2651 | 0.2427 |
| MC explained variance in the final third of those games | 0.4577 | 0.4248 |

The wider critic fit its GAE targets better. Those targets depend on the
critic's own predictions. To check prediction quality against outcomes, we
scored both final critics on 1,500 fresh self-play games per actor, sampling
legal actions from each policy. The wider critic explained less variance
on games from either actor. The combined difference was −0.0225 (95% interval
−0.0293 to −0.0154, resampling whole games within each actor's sample).

The last ten 200-game validations against 215919 averaged 46.3% in 2v2.
At iteration 1,500, `train.compare` gave 49.6% over 5,000 games. A separate
test on fresh boards used each two-seat assignment equally often and counted
one completed game per board. The table shows 230558's results in that
test, where parity is 50%.

| Opponent | Wins / games | Win rate | 95% Wilson interval | VP per seat, 230558 vs opponent |
|---|---:|---:|---:|---:|
| 215919 | 5,751 / 12,000 | 47.93% | 47.03–48.82% | 7.07 vs 7.19 |
| 111037 | 2,960 / 6,000 | 49.33% | 48.07–50.60% | 7.17 vs 7.22 |

These intervals measure variation across games for the final checkpoints.
We only trained one run per configuration, so training seed effects remain
uncertain.

**Next experiment — four actor layers.** Start a fresh run with 215919's
settings and increase actor depth from three to four (`--actor-layers 4`).
Use `--global-features 125 --critic-hidden-size 128` and validate against
215919's final actor. A fourth layer extends the average
number of intersections whose local features can reach a node from 14.4
to 21.3, including the node itself. Actor parameters rise from 366,698 to
433,898. The older six-layer experiment (20261101-215109) stalled under
an earlier training setup.

Keep four heads for this test. On 19,508 decisions with multiple legal
actions from 215919, forcing the heads to share their mean attention weights
in all three layers changed 11.4% of top choices. This shows that the actor
uses different attention patterns. Whether eight heads help at width 128
(16 channels per head instead of 32) remains open.

### 20261212-111037 — 177 public global features

This run added 15 opponent production estimates by resource and 37 features
for the bank, development deck, remaining pieces and robber. Both networks
kept width 128. Training took 7 h 55 min for 1,500 iterations.

- Against 215919, `train.compare` reported 48.4% ± 1.4 percentage points
  in 5,000 2v2 games, with 7.11 vs 7.17 VP per seat. As the lone player
  against three copies of the other policy, 111037 won 23.3% and 215919
  won 25.1% in the reverse matchup.
- Final 100-iteration `explained_var_mc` averaged 0.2441 vs 0.2531 for
  215919. The two actors were close in the wider Elo pool (1701.5 vs 1699.7
  in the December 12 ratings). Use 125 globals for the next controlled test.

### 20261208-214026 — 312 public global features

The first expansion added 150 opponent production values by resource and
dice roll plus 37 board features. The actor trailed 215919 at every matched
checkpoint tested. Its 2v2 win rate rose from 44.17% at iteration 300 to
49.18% at iteration 1,500 (11,804 wins in 24,000 games, 95% interval
48.55–49.82%). On the same 780,699 positions its critic explained 0.2402
of MC return variance vs 0.2476 for 215919. This led to the smaller
production summary in 111037. The 2,220-float layout has since been removed.

### 20261206-215919: 1500 iterations (current best)

- **Tests:** whether a longer run with a slower learning-rate decay keeps
  improving. In 222940, resuming at the minimum learning rate didn't.
- **Changes from 222940:** 1500 iterations in one run, with linear decay
  from 1e-4 to 3e-5 spread over 1500 instead of 900. Baseline: 222940's
  `actor_iter_900.pt`, played 2 vs 2. Everything else the same as 222940's
  iterations 1-900: actor weight decay 0.01, privileged critic, 128 games,
  2 actor passes and 1 critic pass, VP fade 150:450. No resume. Run from
  `26a850b` with uncommitted changes.
- **Result:**
  - vs baseline (2 vs 2), by 100-iteration block: 15.5%, 30.8%, 34.2%,
    37.8%, 40.8%, 45.1%, 45.3%, 45.5%, 48.1%, 47.9%, 48.0%, 50.1%, 50.0%,
    49.6%, 50.3%. Level at about 50% from iteration 1100 on.
  - Entropy came down more slowly with the slower decay (0.354 vs 0.297
    over 801-900) and reached 0.294 by 1401-1500.
  - The weight norm levelled at about 45.3 from iteration 700, a little above
    222940's 43.4. As in 222940, the actor gradient norm and the share of
    steps clipped rose as the learning rate fell: 1.49 and 5.0% over
    1401-1500. KL fell from 0.0075 to 0.0031 (max 0.0080).
  - `ev_mc` 0.253 over 1401-1500, against 0.260 for 222940 over 801-900.
    Steps to beat random bots 156.5 vs 153.6.
  - About 7 h 42 min, 18.5 s per iteration.
- **Head-to-head at 1500 vs 222940 iteration 900** (`train.compare`, 5000
  games per matchup):
  - 1 215919 vs 3 222940: 26.7% ± 1.2% (parity 25%).
  - 1 222940 vs 3 215919: 21.6% ± 1.1% (parity 25%).
  - 2 vs 2: 53.6% ± 1.4% (parity 50%). VP per seat 7.17 vs 7.01.
  - The new run wins all three matchups, and none of the intervals includes
    parity. The validation curve put it at only about 50% against the same
    opponent. That evaluation uses fewer games on fixed boards.
- **Verdict:** about +3.6 points over 222940 iteration 900 in 2 vs 2, the
  second measurable gain in this series. The best checkpoint is now
  `actor_latest.pt` (iteration 1500). Still open: how much of the gain comes
  from the extra iterations and how much from the slower decay. To find
  out, compare `actor_iter_900.pt` from this run against 222940 iteration
  900.

### 20261206-150746: stronger actor weight decay (0.03)

- **Tests:** whether more decay than 222940's 0.01 helps more.
- **Changes from 222940:** `--actor-weight-decay 0.03`. Baseline: 222940's
  `actor_iter_900.pt`, played 2 vs 2. Everything else the same: privileged
  critic, 128 games, 2 actor passes and 1 critic pass, linear decay from
  1e-4 to 3e-5 over 900 iterations, VP fade 150:450. Run from `348b0b6`
  with the privileged-critic, weight-decay and resume changes not yet
  committed.
- **Result:**
  - The weight norm fell throughout (37.5 to 34.5) instead of levelling
    off. Entropy stayed higher: 0.347 vs 0.297 over 801-900.
  - The gradient rose as the weights shrank, as the LayerNorm explanation
    in 222940 predicts: actor gradient norm 0.86 to 1.88, and the share of
    steps clipped at 2.0 rose to 30% over 801-900 (41% by iteration 900).
    The clip was then cutting the learning rate, not trimming outliers.
    Single-batch spikes reached 42 (iteration 530); KL stayed under
    0.0087.
  - `ev_mc` 0.265 vs 0.260, the same.
  - vs baseline (2 vs 2), by 100-iteration block: 14.1%, 28.8%, 33.3%,
    35.5%, 37.6%, 45.0%, 46.1%, 47.6%, 49.5%. Behind 222940 against its own
    baseline in every block from 101. Steps to beat random bots 156.9 vs
    153.6.
- **Head-to-head vs 222940 iteration 900** (2 vs 2, 1000 games each on the
  validation boards and seeds 777, 1234, 4321): 49.2%, 49.0%, 51.3%, 50.7%,
  so 50.1% ± 0.8% over 4000 games. VP margin -0.05 ± 0.04.
- **Verdict:** no better than 0.01, and it learned more slowly. 0.01 stays
  the setting; more decay mostly turns into gradient clipping. 222940
  iteration 900 is still the best.

### 20261205-222940: actor weight decay (best until 215919: iteration 900)

- **Tests:** whether decoupled weight decay on the actor stops the weight
  growth seen in every run (41.7 to 53.6 in 234940), keeps entropy up and
  plays better.
- **Changes from 102239:**
  - `--actor-weight-decay 0.01`: after each actor optimizer step, the
    actor's weight matrices (not biases or LayerNorm gains) are multiplied
    by `1 - lr * 0.01`, outside Adam (AdamW-style).
  - Baseline: 102239's final actor, played 2 vs 2.
  - Everything else the same as 102239 for iterations 1-900: privileged
    critic, 128 games, 2 actor passes and 1 critic pass, linear decay from
    1e-4 to 3e-5, VP fade 150:450.
  - Resumed at 900 for 300 more iterations at 3e-5. The resume didn't keep
    the run's settings: it used the defaults of 64 games, 4 actor passes
    and 2 critic passes. The validation opponents also moved, from
    iterations 450/675 to 600/900, so `vs_50` and `vs_75` don't compare
    across iteration 900.
  - Run from `348b0b6` with the privileged-critic and weight-decay changes
    not yet committed.
- **Result (1-900):**
  - The weight norm stopped growing: 37.0 at the start, about 43.4 from
    iteration 500 on (102239 kept growing). The encoder's weight matrices
    stayed at about 28, against 30 to 38 without decay.
  - Entropy stayed higher in every block: 0.297 vs 0.268 over 801-900.
  - The actor gradient norm and the share of steps clipped went up, not
    down: 1.42 vs 1.21 and 2.8% vs 0.69% over 801-900. With the same
    positions and advantages, the encoder's gradient was 0.774 with decay
    and 0.656 without, at smaller weights. So weight growth was not what
    raised the gradient in 234940. Likely cause: the encoder's layers feed
    LayerNorms, which are scale-invariant, so their gradients scale with
    1/‖W‖ and decay raises them. 150746 (0.03) fits this. KL stayed normal (max
    0.0078).
  - `ev_mc` 0.260 vs 0.263, the same.
  - vs baseline (2 vs 2), by 100-iteration block from 601: 49.7%, 52.9%,
    53.8%. Steps to beat random bots 153.6 vs 157.4.
  - About 19 s per iteration.
- **Head-to-head at 900 vs 102239** (2 vs 2, 1000 games each on the
  validation boards and seeds 777, 1234, 4321): 51.2%, 55.1%, 52.1%,
  53.2%, so 52.9% ± 0.8% over 4000 games. VP margin +0.08 ± 0.04 per game.
- **Result (resume, 901-1200):**
  - vs baseline by block: 53.2%, 50.7%, 52.5%, no gain. vs iteration 900
    (now the `vs_75` opponent, parity 25%): 27.3%, 26.2%, 23.9%.
  - With 4 passes, KL rose from 0.0032 to 0.0050 and the share of steps
    clipped from 2.8% to 17% (1101-1200). `ev_mc` fell from 0.260 to 0.237
    with half the games per buffer. Entropy level at about 0.29.
- **Head-to-head at 1200** (2 vs 2, 1000 games each on the same four board
  sets):
  - vs iteration 900: 49.4%, 48.2%, 46.5%, 51.2%, so 48.8% ± 0.8%. VP
    margin -0.07 ± 0.04.
  - vs 102239: 51.5%, 51.8%, 49.6%, 50.6%, so 50.9% ± 0.8%, against 52.9%
    for iteration 900. VP margin -0.01 ± 0.04.
- **Verdict:** the first measurable gain in this series: about +3 points
  against 102239. Keep `--actor-weight-decay 0.01` for the next run.
  The resume gained nothing and probably lost a little, so the best
  checkpoint is `actor_iter_900.pt`, not `actor_latest.pt` (iteration
  1200). Resuming at the minimum learning rate didn't help, though the
  change to 64 games and 4/2 passes is mixed into that result.

### 20261205-102239: privileged critic (asymmetric actor-critic)

- **Tests:** whether the critic predicts outcomes better, and the policy
  plays better, when the critic also sees hidden information the actor
  can't: each opponent's true resource counts, dev cards by type (VP cards
  included) and full VPs.
- **Changes from 234940:**
  - `--critic-privileged` (now the default): the critic reads the state plus
    33 floats from `Engine.state_with_privileged`. It keeps the card
    estimates too, since a critic of the hidden state alone can bias the
    policy gradient (Baisero & Amato, 2022). The actor is unchanged.
  - Baseline: 234940's final actor, played 2 vs 2.
  - Everything else the same: `entity-robber`, 128 games, 2 actor passes and
    1 critic pass, linear decay from 1e-4 to 3e-5 over 900 iterations, VP
    fade 150:450.
  - Run from `348b0b6` with the privileged-critic changes not yet committed.
- **Result:**
  - `ev_mc` was the same as 234940's until about iteration 200, then higher
    in every 100-iteration block by 0.01-0.016 (0.263 vs 0.254 over
    801-900). The gap didn't grow after the VP fade ended at 450.
  - Slightly smoother updates: the actor gradient norm was a little lower
    throughout, and the share of steps clipped ended at 0.69% vs 0.95%.
    Entropy ended the same (0.268 vs 0.269).
  - vs baseline (2 vs 2), by 100-iteration block from 401: 43.8%, 45.9%,
    47.8%, 49.8%, 51.6% (801-900).
  - Same speed as 234940: about 19 s per iteration, 4 h 45 min in all.
- **Head-to-head vs 234940** (2 vs 2, 1000 games on the validation boards
  and 1000 on others): 51.9% ± 1.6% and 50.4% ± 1.6%, so 51.1% ± 1.1% over
  2000 games. VP margin +0.06 ± 0.05 per game.
- **Verdict:** no measurable gain in play. The hidden information helps the
  critic only a little; most of what it can't predict is dice and future
  play. The flag stays on, since it costs nothing and the updates are
  slightly smoother. The policy side looks like the limit now: entropy
  falls to about 0.27 and the weights keep growing in every run.

### 20261204-234940: retrain on the dev-card-before-roll rules

- **Tests:** the 091805 setup on the current engine. Since 091805's commit
  (`657d9b4`) the engine gained a bank resource limit, a fix for a win
  during the discard phase, a legal-road fix and, in `1d4971e`, playing a
  dev card before rolling (the `RollDice` action, index 300).
- **Changes from 091805:**
  - The new engine rules and the 2033-float state (the before-roll phase
    and flag).
  - One linear decay from 1e-4 to 3e-5 over all 900 iterations, instead of
    600 iterations of decay plus 300 at 3e-5.
  - Baseline: 091805's final actor, played 2 vs 2. It predates `RollDice`,
    so `RollFirstActor` makes it always roll first.
- **Result:**
  - vs baseline (2 vs 2), by 100-iteration block: 18.0%, 30.4%, 36.6%,
    39.9%, 43.3%, 45.1%, 47.3%, 50.2%, 47.9%. Flat from about iteration 700.
    The best single evaluation (57% at 770) was noise.
  - Learned to play dev cards before rolling, with sensible choices (200
    self-play games): it plays a card instead of rolling at 41% of
    before-roll decisions. A knight 55% of the times one is playable and
    road building 64%, but never year of plenty or monopoly, which it plays
    after the roll.
  - Entropy fell from 0.68 to 0.27. KL went from 0.006 to 0.003 and
    `clip_frac` from 7% to 3% as the learning rate decayed.
  - The actor gradient norm crept up from 0.76 to 1.24 and the share of
    steps clipped at 2.0 from 0.2% to 1%, while KL fell, so the updates
    did not get larger. The actor's weight norm rose from 41.7 (iteration
    90) to 53.6 (900), and the median gap between the top two logits
    doubled (1.55 to 2.94). With the same positions and advantages, the
    iteration-900 actor's gradient is 22% larger than iteration 90's.
    Weight growth was first taken as the cause, but 222940 stopped the
    growth and its gradient rose more, so the cause is still unknown.
  - `ev_mc` about 0.25, the same as 091805. `explained_var` about 0.63.
  - 4 h 46 min.
- **Head-to-head vs 091805** (2 vs 2, 1000 games): 49.7% ± 1.6%, VP margin
  -0.07 ± 0.08. The per-seat VP standard deviation (2.17) was the same at
  iterations 300 and 900, so it measures the game's spread, not the
  policy. VP margin was no more sensitive than win rate (z -7.9 vs -7.6 for
  iteration 300 against 091805).
- **Verdict:** as strong as 091805, even though 091805 never plays a dev
  card before rolling, so the new rules gained nothing in this matchup.
  Baseline for 102239.

### 20261108-091805: VP reward fade-out, extended to 900 iterations

- **Tests:** whether the bot plays better when the +0.1 per VP reward fades
  out during training, so the late policy is trained only on winning or
  losing (+1 / -1).
- **Changes from 155220:**
  - `--vp-reward-fade 150:450`: the full VP reward until iteration 150, then
    linearly down to none at iteration 450. From then on only the win reward
    counts. The scaling is done in Python (`scale_vp_rewards`); the engine
    and the game rules are unchanged.
  - Baseline: the fully trained 155220, played 2 vs 2 (parity 50%).
  - Everything else the same: `entity-robber`, 128 games, 2 actor passes and
    1 critic pass, linear decay from 1e-4 to 3e-5 over 600 iterations.
  - Resumed at iteration 600 for 300 more iterations at a fixed 3e-5, still
    with no VP reward.
- **Result:**
  - Identical to 155220 until the fade began (entropy 0.424 vs 0.426,
    `ev_mc` 0.253 vs 0.256 over iterations 121-150), so the fade is the only
    difference.
  - vs baseline (2 vs 2), by 50-iteration block: 42.2% (301-350), 45.0%,
    45.9%, 44.6% (451-500, no VP reward), 48.9%, 50.9% (551-600). Even with
    155220 at the same 600 iterations.
  - It kept rising during the win-only phase (451-600). Over the same
    iterations 155220 was flat against its own baseline (22.3%, 22.5%,
    20.6%, 1 vs 3 against 230211).
  - Iterations 601-900: 50.2% (610-650), 45.6%, 50.1%, 52.6%, 52.4%, 55.5%
    (860-900). 53.4% ± 1.9% over iterations 751-890. Wins against random
    bots in 149-155 steps, against about 160 at iteration 600.
  - The critic held up without the VP reward. `ev_mc` dipped from 0.257 to
    about 0.233 during the fade, recovered to 0.252 by iteration 600, and
    stayed at 0.245-0.27 to iteration 900.
  - Entropy was 0.01-0.02 above 155220 during the fade. It ended at 0.283
    at iteration 600 and 0.242 at iteration 900.
  - `return_mean` fell from -0.15 to about -0.32 as the VP reward went away.
    That's expected: one +1 and three -1s per game, with no VP reward to
    offset them.
  - The actor gradient norm crept up from 1.05 to 1.41. The share of steps
    clipped at 2.0 rose from 1% to about 3% by iteration 900.
  - 3 h 17 min for 600 iterations, 1 h 37 min for the extra 300.
- **Open:** the gain over 155220 came only in the extra 300 iterations, and
  155220 never trained past 600. So this doesn't yet separate the fade
  from longer training. The control is 155220 resumed for 300 iterations
  without the fade, then iteration 900 against iteration 900 in
  `train.compare`.
- **Verdict:** the strongest bot so far, 55.5% at 2 vs 2 against 155220 at
  the end. Probably due to the fade: the run kept improving in the
  win-only phase where 155220 had levelled off. That isn't confirmed until
  the control run.

### 20261107-155220: bayesian estimation

Include the bayesian estimation of the other player's card from the current
player's perspective.

```
~/learn/rcatan/python on  main [!] took 56s
❯  uv run --no-sync python -m train.compare 20261107-155220 20261102-230211 --matches 3000
A: 20261107-155220 (graph)  [checkpoints/20261107-155220/actor_latest.pt]
B: 20261102-230211 (graph)  [checkpoints/20261102-230211/actor_latest.pt]
3000 games per matchup

1 A vs 3 B: win  22.9% ± 1.5% (parity 25%)  | vp/seat 6.83 vs 7.14  | steps 221
1 B vs 3 A: win  16.0% ± 1.3% (parity 25%)  | vp/seat 6.68 vs 7.27  | steps 230
2 A vs 2 B: win  54.0% ± 1.8% (parity 50%)  | vp/seat 7.17 vs 6.99  | steps 226

~/learn/rcatan/python on  main [!] took 55s
❯  uv run --no-sync python -m train.compare 20261107-155220 20261106-221927 --matches 3000
A: 20261107-155220 (graph)  [checkpoints/20261107-155220/actor_latest.pt]
B: 20261106-221927 (graph)  [checkpoints/20261106-221927/actor_latest.pt]
3000 games per matchup

1 A vs 3 B: win  25.2% ± 1.6% (parity 25%)  | vp/seat 7.23 vs 7.21  | steps 230
1 B vs 3 A: win  22.0% ± 1.5% (parity 25%)  | vp/seat 7.03 vs 7.28  | steps 234
2 A vs 2 B: win  52.8% ± 1.8% (parity 50%)  | vp/seat 7.30 vs 7.16  | steps 233
```

Slightly better than previous runs 
  - 53% advantage over the robber head fix.
  - 54% advantage over the previous "best" graph.

### 20261106-221927: robber head (`entity-robber`)

- **Tests:** whether robber moves score better from the tile they target
  than from the pooled board summary. In the old entity head, all 19 robber
  moves came from the same pooled vector, so the head could not tell one tile
  from another except through 19 separate output weights.
- **Changes from 115058:**
  - `--actor-head entity-robber` (now the default): each robber move is
    scored from the mean and max of its tile's 6 corner nodes plus the global
    features (`robber_head`).
  - `--max-grad-norm` 2.0 (115058 had no clipping). Almost no steps were
    clipped (under 1%), so this should not have changed the outcome.
  - Built on a tree that already had the card estimate in the engine, but
    the estimate is not in the state yet, so the actor could not see it.
- **Result:**
  - vs baseline (fully trained 230211): 23.4% average over iterations
    501-600, the best of any run against this baseline (115058: 21.7%,
    transformer 075928: 18.5%). Ahead of 115058 in 5 of the 6
    100-iteration blocks (9.9% vs 8.0%, 15.8 vs 13.2, 17.7 vs 18.8,
    19.9 vs 17.7, 21.3 vs 19.3, 23.4 vs 21.7), and still rising at the end.
  - Games against random bots are shorter (154 steps vs 158).
  - Entropy ended lower (0.26 vs 0.29); KL, clip fraction and explained
    variance were close to 115058's.
  - 3 h 13 min.
- **Head-to-head vs 230211** (`train.compare`, 10000 games per matchup):
  - 1 221927 vs 3 230211: 22.5% ± 0.8% (parity 25%).
  - 1 230211 vs 3 221927: 18.5% ± 0.8% (parity 25%).
  - 2 vs 2: 53.3% ± 1.0% for 221927 (parity 50%).
  - Whichever policy is alone at the table loses, so the 1 vs 3 numbers
    include a penalty for being the odd one out. With both lone results
    compared, 221927 does 4 points better as the lone player, and it wins the
    2 vs 2. The validation "vs baseline" check is always 1 vs 3, so it
    understates this run.
- **Verdict:** the first run to beat 230211, by a small margin.

### 20261103-224739: flat actor head

- **Tests:** whether the per-action entity heads matter, or whether one flat
  layer over a pooled board summary is enough.
- **Changes from 115058:** the actor head only (`--actor-head flat`).
- **Result:** clearly behind 115058 in head-to-head play from iteration 130
  on. vs baseline: 13.6%, against 20.6% for 115058.
- **Verdict:** the entity head stays. The flat head was removed, so these
  checkpoints no longer load.

### 20261103-185950: global fusion (stopped at iteration 288)

- **Tests:** whether mixing the global features into every node inside the
  encoder (global fusion) helps.
- **Changes from 115058:** `global_fusion` only.
- **Result:** even with 115058 or slightly behind in head-to-head play at
  every checkpoint up to iteration 250. For example, at iteration 250: 22.5%
  for 1 fusion vs 3 non-fusion, and 26.9% the other way round. vs baseline:
  16.9% at iteration 280.
- **Verdict:** no gain. Global fusion was removed on 2026-11-05, and these
  checkpoints no longer load.

### 20261103-115058: critic lr 1x, lr floor 3e-5 (best entity run since the steal-card fix)

- **Tests:**
  - whether the critic learns better at the same learning rate as the actor
    (1x) than at the 10x used in 082357;
  - whether a higher minimum learning rate (3e-5 instead of 1e-5) keeps the
    policy improving late in the run.
- **Setup:**
  - The same as 230211 (128 games, 2 actor passes, 1 critic pass, linear
    decay), but with the minimum learning rate at 3e-5.
  - Trained after the steal-card fix (`7dea96b`).
- **Result:**
  - Even with 230211 in head-to-head play at every iteration compared up to 452.
  - vs baseline (fully trained 230211): 20.6% at the end, still rising
    (21.7% average over iterations 501-600).
  - One KL spike (0.016 at iteration 32).
- **Verdict:** the reference run for every later experiment (fusion, flat,
  transformer).

### 20261103-105716: critic lr 1x, constant learning rate (stopped at iteration 143)

- **Tests:** a critic learning rate of 1x with no learning-rate decay.
- **Result:** vs baseline 11.3% at iteration 140. Replaced by 115058, which
  adds the linear decay.

### 20261103-082357: critic lr 10x with linear decay (stopped at iteration 418)

- **Tests:** whether a 10x critic learning rate (critic 1e-3, actor 1e-4)
  gives better advantages.
- **Result:** vs baseline 17.9% at iteration 410. No clear gain over 1x, so
  the default went back to 1x (`--critic-lr-scale 1`).

### 20261103-080935: critic lr 10x, constant learning rate (stopped at iteration 37)

- **Tests:** the same as 082357, but started without `--lr-decay linear` by
  mistake. Stopped and restarted as 082357.

### 20261102-230211: larger batch, fewer passes, 600 iterations (current baseline)

- **Tests:** whether more games per update and fewer passes over each buffer
  give a stronger bot than 211405.
- **Changes from 211405:**
  - 128 games per iteration instead of 64.
  - 2 actor passes and 1 critic pass instead of 4 and 2.
  - 600 iterations with linear decay down to 1e-5.
- **Result:**
  - vs baseline (211405): 43.9%, by far the biggest jump in this history.
  - Most of the gain came in one step around iterations 400-470; it was flat
    after that.
  - Started the same minute the steal-card fix (`7dea96b`) was committed. Its
    `config.json` records `328754f` with uncommitted changes.
- **Verdict:** the baseline for every run since 2026-11-03.

### 20261102-211405: linear learning-rate decay

- **Tests:** whether lowering the learning rate over the run helps the
  policy settle.
- **Changes from 194612:** `--lr-decay linear`, 300 iterations.
- **Result:** vs baseline (194612): 26.3%, about equal; entropy dropped to
  0.36. Later extended by resuming at a fixed learning rate.
- **Verdict:** linear decay became the default for every later run.

### 20261101-215109: 6-layer actor

- **Tests:** whether a deeper actor encoder (6 layers, `--actor-layers 6`)
  plays better. The critic stays at 3 layers.
- **Result:**
  - vs baseline (194612, the 3-layer run): about 20% over iterations 510-600,
    clearly below equal.
  - It reached 20% by iteration 220 and stayed there.
  - Its updates were too large for the learning rate kept from the 3-layer
    setup.
- **Verdict:** stay at 3 layers.

### 20261101-194612: 2 critic passes (stopped at about iteration 365)

- **Tests:** whether fewer critic passes per buffer (2 instead of 4) stop the
  critic from overfitting each batch.
- **Result:**
  - The critic's `explained_var_mc` was higher than in 125508 at the same
    iterations.
  - About 20 s per iteration instead of 25 s.
  - vs baseline (FF run 185907): 32.0%, and 36-39% for 1 graph vs 3 FF in
    head-to-head play.
- **Verdict:** 2 critic passes became the default. Baseline for 215109 and 211405.

### 20261101-125508: first graph run with GAE

- **Tests:** the graph network with GAE (lambda 0.95) against the
  fully trained FF GAE bot (123034).
- **Setup:** 4 critic passes, 300 iterations.
- **Result:**
  - vs baseline (123034): 34.7%, so the graph network beats FF at the same
    number of iterations.
  - The critic stayed well above 0 explained variance. The Monte Carlo graph
    run (225020) had gone negative by about iteration 20.

### 20261031-225020: first graph run (Monte Carlo returns)

- **Tests:** the graph network against FF on the 2016-float state.
- **Result:**
  - Beat the FF run 092834 in head-to-head play: 35.2% for 1 graph vs 3 FF,
    17.0% for 1 FF vs 3 graph (500 games each).
  - The critic memorized each batch: training loss 0.046 against a return
    variance of 0.59, and negative explained variance on new data.
- **Verdict:** the graph encoder is better, but the critic needed GAE and
  fewer passes.

## Feed forward network

`--network ff` (`train/shared/flat_mlp.py`): an MLP over the flat 2016-float
state.

### 20261204-221724: FF with the entity head label, 600 iterations

- **Tests:** not recorded. Run from `1612995` with uncommitted changes, so
  before the dev-card-before-roll rules.
- **Setup:** `--network ff`, 128 games, 2 actor passes and 1 critic pass,
  linear decay from 1e-4 to 3e-5 over 600 iterations, no VP fade.
  Baseline: 20261107-101800 (FF, 600 iterations), played 2 vs 2.
- **Result:**
  - vs baseline (2 vs 2), by 100-iteration block: 16.0%, 34.1%, 40.4%,
    44.7%, 49.6%, 53.0%; still rising at the end.
  - `ev_mc` rose from 0.24 to 0.30, higher than any graph run's (about
    0.25). Entropy ended at 0.28.
  - 55 min.
- **Verdict:** none yet; no head-to-head was played.

### 20261102-203517: potential-based reward shaping (PBRS)

- **Tests:** replacing the +0.1 per VP reward with potential-based VP shaping
  (the winner gets +1; the shaping cancels out over a game).
- **Result:** lost to 123034, the same setup with the old reward, at the same
  300 iterations: 19.9% (25% = equal).
- **Verdict:** PBRS was reverted.

### 20261101-185907: GAE, 600 iterations (best FF run)

- **Tests:** whether the FF network keeps improving with twice the
  iterations.
- **Result:** the strongest FF bot. It was the baseline for 194612, which
  beat it at 32-39%. It predates the steal-card fix and was never compared
  directly with 123034.

### 20261101-123034: GAE

- **Tests:** GAE (lambda 0.95) instead of Monte Carlo returns, for a full
  300 iterations.
- **Result:**
  - The critic predicts outcomes better than with Monte Carlo returns.
  - The policy levelled off after about 150 iterations.
  - Baseline for 125508 and the PBRS run 203517.

### 20261101-120905: first GAE run (stopped at iteration 254)

- **Tests:** the first try of GAE on FF. Restarted as 123034.

### 20261031-092834: Monte Carlo returns

- **Tests:** a second FF run on the 2016-float state.
- **Result:** the critic was weak (explained variance about 0 by iteration
  100). It was the FF side of the first graph vs FF comparison (225020).

### 20261031-083317: first baseline on the 2016-float state

- **Tests:** retraining FF after the state gained the board information:
  dice numbers per node, ports, cards received per dice number and resource,
  public VP, longest road and dev-card counts.
- **Result:**
  - 99% against random bots, 248 steps per game.
  - 36.5%, 39% and 29% against its own checkpoints at 50%, 75% and 90% of the
    run, so it was still improving at iteration 300.
  - Entropy about 0.57.

### 20261030-221401: old 1002-float state

- **Tests:** the first checkpointed FF run, on the original 1002-float state
  (no dice numbers, ports or opponent information).
- **Result:** it beat random bots, but its checkpoints no longer load since
  the state changed size.
