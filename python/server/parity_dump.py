"""Record `GameSession` games for the in-browser port's parity test.

    uv run --no-sync python -m server.parity_dump <out.json>

The TypeScript `LocalSession` (packages/game/src/local/session.ts) replays
the same games with the WebAssembly engine and must produce identical
views (packages/game/src/local/session.parity.test.ts). Bots and the human
both play `ParityBot`, a fixed function of the state vector, so either side
can compute every move without sharing an RNG.
"""

from __future__ import annotations

import copy
import json
import sys

import numpy as np

from .actions import INITIATE_TRADE, NUM_ACTIONS
from .session import GameSession

SEEDS = (1, 2, 3)
# A safety cap on human decisions per game; all three games end well before
# it (the human wins seed 1), so the game-over path is covered too.
MAX_HUMAN_ACTIONS = 1000


def parity_logits(state: list[float]) -> np.ndarray:
    """Logits that depend only on exactly representable parts of the state:
    the piece ownership one-hots and the current player's card counts. Keep
    in step with `parityLogits` in session.parity.test.ts."""
    s = np.asarray(state, dtype=np.float32)
    pieces = int(s[:720].sum())
    cards = int(np.rint(s[720:725] * 10).sum())
    i = np.arange(NUM_ACTIONS, dtype=np.int64)
    logits = ((i * 7919 + pieces * 104729 + cards * 1299709) % 1000).astype(np.float32)
    # Start a trade only now and then: otherwise the bots trade at every
    # chance and the recorded games get too long for the test to load.
    if (pieces + cards) % 16:
        logits[INITIATE_TRADE] = -1.0
    return logits


class ParityBot:
    def pick_argmax(self, state, mask) -> int:
        logits = np.where(mask, parity_logits(state), -np.inf)
        return int(np.argmax(logits))

    def top_k(self, state, mask, k: int = 3) -> list[tuple[int, float]]:
        logits = parity_logits(state)
        legal = np.flatnonzero(mask)
        # Ties go to the lower index, as in the port.
        order = sorted(legal, key=lambda i: (-logits[i], i))[:k]
        return [(int(i), float(logits[i])) for i in order]


def record(seed: int) -> dict:
    human_seat = seed % 4
    bot = ParityBot()
    session = GameSession.new(bot, human_seat=human_seat, seed=seed)
    # Deep copies: a view shares the session's history list, which grows.
    views = [copy.deepcopy(session.view())]
    actions = []
    while not session.finished and len(actions) < MAX_HUMAN_ACTIONS:
        state, mask = session._state_and_mask()
        action = bot.pick_argmax(state, np.asarray(mask))
        session.apply_human_action(action)
        actions.append(action)
        views.append(copy.deepcopy(session.view()))
    return {"seed": seed, "human_seat": human_seat, "actions": actions, "views": views}


def main() -> None:
    games = [record(seed) for seed in SEEDS]
    with open(sys.argv[1], "w") as f:
        json.dump(games, f)
    moves = sum(len(g["views"][-1]["history"]) for g in games)
    print(f"recorded {len(games)} games, {moves} moves")


if __name__ == "__main__":
    main()
