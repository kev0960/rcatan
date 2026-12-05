"""History logging in `GameSession`.

    uv run --no-sync python -m pytest -q server
"""

import numpy as np

from server.bot import RandomBot
from server.session import GameSession


def _play(seed: int) -> list[dict]:
    """A whole game with random moves in every seat; returns its history."""
    rng = np.random.default_rng(seed)
    session = GameSession.new(RandomBot(seed), human_seat=0, seed=seed)
    while not session.finished:
        _, mask = session._state_and_mask()
        session.apply_human_action(int(rng.choice(np.flatnonzero(mask))))
    return session.history


def test_each_turn_logs_one_roll_by_the_turn_owner():
    """Every turn has exactly one roll entry, credited to the player whose
    turn it is, even when a seven hands control to a discarder first."""
    sevens_with_discards = 0
    explicit_rolls = 0
    for seed in range(10):
        history = _play(seed)
        # The turn owner is whoever ends the turn; the last turn of a game
        # ends with a win instead, so only complete turns are checked.
        rolls = []
        for i, entry in enumerate(history):
            if entry.get("dice") is not None:
                rolls.append(entry)
                if entry["action"]["kind"] == "roll_dice" and entry["action"]["index"] == 300:
                    explicit_rolls += 1
                nxt = history[i + 1] if i + 1 < len(history) else None
                if (
                    entry["dice"] == 7
                    and nxt is not None
                    and nxt["action"]["kind"] == "discard_resource"
                    and nxt["seat"] != entry["seat"]
                ):
                    sevens_with_discards += 1
            elif entry["action"]["kind"] == "end_turn":
                assert len(rolls) == 1, f"seed {seed}, seq {entry['seq']}: {rolls}"
                assert rolls[0]["seat"] == entry["seat"], (
                    f"seed {seed}: roll at seq {rolls[0]['seq']} credited to "
                    f"P{rolls[0]['seat']}, but the turn is P{entry['seat']}'s"
                )
                rolls = []
    # Both paths this test is about came up.
    assert sevens_with_discards > 0
    assert explicit_rolls > 0


class RecordingBot(RandomBot):
    """Counts the bots' explicit rolls (RollDice, index 300)."""

    def __init__(self, seed: int):
        super().__init__(seed)
        self.explicit_rolls = 0

    def pick_argmax(self, state, mask):
        action = super().pick_argmax(state, mask)
        self.explicit_rolls += action == 300
        return action


def test_bot_explicit_rolls_look_like_automatic_ones():
    """The engine only stops before the roll when the player holds a
    playable dev card, so a bot's explicit roll must not stand out in the
    history: that would tell the human its hidden card isn't a VP card."""
    bot_explicit_rolls = 0
    for seed in range(10):
        rng = np.random.default_rng(seed)
        bot = RecordingBot(seed)
        session = GameSession.new(bot, human_seat=0, seed=seed)
        while not session.finished:
            _, mask = session._state_and_mask()
            session.apply_human_action(int(rng.choice(np.flatnonzero(mask))))
        bot_explicit_rolls += bot.explicit_rolls

        automatic = {"index": -1, "kind": "roll_dice"}
        for entry in session.history:
            if entry["seat"] == session.human_seat or entry.get("dice") is None:
                continue
            action = entry["action"]
            assert set(action) == {"index", "kind", "label"}, entry
            assert {k: action[k] for k in automatic} == automatic, entry
            assert action["label"] == f"Rolled {entry['dice']}"
    assert bot_explicit_rolls > 0
