"""Per-game session state and engine driver.

Each `GameSession` owns a single-game `Engine(batch_size=1)`. The session
exposes a `view()` snapshot for the client and an `apply_human_action()` that
also auto-runs AI turns until either the human is on the clock again or the
game ends.

Concurrency: each session has its own `threading.Lock`. FastAPI's default
threadpool calls sync handlers off the event loop, so a per-session lock is
sufficient — simultaneous actions on the same game are serialized.
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

from catan_engine import Engine
from train.ppo import legal_offer_mask, uses_offer_mask

from .actions import decode_action
from .bot import Bot, RandomBot

AnyBot = Bot | RandomBot


@dataclass
class GameSession:
    game_id: str
    human_seat: int
    engine: Engine
    bot: AnyBot
    lock: threading.Lock = field(default_factory=threading.Lock)
    last_ai_actions: list[dict[str, Any]] = field(default_factory=list)
    # Every action taken in this game (human and AI), oldest first.
    history: list[dict[str, Any]] = field(default_factory=list)
    finished: bool = False
    winner: int | None = None
    # Snapshot of the finished game. The engine resets to a fresh game as soon
    # as one ends, so the live `full_state` no longer shows this game.
    final_state: dict[str, Any] | None = None
    # Board snapshots for the client to replay the steps of the last request
    # one at a time: frames[0] is the state before the first step, and each
    # later frame is the state after a step, with `seq_end` the history
    # length at that point (the step's entries end there).
    frames: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def new(
        cls,
        bot: AnyBot,
        human_seat: int,
        seed: int,
    ) -> "GameSession":
        engine = Engine(batch_size=1, seed=seed)
        session = cls(
            game_id=str(uuid.uuid4()),
            human_seat=human_seat,
            engine=engine,
            bot=bot,
        )
        session.frames = [session._frame()]
        session._advance_until_human_or_end()
        return session

    def _current_player(self) -> int:
        _, players = self.engine.state()
        return int(players[0])

    def _state_and_mask(self) -> tuple[list[float], list[bool]]:
        states, _ = self.engine.state()
        mask = self.engine.get_action_mask()[0]
        return list(states[0]), list(mask)

    def _bot_context(self) -> dict[str, Any]:
        # The UI uses two-step actions, but the policy scores available
        # proposals before it decides whether to initiate a trade.
        if isinstance(self.bot, Bot) and uses_offer_mask(self.bot.actor):
            return {"offer_mask": legal_offer_mask(self.engine)[0]}
        return {}

    def _advance_until_human_or_end(self) -> None:
        """Run AI turns until it is the human's turn (or the game ends).
        Records each AI action in `last_ai_actions` for the next client view."""
        self.last_ai_actions = []
        while not self.finished:
            if self._current_player() == self.human_seat:
                return
            state, mask = self._state_and_mask()
            action_index = self.bot.pick_argmax(state, mask, **self._bot_context())
            entry, ended = self._step(action_index)
            self.last_ai_actions.append(entry)
            if ended:
                return

    def _step(self, action_index: int) -> tuple[dict[str, Any], bool]:
        """Apply one action and append it to `history`. The seat is captured
        *before* stepping, since the engine may advance current_player (e.g.
        on EndTurn)."""
        seat = self._current_player()
        was_setup = self._in_setup()
        dice_before = self.engine.full_state(0).get("last_dice_roll")
        _, ended, _ = self.engine.step([action_index])
        decoded = decode_action(action_index, seat)
        entry: dict[str, Any] = {
            "seq": len(self.history),
            "seat": seat,
            "action": decoded,
        }
        self.history.append(entry)
        result = self._log_roll(
            entry, decoded, seat, was_setup, dice_before, bool(ended[0])
        )
        # Finalize before the frame so the game's last frame shows its final
        # board, not the fresh game the engine has already reset to.
        if ended[0]:
            self._finalize()
        self.frames.append(self._frame())
        return result

    def _log_roll(
        self,
        entry: dict[str, Any],
        decoded: dict[str, Any],
        seat: int,
        was_setup: bool,
        dice_before: int | None,
        ended: bool,
    ) -> tuple[dict[str, Any], bool]:
        # An explicit roll (when a dev card could have been played first)
        # becomes the roll entry itself. Otherwise the engine rolls on its
        # own: for the next player when a turn ends, for the first player
        # once setup finishes, and once a dev card played before the roll has
        # resolved. Log those rolls as their own entry. Skip on game end: the
        # engine auto-resets, so its state no longer reflects this game.
        if not ended:
            fs = self.engine.full_state(0)
            dice = fs.get("last_dice_roll")
            if decoded["kind"] == "roll_dice":
                # A bot's explicit roll is logged exactly like an automatic
                # one: the engine only stops before the roll when the player
                # holds a playable dev card, so index 300 would tell the
                # human that a hidden card isn't a VP card. The human's own
                # rolls reveal nothing they don't know.
                index = decoded["index"] if seat == self.human_seat else -1
                entry["action"] = {
                    "index": index,
                    "kind": "roll_dice",
                    "label": f"Rolled {dice}",
                }
                entry["dice"] = dice
                return entry, False
            rolled = (
                decoded["kind"] == "end_turn" or was_setup or dice_before is None
            )
            # The roller, captured from this step: after a seven,
            # `current_player` may already point at a discarder. EndTurn
            # rolls for the next seat; setup ends with player 0 placing the
            # last road and rolling; a dev card played before the roll rolls
            # for the seat that played it.
            roller = (seat + 1) % 4 if decoded["kind"] == "end_turn" else seat
            if rolled and dice is not None and not self._in_setup(fs):
                self.history.append(
                    {
                        "seq": len(self.history),
                        "seat": roller,
                        "action": {
                            "index": -1,
                            "kind": "roll_dice",
                            "label": f"Rolled {dice}",
                        },
                        "dice": dice,
                    }
                )
        return entry, ended

    def _in_setup(self, fs: dict[str, Any] | None = None) -> bool:
        fs = fs if fs is not None else self.engine.full_state(0)
        return str(fs.get("phase", "")).startswith("initial")

    def _finalize(self) -> None:
        self.final_state = self.engine.final_state(0)
        self.finished = True
        self.winner = self.final_state.get("winner") if self.final_state else None

    def apply_human_action(self, action_index: int) -> None:
        if self.finished:
            raise RuntimeError("game already ended")
        if self._current_player() != self.human_seat:
            raise RuntimeError(
                f"not human's turn (current_player={self._current_player()})"
            )
        _, mask = self._state_and_mask()
        if not mask[action_index]:
            raise ValueError(f"action {action_index} is not legal in current state")
        self.frames = [self._frame()]
        _, ended = self._step(action_index)
        if ended:
            return
        self._advance_until_human_or_end()

    def _mask_player(self, p: dict[str, Any]) -> dict[str, Any]:
        """Hide opponents' dev cards while the game is running: they only see
        public VPs (buildings, longest road, largest army) and how many dev
        cards each holds, not which."""
        if self.finished or p["id"] == self.human_seat:
            return p
        hidden = {k: v for k, v in p.items() if k not in ("dev_hand", "dev_bought")}
        return {**hidden, "vp": p["public_vp"]}

    def _masked_state(self) -> dict[str, Any]:
        if self.finished and self.final_state is not None:
            full_state = dict(self.final_state)
        else:
            full_state = self.engine.full_state(0)
        full_state["players"] = [
            self._mask_player(p) for p in full_state["players"]
        ]
        return full_state

    def _frame(self) -> dict[str, Any]:
        return {"seq_end": len(self.history), "state": self._masked_state()}

    def view(self) -> dict[str, Any]:
        """Snapshot the session for the client."""
        full_state = self._masked_state()
        is_human_turn = (not self.finished) and self._current_player() == self.human_seat
        legal_actions: list[dict[str, Any]] = []
        top_ai_moves: list[dict[str, Any]] = []
        if is_human_turn:
            state, mask = self._state_and_mask()
            legal_actions = [
                decode_action(i, self.human_seat) for i, m in enumerate(mask) if m
            ]
            top_ai_moves = [
                {**decode_action(idx, self.human_seat), "logit": logit}
                for idx, logit in self.bot.top_k(state, mask, k=3, **self._bot_context())
            ]
        return {
            "game_id": self.game_id,
            "human_seat": self.human_seat,
            "is_human_turn": is_human_turn,
            "finished": self.finished,
            "winner": self.winner,
            "state": full_state,
            "legal_actions": legal_actions,
            "top_ai_moves": top_ai_moves,
            "last_ai_actions": self.last_ai_actions,
            "history": self.history,
            "frames": self.frames,
        }
