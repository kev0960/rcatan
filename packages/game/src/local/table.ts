// One game of the engine with its log: what happened, in the words the UI
// shows, as nobody in particular sees it. `LocalSession` (one human, in the
// page) and the online rooms (play/worker) both play on this, and each hides
// what a viewer may not know before showing it.

import type { DecodedAction, FullState, HistoryEntry } from "../types";
import { decodeAction } from "./actions";

/** One game of the engine (crates/engine_wasm's `Game`). */
export interface EngineLike {
  currentPlayer(): number;
  stateVector(): Float32Array;
  /** 1 for every legal action index. */
  actionMask(): Uint8Array;
  /** Legal proposals, including the options behind InitiateTrade. */
  offerMask(): Uint8Array;
  /** True if the action ended the game (the engine then resets). */
  step(actionIndex: number): boolean;
  fullStateJson(): string;
  finalStateJson(): string | undefined;
}

/** The indices set in a mask. */
export function maskIndices(mask: Uint8Array): number[] {
  const out: number[] = [];
  mask.forEach((m, i) => {
    if (m) out.push(i);
  });
  return out;
}

export class Table {
  readonly engine: EngineLike;
  /** Unmasked: see `entryFor`. */
  readonly history: HistoryEntry[] = [];
  finished = false;
  winner: number | null = null;
  // The engine resets to a fresh game as soon as one ends, so the finished
  // board is kept here.
  private finalState: FullState | null = null;

  constructor(engine: EngineLike) {
    this.engine = engine;
  }

  get currentPlayer(): number {
    return this.engine.currentPlayer();
  }

  isLegal(actionIndex: number): boolean {
    return !this.finished && !!this.engine.actionMask()[actionIndex];
  }

  /** What the player to act can do. */
  legalActions(): DecodedAction[] {
    if (this.finished) return [];
    const seat = this.currentPlayer;
    return maskIndices(this.engine.actionMask()).map((i) => decodeAction(i, seat));
  }

  /** The whole board, hidden cards included. */
  state(): FullState {
    return this.finalState ? { ...this.finalState } : this.liveState();
  }

  private liveState(): FullState {
    return JSON.parse(this.engine.fullStateJson()) as FullState;
  }

  /** Apply one action and log it (see session.py `_step`). The seat is
   * captured before stepping: the engine may pass the turn on. Returns
   * whether the game ended. */
  step(actionIndex: number): boolean {
    const seat = this.engine.currentPlayer();
    const before = this.liveState();
    const ended = this.engine.step(actionIndex);
    const decoded = decodeAction(actionIndex, seat);
    const entry: HistoryEntry = { seq: this.history.length, seat, action: decoded };
    this.history.push(entry);
    if (ended) this.finalize();
    // Not on game end: the engine has reset, so its state no longer shows
    // this game.
    else this.logRoll(entry, before);
    return ended;
  }

  /** Log a roll this step made (see session.py `_log_roll`). */
  private logRoll(entry: HistoryEntry, before: FullState): void {
    const { action, seat } = entry;
    const after = this.liveState();
    const dice = after.last_dice_roll;
    if (action.kind === "roll_dice") {
      entry.action = { index: action.index, kind: "roll_dice", label: `Rolled ${dice}` };
      if (dice !== null) entry.dice = dice;
      return;
    }
    const rolled =
      action.kind === "end_turn" || inSetup(before) || before.last_dice_roll === null;
    // EndTurn rolls for the next seat; setup ends with player 0 placing the
    // last road and rolling; a dev card played before the roll rolls for
    // the seat that played it.
    const roller = action.kind === "end_turn" ? (seat + 1) % 4 : seat;
    if (rolled && dice !== null && !inSetup(after)) {
      this.history.push({
        seq: this.history.length,
        seat: roller,
        action: { index: -1, kind: "roll_dice", label: `Rolled ${dice}` },
        dice,
      });
    }
  }

  private finalize(): void {
    const text = this.engine.finalStateJson();
    this.finalState = text ? (JSON.parse(text) as FullState) : null;
    this.finished = true;
    this.winner = this.finalState?.winner ?? null;
  }
}

function inSetup(fs: FullState): boolean {
  return fs.phase.startsWith("initial");
}

/** A history entry (copied) as `viewer` sees it. Another player's explicit
 * roll looks exactly like an automatic one: the engine only stops before the
 * roll when the player holds a playable dev card, so index 300 would tell the
 * viewer a hidden card isn't a VP card. */
export function entryFor(entry: HistoryEntry, viewer: number): HistoryEntry {
  if (entry.action.kind !== "roll_dice" || entry.seat === viewer) return { ...entry };
  return { ...entry, action: { ...entry.action, index: -1 } };
}
