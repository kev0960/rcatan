// One game against bots, run entirely in the client. A port of
// python/server/session.py (GameSession): the same history, roll logging,
// replay frames and hidden-VP masking, so `view()` returns what the server
// would. Keep the two in step: session.parity.test.ts replays games
// recorded by python/server/parity_dump.py and compares every view.

import type {
  AIActionLog,
  DecodedAction,
  Frame,
  FullState,
  GameView,
  HistoryEntry,
  PlayerInfo,
} from "../types";
import {
  decodeAction,
  INITIATE_TRADE,
  NUM_ACTIONS,
  REJECT_TRADE,
  SELECT_TRADE_PARTNER,
} from "./actions";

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

/** The trained actor: raw logits for every action index. */
export interface Policy {
  needsOfferMask?: boolean;
  logits(state: Float32Array, offerMask?: Uint8Array): Promise<Float32Array>;
}

function legalIndices(mask: Uint8Array): number[] {
  const out: number[] = [];
  mask.forEach((m, i) => {
    if (m) out.push(i);
  });
  return out;
}

// Far from any trained logit; see `NoTradeActor` in python/train/ppo.py.
const TRADE_LOGIT = 1e4;

/** Logits for the whole action space. Models exported before trades between
 * players output only the first 301: like `NoTradeActor`, they never start a
 * trade, reject every offer, and pick nobody as a partner. */
export function withTradeLogits(logits: Float32Array): Float32Array {
  if (logits.length >= NUM_ACTIONS) return logits;
  if (logits.length !== INITIATE_TRADE) {
    throw new RangeError(
      `model outputs ${logits.length} logits; expected ${INITIATE_TRADE} or ${NUM_ACTIONS}`,
    );
  }
  const out = new Float32Array(NUM_ACTIONS).fill(-TRADE_LOGIT);
  out.set(logits);
  out[REJECT_TRADE] = TRADE_LOGIT;
  out[SELECT_TRADE_PARTNER] = TRADE_LOGIT;
  return out;
}

/** Legal actions by descending logit. */
async function ranked(
  policy: Policy,
  engine: EngineLike,
): Promise<Array<{ index: number; logit: number }>> {
  const offers = policy.needsOfferMask ? engine.offerMask() : undefined;
  const logits = withTradeLogits(await policy.logits(engine.stateVector(), offers));
  return legalIndices(engine.actionMask())
    .map((index) => ({ index, logit: logits[index] }))
    .sort((a, b) => b.logit - a.logit || a.index - b.index);
}

export class LocalSession {
  readonly gameId: string;
  readonly humanSeat: number;
  private readonly engine: EngineLike;
  private readonly policy: Policy;
  private lastAiActions: AIActionLog[] = [];
  private history: HistoryEntry[] = [];
  private frames: Frame[] = [];
  private finished = false;
  private winner: number | null = null;
  // The engine resets to a fresh game as soon as one ends, so the finished
  // board is kept here.
  private finalState: FullState | null = null;
  private topAiMoves: DecodedAction[] = [];

  private constructor(
    gameId: string,
    engine: EngineLike,
    policy: Policy,
    humanSeat: number,
  ) {
    this.gameId = gameId;
    this.engine = engine;
    this.policy = policy;
    this.humanSeat = humanSeat;
  }

  /** A new game, with the bots' moves up to the human's first decision
   * already played. */
  static async create(
    gameId: string,
    engine: EngineLike,
    policy: Policy,
    humanSeat: number,
  ): Promise<LocalSession> {
    const session = new LocalSession(gameId, engine, policy, humanSeat);
    session.frames = [session.frame()];
    await session.advanceUntilHumanOrEnd();
    return session;
  }

  /** Play the human's action, then the bots' until the human is up again. */
  async applyHumanAction(actionIndex: number): Promise<void> {
    if (this.finished) throw new Error("game already ended");
    const current = this.engine.currentPlayer();
    if (current !== this.humanSeat) {
      throw new Error(`not human's turn (current_player=${current})`);
    }
    if (!this.engine.actionMask()[actionIndex]) {
      throw new Error(`action ${actionIndex} is not legal in current state`);
    }
    this.frames = [this.frame()];
    if (this.stepEngine(actionIndex)) return;
    await this.advanceUntilHumanOrEnd();
  }

  private async advanceUntilHumanOrEnd(): Promise<void> {
    this.lastAiActions = [];
    this.topAiMoves = [];
    while (!this.finished) {
      if (this.engine.currentPlayer() === this.humanSeat) {
        // The bot's own top picks for the human, for the hint panel.
        const top = (await ranked(this.policy, this.engine)).slice(0, 3);
        this.topAiMoves = top.map(({ index, logit }) => ({
          ...decodeAction(index, this.humanSeat),
          logit,
        }));
        return;
      }
      const [best] = await ranked(this.policy, this.engine);
      const seq = this.history.length;
      const ended = this.stepEngine(best.index);
      // The action's own history entry, as the server sends it.
      this.lastAiActions.push(this.history[seq]);
      if (ended) return;
    }
  }

  private fullState(): FullState {
    return JSON.parse(this.engine.fullStateJson()) as FullState;
  }

  private inSetup(fs?: FullState): boolean {
    return (fs ?? this.fullState()).phase.startsWith("initial");
  }

  /** Apply one action and log it (see session.py `_step`). The seat is
   * captured before stepping: the engine may pass the turn on. Returns
   * whether the game ended. */
  private stepEngine(actionIndex: number): boolean {
    const seat = this.engine.currentPlayer();
    const wasSetup = this.inSetup();
    const diceBefore = this.fullState().last_dice_roll;
    const ended = this.engine.step(actionIndex);
    const decoded = decodeAction(actionIndex, seat);
    const entry: HistoryEntry = { seq: this.history.length, seat, action: decoded };
    this.history.push(entry);
    this.logRoll(entry, decoded, seat, wasSetup, diceBefore, ended);
    // Finalize before the frame, so a game's last frame shows its final
    // board rather than the fresh game the engine has already reset to.
    if (ended) this.finalize();
    this.frames.push(this.frame());
    return ended;
  }

  /** Log a roll this step made (see session.py `_log_roll`). Skipped on game
   * end: the engine has reset, so its state no longer shows this game. */
  private logRoll(
    entry: HistoryEntry,
    decoded: DecodedAction,
    seat: number,
    wasSetup: boolean,
    diceBefore: number | null,
    ended: boolean,
  ): void {
    if (ended) return;
    const fs = this.fullState();
    const dice = fs.last_dice_roll;
    if (decoded.kind === "roll_dice") {
      // A bot's explicit roll looks exactly like an automatic one: the engine
      // only stops before the roll when the player holds a playable dev card,
      // so index 300 would tell the human a hidden card isn't a VP card.
      entry.action = {
        index: seat === this.humanSeat ? decoded.index : -1,
        kind: "roll_dice",
        label: `Rolled ${dice}`,
      };
      if (dice !== null) entry.dice = dice;
      return;
    }
    const rolled = decoded.kind === "end_turn" || wasSetup || diceBefore === null;
    // EndTurn rolls for the next seat; setup ends with player 0 placing the
    // last road and rolling; a dev card played before the roll rolls for
    // the seat that played it.
    const roller = decoded.kind === "end_turn" ? (seat + 1) % 4 : seat;
    if (rolled && dice !== null && !this.inSetup(fs)) {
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

  /** Opponents' VP cards stay hidden while the game runs. */
  private maskPlayer(p: PlayerInfo): PlayerInfo {
    if (this.finished || p.id === this.humanSeat) return p;
    // Opponents' dev cards: how many, not which.
    const { dev_hand: _hand, dev_bought: _bought, ...rest } = p;
    return { ...rest, vp: p.public_vp };
  }

  private maskedState(): FullState {
    const fs =
      this.finished && this.finalState
        ? { ...this.finalState }
        : this.fullState();
    fs.players = fs.players.map((p) => this.maskPlayer(p));
    return fs;
  }

  private frame(): Frame {
    return { seq_end: this.history.length, state: this.maskedState() };
  }

  view(): GameView {
    const isHumanTurn =
      !this.finished && this.engine.currentPlayer() === this.humanSeat;
    return {
      game_id: this.gameId,
      human_seat: this.humanSeat,
      is_human_turn: isHumanTurn,
      finished: this.finished,
      winner: this.winner,
      state: this.maskedState(),
      legal_actions: isHumanTurn
        ? legalIndices(this.engine.actionMask()).map((i) =>
            decodeAction(i, this.humanSeat),
          )
        : [],
      top_ai_moves: isHumanTurn ? this.topAiMoves : [],
      last_ai_actions: this.lastAiActions.map((e) => ({ ...e })),
      // Copies: the session keeps appending, and a view is a snapshot.
      history: this.history.map((e) => ({ ...e })),
      frames: this.frames,
    };
  }
}
