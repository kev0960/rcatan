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
  PlayerInfo,
} from "../types";
import {
  decodeAction,
  INITIATE_TRADE,
  NUM_ACTIONS,
  REJECT_TRADE,
  SELECT_TRADE_PARTNER,
} from "./actions";
import { entryFor, maskIndices, Table, type EngineLike } from "./table";

/** The trained actor: raw logits for every action index. */
export interface Policy {
  needsOfferMask?: boolean;
  logits(state: Float32Array, offerMask?: Uint8Array): Promise<Float32Array>;
}

/** A decision to make: what the policy reads, and what it may pick. */
export interface Position {
  state: Float32Array;
  /** Legal action indices. */
  legal: number[];
  /** See `EngineLike.offerMask`. */
  offers: Uint8Array;
}

export function positionOf(engine: EngineLike): Position {
  return {
    state: engine.stateVector(),
    legal: maskIndices(engine.actionMask()),
    offers: engine.offerMask(),
  };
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

/** Legal actions by descending logit. The bot plays the first. */
export async function ranked(
  policy: Policy,
  { state, legal, offers }: Position,
): Promise<Array<{ index: number; logit: number }>> {
  const logits = withTradeLogits(
    await policy.logits(state, policy.needsOfferMask ? offers : undefined),
  );
  return legal
    .map((index) => ({ index, logit: logits[index] }))
    .sort((a, b) => b.logit - a.logit || a.index - b.index);
}

export class LocalSession {
  readonly gameId: string;
  readonly humanSeat: number;
  private readonly table: Table;
  private readonly policy: Policy;
  private lastAiActions: AIActionLog[] = [];
  private frames: Frame[] = [];
  private topAiMoves: DecodedAction[] = [];

  private constructor(
    gameId: string,
    engine: EngineLike,
    policy: Policy,
    humanSeat: number,
  ) {
    this.gameId = gameId;
    this.table = new Table(engine);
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
    if (this.table.finished) throw new Error("game already ended");
    const current = this.table.currentPlayer;
    if (current !== this.humanSeat) {
      throw new Error(`not human's turn (current_player=${current})`);
    }
    if (!this.table.isLegal(actionIndex)) {
      throw new Error(`action ${actionIndex} is not legal in current state`);
    }
    this.frames = [this.frame()];
    if (this.step(actionIndex)) return;
    await this.advanceUntilHumanOrEnd();
  }

  private async advanceUntilHumanOrEnd(): Promise<void> {
    this.lastAiActions = [];
    this.topAiMoves = [];
    const { table } = this;
    while (!table.finished) {
      const moves = await ranked(this.policy, positionOf(table.engine));
      if (table.currentPlayer === this.humanSeat) {
        // The bot's own top picks for the human, for the hint panel.
        this.topAiMoves = moves.slice(0, 3).map(({ index, logit }) => ({
          ...decodeAction(index, this.humanSeat),
          logit,
        }));
        return;
      }
      const seq = table.history.length;
      const ended = this.step(moves[0].index);
      // The action's own history entry, as the server sends it.
      this.lastAiActions.push(entryFor(table.history[seq], this.humanSeat));
      if (ended) return;
    }
  }

  private step(actionIndex: number): boolean {
    const ended = this.table.step(actionIndex);
    this.frames.push(this.frame());
    return ended;
  }

  /** Opponents' VP cards stay hidden while the game runs. */
  private maskPlayer(p: PlayerInfo): PlayerInfo {
    if (this.table.finished || p.id === this.humanSeat) return p;
    // Opponents' dev cards: how many, not which.
    const { dev_hand: _hand, dev_bought: _bought, ...rest } = p;
    return { ...rest, vp: p.public_vp };
  }

  private maskedState(): FullState {
    const fs = this.table.state();
    fs.players = fs.players.map((p) => this.maskPlayer(p));
    return fs;
  }

  private frame(): Frame {
    return { seq_end: this.table.history.length, state: this.maskedState() };
  }

  view(): GameView {
    const { table } = this;
    const isHumanTurn = !table.finished && table.currentPlayer === this.humanSeat;
    return {
      game_id: this.gameId,
      human_seat: this.humanSeat,
      is_human_turn: isHumanTurn,
      finished: table.finished,
      winner: table.winner,
      state: this.maskedState(),
      legal_actions: isHumanTurn ? table.legalActions() : [],
      top_ai_moves: isHumanTurn ? this.topAiMoves : [],
      last_ai_actions: this.lastAiActions.map((e) => ({ ...e })),
      // Copies: the session keeps appending, and a view is a snapshot.
      history: table.history.map((e) => entryFor(e, this.humanSeat)),
      frames: this.frames,
    };
  }
}
