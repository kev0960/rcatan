// What one player may see of an online game. Unlike in LocalSession, whose
// view never leaves the player's own browser, hidden cards are removed from
// the data and not just from the screen.

import { entryFor, type Table } from "../local/table";
import type { CardChange, Frame, FullState, GameView, PlayerInfo } from "../types";
import type { StepMessage } from "./protocol";

const RESOURCES = ["brick", "lumber", "ore", "grain", "wool"] as const;
const NO_CARDS = { brick: 0, lumber: 0, ore: 0, grain: 0, wool: 0 };

const total = (counts: CardChange): number =>
  Object.values(counts).reduce<number>((n, c) => n + (c ?? 0), 0);

function maskPlayer(p: PlayerInfo): PlayerInfo {
  const { dev_hand: _hand, dev_bought: _bought, ...rest } = p;
  return { ...rest, vp: p.public_vp, cards: NO_CARDS, card_count: total(p.cards) };
}

/** Everyone's cards are shown once the game is over. */
function maskState(state: FullState, seat: number, finished: boolean): FullState {
  if (finished) return state;
  return {
    ...state,
    players: state.players.map((p) => (p.id === seat ? p : maskPlayer(p))),
  };
}

/** The whole game as `seat` sees it, without a replay. */
export function seatView(table: Table, gameId: string, seat: number): GameView {
  const yourTurn = !table.finished && table.currentPlayer === seat;
  return {
    game_id: gameId,
    human_seat: seat,
    is_human_turn: yourTurn,
    finished: table.finished,
    winner: table.winner,
    state: maskState(table.state(), seat, table.finished),
    legal_actions: yourTurn ? table.legalActions() : [],
    top_ai_moves: [],
    last_ai_actions: [],
    history: table.history.map((e) => entryFor(e, seat)),
  };
}

/** One action played on a table, to be told to each seat. */
export class TableStep {
  private readonly table: Table;
  private readonly seqStart: number;
  private readonly changes: CardChange[];
  private readonly state: FullState;
  /** The two seats of a steal: only they know the card. */
  private readonly secretBetween: number[] | null = null;

  /** Plays `action`, which must be legal. */
  constructor(table: Table, action: number) {
    const before = table.state();
    this.table = table;
    this.seqStart = table.history.length;
    table.step(action);
    this.state = table.state();
    this.changes = this.state.players.map((p, seat) => {
      const change: CardChange = {};
      for (const r of RESOURCES) {
        const d = p.cards[r] - before.players[seat].cards[r];
        if (d) change[r] = d;
      }
      return change;
    });
    const played = table.history[this.seqStart];
    if (played.action.kind === "steal_card") {
      this.secretBetween = [played.seat, played.action.player_id!];
    }
  }

  private frameFor(seat: number): Frame {
    const secret = this.secretBetween;
    return {
      seq_end: this.table.history.length,
      state: maskState(this.state, seat, this.table.finished),
      // A steal before the roll also holds the roll's payout: hide it with
      // the card, or the difference would give the card away.
      card_changes:
        secret && !secret.includes(seat)
          ? this.changes.map((c, i) => (secret.includes(i) ? { hidden: total(c) } : c))
          : this.changes,
    };
  }

  messageFor(seat: number, step: number): StepMessage {
    const { table } = this;
    return {
      type: "step",
      step,
      entries: table.history.slice(this.seqStart).map((e) => entryFor(e, seat)),
      frame: this.frameFor(seat),
      legal_actions: table.currentPlayer === seat ? table.legalActions() : [],
      finished: table.finished,
      winner: table.winner,
    };
  }
}
