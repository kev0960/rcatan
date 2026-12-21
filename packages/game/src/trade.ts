import type { DecodedAction, GameView } from "./types";

/** How an opponent answered the human's offer. A player whose hand doesn't
 * cover the offer is rejected for by the engine, without a step of their own
 * (see `skip_forced_trade_steps` in crates/engine/src/game.rs). They show as
 * "rejected" like anyone else: which of the two it was would tell the human
 * what cards they hold. */
export type TradeAnswer = "accepted" | "rejected";

export interface TradeResponse {
  seat: number;
  answer: TradeAnswer;
  /** The action that trades with this seat, while the human is choosing. */
  select?: DecodedAction;
}

export interface OwnTradeOffer {
  /** What the human gives and wants, by resource. */
  gives: Record<string, number>;
  wants: Record<string, number>;
  /** One per opponent, in the order the engine asked them. */
  responses: TradeResponse[];
  /** The action that trades with nobody: present while the human is choosing
   * a partner, absent once the offer has failed. */
  decline?: DecodedAction;
}

/** The human's latest offer and how each opponent answered it, or null once
 * the human has done anything else. It stays after an offer nobody accepted
 * (the engine then skips the partner choice), so the answers can still be
 * read. */
export function ownTradeOffer(view: GameView): OwnTradeOffer | null {
  const history = view.history ?? [];
  const me = view.human_seat;
  let at = history.length - 1;
  while (at >= 0 && history[at].seat !== me) at--;
  const offer = at >= 0 ? history[at].action : null;
  if (!offer || offer.kind !== "broadcast_trade_offer") return null;
  if (view.finished || !view.is_human_turn) return null;

  const accepted = new Set<number>();
  for (const entry of history.slice(at + 1)) {
    if (entry.action.kind === "accept_trade") accepted.add(entry.seat);
  }
  const selects = view.legal_actions.filter((a) => a.kind === "select_trade_partner");
  const responses = [1, 2, 3].map((offset): TradeResponse => {
    const seat = (me + offset) % 4;
    return {
      seat,
      answer: accepted.has(seat) ? "accepted" : "rejected",
      select: selects.find((a) => a.player_id === seat),
    };
  });
  return {
    gives: offer.gives ?? {},
    wants: offer.wants ?? {},
    responses,
    decline: selects.find((a) => a.player_id === undefined),
  };
}
