import { describe, expect, it } from "vitest";
import { ownTradeOffer } from "./trade";
import type { DecodedAction, FullState, GameView, HistoryEntry } from "./types";

const OFFER: DecodedAction = {
  index: 302,
  kind: "broadcast_trade_offer",
  label: "Offer 1 brick for 1 lumber",
  gives: { brick: 1 },
  wants: { lumber: 1 },
};
const ACCEPT: DecodedAction = { index: 622, kind: "accept_trade", label: "Accept the trade" };
const REJECT: DecodedAction = { index: 623, kind: "reject_trade", label: "Reject the trade" };
const NOBODY: DecodedAction = { index: 624, kind: "select_trade_partner", label: "Trade with nobody" };
const END_TURN: DecodedAction = { index: 283, kind: "end_turn", label: "End turn" };

function partner(seat: number): DecodedAction {
  return { index: 625, kind: "select_trade_partner", label: `Trade with p${seat}`, player_id: seat };
}

/** A view for the human in seat 1, on their turn. */
function view(
  actions: Array<[seat: number, action: DecodedAction]>,
  legal: DecodedAction[] = [END_TURN],
  overrides: Partial<GameView> = {},
): GameView {
  const history: HistoryEntry[] = actions.map(([seat, action], seq) => ({ seq, seat, action }));
  return {
    game_id: "g",
    human_seat: 1,
    is_human_turn: true,
    finished: false,
    winner: null,
    state: {} as FullState,
    legal_actions: legal,
    top_ai_moves: [],
    last_ai_actions: [],
    history,
    ...overrides,
  };
}

describe("ownTradeOffer", () => {
  it("lists every opponent's answer and who can be picked", () => {
    // Seat 3 couldn't cover the offer, so the engine never asked it. It
    // shows as a rejection, like seat 0's own.
    const offer = ownTradeOffer(
      view(
        [[1, OFFER], [2, ACCEPT], [0, REJECT]],
        [NOBODY, partner(2)],
      ),
    );
    expect(offer).toEqual({
      gives: { brick: 1 },
      wants: { lumber: 1 },
      responses: [
        { seat: 2, answer: "accepted", select: partner(2) },
        { seat: 3, answer: "rejected", select: undefined },
        { seat: 0, answer: "rejected", select: undefined },
      ],
      decline: NOBODY,
    });
  });

  it("keeps the answers after an offer nobody accepted", () => {
    const offer = ownTradeOffer(view([[1, OFFER], [2, REJECT], [3, REJECT]]));
    expect(offer?.responses.map((r) => r.answer)).toEqual(["rejected", "rejected", "rejected"]);
    expect(offer?.decline).toBeUndefined();
  });

  it("only reads the answers to the latest offer", () => {
    const offer = ownTradeOffer(
      view([[1, OFFER], [2, ACCEPT], [1, NOBODY], [1, OFFER], [2, REJECT]]),
    );
    expect(offer?.responses[0].answer).toBe("rejected");
  });

  it("is gone once the human has done something else", () => {
    expect(ownTradeOffer(view([[1, OFFER], [2, REJECT], [1, END_TURN]]))).toBeNull();
    expect(ownTradeOffer(view([[1, OFFER], [2, ACCEPT], [1, partner(2)]]))).toBeNull();
    expect(ownTradeOffer(view([[0, OFFER], [2, REJECT]]))).toBeNull();
    expect(ownTradeOffer(view([[1, OFFER]], [], { finished: true }))).toBeNull();
  });
});
