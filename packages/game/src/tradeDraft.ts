import type { DecodedAction, PlayerInfo } from "./types";

type Resource = keyof PlayerInfo["cards"];
export interface TradeDraft {
  gives: Resource[];
  wants: Resource[];
}

function count(cards: Resource[], resource: Resource) {
  return cards.filter((card) => card === resource).length;
}

function total(counts: Record<string, number> = {}) {
  return Object.values(counts).reduce((sum, n) => sum + n, 0);
}

function covers(counts: Record<string, number> | undefined, cards: Resource[]) {
  return cards.every((r) => (counts?.[r] ?? 0) >= count(cards, r));
}

/** A partial selection must still lead to a legal offer. Using the current
 * action list also accounts for the hand and previously rejected offers. */
export function tradeOptions(offers: DecodedAction[], draft: TradeDraft) {
  const candidates = offers.filter((offer) => {
    const give = total(offer.gives);
    const get = total(offer.wants);
    // Only 1:1, 1:2 and 2:1 are playable, even though the action catalog
    // also has indices reserved for 1:3 and 3:1.
    return (
      give >= 1 &&
      get >= 1 &&
      give + get <= 3 &&
      covers(offer.gives, draft.gives) &&
      covers(offer.wants, draft.wants)
    );
  });

  function allowsPair(side: keyof TradeDraft) {
    return candidates.some((offer) => total(offer[side]) === 2);
  }

  function canAdd(side: keyof TradeDraft, resource: Resource) {
    const selected = count(draft[side], resource);
    return candidates.some((offer) => (offer[side]?.[resource] ?? 0) > selected);
  }

  const match = candidates.find(
    (offer) =>
      total(offer.gives) === draft.gives.length &&
      total(offer.wants) === draft.wants.length,
  );
  return { allowsPair, canAdd, match };
}
