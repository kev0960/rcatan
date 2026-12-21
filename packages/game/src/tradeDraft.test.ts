import { describe, expect, it } from "vitest";
import { BROADCAST_TRADE_OFFER, decodeAction, RESOURCES, TRADE_OFFERS } from "./local/actions";
import { tradeOptions, type TradeDraft } from "./tradeDraft";

const offers = TRADE_OFFERS.map((_, i) => decodeAction(BROADCAST_TRADE_OFFER + i, 0));

describe("tradeOptions", () => {
  it("matches every playable offer by counts, regardless of pick order", () => {
    const expand = (counts: number[]) =>
      RESOURCES.flatMap((r, i) => Array.from({ length: counts[i] }, () => r)).reverse();
    TRADE_OFFERS.forEach(([give, get], i) => {
      const draft = { gives: expand(give), wants: expand(get) };
      const { match } = tradeOptions(offers, draft);
      if (draft.gives.length > 2 || draft.wants.length > 2) {
        // The catalog reserves indices for 3:1 and 1:3.
        expect(match).toBeUndefined();
      } else {
        expect(match).toBe(offers[i]);
      }
    });
  });

  it("allows picking either side first and stops at two cards on one side", () => {
    const first = tradeOptions(offers, { gives: [], wants: ["ore"] });
    expect(first.match).toBeUndefined();
    expect(first.canAdd("gives", "ore")).toBe(false);
    expect(first.canAdd("wants", "ore")).toBe(true);
    const pair = tradeOptions(offers, { gives: [], wants: ["ore", "ore"] });
    expect(pair.allowsPair("gives")).toBe(false);
    expect(pair.canAdd("gives", "grain")).toBe(true);
    expect(pair.canAdd("wants", "ore")).toBe(false);
    expect(pair.canAdd("wants", "wool")).toBe(false);
    for (const draft of [
      { gives: ["grain"], wants: ["ore", "ore"] },
      { gives: ["ore", "wool"], wants: ["grain"] },
    ] satisfies TradeDraft[]) {
      const { match, canAdd } = tradeOptions(offers, draft);
      expect(match).toBeDefined();
      expect(RESOURCES.some((r) => canAdd("gives", r) || canAdd("wants", r))).toBe(false);
    }
  });

  it("only suggests a pair on the side that can supply one", () => {
    const oneBrick = offers.filter((a) => a.label === "Offer 1 brick for 2 ore");
    const { allowsPair } = tradeOptions(oneBrick, { gives: [], wants: [] });
    expect(allowsPair("gives")).toBe(false);
    expect(allowsPair("wants")).toBe(true);
  });

  it("only enables legal continuations when a smaller offer is unavailable", () => {
    // The hand has one brick and one grain. Brick for ore already failed.
    const legal = offers.filter((a) => a.label === "Offer 1 brick, 1 grain for 1 ore");
    const draft: TradeDraft = { gives: ["brick"], wants: ["ore"] };
    const { match, canAdd } = tradeOptions(legal, draft);
    expect(match).toBeUndefined();
    expect(canAdd("gives", "brick")).toBe(false);
    expect(canAdd("gives", "grain")).toBe(true);
    expect(canAdd("wants", "grain")).toBe(false);
    expect(tradeOptions(legal, { ...draft, gives: ["brick", "brick"] }).match).toBeUndefined();
    expect(tradeOptions(legal, { ...draft, gives: ["brick", "grain"] }).match).toBe(legal[0]);
  });
});
