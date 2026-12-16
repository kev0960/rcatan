import { describe, expect, it } from "vitest";
import {
  ACCEPT_TRADE,
  BROADCAST_TRADE_OFFER,
  decodeAction,
  NUM_ACTIONS,
  REJECT_TRADE,
  SELECT_TRADE_PARTNER,
  TRADE_OFFERS,
} from "./actions";
import { withTradeLogits } from "./session";

describe("trade offers", () => {
  it("has one distinct offer per BroadcastTradeOffer index", () => {
    expect(TRADE_OFFERS).toHaveLength(ACCEPT_TRADE - BROADCAST_TRADE_OFFER);
    const keys = new Set(TRADE_OFFERS.map((o) => JSON.stringify(o)));
    expect(keys.size).toBe(TRADE_OFFERS.length);
  });

  it("follows the engine's order", () => {
    // Pinned like `index_is_stable` in crates/engine/src/trade_offer.rs.
    expect(TRADE_OFFERS[0]).toEqual([
      [1, 0, 0, 0, 0],
      [0, 1, 0, 0, 0],
    ]);
    expect(TRADE_OFFERS[TRADE_OFFERS.length - 1]).toEqual([
      [0, 0, 0, 0, 3],
      [0, 0, 0, 1, 0],
    ]);
  });

  it("decodes every action index", () => {
    for (let i = 0; i < NUM_ACTIONS; i++) {
      expect(decodeAction(i, 1).index).toBe(i);
    }
  });

  it("decodes trade actions", () => {
    expect(decodeAction(BROADCAST_TRADE_OFFER, 0)).toEqual({
      index: BROADCAST_TRADE_OFFER,
      kind: "broadcast_trade_offer",
      gives: { brick: 1, lumber: 0, ore: 0, grain: 0, wool: 0 },
      wants: { brick: 0, lumber: 1, ore: 0, grain: 0, wool: 0 },
      label: "Offer 1 brick for 1 lumber",
    });
    expect(decodeAction(SELECT_TRADE_PARTNER, 2).player_id).toBeUndefined();
    // The partner is relative to the offerer.
    expect(decodeAction(SELECT_TRADE_PARTNER + 1, 3).player_id).toBe(0);
  });
});

describe("withTradeLogits", () => {
  it("leaves a full set of logits alone", () => {
    const logits = new Float32Array(NUM_ACTIONS);
    expect(withTradeLogits(logits)).toBe(logits);
  });

  it("makes a pre-trade model reject and never offer", () => {
    const logits = new Float32Array(301).fill(3);
    const out = withTradeLogits(logits);
    expect(out).toHaveLength(NUM_ACTIONS);
    expect(out[300]).toBe(3);
    expect(out[301]).toBeLessThan(-1000); // InitiateTrade
    expect(out[ACCEPT_TRADE]).toBeLessThan(out[REJECT_TRADE]);
    expect(out[SELECT_TRADE_PARTNER]).toBeGreaterThan(out[SELECT_TRADE_PARTNER + 1]);
  });

  it("refuses other sizes", () => {
    expect(() => withTradeLogits(new Float32Array(10))).toThrow(RangeError);
  });
});
