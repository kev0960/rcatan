// Engine action index -> structured, human-readable action. A port of
// python/server/actions.py; the index layout is `rcatan::encoding` in
// crates/engine/src/encoding.rs.

import type { DecodedAction } from "../types";

export const NUM_ACTIONS = 628;

export const INITIATE_TRADE = 301;
export const BROADCAST_TRADE_OFFER = 302;
export const ACCEPT_TRADE = 622;
export const REJECT_TRADE = 623;
export const SELECT_TRADE_PARTNER = 624;

export const RESOURCES = ["brick", "lumber", "ore", "grain", "wool"] as const;

// DevCard::ALL order in crates/engine/src/action.rs.
const DEV_CARDS = [
  "knight",
  "victory_point",
  "road_building",
  "year_of_plenty",
  "monopoly",
] as const;

const PLAY_DEV_CARD_LABELS: Record<(typeof DEV_CARDS)[number], string> = {
  knight: "Play knight",
  victory_point: "Reveal victory point",
  road_building: "Play road building",
  year_of_plenty: "Play year of plenty",
  monopoly: "Play monopoly",
};

const pad2 = (n: number) => n.toString().padStart(2, "0");

type Counts = number[];

/** Every offer as [gives, wants] counts in RESOURCES order, in the order of
 * the engine's `TradeOffer::index`: one card for one to three others, or two
 * or three cards for one other, sorted by the packed (2 bits per resource)
 * gives, then wants. A port of `_trade_offers` in python/server/actions.py,
 * which is checked against the engine. */
function buildTradeOffers(): Array<[Counts, Counts]> {
  const n = RESOURCES.length;
  const counts = (group: number[]): Counts => {
    const c = new Array<number>(n).fill(0);
    for (const r of group) c[r] += 1;
    return c;
  };
  // Multisets of `size` resources from `pool`, as sorted index lists.
  const groups = (pool: number[], size: number, from = 0): number[][] =>
    size === 0
      ? [[]]
      : pool
          .slice(from)
          .flatMap((r, i) => groups(pool, size - 1, from + i).map((g) => [r, ...g]));

  const offers: Array<[Counts, Counts]> = [];
  for (let single = 0; single < n; single++) {
    const others = [...Array(n).keys()].filter((r) => r !== single);
    for (const size of [1, 2, 3]) {
      for (const group of groups(others, size)) {
        offers.push([counts([single]), counts(group)]);
        if (size > 1) offers.push([counts(group), counts([single])]);
      }
    }
  }
  const packed = (side: Counts) => side.reduce((acc, c, i) => acc + c * 4 ** i, 0);
  return offers.sort(
    (a, b) => packed(a[0]) - packed(b[0]) || packed(a[1]) - packed(b[1]),
  );
}

export const TRADE_OFFERS = buildTradeOffers();

const cards = (c: Counts): Record<string, number> =>
  Object.fromEntries(RESOURCES.map((r, i) => [r, c[i]]));

const cardsLabel = (c: Counts): string =>
  RESOURCES.flatMap((r, i) => (c[i] ? [`${c[i]} ${r}`] : [])).join(", ");

/** `currentPlayer` is the seat taking the action, needed to turn a steal's
 * relative victim into an absolute seat. */
export function decodeAction(index: number, currentPlayer: number): DecodedAction {
  if (!Number.isInteger(index) || index < 0 || index >= NUM_ACTIONS) {
    throw new RangeError(`action index out of range: ${index}`);
  }
  if (index < 72) {
    return { index, kind: "build_road", road_id: index, label: `Build road r${pad2(index)}` };
  }
  if (index < 126) {
    const node_id = index - 72;
    return {
      index,
      kind: "build_settlement",
      node_id,
      label: `Build settlement on n${pad2(node_id)}`,
    };
  }
  if (index < 180) {
    const node_id = index - 126;
    return { index, kind: "build_city", node_id, label: `Build city on n${pad2(node_id)}` };
  }
  if (index < 185) {
    const resource = RESOURCES[index - 180];
    return { index, kind: "discard_resource", resource, label: `Discard 1 ${resource}` };
  }
  if (index < 204) {
    const tile_id = index - 185;
    return { index, kind: "move_robber", tile_id, label: `Move robber to t${pad2(tile_id)}` };
  }
  if (index < 208) {
    const player_id = (currentPlayer + index - 204) % 4;
    return { index, kind: "steal_card", player_id, label: `Steal from p${player_id}` };
  }
  if (index < 283) {
    const offset = index - 208;
    const give_resource = RESOURCES[Math.floor(offset / 15)];
    const give_amount = Math.floor((offset % 15) / 5) + 2;
    const want_resource = RESOURCES[offset % 5];
    return {
      index,
      kind: "maritime_trade",
      give_resource,
      give_amount,
      want_resource,
      label: `Trade ${give_amount} ${give_resource} → 1 ${want_resource}`,
    };
  }
  if (index === 283) return { index, kind: "end_turn", label: "End turn" };
  if (index === 284) return { index, kind: "buy_dev_card", label: "Buy dev card" };
  if (index < 290) {
    const dev_card = DEV_CARDS[index - 285];
    return {
      index,
      kind: `play_${dev_card}`,
      dev_card,
      label: PLAY_DEV_CARD_LABELS[dev_card],
    };
  }
  if (index < 295) {
    const resource = RESOURCES[index - 290];
    return { index, kind: "year_of_plenty_select", resource, label: `Take 1 ${resource}` };
  }
  if (index === 300) return { index, kind: "roll_dice", label: "Roll dice" };
  if (index === INITIATE_TRADE) {
    return { index, kind: "initiate_trade", label: "Offer a trade" };
  }
  if (index >= BROADCAST_TRADE_OFFER && index < ACCEPT_TRADE) {
    const [gives, wants] = TRADE_OFFERS[index - BROADCAST_TRADE_OFFER];
    return {
      index,
      kind: "broadcast_trade_offer",
      gives: cards(gives),
      wants: cards(wants),
      label: `Offer ${cardsLabel(gives)} for ${cardsLabel(wants)}`,
    };
  }
  if (index === ACCEPT_TRADE) {
    return { index, kind: "accept_trade", label: "Accept the trade" };
  }
  if (index === REJECT_TRADE) {
    return { index, kind: "reject_trade", label: "Reject the trade" };
  }
  if (index === SELECT_TRADE_PARTNER) {
    return { index, kind: "select_trade_partner", label: "Trade with nobody" };
  }
  if (index > SELECT_TRADE_PARTNER) {
    // The partner is relative to the offerer, who is the one choosing.
    const player_id = (currentPlayer + index - SELECT_TRADE_PARTNER) % 4;
    return {
      index,
      kind: "select_trade_partner",
      player_id,
      label: `Trade with p${player_id}`,
    };
  }
  const resource = RESOURCES[index - 295];
  return { index, kind: "monopoly_select", resource, label: `Take all ${resource}` };
}
