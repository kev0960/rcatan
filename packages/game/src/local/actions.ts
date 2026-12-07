// Engine action index -> structured, human-readable action. A port of
// python/server/actions.py; the index layout is `rcatan::encoding` in
// crates/engine/src/encoding.rs.

import type { DecodedAction } from "../types";

export const NUM_ACTIONS = 301;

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
  const resource = RESOURCES[index - 295];
  return { index, kind: "monopoly_select", resource, label: `Take all ${resource}` };
}
