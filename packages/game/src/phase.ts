import type { DecodedAction, FullState } from "./types";

const YOUR_TURN: Record<FullState["phase"], string> = {
  initial_settlement_placement: "place a settlement",
  initial_road_placement: "place a road",
  discard: "discard cards",
  move_robber: "move the robber",
  steal_resource: "pick who to rob",
  before_roll: "roll or play a card",
  continue_action: "build, trade or end turn",
  propose_trade: "make an offer",
  respond_to_trade: "accept the trade?",
  select_trade_partner: "pick a trade partner",
  game_ended: "game over",
};

const THEIR_TURN: Record<FullState["phase"], string> = {
  initial_settlement_placement: "placing a settlement",
  initial_road_placement: "placing a road",
  discard: "discarding",
  move_robber: "moving the robber",
  steal_resource: "stealing a card",
  // The engine only stops here for a player holding a playable dev card, so
  // naming the phase would give that away.
  before_roll: "playing…",
  continue_action: "playing…",
  propose_trade: "offering a trade",
  respond_to_trade: "answering a trade",
  select_trade_partner: "picking a trade partner",
  game_ended: "game over",
};

/** A resolving dev card has no phase of its own: it shows as the only kind of
 * action left. */
const CARD_STEP: Record<string, string> = {
  build_road: "place a free road",
  year_of_plenty_select: "take a card from the bank",
  monopoly_select: "pick a resource to take",
};

/** What the human has to do now, short enough for one line on a phone. */
export function yourPhaseText(
  state: FullState,
  seat: number,
  legal: DecodedAction[],
): string {
  if (state.phase === "continue_action" && legal.length > 0) {
    const kind = legal[0].kind;
    if (kind in CARD_STEP && legal.every((a) => a.kind === kind)) {
      return CARD_STEP[kind];
    }
  }
  if (state.phase === "discard") {
    const targets = state.phase_data?.target_counts as number[] | undefined;
    const hand = Object.values(state.players[seat].cards).reduce((a, b) => a + b, 0);
    const n = targets ? hand - targets[seat] : 0;
    if (n > 0) return `discard ${n} card${n === 1 ? "" : "s"}`;
  }
  return YOUR_TURN[state.phase];
}

/** What `actor` is doing during the replay. The phase describes the player
 * about to move; once the turn has passed on, it says nothing about `actor`. */
export function replayPhaseText(state: FullState, actor: number): string {
  return actor === state.current_player ? THEIR_TURN[state.phase] : "playing…";
}
