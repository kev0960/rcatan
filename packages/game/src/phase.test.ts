import { expect, test } from "vitest";
import { replayPhaseText, yourPhaseText } from "./phase";
import type { DecodedAction, FullState } from "./types";

const cards = { brick: 3, lumber: 2, ore: 2, grain: 1, wool: 0 };
const state = (phase: FullState["phase"], phase_data: FullState["phase_data"] = null) =>
  ({ phase, phase_data, current_player: 0, players: [{ id: 0, cards }] }) as unknown as FullState;
const acts = (...kinds: string[]) =>
  kinds.map((kind, index): DecodedAction => ({ index, kind, label: kind }));

test("counts the cards left to discard", () => {
  const s = state("discard", { target_counts: [4, 0, 0, 0] });
  expect(yourPhaseText(s, 0, acts("discard_resource"))).toBe("discard 4 cards");
});

test("names the dev card step only when nothing else is legal", () => {
  const s = state("continue_action");
  expect(yourPhaseText(s, 0, acts("build_road", "build_road"))).toBe("place a free road");
  expect(yourPhaseText(s, 0, acts("build_road", "end_turn"))).toBe("build, trade or end turn");
});

test("replay ignores the next player's phase and hides before_roll", () => {
  expect(replayPhaseText(state("move_robber"), 0)).toBe("moving the robber");
  expect(replayPhaseText(state("move_robber"), 2)).toBe("playing…");
  expect(replayPhaseText(state("before_roll"), 0)).toBe("playing…");
});
