/// <reference types="node" />
// Plays random games as an online room would, and checks that what each seat
// is sent adds up to the real game, without what it may not know. Needs
// `pnpm -C packages/engine-wasm build`.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Game, initSync } from "@rcatan/engine-wasm";
import { expect, it } from "vitest";
import { Table } from "../local/table";
import type { GameView } from "../types";
import { applyStep } from "./applyStep";
import { seatView, TableStep } from "./seatView";

const wasm = new URL("../../../engine-wasm/pkg/catan_engine_wasm_bg.wasm", import.meta.url);
initSync({ module: readFileSync(fileURLToPath(wasm)) });

const SEATS = [0, 1, 2, 3];
const sum = (o: object) => Object.values(o).reduce((a: number, b: number) => a + b, 0);

it("tells every seat the same game, and nobody else's cards", () => {
  let seed = 11;
  const rand = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
  let hiddenSteals = 0;
  let finished = 0;
  for (let g = 0; g < 4; g++) {
    const table = new Table(new Game(g + 1));
    const views: GameView[] = SEATS.map((s) => seatView(table, "g", s));
    for (let step = 1; step <= 3000 && !table.finished; step++) {
      const legal = table.legalActions();
      const before = table.state();
      const played = new TableStep(table, legal[rand(legal.length)].index);
      const truth = table.state();
      for (const seat of SEATS) {
        const msg = JSON.parse(JSON.stringify(played.messageFor(seat, step)));
        views[seat] = applyStep(views[seat], msg);

        for (const p of msg.frame.state.players) {
          const real = truth.players[p.id];
          const change = msg.frame.card_changes[p.id];
          expect(sum(change)).toBe(sum(real.cards) - sum(before.players[p.id].cards));
          if (p.id === seat || table.finished) {
            expect(p).toEqual(real);
            expect(change.hidden).toBeUndefined();
            continue;
          }
          expect(sum(p.cards)).toBe(0);
          expect(p.card_count).toBe(sum(real.cards));
          expect(p.vp).toBe(real.public_vp);
          expect(p.dev_hand ?? p.dev_bought).toBeUndefined();
        }
        const [entry] = msg.entries;
        if (entry.action.kind === "steal_card" && !table.finished) {
          const known = [entry.seat, entry.action.player_id];
          const hides = known.map((s: number) => "hidden" in msg.frame.card_changes[s]);
          expect(hides).toEqual(known.includes(seat) ? [false, false] : [true, true]);
          if (hides[0]) hiddenSteals++;
        }
      }
    }
    for (const seat of SEATS) {
      const { frames, ...rest } = views[seat];
      expect(frames!.length).toBeLessThanOrEqual(60);
      expect(rest).toEqual(JSON.parse(JSON.stringify(seatView(table, "g", seat))));
    }
    if (table.finished) finished++;
  }
  expect(hiddenSteals).toBeGreaterThan(0);
  expect(finished).toBeGreaterThan(0);
}, 60_000);
