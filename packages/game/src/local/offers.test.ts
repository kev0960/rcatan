/// <reference types="node" />
// The offers the UI composes from must be the ones the engine lists once the
// trade is started. Needs `pnpm -C packages/engine-wasm build`.

import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { Game, initSync } from "@rcatan/engine-wasm";
import { expect, it } from "vitest";
import { offersAfterInitiate } from "../trade";
import { INITIATE_TRADE, NUM_ACTIONS } from "./actions";
import { LocalSession } from "./session";

const wasm = new URL("../../../engine-wasm/pkg/catan_engine_wasm_bg.wasm", import.meta.url);
initSync({ module: readFileSync(fileURLToPath(wasm)) });

it("offersAfterInitiate matches the engine, failed and completed trades included", async () => {
  let seed = 7;
  const rand = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
  const policy = {
    logits: async () => Float32Array.from({ length: NUM_ACTIONS }, () => rand(1000)),
  };
  let compared = 0;
  let afterFailure = 0;
  let completed = 0;
  for (let g = 0; g < 4; g++) {
    const session = await LocalSession.create("g", new Game(g + 1), policy, g);
    for (let n = 0; n < 250; n++) {
      const view = session.view();
      if (view.finished) break;
      const legal = view.legal_actions;
      if (legal.some((a) => a.index === INITIATE_TRADE) && rand(3)) {
        const want = offersAfterInitiate(view).map((a) => a.index);
        const before = view.history!.at(-1)!.action;
        if (before.kind === "reject_trade") afterFailure++;
        if (before.kind === "select_trade_partner" && before.player_id !== undefined) completed++;
        await session.applyHumanAction(INITIATE_TRADE);
        expect(session.view().legal_actions.map((a) => a.index)).toEqual(want);
        compared++;
      } else {
        await session.applyHumanAction(legal[rand(legal.length)].index);
      }
    }
  }
  expect(compared).toBeGreaterThan(50);
  expect(afterFailure).toBeGreaterThan(0);
  expect(completed).toBeGreaterThan(0);
}, 60_000);
