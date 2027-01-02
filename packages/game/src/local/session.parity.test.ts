/// <reference types="node" />
// LocalSession must play exactly like the server's GameSession: same
// history, rolls, replay frames and views. Python records fixed games
// (python/server/parity_dump.py); this replays them with the WebAssembly
// engine. Needs `pnpm -C packages/engine-wasm build` and the Python env.

import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { Game, initSync } from "@rcatan/engine-wasm";
import { describe, expect, it } from "vitest";
import type { GameView } from "../types";
import {
  ACCEPT_TRADE,
  BROADCAST_TRADE_OFFER,
  INITIATE_TRADE,
  NUM_ACTIONS,
  REJECT_TRADE,
} from "./actions";
import { LocalSession, type Policy } from "./session";
import type { EngineLike } from "./table";

const root = fileURLToPath(new URL("../../../../", import.meta.url));

interface Recorded {
  seed: number;
  human_seat: number;
  actions: number[];
  views: GameView[];
}

/** Keep in step with `parity_logits` in parity_dump.py. */
function parityLogits(state: Float32Array): Float32Array {
  let pieces = 0;
  for (let i = 0; i < 720; i++) pieces += state[i];
  let cards = 0;
  for (let i = 720; i < 725; i++) cards += Math.round(state[i] * 10);
  pieces = Math.round(pieces);
  const out = new Float32Array(NUM_ACTIONS);
  for (let i = 0; i < NUM_ACTIONS; i++) {
    out[i] = (i * 7919 + pieces * 104729 + cards * 1299709) % 1000;
  }
  // Start a trade only now and then (see parity_dump.py).
  if ((pieces + cards) % 16) out[INITIATE_TRADE] = -1;
  return out;
}

const parityPolicy: Policy = { logits: async (s) => parityLogits(s) };

function argmaxLegal(engine: EngineLike): number {
  const logits = parityLogits(engine.stateVector());
  let best = -1;
  engine.actionMask().forEach((m, i) => {
    if (m && (best < 0 || logits[i] > logits[best])) best = i;
  });
  return best;
}

function record(): Recorded[] {
  const out = join(mkdtempSync(join(tmpdir(), "rcatan-parity-")), "games.json");
  execFileSync("uv", ["run", "--no-sync", "python", "-m", "server.parity_dump", out], {
    cwd: join(root, "python"),
    stdio: "inherit",
  });
  return JSON.parse(readFileSync(out, "utf8")) as Recorded[];
}

/** The first path where `a` and `b` differ, or null: the views are too big
 * for a readable full diff. */
function firstDiff(a: unknown, b: unknown, path = "view"): string | null {
  if (a === b) return null;
  if (typeof a !== "object" || typeof b !== "object" || a === null || b === null) {
    return `${path}: ${JSON.stringify(a)} != ${JSON.stringify(b)}`;
  }
  const keys = new Set([...Object.keys(a), ...Object.keys(b)]);
  for (const k of keys) {
    const d = firstDiff(
      (a as Record<string, unknown>)[k],
      (b as Record<string, unknown>)[k],
      `${path}.${k}`,
    );
    if (d) return d;
  }
  return null;
}

initSync({
  module: readFileSync(join(root, "packages/engine-wasm/pkg/catan_engine_wasm_bg.wasm")),
});

it("shows the policy only the offers still legal after a rejection", async () => {
  const engine = new Game(0);
  try {
    for (let i = 0; i < 100 && !engine.actionMask()[INITIATE_TRADE]; i++) {
      engine.step(engine.actionMask().findIndex(Boolean));
    }
    const before = engine.offerMask();
    engine.step(INITIATE_TRADE);
    expect(engine.actionMask().slice(BROADCAST_TRADE_OFFER, ACCEPT_TRADE)).toEqual(before);
    const rejected = before.findIndex(Boolean);
    engine.step(BROADCAST_TRADE_OFFER + rejected);
    while (engine.actionMask()[REJECT_TRADE]) engine.step(REJECT_TRADE);
    const expected = before.slice();
    expected[rejected] = 0;
    let seen: Uint8Array | undefined;
    const policy: Policy = {
      needsOfferMask: true,
      async logits(_, offers) {
        seen = offers;
        return new Float32Array(NUM_ACTIONS);
      },
    };
    await LocalSession.create("local", engine, policy, engine.currentPlayer());
    expect(seen).toEqual(expected);
  } finally {
    engine.free();
  }
});

describe("LocalSession matches the server's GameSession", () => {
  const games = record();
  for (const game of games) {
    it(`seed ${game.seed}, human P${game.human_seat}`, async () => {
      const engine: EngineLike = new Game(game.seed);
      const session = await LocalSession.create(
        "local",
        engine,
        parityPolicy,
        game.human_seat,
      );
      const check = (i: number) => {
        const want = { ...game.views[i], game_id: "local" };
        // JSON round trip: the server's view as the client receives it.
        const got = JSON.parse(JSON.stringify(session.view()));
        expect(firstDiff(got, want, `view ${i}`)).toBeNull();
      };
      check(0);
      for (let i = 0; i < game.actions.length; i++) {
        // The human's moves come from the same function on both sides.
        expect(argmaxLegal(engine)).toBe(game.actions[i]);
        await session.applyHumanAction(game.actions[i]);
        check(i + 1);
      }
    }, 120_000);
  }
});
