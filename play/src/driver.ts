// The page's side of the bot worker: the GameDriver for the in-browser game,
// and the bots' moves in an online one.
import type { GameDriver } from "@rcatan/game";
import type { Position } from "@rcatan/game/local";
import type { WorkerRequest, WorkerResponse } from "./protocol";

type Answer = Exclude<WorkerResponse, { error: string }>;
type Pending = { resolve: (a: Answer) => void; reject: (e: Error) => void };
type Request = WorkerRequest extends infer R ? (R extends unknown ? Omit<R, "id"> : never) : never;

let worker: Worker | null = null;
const pending = new Map<number, Pending>();
let nextId = 1;

function call<T extends Answer>(req: Request): Promise<T> {
  if (!worker) {
    worker = new Worker(new URL("./bot.worker.ts", import.meta.url), {
      type: "module",
    });
    worker.onmessage = (e: MessageEvent<WorkerResponse>) => {
      const res = e.data;
      const p = pending.get(res.id);
      pending.delete(res.id);
      if (!p) return;
      if ("error" in res) p.reject(new Error(res.error));
      else p.resolve(res);
    };
    worker.onerror = (e) => {
      for (const p of pending.values()) p.reject(new Error(e.message || "the bot didn't load"));
      pending.clear();
      // It may never have started, and would then never answer: the next call
      // makes a new one.
      worker?.terminate();
      worker = null;
    };
  }
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve: resolve as (a: Answer) => void, reject });
    worker!.postMessage({ ...req, id } as WorkerRequest);
  });
}

type ViewAnswer = Extract<Answer, { view: unknown }>;
type ActionAnswer = Extract<Answer, { action: unknown }>;

/** The move the bot exported to `modelUrl` makes. */
export async function decide(modelUrl: string, position: Position): Promise<number> {
  return (await call<ActionAnswer>({ kind: "decide", modelUrl, position })).action;
}

/** Games against the bot exported to `modelUrl`. */
export function localDriver(modelUrl: string): GameDriver {
  return {
    newGame: async (opts) =>
      (await call<ViewAnswer>({ kind: "new", modelUrl, humanSeat: opts.human_seat })).view,
    act: async (view, actionIndex) =>
      (await call<ViewAnswer>({ kind: "act", gameId: view.game_id, actionIndex })).view,
  };
}
