// The GameDriver for the in-browser game: forwards to the bot worker.
import type { GameDriver, GameView } from "@rcatan/game";
import type { WorkerRequest, WorkerResponse } from "./protocol";

type Pending = { resolve: (v: GameView) => void; reject: (e: Error) => void };
type Request = WorkerRequest extends infer R ? (R extends unknown ? Omit<R, "id"> : never) : never;

let worker: Worker | null = null;
const pending = new Map<number, Pending>();
let nextId = 1;

function call(req: Request): Promise<GameView> {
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
      else p.resolve(res.view);
    };
    worker.onerror = (e) => {
      for (const p of pending.values()) p.reject(new Error(e.message));
      pending.clear();
    };
  }
  const id = nextId++;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker!.postMessage({ ...req, id } as WorkerRequest);
  });
}

/** Games against the bot exported to `modelUrl`. */
export function localDriver(modelUrl: string): GameDriver {
  return {
    newGame: (opts) => call({ kind: "new", modelUrl, humanSeat: opts.human_seat }),
    act: (view, actionIndex) =>
      call({ kind: "act", gameId: view.game_id, actionIndex }),
  };
}
