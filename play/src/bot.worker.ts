// Runs whole games off the main thread: the engine (WebAssembly), the bot
// (ONNX Runtime, WebAssembly backend) and the session logic shared with the
// server's port (@rcatan/game/local). A bot round can take a moment, and
// the page keeps animating meanwhile. For an online game, whose engine runs
// in the room, it only picks the bots' moves.

import initEngine, { Game } from "@rcatan/engine-wasm";
import engineWasmUrl from "@rcatan/engine-wasm/engine.wasm?url";
import { LocalSession, ranked, type Policy } from "@rcatan/game/local";
import * as ort from "onnxruntime-web/wasm";
import ortWasmUrl from "onnxruntime-web/ort-wasm-simd-threaded.wasm?url";
import ortMjsUrl from "onnxruntime-web/ort-wasm-simd-threaded.mjs?url";
import type { WorkerRequest, WorkerResponse } from "./protocol";

// One thread: multi-threaded WebAssembly needs cross-origin isolation
// headers that a plain static server doesn't send, and one move of this
// network takes a few milliseconds anyway.
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = { wasm: ortWasmUrl, mjs: ortMjsUrl };

const engineReady = initEngine({ module_or_path: engineWasmUrl });

const policies = new Map<string, Promise<Policy>>();

function policyFor(modelUrl: string): Promise<Policy> {
  let p = policies.get(modelUrl);
  if (!p) {
    p = ort.InferenceSession.create(modelUrl, {
      executionProviders: ["wasm"],
    }).then((session) => {
      // A model trained on an older, shorter state reads only its first
      // floats: the engine appends new features at the end.
      const meta = session.inputMetadata[0];
      const width = meta?.isTensor ? meta.shape[1] : undefined;
      const stateLen = typeof width === "number" ? width : undefined;
      return {
        needsOfferMask: session.inputNames.includes("offer_mask"),
        async logits(full: Float32Array, offerMask?: Uint8Array) {
          const state = stateLen === undefined ? full : full.subarray(0, stateLen);
          const input = new ort.Tensor("float32", state, [1, state.length]);
          const feeds: Record<string, ort.Tensor> = { state: input };
          if (offerMask) {
            feeds.offer_mask = new ort.Tensor("bool", offerMask, [1, offerMask.length]);
          }
          const out = await session.run(feeds);
          return out.logits.data as Float32Array;
        },
      };
    });
    // Let a failed load be retried.
    p.catch(() => policies.delete(modelUrl));
    policies.set(modelUrl, p);
  }
  return p;
}

// Only the latest game is kept; its engine's memory is freed on the next.
let current: { session: LocalSession; engine: Game } | null = null;

function randomU32(): number {
  return crypto.getRandomValues(new Uint32Array(1))[0];
}

async function handle(req: WorkerRequest): Promise<WorkerResponse> {
  if (req.kind === "new") {
    const [, policy] = await Promise.all([engineReady, policyFor(req.modelUrl)]);
    const engine = new Game(randomU32());
    const humanSeat = req.humanSeat ?? randomU32() % 4;
    const session = await LocalSession.create(
      crypto.randomUUID(),
      engine,
      policy,
      humanSeat,
    );
    current?.engine.free();
    current = { session, engine };
    return { id: req.id, view: session.view() };
  }
  if (req.kind === "decide") {
    const [best] = await ranked(await policyFor(req.modelUrl), req.position);
    return { id: req.id, action: best.index };
  }
  if (!current || current.session.gameId !== req.gameId) {
    throw new Error("game not found: start a new one");
  }
  await current.session.applyHumanAction(req.actionIndex);
  return { id: req.id, view: current.session.view() };
}

// Requests run one at a time, in order.
let queue: Promise<unknown> = Promise.resolve();

self.onmessage = (e: MessageEvent<WorkerRequest>) => {
  const req = e.data;
  queue = queue.then(async () => {
    let res: WorkerResponse;
    try {
      res = await handle(req);
    } catch (err) {
      res = { id: req.id, error: err instanceof Error ? err.message : String(err) };
    }
    self.postMessage(res);
  });
};
