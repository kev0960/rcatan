// Messages between the page and the bot worker (bot.worker.ts).
import type { GameView } from "@rcatan/game";

export type WorkerRequest =
  | { id: number; kind: "new"; modelUrl: string; humanSeat?: number }
  | { id: number; kind: "act"; gameId: string; actionIndex: number };

export type WorkerResponse =
  | { id: number; view: GameView }
  | { id: number; error: string };
