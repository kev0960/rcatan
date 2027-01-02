// Messages between the page and the bot worker (bot.worker.ts).
import type { GameView } from "@rcatan/game";
import type { Position } from "@rcatan/game/local";

export type WorkerRequest =
  | { id: number; kind: "new"; modelUrl: string; humanSeat?: number }
  | { id: number; kind: "act"; gameId: string; actionIndex: number }
  /** The bot's move in an online game, which the room keeps. */
  | { id: number; kind: "decide"; modelUrl: string; position: Position };

export type WorkerResponse =
  | { id: number; view: GameView }
  | { id: number; action: number }
  | { id: number; error: string };
