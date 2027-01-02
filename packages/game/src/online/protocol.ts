// Messages between a player's page and an online room, a Durable Object
// (play/worker/room.ts), over one WebSocket.
//
// The room owns the game: it runs the rules engine, takes each player's turn
// and sends everyone what they may see of it. It has no bot: when a bot is to
// move it asks the host, the player who made the room, whose page runs the
// network and answers with the action.

import type { DecodedAction, Frame, GameView, HistoryEntry } from "../types";

/** A room code: no letters or digits that are easily mixed up. */
export const CODE_ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789";
export const CODE_LENGTH = 6;
export const CODE_PATTERN = new RegExp(`^[${CODE_ALPHABET}]{${CODE_LENGTH}}$`);

/** The secret that makes a connection a given player: 32 hex digits, made by
 * the page and kept for reloads. */
export const TOKEN_PATTERN = /^[0-9a-f]{32}$/;

export const MAX_PLAYERS = 4;
export const MAX_NAME_LENGTH = 20;

export type ClientMessage =
  /** First on every connection: join, or come back. */
  | { type: "hello"; token: string; name: string }
  /** Host: deal a game to everyone connected, with bots in the other seats. */
  | { type: "start" }
  /** Host: back to the lobby after a game. */
  | { type: "lobby" }
  /** Host: have a bot play for a player who is away (an index into `players`),
   * until they come back. */
  | { type: "stand_in"; player: number }
  /** The sender's move, or (host) the bot's. `step` is the number of actions
   * played before it, so a late or repeated message can't act twice. */
  | { type: "act"; step: number; action: number }
  | { type: "bot_act"; step: number; action: number };

export type ServerMessage =
  /** The room has changed (or you have just joined). */
  | { type: "room"; room: RoomInfo }
  /** The whole game as you see it: on joining, and when one starts. */
  | { type: "sync"; step: number; view: GameView }
  | StepMessage
  | ThinkMessage
  | { type: "error"; message: string };

/** One action was played. */
export interface StepMessage {
  type: "step";
  /** Actions played so far, this one included. */
  step: number;
  /** New history entries. */
  entries: HistoryEntry[];
  frame: Frame;
  /** What you can do now: empty unless it's your turn. */
  legal_actions: DecodedAction[];
  finished: boolean;
  winner: number | null;
}

/** To the host: a bot is to move. `state` is the bot's own view. */
export interface ThinkMessage {
  type: "think";
  step: number;
  state: number[];
  /** Legal action indices. */
  legal: number[];
  /** Legal offers, as indices into the offer catalog. */
  offers: number[];
}

export interface RoomPlayer {
  name: string;
  host: boolean;
  connected: boolean;
  /** Away, with a bot playing for them. */
  standIn: boolean;
}

export interface RoomInfo {
  code: string;
  phase: "lobby" | "playing" | "finished";
  /** In joining order. */
  players: RoomPlayer[];
  /** Your index in `players`. */
  you: number;
  /** Who sits where once a game has started: an index into `players`, or
   * null for a bot. */
  seats: Array<number | null> | null;
}

/** Why the room closed a connection, when reconnecting won't help. */
export const CLOSE = {
  badMessage: 4000,
  /** The same player connected from another tab. */
  replaced: 4001,
  full: 4002,
  started: 4003,
  notFound: 4004,
} as const;

/** Keep-alive, answered by the runtime without waking the room. */
export const PING = "ping";
export const PONG = "pong";
