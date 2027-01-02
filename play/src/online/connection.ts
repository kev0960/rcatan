// A player's side of an online room (packages/game/src/online/protocol.ts):
// keeps the connection up and the game's view current. On the host's page it
// also has the bots' moves picked when the room asks for them.

import { TRADE_OFFERS, type Position } from "@rcatan/game/local";
import {
  applyStep,
  CLOSE,
  PING,
  PONG,
  type ClientMessage,
  type GameView,
  type RoomInfo,
  type ServerMessage,
  type ThinkMessage,
} from "@rcatan/game/online";

const PING_EVERY_MS = 20_000;
const MAX_RETRY_MS = 10_000;
const BOT_RETRY_MS = 3_000;

const CLOSE_TEXT: Record<number, string> = {
  [CLOSE.badMessage]: "The room didn't understand this page. Reload it to get the latest version.",
  [CLOSE.replaced]: "You joined this game from another tab.",
  [CLOSE.full]: "This room is full.",
  [CLOSE.started]: "This game has already started without you.",
  [CLOSE.notFound]: "There is no such room. It may have been empty for too long.",
};

export interface RoomSnapshot {
  connected: boolean;
  /** Why the room won't have us, if so: there are no more attempts. */
  closed: string | null;
  room: RoomInfo | null;
  view: GameView | null;
  /** A move of ours is on its way. */
  busy: boolean;
  error: string | null;
}

export class RoomConnection {
  /** Picks a bot's move. Only the host is asked. */
  decide: (position: Position) => Promise<number> = () =>
    Promise.reject(new Error("no bot is loaded"));

  private readonly url: string;
  private readonly hello: ClientMessage;
  private snapshot: RoomSnapshot = {
    connected: false,
    closed: null,
    room: null,
    view: null,
    busy: false,
    error: null,
  };
  private readonly listeners = new Set<() => void>();
  private ws: WebSocket | null = null;
  // Actions played in the current game.
  private step = 0;
  // The step at which the last of our moves on their way will have been played.
  private busyUntil = 0;
  private retries = 0;
  private retryTimer: number | undefined;
  private botTimer: number | undefined;
  private pingTimer: number | undefined;
  private awaitingPong = false;

  constructor(code: string, token: string, name: string) {
    const url = new URL(`api/rooms/${code}`, document.baseURI);
    url.protocol = url.protocol.replace("http", "ws");
    url.hash = "";
    this.url = url.href;
    this.hello = { type: "hello", token, name };
  }

  // For useSyncExternalStore.
  readonly getSnapshot = (): RoomSnapshot => this.snapshot;
  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => this.listeners.delete(listener);
  };

  /** Connects, and stays connected until `close`. */
  open(): void {
    document.addEventListener("visibilitychange", this.onVisible);
    this.connect();
  }

  close(): void {
    document.removeEventListener("visibilitychange", this.onVisible);
    clearTimeout(this.retryTimer);
    this.dropSocket();
  }

  start(): void {
    this.send({ type: "start" });
  }

  backToLobby(): void {
    this.send({ type: "lobby" });
  }

  /** Has a bot play for a player who is away. */
  standIn(player: number): void {
    this.send({ type: "stand_in", player });
  }

  /** Plays these actions one after the other. */
  act(...actions: number[]): void {
    if (this.snapshot.busy || !this.snapshot.connected) return;
    this.busyUntil = this.step + actions.length;
    this.update({ busy: true, error: null });
    actions.forEach((action, i) => this.send({ type: "act", step: this.step + i, action }));
  }

  private update(change: Partial<RoomSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...change };
    for (const listener of this.listeners) listener();
  }

  private send(msg: ClientMessage): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(msg));
  }

  private connect(): void {
    clearTimeout(this.retryTimer);
    this.dropSocket();
    const ws = new WebSocket(this.url);
    this.ws = ws;
    ws.onopen = () => this.send(this.hello);
    ws.onmessage = (e: MessageEvent<string>) => {
      this.awaitingPong = false;
      if (e.data !== PONG) this.receive(JSON.parse(e.data) as ServerMessage);
    };
    ws.onclose = (e) => {
      if (e.code in CLOSE_TEXT) {
        this.dropSocket();
        this.update({ closed: CLOSE_TEXT[e.code] });
      } else {
        this.reconnect();
      }
    };
    this.awaitingPong = false;
    this.pingTimer = window.setInterval(this.ping, PING_EVERY_MS);
  }

  /** Forgets the socket without waiting for it: a dead connection can take
   * minutes to report that it has closed. */
  private dropSocket(): void {
    clearInterval(this.pingTimer);
    clearTimeout(this.botTimer);
    const { ws } = this;
    this.ws = null;
    if (ws) {
      ws.onopen = ws.onmessage = ws.onclose = null;
      ws.close();
    }
    if (this.snapshot.connected) this.update({ connected: false, busy: false });
  }

  private reconnect(): void {
    this.dropSocket();
    const delay = Math.min(500 * 2 ** this.retries++, MAX_RETRY_MS);
    this.retryTimer = window.setTimeout(() => this.connect(), delay);
  }

  private readonly ping = (): void => {
    if (this.awaitingPong) {
      this.reconnect();
      return;
    }
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    this.awaitingPong = true;
    this.ws.send(PING);
  };

  /** Phones cut connections in the background: don't wait out the delay. */
  private readonly onVisible = (): void => {
    if (!document.hidden && !this.ws && !this.snapshot.closed) this.connect();
  };

  private receive(msg: ServerMessage): void {
    switch (msg.type) {
      case "room":
        this.retries = 0;
        this.update({
          connected: true,
          room: msg.room,
          ...(msg.room.phase === "lobby" ? { view: null, busy: false } : {}),
        });
        break;
      case "sync":
        this.step = msg.step;
        this.update({ view: msg.view, busy: false, error: null });
        break;
      case "step":
        if (!this.snapshot.view || msg.step !== this.step + 1) {
          // Steps come in order, so this shouldn't happen. Start afresh.
          this.reconnect();
          break;
        }
        this.step = msg.step;
        this.update({
          view: applyStep(this.snapshot.view, msg),
          busy: this.snapshot.busy && this.step < this.busyUntil,
        });
        break;
      case "think":
        void this.think(msg, false);
        break;
      case "error":
        this.update({ error: msg.message, busy: false });
        break;
    }
  }

  private async think(msg: ThinkMessage, retrying: boolean): Promise<void> {
    const offers = new Uint8Array(TRADE_OFFERS.length);
    for (const i of msg.offers) offers[i] = 1;
    const { ws } = this;
    try {
      const action = await this.decide({
        state: Float32Array.from(msg.state),
        legal: msg.legal,
        offers,
      });
      // After a reconnection the room has asked again.
      if (this.ws !== ws) return;
      this.send({ type: "bot_act", step: msg.step, action });
      if (retrying) this.update({ error: null });
    } catch (e) {
      if (this.ws !== ws) return;
      const reason = e instanceof Error ? e.message : String(e);
      this.update({ error: `the bot couldn't move (${reason}); trying again…` });
      this.botTimer = window.setTimeout(() => void this.think(msg, true), BOT_RETRY_MS);
    }
  }
}

// Each room's token is kept so that a reload, or coming back later, finds the
// same seat.
const tokenKey = (code: string) => `rcatan.room.${code}`;
const NAME_KEY = "rcatan.name";

export const savedName = (): string => localStorage.getItem(NAME_KEY) ?? "";
export const saveName = (name: string): void => localStorage.setItem(NAME_KEY, name);
export const savedToken = (code: string): string | null =>
  localStorage.getItem(tokenKey(code));

export function newToken(): string {
  const bytes = crypto.getRandomValues(new Uint8Array(16));
  return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
}

export function tokenFor(code: string): string {
  const token = savedToken(code) ?? newToken();
  localStorage.setItem(tokenKey(code), token);
  return token;
}

/** Makes a room with this browser as its host, and returns its code. */
export async function createRoom(): Promise<string> {
  const token = newToken();
  const res = await fetch(new URL("api/rooms", document.baseURI), {
    method: "POST",
    headers: { "content-type": "application/json" },
    body: JSON.stringify({ token }),
  });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`);
  const { code } = (await res.json()) as { code: string };
  localStorage.setItem(tokenKey(code), token);
  return code;
}
