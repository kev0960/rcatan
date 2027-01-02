// The page's side of a room, against a WebSocket the test plays the room on.

import { afterEach, beforeEach, expect, it, vi } from "vitest";
import {
  CLOSE,
  PING,
  PONG,
  type ClientMessage,
  type GameView,
  type RoomInfo,
  type ServerMessage,
  type StepMessage,
  type ThinkMessage,
} from "@rcatan/game/online";
import { RoomConnection } from "./connection";

class FakeSocket {
  static OPEN = 1;
  static all: FakeSocket[] = [];
  readyState = 0;
  sent: string[] = [];
  onopen: (() => void) | null = null;
  onmessage: ((e: { data: string }) => void) | null = null;
  onclose: ((e: { code: number }) => void) | null = null;
  constructor(readonly url: string) {
    FakeSocket.all.push(this);
  }
  send(data: string) {
    this.sent.push(data);
  }
  close() {
    this.readyState = 3;
  }
  open() {
    this.readyState = 1;
    this.onopen?.();
  }
  tell(msg: ServerMessage) {
    this.onmessage?.({ data: JSON.stringify(msg) });
  }
  /** What was sent, without the hello. */
  get moves(): ClientMessage[] {
    return this.sent
      .filter((d) => d !== PING)
      .map((d) => JSON.parse(d) as ClientMessage)
      .filter((m) => m.type !== "hello");
  }
}

const ROOM: RoomInfo = {
  code: "ABC234",
  phase: "playing",
  players: [{ name: "Ann", host: true, connected: true, standIn: false }],
  you: 0,
  seats: [0, null, null, null],
};
const VIEW = { game_id: "g", state: {}, history: [], legal_actions: [] } as unknown as GameView;
const step = (n: number): StepMessage => ({
  type: "step",
  step: n,
  entries: [],
  frame: { seq_end: n, state: {} as GameView["state"] },
  legal_actions: [],
  finished: false,
  winner: null,
});
const THINK: ThinkMessage = { type: "think", step: 3, state: [0], legal: [1], offers: [2] };

let conn: RoomConnection;
const socket = () => FakeSocket.all.at(-1)!;

function connect(): FakeSocket {
  socket().open();
  socket().tell({ type: "room", room: ROOM });
  socket().tell({ type: "sync", step: 3, view: VIEW });
  return socket();
}

beforeEach(() => {
  vi.useFakeTimers();
  FakeSocket.all = [];
  vi.stubGlobal("WebSocket", FakeSocket);
  vi.stubGlobal("window", globalThis);
  vi.stubGlobal("document", {
    baseURI: "https://play.test/catan/",
    hidden: false,
    addEventListener: () => undefined,
    removeEventListener: () => undefined,
  });
  conn = new RoomConnection("ABC234", "0".repeat(32), "Ann");
  conn.open();
});

afterEach(() => {
  conn.close();
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it("is busy until the last of its moves has been played", () => {
  const ws = connect();
  expect(ws.url).toBe("wss://play.test/catan/api/rooms/ABC234");
  conn.act(301, 302);
  conn.act(1); // ignored
  expect(ws.moves).toEqual([
    { type: "act", step: 3, action: 301 },
    { type: "act", step: 4, action: 302 },
  ]);
  ws.tell(step(4));
  expect(conn.getSnapshot().busy).toBe(true);
  ws.tell(step(5));
  expect(conn.getSnapshot().busy).toBe(false);

  conn.act(301, 302);
  ws.tell({ type: "error", message: "no" });
  expect(conn.getSnapshot()).toMatchObject({ busy: false, error: "no" });
});

it("retries a failed bot move, and then drops the warning", async () => {
  const ws = connect();
  conn.decide = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValue(1);
  ws.tell(THINK);
  await vi.advanceTimersByTimeAsync(0);
  expect(conn.getSnapshot().error).toContain("offline");
  expect(ws.moves).toEqual([]);
  await vi.advanceTimersByTimeAsync(3000);
  expect(ws.moves).toEqual([{ type: "bot_act", step: 3, action: 1 }]);
  expect(conn.getSnapshot().error).toBeNull();
});

it("doesn't answer for an earlier connection", async () => {
  const first = connect();
  conn.decide = vi.fn().mockRejectedValue(new Error("offline"));
  first.tell(THINK);
  await vi.advanceTimersByTimeAsync(0);
  first.onclose?.({ code: 1006 });
  expect(conn.getSnapshot().connected).toBe(false);
  await vi.advanceTimersByTimeAsync(10_000);
  expect(conn.decide).toHaveBeenCalledTimes(1);
  expect(FakeSocket.all).toHaveLength(2);
  connect();
  expect(conn.getSnapshot()).toMatchObject({ connected: true, error: null });
});

it("reconnects when pings go unanswered or a step is missing, not when turned away", async () => {
  const first = connect();
  await vi.advanceTimersByTimeAsync(20_000);
  expect(first.sent.at(-1)).toBe(PING);
  first.onmessage?.({ data: PONG });
  await vi.advanceTimersByTimeAsync(40_000);
  await vi.advanceTimersByTimeAsync(1000);
  expect(FakeSocket.all).toHaveLength(2);

  connect().tell(step(6));
  await vi.advanceTimersByTimeAsync(1000);
  expect(FakeSocket.all).toHaveLength(3);

  connect().onclose?.({ code: CLOSE.replaced });
  await vi.advanceTimersByTimeAsync(60_000);
  expect(FakeSocket.all).toHaveLength(3);
  expect(conn.getSnapshot().closed).toMatch(/another tab/);
});
