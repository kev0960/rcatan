// Plays online games through the Worker, over WebSockets, as browsers would.

import { evictDurableObject, runDurableObjectAlarm, runInDurableObject } from "cloudflare:test";
import { exports } from "cloudflare:workers";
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
import { expect, it, vi } from "vitest";

const ORIGIN = "https://play.test";
const newToken = () => crypto.randomUUID().replaceAll("-", "");

async function createRoom(token: string): Promise<string> {
  const res = await exports.default.fetch(`${ORIGIN}/api/rooms`, {
    method: "POST",
    body: JSON.stringify({ token }),
  });
  expect(res.status).toBe(200);
  return ((await res.json()) as { code: string }).code;
}

/** One player's page. */
class Client {
  room: RoomInfo | null = null;
  view: GameView | null = null;
  step = 0;
  think: ThinkMessage | null = null;
  errors: string[] = [];
  closed: number | null = null;
  pongs = 0;
  private ws!: WebSocket;

  constructor(
    readonly code: string,
    readonly name: string,
    readonly token = newToken(),
  ) {}

  async join(): Promise<this> {
    const res = await exports.default.fetch(`${ORIGIN}/api/rooms/${this.code}`, {
      headers: { Upgrade: "websocket" },
    });
    this.ws = res.webSocket!;
    this.closed = null;
    this.room = null;
    this.ws.addEventListener("message", (e) => this.receive(e.data as string));
    this.ws.addEventListener("close", (e) => {
      this.closed = e.code;
    });
    this.ws.accept();
    this.send({ type: "hello", token: this.token, name: this.name });
    await vi.waitFor(() => expect(this.room ?? this.closed).not.toBeNull());
    return this;
  }

  send(msg: ClientMessage): void {
    this.ws.send(JSON.stringify(msg));
  }

  raw(data: string): void {
    this.ws.send(data);
  }

  leave(): void {
    this.ws.close(1000);
  }

  private receive(data: string): void {
    if (data === PONG) {
      this.pongs++;
      return;
    }
    const msg = JSON.parse(data) as ServerMessage;
    if (msg.type === "room") this.room = msg.room;
    else if (msg.type === "error") this.errors.push(msg.message);
    else if (msg.type === "think") this.think = msg;
    else if (msg.type === "sync") [this.view, this.step] = [msg.view, msg.step];
    else {
      expect(msg.step).toBe(this.step + 1);
      this.step = msg.step;
      this.view = applyStep(this.view!, msg);
    }
  }
}

let seed = 5;
const rand = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
const pick = <T>(items: T[]): T => items[rand(items.length)];

/** Plays random legal moves, the bots' through the host, until `done`. */
async function play(clients: Client[], done: () => boolean): Promise<void> {
  const host = clients[0];
  while (!done()) {
    const { step } = host;
    const mover = clients.find((c) => c.view!.is_human_turn);
    if (mover) {
      mover.send({ type: "act", step, action: pick(mover.view!.legal_actions).index });
    } else {
      await vi.waitFor(() => expect(host.think?.step).toBe(step), { interval: 1 });
      host.send({ type: "bot_act", step, action: pick(host.think!.legal) });
    }
    await vi.waitFor(
      () => {
        for (const c of clients) expect(c.step).toBe(step + 1);
      },
      { interval: 1 },
    );
  }
}

async function startGame(names: string[]): Promise<Client[]> {
  const token = newToken();
  const code = await createRoom(token);
  const clients: Client[] = [];
  for (const [i, name] of names.entries()) {
    clients.push(await new Client(code, name, i === 0 ? token : undefined).join());
  }
  clients[0].send({ type: "start" });
  await vi.waitFor(() => {
    for (const c of clients) expect(c.view).not.toBeNull();
  });
  return clients;
}

const stub = (c: Client) => exports.Room.getByName(c.code);

it("plays a whole game with two humans and two bots, hibernating on the way", async () => {
  const clients = await startGame(["Ann", "Bo"]);
  const [ann, bo] = clients;
  expect(ann.room!.seats!.filter((s) => s === null)).toHaveLength(2);
  expect(ann.view!.human_seat).toBe(ann.room!.seats!.indexOf(0));
  expect(bo.view!.human_seat).toBe(ann.room!.seats!.indexOf(1));

  for (const until of [7, 60, 200]) {
    await play(clients, () => ann.step >= until);
    await evictDurableObject(stub(ann));
  }
  await play(clients, () => ann.view!.finished);

  await vi.waitFor(() => expect(ann.room!.phase).toBe("finished"));
  expect(ann.view!.winner).toBe(bo.view!.winner);
  // The ids of other players' rolls are masked, so compare what's shown.
  const shown = (c: Client) => c.view!.history!.map((e) => [e.seat, e.action.label]);
  expect(shown(ann)).toEqual(shown(bo));
  expect([...ann.errors, ...bo.errors]).toEqual([]);

  // A finished game survives too, and can be followed by another.
  await evictDurableObject(stub(ann));
  const again = await new Client(bo.code, "Bo", bo.token).join();
  await vi.waitFor(() => expect(again.view?.finished).toBe(true));
  expect(again.view!.state).toEqual(ann.view!.state);
  const firstGame = ann.view!.game_id;
  ann.send({ type: "lobby" });
  await vi.waitFor(() => expect(again.room!.phase).toBe("lobby"));
  ann.send({ type: "start" });
  await vi.waitFor(() => expect(again.view!.game_id).not.toBe(firstGame));
  expect(again.step).toBe(0);
}, 60_000);

it("refuses moves that aren't the sender's to make", async () => {
  const clients = await startGame(["Ann", "Bo"]);
  const [ann, bo] = clients;
  const errorOf = async (c: Client, msg: ClientMessage) => {
    const n = c.errors.length;
    c.send(msg);
    await vi.waitFor(() => expect(c.errors).toHaveLength(n + 1));
    return c.errors[n];
  };

  await play(clients, () => bo.view!.is_human_turn);
  const { step } = bo;
  const action = bo.view!.legal_actions[0].index;
  expect(await errorOf(ann, { type: "act", step, action })).toMatch(/your turn/);
  ann.send({ type: "bot_act", step, action }); // ignored: the next error is its own
  expect(await errorOf(bo, { type: "act", step, action: 627 })).toMatch(/legal/);
  expect(await errorOf(bo, { type: "act", step, action: -1 })).toMatch(/legal/);

  await play(clients, () => ann.think?.step === ann.step);
  const bot = { step: ann.step, action: ann.think!.legal[0] };
  expect(await errorOf(bo, { type: "bot_act", ...bot })).toMatch(/host/);
  expect(await errorOf(bo, { type: "act", ...bot })).toMatch(/your turn/);
  expect(await errorOf(bo, { type: "start" })).toMatch(/host/);
  // A repeated move acts once.
  ann.send({ type: "bot_act", ...bot });
  ann.send({ type: "bot_act", ...bot });
  await vi.waitFor(() => expect(bo.step).toBe(bot.step + 1));
  await play(clients, () => ann.step >= bot.step + 3);
  expect(bo.think).toBeNull();
}, 20_000);

it("waits for the host's bots, and lets players reload", async () => {
  const clients = await startGame(["Ann", "Bo"]);
  const [ann, bo] = clients;
  await play(clients, () => ann.think?.step === ann.step);
  const { step, view } = bo;

  ann.leave();
  await vi.waitFor(() => expect(bo.room!.players[0].connected).toBe(false));
  const ann2 = await new Client(ann.code, "Ann", ann.token).join();
  await vi.waitFor(() => expect(ann2.think?.step).toBe(step));
  expect(ann2.view!.human_seat).toBe(ann.view!.human_seat);

  // From a second tab: the first is told, and the game goes on in the new one.
  const bo2 = await new Client(bo.code, "Bo", bo.token).join();
  await vi.waitFor(() => expect(bo.closed).toBe(CLOSE.replaced));
  await vi.waitFor(() => expect(bo2.view).not.toBeNull());
  expect(bo2.view!.state).toEqual(view!.state);
  expect(bo2.room!.players.map((p) => p.connected)).toEqual([true, true]);
  await play([ann2, bo2], () => ann2.step >= step + 20);

  const late = await new Client(ann.code, "Cy").join();
  expect(late.closed).toBe(CLOSE.started);
}, 20_000);

it("lets a bot play for someone away, until they are back", async () => {
  const clients = await startGame(["Ann", "Bo"]);
  const [ann, bo] = clients;
  const errorOf = async (c: Client, msg: ClientMessage) => {
    c.errors = [];
    c.send(msg);
    await vi.waitFor(() => expect(c.errors).toHaveLength(1));
    return c.errors[0];
  };
  expect(await errorOf(ann, { type: "stand_in", player: 1 })).toMatch(/back/);
  expect(await errorOf(ann, { type: "stand_in", player: 7 })).toMatch(/nobody/);
  expect(await errorOf(bo, { type: "stand_in", player: 0 })).toMatch(/host/);

  await play(clients, () => bo.view!.is_human_turn);
  bo.leave();
  await vi.waitFor(() => expect(ann.room!.players[1].connected).toBe(false));
  ann.send({ type: "stand_in", player: 1 });
  await vi.waitFor(() => expect(ann.think?.step).toBe(ann.step));
  expect(ann.room!.players[1].standIn).toBe(true);
  await play([ann], () => ann.step >= 40);
  await evictDurableObject(stub(ann));
  await play([ann], () => ann.step >= 60);

  // Back in the middle of their turn, which the bot was about to play.
  const seat = bo.view!.human_seat;
  await play([ann], () => ann.view!.state.current_player === seat);
  await vi.waitFor(() => expect(ann.think?.step).toBe(ann.step));
  const bo2 = await new Client(bo.code, "Bo", bo.token).join();
  await vi.waitFor(() => expect(bo2.view?.is_human_turn).toBe(true));
  expect(ann.room!.players[1]).toMatchObject({ connected: true, standIn: false });
  const { step } = ann;
  ann.send({ type: "bot_act", step, action: ann.think!.legal[0] });
  await play([ann, bo2], () => ann.step >= step + 20);
  expect(bo2.view!.human_seat).toBe(seat);
}, 20_000);

it("fills the lobby, and frees the place of whoever leaves", async () => {
  const token = newToken();
  const code = await createRoom(token);
  // A place is kept for the host, who isn't here yet.
  const guests: Client[] = [];
  for (const name of ["Bo", "Cy", "Di"]) guests.push(await new Client(code, name).join());
  expect((await new Client(code, "Ed").join()).closed).toBe(CLOSE.full);
  const host = await new Client(code, `  ${"x".repeat(50)}`, token).join();
  expect(host.room!.players).toHaveLength(4);
  expect(host.room!.players[3]).toEqual({
    name: "x".repeat(20),
    host: true,
    connected: true,
    standIn: false,
  });

  guests[0].leave();
  await vi.waitFor(() => expect(host.room!.players).toHaveLength(3));
  host.send({ type: "start" });
  await vi.waitFor(() => expect(host.room!.phase).toBe("playing"));
  expect([...host.room!.seats!].sort()).toEqual([0, 1, 2, null]);
});

it("frees the places of guests who vanished without a close event", async () => {
  const token = newToken();
  const code = await createRoom(token);
  const host = await new Client(code, "Ann", token).join();
  for (const name of ["Bo", "Cy", "Di"]) await new Client(code, name).join();
  // As a deployment does.
  await evictDurableObject(stub(host), { webSockets: "close" });
  await host.join();
  const ed = await new Client(code, "Ed").join();
  expect(ed.room!.players.map((p) => p.name)).toEqual(["Ann", "Ed"]);

  // One connection is one player.
  ed.send({ type: "hello", token: newToken(), name: "Flo" });
  await vi.waitFor(() => expect(ed.closed).toBe(CLOSE.badMessage));
  await vi.waitFor(() => expect(host.room!.players).toHaveLength(1));
});

it("goes on, and can finish, after a player couldn't be reached", async () => {
  const clients = await startGame(["Ann", "Bo"]);
  const [ann, bo] = clients;
  // Someone else's turn, so that there is a step to tell Bo about.
  await play(clients, () => !bo.view!.is_human_turn);
  const { send } = WebSocket.prototype;
  const broken = vi.spyOn(WebSocket.prototype, "send").mockImplementation(function (
    this: WebSocket,
    data: Parameters<typeof send>[0],
  ) {
    const to = (this.deserializeAttachment() as { token?: string } | null)?.token;
    if (to === bo.token) throw new Error("broken");
    send.call(this, data);
  });
  try {
    await play(clients.slice(0, 1), () => ann.view!.finished || !ann.view);
  } catch {
    // Bo's turn: nobody can take it until they are back.
  } finally {
    broken.mockRestore();
  }
  const { step } = ann;
  await vi.waitFor(() => expect(ann.room!.players[1].connected).toBe(false));
  const again = await new Client(bo.code, "Bo", bo.token).join();
  await vi.waitFor(() => expect(again.step).toBe(step));
  await play([ann, again], () => ann.view!.finished);
  await vi.waitFor(() => expect(again.room!.phase).toBe("finished"));
}, 60_000);

it("turns away bad requests", async () => {
  const missing = await new Client("ABCDEF", "Ann").join();
  expect(missing.closed).toBe(CLOSE.notFound);
  await runInDurableObject(stub(missing), (_, state) => {
    expect([...state.storage.kv.list()]).toEqual([]);
  });

  const post = (body: string) =>
    exports.default.fetch(`${ORIGIN}/api/rooms`, { method: "POST", body });
  expect((await post("nonsense")).status).toBe(400);
  expect((await post(JSON.stringify({ token: "short" }))).status).toBe(400);
  const plain = await exports.default.fetch(`${ORIGIN}/api/rooms/ABCDEF`);
  expect(plain.status).toBe(426);

  const token = newToken();
  const ann = await new Client(await createRoom(token), "Ann", token).join();
  ann.raw(PING);
  await vi.waitFor(() => expect(ann.pongs).toBe(1));
  ann.raw('{"type":"act","step":"0"}');
  await vi.waitFor(() => expect(ann.closed).toBe(CLOSE.badMessage));
});

it("deletes a room once nobody has been there for a while", async () => {
  const [ann] = await startGame(["Ann"]);
  await runDurableObjectAlarm(stub(ann));
  expect((await new Client(ann.code, "Ann", ann.token).join()).closed).toBeNull();

  await evictDurableObject(stub(ann), { webSockets: "close" });
  await new Promise((r) => setTimeout(r, 50));
  await runInDurableObject(stub(ann), () => undefined);
  expect(await runDurableObjectAlarm(stub(ann))).toBe(true);
  expect((await new Client(ann.code, "Ann", ann.token).join()).closed).toBe(CLOSE.notFound);
});
