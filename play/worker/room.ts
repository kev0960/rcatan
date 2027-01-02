// One online game: who is in it, whose turn it is, and what has been played.
// The protocol is packages/game/src/online/protocol.ts.
//
// Only the seed and the actions are stored. Both fix the game completely, so
// after a hibernation it is played again from the start, which takes a few
// milliseconds.

import { DurableObject } from "cloudflare:workers";
import { Game, initSync } from "@rcatan/engine-wasm";
import engineWasm from "@rcatan/engine-wasm/engine.wasm";
import { maskIndices, positionOf, Table } from "@rcatan/game/local";
import {
  CLOSE,
  MAX_NAME_LENGTH,
  MAX_PLAYERS,
  PING,
  PONG,
  seatView,
  TableStep,
  TOKEN_PATTERN,
  type ClientMessage,
  type RoomInfo,
  type ServerMessage,
} from "@rcatan/game/online";

initSync({ module: engineWasm });

/** An empty room is deleted after this long. */
const KEEP_MS = 24 * 60 * 60 * 1000;
/** Every real message is far shorter. */
const MAX_MESSAGE_LENGTH = 1000;

interface Player {
  token: string;
  name: string;
}

interface RoomState {
  code: string;
  phase: RoomInfo["phase"];
  /** The host's token: whoever made the room, and runs the bots. */
  host: string;
  players: Player[];
  /** Index into `players` by seat, null for a bot. Null in the lobby. */
  seats: Array<number | null> | null;
  /** Players (indices) a bot is playing for until they come back. */
  standIns: number[];
  /** Games dealt so far, so that each has its own id. */
  games: number;
  seed: number;
}

/** Kept with each socket, across hibernation, once it has said hello. */
interface Attachment {
  token: string;
}

const randomU32 = () => crypto.getRandomValues(new Uint32Array(1))[0];

function shuffled<T>(items: T[]): T[] {
  const out = [...items];
  for (let i = out.length - 1; i > 0; i--) {
    const j = randomU32() % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

const tokenOf = (ws: WebSocket) =>
  (ws.deserializeAttachment() as Attachment | null)?.token;

/** One broken connection mustn't keep a step from everyone else. Its player
 * reconnects, and is then sent the whole game. */
function send(ws: WebSocket, msg: ServerMessage): void {
  try {
    ws.send(JSON.stringify(msg));
  } catch {
    ws.close(1011, "sending failed");
  }
}

/** A mistake by the client, told to it. */
class Refused extends Error {}

function parseMessage(data: unknown): ClientMessage | null {
  if (typeof data !== "string" || data.length > MAX_MESSAGE_LENGTH) return null;
  let msg: Record<string, unknown> | null;
  try {
    msg = JSON.parse(data);
  } catch {
    return null;
  }
  switch (msg?.type) {
    case "hello": {
      const { token, name } = msg;
      if (typeof token !== "string" || !TOKEN_PATTERN.test(token)) return null;
      if (typeof name !== "string") return null;
      return { type: "hello", token, name: name.trim().slice(0, MAX_NAME_LENGTH) };
    }
    case "start":
    case "lobby":
      return { type: msg.type };
    case "stand_in": {
      const { player } = msg;
      if (!Number.isInteger(player)) return null;
      return { type: "stand_in", player: player as number };
    }
    case "act":
    case "bot_act": {
      const { step, action } = msg;
      if (!Number.isInteger(step) || !Number.isInteger(action)) return null;
      return { type: msg.type, step: step as number, action: action as number };
    }
    default:
      return null;
  }
}

export class Room extends DurableObject<Env> {
  private room: RoomState | null;
  // The game being played, rebuilt when first needed.
  private game: { table: Table; engine: Game; steps: number } | null = null;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    this.room = ctx.storage.kv.get<RoomState>("room") ?? null;
    ctx.setWebSocketAutoResponse(new WebSocketRequestResponsePair(PING, PONG));
  }

  /** Returns false if the code is taken. */
  async create(code: string, host: string): Promise<boolean> {
    if (this.room) return false;
    this.ctx.storage.sql.exec(
      "CREATE TABLE actions (step INTEGER PRIMARY KEY, action INTEGER NOT NULL)",
    );
    this.save({
      code,
      phase: "lobby",
      host,
      players: [],
      seats: null,
      standIns: [],
      games: 0,
      seed: 0,
    });
    await this.keepAlive();
    return true;
  }

  async fetch(): Promise<Response> {
    const [client, server] = Object.values(new WebSocketPair());
    this.ctx.acceptWebSocket(server);
    // A browser can't read why an upgrade was refused, so accept and close.
    if (!this.room) server.close(CLOSE.notFound, "no such room");
    return new Response(null, { status: 101, webSocket: client });
  }

  async webSocketMessage(ws: WebSocket, data: string | ArrayBuffer): Promise<void> {
    // A closing socket can still deliver: a replaced tab mustn't move.
    if (ws.readyState !== WebSocket.OPEN) return;
    if (!this.room) {
      ws.close(CLOSE.notFound, "no such room");
      return;
    }
    const msg = parseMessage(data);
    if (!msg || (msg.type === "hello" && tokenOf(ws))) {
      ws.close(CLOSE.badMessage, "bad message");
      return;
    }
    try {
      this.handle(ws, this.room, msg);
      // From here too, not only when the last one leaves: a deployment drops
      // connections without a close event.
      if (msg.type === "hello") await this.keepAlive();
    } catch (e) {
      if (!(e instanceof Refused)) {
        console.error({ message: "room failed", room: this.room.code, error: String(e) });
        // Whatever state it was left in, the stored one is good.
        this.dropGame();
      }
      send(ws, {
        type: "error",
        message: e instanceof Refused ? e.message : "something went wrong in the room",
      });
    }
  }

  async webSocketClose(ws: WebSocket): Promise<void> {
    await this.left(ws);
  }

  async webSocketError(ws: WebSocket): Promise<void> {
    await this.left(ws);
  }

  async alarm(): Promise<void> {
    if (this.sockets().length > 0) {
      await this.keepAlive();
      return;
    }
    await this.ctx.storage.deleteAll();
    this.room = null;
    this.dropGame();
  }

  private async left(ws: WebSocket): Promise<void> {
    const { room } = this;
    const token = tokenOf(ws);
    if (!room || !token) return;
    const others = this.sockets().filter((s) => s !== ws);
    const stillHere = others.some((s) => tokenOf(s) === token);
    if (room.phase === "lobby" && token !== room.host && !stillHere) {
      this.save({ ...room, players: room.players.filter((p) => p.token !== token) });
    }
    this.sendRoom(others);
    if (others.length === 0) await this.keepAlive();
  }

  private async keepAlive(): Promise<void> {
    await this.ctx.storage.setAlarm(Date.now() + KEEP_MS);
  }

  private handle(ws: WebSocket, room: RoomState, msg: ClientMessage): void {
    if (msg.type === "hello") {
      this.hello(ws, room, msg);
      return;
    }
    const token = tokenOf(ws);
    if (!token) throw new Refused("say hello first");
    if (msg.type !== "act" && token !== room.host) {
      throw new Refused("only the host can do that");
    }
    switch (msg.type) {
      case "start":
        this.start(room);
        break;
      case "lobby":
        if (room.phase !== "finished") throw new Refused("the game isn't over");
        this.dropGame();
        this.save({
          ...room,
          phase: "lobby",
          seats: null,
          standIns: [],
          players: this.presentPlayers(room),
        });
        this.sendRoom();
        break;
      case "stand_in":
        this.standIn(room, msg.player);
        break;
      case "act":
      case "bot_act":
        this.act(room, token, msg);
        break;
    }
  }

  private hello(
    ws: WebSocket,
    room: RoomState,
    { token, name }: { token: string; name: string },
  ): void {
    const known = room.players.findIndex((p) => p.token === token);
    if (room.standIns.includes(known)) {
      this.save({ ...room, standIns: room.standIns.filter((i) => i !== known) });
    }
    if (known < 0) {
      if (room.phase !== "lobby") {
        ws.close(CLOSE.started, "the game has started");
        return;
      }
      // Whoever left without a close event gives up their place here.
      const present = this.presentPlayers(room);
      const players = room.players.filter((p) => p.token === room.host || present.includes(p));
      // The host's place is kept until they arrive.
      const hostHere = token === room.host || players.some((p) => p.token === room.host);
      if (players.length >= MAX_PLAYERS - (hostHere ? 0 : 1)) {
        ws.close(CLOSE.full, "the room is full");
        return;
      }
      this.save({ ...room, players: [...players, { token, name: name || "Player" }] });
    }
    for (const other of this.sockets()) {
      if (other !== ws && tokenOf(other) === token) {
        other.close(CLOSE.replaced, "connected from somewhere else");
      }
    }
    ws.serializeAttachment({ token } satisfies Attachment);
    this.sendRoom();
    this.sendGame(ws);
    if (token === room.host) this.askForBotMove();
  }

  private start(room: RoomState): void {
    if (room.phase !== "lobby") throw new Refused("the game has already started");
    const players = this.presentPlayers(room);
    const seats = Array.from({ length: 4 }, (_, i) => (i < players.length ? i : null));
    this.dropGame();
    this.ctx.storage.sql.exec("DELETE FROM actions");
    this.save({
      ...room,
      phase: "playing",
      players,
      seats: shuffled(seats),
      standIns: [],
      games: room.games + 1,
      seed: randomU32(),
    });
    this.sendRoom();
    for (const ws of this.sockets()) this.sendGame(ws);
    this.askForBotMove();
  }

  private standIn(room: RoomState, player: number): void {
    if (room.phase !== "playing" || !room.players[player]) {
      throw new Refused("there is nobody to stand in for");
    }
    if (this.presentPlayers(room).includes(room.players[player])) {
      throw new Refused("they are back");
    }
    if (room.standIns.includes(player)) return;
    this.save({ ...room, standIns: [...room.standIns, player] });
    this.sendRoom();
    this.askForBotMove();
  }

  /** The player who decides for a seat, or null if a bot does. */
  private playerAt(room: RoomState, seat: number): number | null {
    const player = room.seats?.[seat] ?? null;
    return player !== null && room.standIns.includes(player) ? null : player;
  }

  private act(
    room: RoomState,
    token: string,
    { type, step, action }: { type: "act" | "bot_act"; step: number; action: number },
  ): void {
    if (room.phase !== "playing" || !room.seats) throw new Refused("no game is running");
    const game = this.currentGame(room);
    // Late or repeated: the sender has been told of the steps since.
    if (step !== game.steps) return;
    const player = this.playerAt(room, game.table.currentPlayer);
    if (type === "bot_act") {
      // From the host, see `handle`. The player may be back since it was asked.
      if (player !== null) return;
    } else if (player === null || room.players[player].token !== token) {
      throw new Refused("it isn't your turn");
    }
    if (!game.table.isLegal(action)) throw new Refused("that move isn't legal now");

    const played = new TableStep(game.table, action);
    game.steps += 1;
    const { finished } = game.table;
    // Stored together and before anyone is told, so that the room can't be
    // left in a game that is over.
    this.ctx.storage.transactionSync(() => {
      this.ctx.storage.sql.exec(
        "INSERT INTO actions (step, action) VALUES (?, ?)",
        step,
        action,
      );
      if (finished) this.save({ ...room, phase: "finished" });
    });
    for (const ws of this.sockets()) {
      const seat = this.seatOf(room, ws);
      if (seat !== null) send(ws, played.messageFor(seat, game.steps));
    }
    if (finished) this.sendRoom();
    else this.askForBotMove();
  }

  /** If a bot is to move, have the host's page pick its action. Without the
   * host the game waits; their next hello asks again. */
  private askForBotMove(): void {
    const { room } = this;
    if (room?.phase !== "playing" || !room.seats) return;
    const { table, steps } = this.currentGame(room);
    if (this.playerAt(room, table.currentPlayer) !== null) return;
    const host = this.sockets().find((ws) => tokenOf(ws) === room.host);
    if (!host) return;
    const { state, legal, offers } = positionOf(table.engine);
    send(host, {
      type: "think",
      step: steps,
      state: Array.from(state),
      legal,
      offers: maskIndices(offers),
    });
  }

  private currentGame(room: RoomState) {
    if (!this.game) {
      const engine = new Game(room.seed);
      // Kept first, so that `dropGame` frees it if the replay fails.
      const table = new Table(engine);
      this.game = { table, engine, steps: 0 };
      const rows = this.ctx.storage.sql
        .exec<{ action: number }>("SELECT action FROM actions ORDER BY step")
        .toArray();
      for (const { action } of rows) table.step(action);
      this.game.steps = rows.length;
    }
    return this.game;
  }

  private dropGame(): void {
    this.game?.engine.free();
    this.game = null;
  }

  private save(room: RoomState): void {
    this.ctx.storage.kv.put("room", room);
    this.room = room;
  }

  /** Open connections of players who have said hello. */
  private sockets(): WebSocket[] {
    return this.ctx
      .getWebSockets()
      .filter((ws) => ws.readyState === WebSocket.OPEN && tokenOf(ws));
  }

  private presentPlayers(room: RoomState): Player[] {
    const here = new Set(this.sockets().map(tokenOf));
    return room.players.filter((p) => here.has(p.token));
  }

  private seatOf(room: RoomState, ws: WebSocket): number | null {
    const player = room.players.findIndex((p) => p.token === tokenOf(ws));
    const seat = room.seats?.indexOf(player) ?? -1;
    return player >= 0 && seat >= 0 ? seat : null;
  }

  private sendRoom(to = this.sockets()): void {
    const { room } = this;
    if (!room) return;
    const here = new Set(to.map(tokenOf));
    const info: Omit<RoomInfo, "you"> = {
      code: room.code,
      phase: room.phase,
      players: room.players.map((p, i) => ({
        name: p.name,
        host: p.token === room.host,
        connected: here.has(p.token),
        standIn: room.standIns.includes(i),
      })),
      seats: room.seats,
    };
    for (const ws of to) {
      const you = room.players.findIndex((p) => p.token === tokenOf(ws));
      if (you >= 0) send(ws, { type: "room", room: { ...info, you } });
    }
  }

  /** The whole game, if there is one, as the player behind `ws` sees it. */
  private sendGame(ws: WebSocket): void {
    const { room } = this;
    if (!room || room.phase === "lobby") return;
    const seat = this.seatOf(room, ws);
    if (seat === null) return;
    const { table, steps } = this.currentGame(room);
    send(ws, {
      type: "sync",
      step: steps,
      view: seatView(table, `${room.code}-${room.games}`, seat),
    });
  }
}
