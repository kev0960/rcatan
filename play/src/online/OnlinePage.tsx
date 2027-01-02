// Games with friends: make or join a room, wait in its lobby, play.

import { useEffect, useState, useSyncExternalStore, type FormEvent, type ReactNode } from "react";
import { GameScreen } from "@rcatan/game";
import {
  CODE_LENGTH,
  CODE_PATTERN,
  MAX_NAME_LENGTH,
  MAX_PLAYERS,
  type RoomInfo,
} from "@rcatan/game/online";
import { decide } from "../driver";
import {
  createRoom,
  RoomConnection,
  savedName,
  savedToken,
  saveName,
  tokenFor,
} from "./connection";

export const ONLINE_HASH = "#online";
const roomHash = (code: string) => `#room=${code}`;

/** The room a link points to, null for the page without one, or undefined
 * when the hash isn't about online games. */
export function roomFromHash(hash: string): string | null | undefined {
  if (hash === ONLINE_HASH) return null;
  const code = /^#room=(.+)$/.exec(hash)?.[1].toUpperCase();
  return code === undefined ? undefined : CODE_PATTERN.test(code) ? code : null;
}

const goTo = (hash: string) => {
  location.hash = hash;
};

export interface OnlinePageProps {
  code: string | null;
  /** The bot for rooms this browser hosts, or null if none could be loaded. */
  modelUrl: string | null;
  modelSelect: ReactNode;
}

export function OnlinePage({ code, ...bot }: OnlinePageProps) {
  // Whoever has been in this room goes straight back in.
  const [joined, setJoined] = useState<string | null>(null);
  const inside =
    code !== null && (joined === code || (savedToken(code) !== null && savedName() !== ""));
  return inside ? (
    <RoomPage key={code} code={code} {...bot} />
  ) : (
    <EntryPage key={code} code={code} onEnter={setJoined} />
  );
}

/** Name and room code. */
function EntryPage({
  code: linked,
  onEnter,
}: {
  code: string | null;
  onEnter: (code: string) => void;
}) {
  const [name, setName] = useState(savedName);
  const [code, setCode] = useState(linked ?? "");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const named = name.trim() !== "";

  function enter(room: string) {
    saveName(name.trim());
    onEnter(room);
    goTo(roomHash(room));
  }

  async function create() {
    setBusy(true);
    setError(null);
    try {
      enter(await createRoom());
    } catch (e) {
      setError(`Couldn't create a room (${e instanceof Error ? e.message : e}).`);
      setBusy(false);
    }
  }

  function join(e: FormEvent) {
    e.preventDefault();
    if (named && CODE_PATTERN.test(code)) enter(code);
  }

  return (
    <form className="notice online" onSubmit={join}>
      <h2>Play with friends</h2>
      <label>
        Your name
        <input
          value={name}
          maxLength={MAX_NAME_LENGTH}
          autoFocus
          onChange={(e) => setName(e.target.value)}
        />
      </label>
      <label>
        Room code
        <input
          className="room-code"
          value={code}
          maxLength={CODE_LENGTH}
          placeholder="ABC234"
          autoComplete="off"
          onChange={(e) => setCode(e.target.value.toUpperCase())}
        />
      </label>
      {error && <p className="online-error">{error}</p>}
      <div className="online-buttons">
        <button disabled={busy || !named || !CODE_PATTERN.test(code)}>Join room</button>
        {!linked && (
          <button type="button" disabled={busy || !named} onClick={create}>
            Create a room
          </button>
        )}
        <button type="button" onClick={() => goTo("")}>
          Play alone
        </button>
      </div>
    </form>
  );
}

function RoomPage({
  code,
  modelUrl,
  modelSelect,
}: {
  code: string;
  modelUrl: string | null;
  modelSelect: ReactNode;
}) {
  const [conn] = useState(() => new RoomConnection(code, tokenFor(code), savedName()));
  const { connected, closed, room, view, busy, error } = useSyncExternalStore(
    conn.subscribe,
    conn.getSnapshot,
  );
  useEffect(() => {
    conn.open();
    return () => conn.close();
  }, [conn]);
  useEffect(() => {
    if (modelUrl) conn.decide = (position) => decide(modelUrl, position);
  }, [conn, modelUrl]);

  const leave = <button onClick={() => goTo("")}>Leave room</button>;
  if (closed) {
    return (
      <div className="notice online">
        <p>{closed}</p>
        <div className="online-buttons">
          <button onClick={() => goTo(ONLINE_HASH)}>Play with friends</button>
          {leave}
        </div>
      </div>
    );
  }
  // The game follows right behind the room it is in.
  if (!room || (room.phase !== "lobby" && !view)) {
    return <div className="notice online">Connecting to room {code}…</div>;
  }

  const isHost = room.players[room.you].host;
  const warning = connected ? error : "connection lost; reconnecting…";
  if (!view || !room.seats) {
    return (
      <Lobby
        room={room}
        error={warning}
        onStart={() => conn.start()}
        hasBot={modelUrl !== null}
        modelSelect={isHost && modelSelect}
        leave={leave}
      />
    );
  }

  const initiate = view.legal_actions.find((a) => a.kind === "initiate_trade");
  return (
    <GameScreen
      view={view}
      error={warning}
      busy={busy || !connected}
      onAct={(action) => conn.act(action)}
      onOffer={(offer) => initiate && conn.act(initiate.index, offer)}
      names={seatNames(room)}
      waitingText={
        <Waiting
          room={room}
          seat={view.state.current_player}
          onStandIn={modelUrl === null ? undefined : (player) => conn.standIn(player)}
        />
      }
      controls={
        <>
          <span className="room-tag">Room {code}</span>
          {isHost && modelSelect}
          {leave}
        </>
      }
      afterGame={
        isHost ? (
          <button onClick={() => conn.backToLobby()}>Play again</button>
        ) : (
          "The host can start another game"
        )
      }
    />
  );
}

function seatNames(room: RoomInfo): string[] {
  return room.seats!.map((i) => {
    if (i === null) return "Bot";
    const { name, connected, standIn } = room.players[i];
    return connected ? name : `${name} (${standIn ? "bot" : "away"})`;
  });
}

/** Who the game is waiting for. If they are away, the host can go on without
 * them. */
function Waiting({
  room,
  seat,
  onStandIn,
}: {
  room: RoomInfo;
  seat: number;
  /** Absent when this page has no bot. */
  onStandIn?: (player: number) => void;
}) {
  const i = room.seats![seat];
  const player = i === null ? null : room.players[i];
  if (i === null || player === null || player.standIn) {
    const host = room.players.find((p) => p.host);
    return host?.connected
      ? "Bot thinking…"
      : `The bots run on ${host?.name ?? "the host"}'s page: waiting for them to come back…`;
  }
  if (player.connected) return `Waiting for ${player.name}…`;
  return (
    <>
      Waiting for {player.name} to come back…
      {room.players[room.you].host && onStandIn && (
        <button className="stand-in" onClick={() => onStandIn(i)}>
          Let a bot play for them
        </button>
      )}
    </>
  );
}

function Lobby({
  room,
  error,
  onStart,
  hasBot,
  modelSelect,
  leave,
}: {
  room: RoomInfo;
  error: string | null;
  onStart: () => void;
  /** Whether this page could run bots. */
  hasBot: boolean;
  modelSelect: ReactNode;
  leave: ReactNode;
}) {
  const [copied, setCopied] = useState(false);
  const link = new URL(roomHash(room.code), location.href).href;
  const isHost = room.players[room.you].host;
  const bots = MAX_PLAYERS - room.players.filter((p) => p.connected).length;
  return (
    <div className="notice online">
      <h2>
        Room <span className="room-code">{room.code}</span>
      </h2>
      <label>
        Send this link to your friends
        <span className="share">
          <input readOnly value={link} onFocus={(e) => e.target.select()} />
          <button
            onClick={() => {
              // Without clipboard access the link is still there to copy.
              navigator.clipboard?.writeText(link).then(
                () => setCopied(true),
                () => undefined,
              );
            }}
          >
            {copied ? "Copied" : "Copy"}
          </button>
        </span>
      </label>
      <ul className="lobby-players">
        {Array.from({ length: MAX_PLAYERS }, (_, i) => {
          const p = room.players[i];
          if (!p) {
            return (
              <li key={i} className="empty">
                Bot, unless someone joins
              </li>
            );
          }
          return (
            <li key={i}>
              {p.name}
              {i === room.you && <span className="badge">you</span>}
              {p.host && <span className="badge">host</span>}
              {!p.connected && <span className="badge">away</span>}
            </li>
          );
        })}
      </ul>
      {error && <p className="online-error">{error}</p>}
      {isHost ? (
        <>
          {bots > 0 && modelSelect}
          <p className="online-hint">
            {bots === 0
              ? "Seats are drawn at random."
              : hasBot
                ? "The bots run in this tab, so keep it open until the game ends. Seats are drawn at random."
                : "The bot couldn't be loaded, so all four seats need a player."}
          </p>
        </>
      ) : (
        <p className="online-hint">Waiting for the host to start the game…</p>
      )}
      <div className="online-buttons">
        {isHost && (
          <button onClick={onStart} disabled={bots > 0 && !hasBot}>
            {bots > 0 ? `Start with ${bots} bot${bots === 1 ? "" : "s"}` : "Start"}
          </button>
        )}
        {leave}
      </div>
    </div>
  );
}
