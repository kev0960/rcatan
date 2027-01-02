# play

Play against the trained bot in the browser, alone or online with friends.

Alone, there is no server: the engine runs as WebAssembly
(`crates/engine_wasm`), the bot as ONNX (onnxruntime-web), and the game logic
is the server's, ported to TypeScript (`packages/game/src/local`). The board,
animations and panels are shared with `web/` (`packages/game`).

## Online games

One player makes a room and sends the others its link; bots take the seats
nobody does. Each room is a Cloudflare Durable Object (`worker/room.ts`):

- The room runs the rules engine, not the bot. It deals the game, accepts a
  move only from the player whose turn it is, and sends everyone each step.
- The bots run in the host's tab, the player who made the room. When a bot is
  to move, the room sends the host that bot's state vector, and the host
  answers with an action. If the host is away the bots wait.
- If a player is away when it's their turn, the host can have a bot play for
  them. They get their seat back as soon as they return.
- It stores the seed and the actions played. After a hibernation the game is
  replayed from those, so an engine change that alters how a seed plays out
  breaks games in progress when it is deployed.
- A player's secret token is kept in their browser, so reloading or coming
  back later finds the same seat. A room is deleted a day after everyone left.

The messages are in `packages/game/src/online/protocol.ts`.

## Build

From the repo root:

```sh
pnpm install
pnpm -C packages/engine-wasm build      # the engine -> packages/engine-wasm/pkg

# Pick the runs to publish (the first is the default opponent):
cd python && uv run --group export python -m train.export_onnx <run> [<run>...]
cd ..                                    # -> play/public/models/

pnpm -C play build                       # -> play/.cloudflare/output/
```

`pnpm -C play dev` serves the site and the rooms with hot reload on port 5175,
`pnpm -C play preview` the build. `pnpm -C play test` plays online games
against the rooms in the Workers runtime.

`pnpm -C play run deploy` builds and deploys both to Cloudflare as the Worker
`rcatan-play`, at catan.jaebumstuff.com (`cloudflare.config.ts`). Sign in first
with `pnpm -C play exec cf auth login`; the domain has to be in that account.

For single-player games alone, any static file server will do, under any path:
the site is `play/.cloudflare/output/v1/workers/default/assets`. No special
headers are needed (onnxruntime runs single-threaded).

## Keeping it in step with the server

- The state vector, action indices and board snapshot come from the engine
  crate (`rcatan::encoding`, `rcatan::view`), shared with the Python bindings.
- `packages/game/src/local/session.ts` ports `python/server/session.py`.
  `pnpm -C packages/game test` replays games recorded from the Python session
  and fails on any difference in what the player would see.
- Every export is checked against PyTorch before it is written.

## Hidden cards

Playing alone, the bots' hands are in the browser's memory, so a player who
opens the developer tools can read them. In an online game the room sends each
player only what they may see (`packages/game/src/online/seatView.ts`). The
exception is the host, whose tab is sent the bots' hands to play them, and the
hand of a player a bot is standing in for.
