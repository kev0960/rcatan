# play

Play against the trained bot in the browser, with no server: the engine runs
as WebAssembly (`crates/engine_wasm`), the bot as ONNX (onnxruntime-web), and
the game logic is the server's, ported to TypeScript
(`packages/game/src/local`). The board, animations and panels are shared with
`web/` (`packages/game`).

## Build

From the repo root:

```sh
pnpm install
pnpm -C packages/engine-wasm build      # the engine -> packages/engine-wasm/pkg

# Pick the runs to publish (the first is the default opponent):
cd python && uv run --group export python -m train.export_onnx <run> [<run>...]
cd ..                                    # -> play/public/models/

pnpm -C play build                       # -> play/dist/
```

`play/dist/` is the whole site. Serve it with any static file server, under
any path, for example `python -m http.server -d play/dist`. No special
headers are needed (onnxruntime runs single-threaded).

`pnpm -C play dev` serves it with hot reload on port 5175.

## Keeping it in step with the server

- The state vector, action indices and board snapshot come from the engine
  crate (`rcatan::encoding`, `rcatan::view`), shared with the Python bindings.
- `packages/game/src/local/session.ts` ports `python/server/session.py`.
  `pnpm -C packages/game test` replays games recorded from the Python session
  and fails on any difference in what the player would see.
- Every export is checked against PyTorch before it is written.

Opponents' hands are in the browser's memory, so a player who opens the
developer tools can read them.
