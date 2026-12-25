# Engine

The rules, action lists and state encoding, as a plain Rust library
(`rcatan`). Two thin crates expose it: `crates/engine_py` to Python (training
and the game server) and `crates/engine_wasm` to the browser (`play/`).

All commands run from the repository root unless they start with `cd`.

## Build

You need a recent stable Rust toolchain ([rustup](https://rustup.rs)). The
engine uses `slice::split_off_mut`, so 1.87 is the minimum; 1.93 is known to
work.

### The library

```sh
cargo build --release -p rcatan
```

Add `--features json` for `view::full_state_json`, the board snapshot the UI
renders. The Python and WebAssembly crates turn it on themselves.

To check a build without Python, play random games and print the time per step:

```sh
cargo run --release -p rcatan --example random_play -- 32 1500   # games, steps
```

### The Python extension (`catan_engine`)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.14. uv runs maturin, which
builds in release mode, and installs the result into `python/.venv`:

```sh
cd python
uv sync --inexact
```

Run it again after changing `crates/engine` or `crates/engine_py`: Python keeps
using the last installed build until then. Plain `uv sync` also builds it, but
removes packages missing from the lockfile, such as catanatron. `uv run`
rebuilds the extension on every launch; `uv run --no-sync` skips that.

### WebAssembly

Once, add the target and the `wasm-bindgen` CLI. Its version must match the one
pinned in `crates/engine_wasm/Cargo.toml` exactly:

```sh
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.127
```

Then build into `packages/engine-wasm/pkg`:

```sh
pnpm -C packages/engine-wasm build
```

## Commands

Running the tests.

```sh
cargo test -p rcatan
```

Running the benchmarks. `encode` covers what the Python bindings ask for before
every decision (building the state, encoding it, listing legal actions), and
`random_play` covers whole games. `python -m bench.encoding` times the same
calls from the Python side (see `python/README.md`).

```sh
cargo bench -p rcatan
cargo bench -p rcatan -- encode
```

Running the profiler. Build the bench first; the `Executable` line it prints
is the binary to record. The hash in the name changes whenever the code or the
dependencies change, so build again after an edit.

```sh
cargo bench -p rcatan --bench engine --no-run
#   Executable benches/engine.rs (target/release/deps/engine-<hash>)

samply record target/release/deps/engine-<hash> --bench --profile-time 10 random_play/1000
```
