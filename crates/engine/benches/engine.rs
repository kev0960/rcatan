//! Engine benchmarks (Criterion). From the repo root:
//!
//!     cargo bench -p rcatan
//!     cargo bench -p rcatan -- --save-baseline before   # then, after a change:
//!     cargo bench -p rcatan -- --baseline before        # compare against it
//!     cargo bench -p rcatan -- encode                   # only the encoding
//!
//! Reports land in target/criterion/report/index.html.

use std::hint::black_box;

use criterion::BenchmarkId;
use criterion::Criterion;
use criterion::Throughput;
use criterion::criterion_group;
use criterion::criterion_main;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;
use rcatan::Engine;
use rcatan::STATE_VEC_LEN;
use rcatan::encode_state;

/// Games played side by side, like a (small) training batch.
const BATCH: usize = 4;
/// The batch recent training runs use, for the encoding.
const ENCODE_BATCH: usize = 128;

/// Plays `steps` random legal moves in `batch` fresh games. Same seeds every
/// time, so every run does exactly the same work.
fn play(batch: usize, steps: usize) -> Engine {
    let mut engine = Engine::new(batch, 0);
    let mut rng = ChaCha8Rng::seed_from_u64(0);
    for _ in 0..steps {
        let actions = engine
            .get_actions()
            .into_iter()
            .map(|legal| *legal.choose(&mut rng).expect("a legal action"))
            .collect();
        black_box(engine.run_actions(actions));
    }
    engine
}

/// Whole engine (rules, action lists, card estimates), from the first move
/// to `steps` moves in. If the cost per step is constant, time grows linearly
/// with `steps`; faster than linear means later steps are more expensive.
fn random_play(c: &mut Criterion) {
    let mut group = c.benchmark_group("random_play");
    // Long games can take a while per iteration.
    group.sample_size(10);
    for steps in [100, 300, 1000] {
        group.bench_with_input(
            BenchmarkId::from_parameter(steps),
            &steps,
            |b, &steps| b.iter(|| play(BATCH, steps)),
        );
    }
    group.finish();
}

/// What the Python bindings ask of the engine before every decision, for a
/// batch of mid-game positions. `state` and `encode_state` together are the
/// Rust half of `Engine.state()`. `python -m bench.encoding` times the same
/// calls from Python, with the copies into arrays and tensors.
fn encode(c: &mut Criterion) {
    let engine = play(ENCODE_BATCH, 300);
    let mut group = c.benchmark_group("encode");
    group.throughput(Throughput::Elements(ENCODE_BATCH as u64));
    group.bench_function("state", |b| b.iter(|| engine.state()));
    let states = engine.state();
    group.bench_function("encode_state", |b| {
        b.iter(|| {
            let mut all = vec![0.0; ENCODE_BATCH * STATE_VEC_LEN];
            for (state, out) in
                states.iter().zip(all.chunks_exact_mut(STATE_VEC_LEN))
            {
                encode_state(state, out);
            }
            all
        })
    });
    group.bench_function("legal_actions", |b| {
        b.iter(|| engine.get_actions_with_direct_offers())
    });
    group.finish();
}

criterion_group!(benches, random_play, encode);
criterion_main!(benches);
