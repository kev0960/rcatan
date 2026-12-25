use numpy::IntoPyArray;
use numpy::PyArray1;
use numpy::PyArray2;
use numpy::PyArray3;
use numpy::ndarray::Array2;
use numpy::ndarray::Array3;
use pyo3::prelude::*;
use rcatan::Action;
use rcatan::Engine;
use rcatan::FullState;
use rcatan::NUM_ACTIONS;
use rcatan::OtherPlayerCardEstimates;
use rcatan::PlayerId;
use rcatan::ROAD_TO_NODES;
use rcatan::Resource;
use rcatan::STATE_VEC_LEN;
use rcatan::State;
use rcatan::TILE_TO_NODE;
use rcatan::TradeOffer;
use rcatan::action_to_index;
use rcatan::encode_state;
use rcatan::index_to_action;
use rcatan::port_at_node;

// Privileged features for the critic only: hidden information the actor must
// not see, so it can't be in `encode_state`. Training-time critics may use it
// (asymmetric actor-critic); the policy never does. Per other player, rotated
// so index 0 is the next player after current (the same order as the state's
// opponent features), 11 floats each:
//   [0, 5)   true resource counts / 10, clipped at 1, in Resource::ALL order
//            (compare the state's estimates at [2016, 2031))
//   [5, 10)  dev cards held, playable plus bought this turn, / 5, clipped, in
//            DevCard::ALL order (knight, VP, road building, year of plenty,
//            monopoly)
//   10       full VPs / 10, including hidden VP cards
const PRIVILEGED_VEC_LEN: usize = 33;

fn privileged_to_vec(state: &State) -> Vec<f32> {
    let current_idx = u8::from(state.current_player) as usize;
    let mut v = Vec::with_capacity(PRIVILEGED_VEC_LEN);
    for offset in 1..4 {
        let p_idx = (current_idx + offset) % 4;
        for &count in &state.player_cards[p_idx] {
            v.push((count as f32 / 10.0).min(1.0));
        }
        for card in 0..5 {
            let held = state.dev_cards[p_idx][card]
                + state.dev_cards_bought[p_idx][card];
            v.push((held as f32 / 5.0).min(1.0));
        }
        v.push(state.vps[p_idx] as f32 / 10.0);
    }
    debug_assert_eq!(v.len(), PRIVILEGED_VEC_LEN);
    v
}

fn to_array2<T>(rows: usize, cols: usize, flat: Vec<T>) -> PyResult<Array2<T>> {
    Array2::from_shape_vec((rows, cols), flat)
        .map_err(|err| pyo3::exceptions::PyValueError::new_err(err.to_string()))
}

#[pyclass(name = "Engine")]
struct PyEngine {
    inner: Engine,
    batch_size: usize,
}

impl PyEngine {
    /// Each game's state vector and current player, and with `privileged`
    /// the critic's privileged features (empty otherwise). Builds each
    /// game's `State` once.
    fn collect_state(
        &self,
        privileged: bool,
    ) -> PyResult<(Array2<f32>, Vec<u32>, Array2<f32>)> {
        let mut players = Vec::with_capacity(self.batch_size);
        let mut states = vec![0.0; self.batch_size * STATE_VEC_LEN];
        let mut extra = Vec::with_capacity(if privileged {
            self.batch_size * PRIVILEGED_VEC_LEN
        } else {
            0
        });

        // Write directly to the state vector without copying.
        for (state, out) in self
            .inner
            .state()
            .iter()
            .zip(states.chunks_exact_mut(STATE_VEC_LEN))
        {
            players.push(u8::from(state.current_player) as u32);
            if privileged {
                extra.extend(privileged_to_vec(state));
            }
            encode_state(state, out);
        }
        let extra_cols = if privileged { PRIVILEGED_VEC_LEN } else { 0 };
        Ok((
            to_array2(self.batch_size, STATE_VEC_LEN, states)?,
            players,
            to_array2(self.batch_size, extra_cols, extra)?,
        ))
    }
}

#[pymethods]
impl PyEngine {
    #[new]
    fn new(batch_size: usize, seed: u64) -> Self {
        Self {
            batch_size,
            inner: Engine::new(batch_size, seed),
        }
    }

    #[classattr]
    const NUM_ACTIONS: usize = NUM_ACTIONS;

    /// The two node ids at the ends of each road, as ndarray (72, 2) i64,
    /// indexed by road id. Fixed across games; it is the board graph's edge
    /// list for graph networks.
    #[staticmethod]
    fn road_endpoints<'py>(py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let flat: Vec<i64> = ROAD_TO_NODES
            .iter()
            .flat_map(|[a, b]| [u8::from(*a) as i64, u8::from(*b) as i64])
            .collect();
        Array2::from_shape_vec((72, 2), flat)
            .expect("72 roads with 2 endpoints each")
            .into_pyarray(py)
    }

    /// The six corner node ids of each tile, as ndarray (19, 6) i64, indexed
    /// by tile id (the same id as in MoveRobber actions). Fixed across games;
    /// graph actors use it to score a robber move from the tile's corners.
    #[staticmethod]
    fn tile_nodes<'py>(py: Python<'py>) -> Bound<'py, PyArray2<i64>> {
        let flat: Vec<i64> = TILE_TO_NODE
            .iter()
            .flat_map(|corners| corners.iter().map(|n| u8::from(*n) as i64))
            .collect();
        Array2::from_shape_vec((19, 6), flat)
            .expect("19 tiles with 6 corners each")
            .into_pyarray(py)
    }

    /// The port at each node, as ndarray (54,) i64: 0-4 for a 2:1 port in
    /// Resource::ALL order (brick, lumber, ore, grain, wool), 5 for 3:1, -1
    /// for none. Fixed across games (the engine's ports don't move).
    #[staticmethod]
    fn node_ports<'py>(py: Python<'py>) -> Bound<'py, PyArray1<i64>> {
        let ports: Vec<i64> = (0..54u8)
            .map(|n| port_at_node(n.into()).map_or(-1, |p| p as i64))
            .collect();
        ports.into_pyarray(py)
    }

    /// Every offer of a trade between players, as ndarray (320, 2, 5) i64:
    /// [i, 0] the cards the offerer gives and [i, 1] the cards it wants, in
    /// Resource::ALL order. Row i is the offer of action
    /// BroadcastTradeOffer at index 302 + i. Fixed across games.
    #[staticmethod]
    fn trade_offers<'py>(py: Python<'py>) -> Bound<'py, PyArray3<i64>> {
        let flat: Vec<i64> = (0..TradeOffer::COUNT)
            .map(TradeOffer::from_index)
            .flat_map(|offer| {
                offer
                    .gives()
                    .into_iter()
                    .chain(offer.wants())
                    .map(i64::from)
            })
            .collect();
        Array3::from_shape_vec((TradeOffer::COUNT, 2, 5), flat)
            .expect("each offer has 2 sides of 5 counts")
            .into_pyarray(py)
    }

    #[classattr]
    const PRIVILEGED_LEN: usize = PRIVILEGED_VEC_LEN;

    fn state<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<u32>>)> {
        let (states, players, _) = self.collect_state(false)?;
        Ok((states.into_pyarray(py), players.into_pyarray(py)))
    }

    /// `state()` plus the critic's privileged features, as ndarray
    /// (batch_size, PRIVILEGED_LEN) f32: hidden information (opponents' true
    /// hands, dev cards and VPs) that only a training critic may see. See
    /// `privileged_to_vec` for the layout.
    fn state_with_privileged<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<u32>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        let (states, players, privileged) = self.collect_state(true)?;
        Ok((
            states.into_pyarray(py),
            players.into_pyarray(py),
            privileged.into_pyarray(py),
        ))
    }

    // Returns a boolean action mask per game of shape (batch_size,
    // NUM_ACTIONS). Idempotent — calling twice in a row returns the same mask
    // without changing engine state.
    //
    // With `direct_offers`, a game where InitiateTrade is legal lists the
    // offers it leads to instead, and `step` takes one of them straight
    // away: one decision for a trade offer instead of two (see
    // `Game::get_actions_with_direct_offers`). `step` accepts both routes
    // whichever mask was asked for.
    #[pyo3(signature = (direct_offers=false))]
    fn get_action_mask<'py>(
        &self,
        py: Python<'py>,
        direct_offers: bool,
    ) -> PyResult<Bound<'py, PyArray2<bool>>> {
        let actions = if direct_offers {
            self.inner.get_actions_with_direct_offers()
        } else {
            self.inner.get_actions()
        };
        let mut masks = vec![false; self.batch_size * NUM_ACTIONS];
        for (mask, actions) in masks.chunks_exact_mut(NUM_ACTIONS).zip(&actions)
        {
            for action in actions {
                mask[action_to_index(action)] = true;
            }
        }

        let masks_array =
            Array2::from_shape_vec((self.batch_size, NUM_ACTIONS), masks)
                .map_err(|err| {
                    pyo3::exceptions::PyValueError::new_err(err.to_string())
                })?;

        Ok(masks_array.into_pyarray(py))
    }

    /// Advance each game by one action. Takes a list of action indices (one per game).
    /// Returns:
    ///   rewards:      ndarray (batch_size, 4) f32
    ///   ended_mask:   ndarray (batch_size,)   bool — True if the game ended this step
    ///   final_vps:    ndarray (batch_size, 4) u8  — final VPs for ended games, 0 elsewhere
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: Vec<usize>,
    ) -> PyResult<(
        Bound<'py, PyArray2<f32>>,
        Bound<'py, PyArray1<bool>>,
        Bound<'py, PyArray2<u8>>,
    )> {
        let actions: Vec<Action> =
            actions.into_iter().map(index_to_action).collect();
        let (rewards, game_ended_mask) = self.inner.run_actions(actions);

        let rewards_flat: Vec<f32> =
            rewards.into_iter().flat_map(|r| r.reward).collect();
        let rewards_arr =
            Array2::from_shape_vec((self.batch_size, 4), rewards_flat)
                .map_err(|err| {
                    pyo3::exceptions::PyValueError::new_err(err.to_string())
                })?;

        let ended: Vec<bool> =
            game_ended_mask.iter().map(|v| v.is_some()).collect();

        let mut vps_flat: Vec<u8> = Vec::with_capacity(self.batch_size * 4);
        for v in &game_ended_mask {
            match v {
                Some(arr) => vps_flat.extend_from_slice(arr),
                None => vps_flat.extend_from_slice(&[0u8; 4]),
            }
        }
        let vps_arr = Array2::from_shape_vec((self.batch_size, 4), vps_flat)
            .map_err(|err| {
                pyo3::exceptions::PyValueError::new_err(err.to_string())
            })?;

        Ok((
            rewards_arr.into_pyarray(py),
            ended.into_pyarray(py),
            vps_arr.into_pyarray(py),
        ))
    }

    /// Returns each game's victory points as ndarray (batch_size, 4) u8.
    fn vps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u8>>> {
        let flat: Vec<u8> = self.inner.vps().into_iter().flatten().collect();
        Array2::from_shape_vec((self.batch_size, 4), flat)
            .map(|a| a.into_pyarray(py))
            .map_err(|err| {
                pyo3::exceptions::PyValueError::new_err(err.to_string())
            })
    }

    /// Rich snapshot of game `idx` as a Python dict, intended for rendering
    /// (UI, REST responses). Shape:
    ///   {
    ///     "current_player": int,
    ///     "phase": str,
    ///     "phase_data": dict | None,
    ///     "last_dice_roll": int | None,
    ///     "winner": int | None,
    ///     "longest_road": {"player": int, "length": int} | None,
    ///     "largest_army": {"player": int, "knights": int} | None,
    ///     "tiles": list of {tile_id, resource, dice, has_robber},
    ///     "roads": list of {road_id, player},
    ///     "structures": list of {node_id, building, player},
    ///     "players": list of {id, vp, public_vp, knights_played, road_length,
    ///                         dev_cards, cards: {brick, lumber, ore, grain, wool}},
    ///     "bank": {brick, lumber, ore, grain, wool},
    ///     "dev_cards_left": int,
    ///     "trade_offers_left": int,
    ///   }
    fn full_state<'py>(
        &self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        full_state_to_dict(py, &self.inner.full_state(idx))
    }

    /// Final `full_state` of the last game that ended in slot `idx`, or None.
    /// Games auto-reset when they end, so this is the only way to see the
    /// finished board and winner.
    fn final_state<'py>(
        &self,
        py: Python<'py>,
        idx: usize,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .final_state(idx)
            .map(|fs| full_state_to_dict(py, fs))
            .transpose()
    }
}

/// `full_state_json` (shared with the WebAssembly bindings) as a Python
/// dict. Only for rendering, so going through JSON is cheap enough.
fn full_state_to_dict<'py>(
    py: Python<'py>,
    fs: &FullState,
) -> PyResult<Bound<'py, PyAny>> {
    let text = rcatan::view::full_state_json(fs).to_string();
    py.import("json")?.call_method1("loads", (text,))
}

#[pymodule]
fn catan_engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyEngine>()?;
    m.add_class::<PyCardEstimator>()?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    Ok(())
}

/// The engine's card estimator on its own, for games played outside the
/// engine (e.g. bench/catanatron). Players are seats 0-3 and resources are
/// indices into Resource::ALL (brick, lumber, ore, grain, wool). Feed it every
/// public change to every hand; `expected_cards(observer)` then gives what
/// `observer` can infer about the others, as the engine's state encodes it.
#[pyclass(name = "CardEstimator")]
struct PyCardEstimator {
    inner: OtherPlayerCardEstimates,
}

fn resource_at(index: usize) -> PyResult<Resource> {
    Resource::ALL.get(index).copied().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "resource index {index} out of range 0..5"
        ))
    })
}

fn seat(player: usize) -> PyResult<PlayerId> {
    if player < 4 {
        Ok(PlayerId::from(player))
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "player {player} out of range 0..4"
        )))
    }
}

#[pymethods]
impl PyCardEstimator {
    #[new]
    fn new() -> Self {
        Self {
            inner: OtherPlayerCardEstimates::new(true),
        }
    }

    /// `player` gained `count` cards of `resource`, seen by everyone.
    fn observe_gain(
        &mut self,
        player: usize,
        resource: usize,
        count: u8,
    ) -> PyResult<()> {
        self.inner.observe_gain_resource(
            seat(player)?,
            resource_at(resource)?,
            count,
        );
        Ok(())
    }

    /// `player` lost `count` cards of `resource` (paid, traded, discarded or
    /// taken by a monopoly), seen by everyone.
    fn observe_spend(
        &mut self,
        player: usize,
        resource: usize,
        count: u8,
    ) -> PyResult<()> {
        self.inner.observe_discard_resource(
            seat(player)?,
            resource_at(resource)?,
            count,
        );
        Ok(())
    }

    /// `thief` stole one `resource` from `victim`. Only the two of them see
    /// which card it was.
    fn observe_steal(
        &mut self,
        thief: usize,
        victim: usize,
        resource: usize,
    ) -> PyResult<()> {
        self.inner.observe_steal(
            seat(thief)?,
            seat(victim)?,
            resource_at(resource)?,
        );
        Ok(())
    }

    /// What `observer` expects the others to hold, as ndarray (3, 5) f32:
    /// rows in relative order (0 = the next player), columns in
    /// Resource::ALL order.
    fn expected_cards<'py>(
        &self,
        py: Python<'py>,
        observer: usize,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let rows = self.inner.expected_cards(seat(observer)?);
        let flat: Vec<f32> = rows.iter().flatten().copied().collect();
        Ok(Array2::from_shape_vec((3, 5), flat)
            .expect("3 opponents with 5 resources each")
            .into_pyarray(py))
    }
}
