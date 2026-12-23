//! One game of the engine for the browser, mirroring the Python bindings'
//! `Engine` (batch size 1): the same state vector and action indices
//! (`rcatan::encoding`) and the same JSON snapshot (`rcatan::view`), so an
//! actor exported from training plays exactly as it does on the server.

use rcatan::Action;
use rcatan::Engine;
use rcatan::NUM_ACTIONS;
use rcatan::STATE_VEC_LEN;
use rcatan::TradeOffer;
use rcatan::action_to_index;
use rcatan::index_to_action;
use rcatan::state_to_vec;
use rcatan::view::full_state_json;
use wasm_bindgen::prelude::*;

#[wasm_bindgen]
pub struct Game {
    inner: Engine,
}

#[wasm_bindgen]
impl Game {
    /// A new game. The seed fixes the board and every dice roll.
    #[wasm_bindgen(constructor)]
    pub fn new(seed: u32) -> Game {
        Game {
            inner: Engine::new(1, seed as u64),
        }
    }

    #[wasm_bindgen(js_name = numActions)]
    pub fn num_actions() -> usize {
        NUM_ACTIONS
    }

    #[wasm_bindgen(js_name = stateLen)]
    pub fn state_len() -> usize {
        STATE_VEC_LEN
    }

    /// The seat to act.
    #[wasm_bindgen(js_name = currentPlayer)]
    pub fn current_player(&self) -> u8 {
        u8::from(self.inner.state()[0].current_player)
    }

    /// The policy network's input, from the current player's view.
    #[wasm_bindgen(js_name = stateVector)]
    pub fn state_vector(&self) -> Vec<f32> {
        let state = self.inner.state().into_iter().next().expect("one game");
        state_to_vec(state)
    }

    /// 1 for every legal action index, 0 elsewhere (`numActions` long).
    #[wasm_bindgen(js_name = actionMask)]
    pub fn action_mask(&self) -> Vec<u8> {
        let mut mask = vec![0u8; NUM_ACTIONS];
        for action in &self.inner.get_actions()[0] {
            mask[action_to_index(action)] = 1;
        }
        mask
    }

    /// Legal proposals by catalog index, including before InitiateTrade.
    /// The UI still selects actions using the ordinary two-step action mask.
    #[wasm_bindgen(js_name = offerMask)]
    pub fn offer_mask(&self) -> Vec<u8> {
        let mut mask = vec![0; TradeOffer::COUNT];
        for action in &self.inner.get_actions_with_direct_offers()[0] {
            if let Action::BroadcastTradeOffer(offer) = action {
                mask[offer.index()] = 1;
            }
        }
        mask
    }

    /// Apply one action. Returns true if it ended the game; the engine then
    /// starts a fresh one, and `finalStateJson` shows the finished board.
    pub fn step(&mut self, action_index: usize) -> Result<bool, JsError> {
        if action_index >= NUM_ACTIONS {
            return Err(JsError::new(&format!("no action {action_index}")));
        }
        if self.action_mask()[action_index] == 0 {
            return Err(JsError::new(&format!(
                "action {action_index} is not legal now"
            )));
        }
        let (_, ended) = self.inner.run_actions(vec![index_to_action(action_index)]);
        Ok(ended[0].is_some())
    }

    /// The board snapshot the UI renders (`FullState` in packages/game).
    #[wasm_bindgen(js_name = fullStateJson)]
    pub fn full_state_json(&self) -> String {
        full_state_json(&self.inner.full_state(0)).to_string()
    }

    /// The last finished game's final snapshot, if a game has ended.
    #[wasm_bindgen(js_name = finalStateJson)]
    pub fn final_state_json(&self) -> Option<String> {
        self.inner.final_state(0).map(|fs| full_state_json(fs).to_string())
    }
}
