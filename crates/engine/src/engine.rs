use crate::Reward;
use crate::action::Action;
use crate::game::Game;
use crate::state::FullState;
use crate::state::State;

pub struct Engine {
    games: Vec<Game>,
    next_seed: u64,
    // Snapshot of each slot's most recently finished game, taken right before
    // the slot is reset to a new game.
    final_states: Vec<Option<FullState>>,
}

impl Engine {
    pub fn new(batch_size: usize, seed: u64) -> Self {
        Self {
            games: (0..batch_size)
                .map(|index| Game::new(seed + index as u64))
                .collect(),
            next_seed: seed + batch_size as u64,
            final_states: (0..batch_size).map(|_| None).collect(),
        }
    }

    pub fn state(&self) -> Vec<State> {
        self.games.iter().map(|g| g.state()).collect()
    }

    pub fn full_state(&self, idx: usize) -> FullState {
        self.games[idx].full_state()
    }

    /// Final snapshot of the last game that ended in slot `idx`, if any.
    /// Games auto-reset on end, so `full_state` already shows the next game.
    pub fn final_state(&self, idx: usize) -> Option<&FullState> {
        self.final_states[idx].as_ref()
    }

    pub fn vps(&self) -> Vec<[u8; 4]> {
        self.games.iter().map(|g| g.vps()).collect()
    }

    pub fn get_actions(&self) -> Vec<Vec<Action>> {
        self.games.iter().map(|g| g.get_actions()).collect()
    }

    /// `get_actions` with each game's offers moved into the main phase; see
    /// `Game::get_actions_with_direct_offers`.
    pub fn get_actions_with_direct_offers(&self) -> Vec<Vec<Action>> {
        self.games
            .iter()
            .map(|g| g.get_actions_with_direct_offers())
            .collect()
    }

    // Returns reward and VPs (only when the corresponding game has ended)
    pub fn run_actions(
        &mut self,
        actions: Vec<Action>,
    ) -> (Vec<Reward>, Vec<Option<[u8; 4]>>) {
        let rewards = actions
            .into_iter()
            .enumerate()
            .map(|(i, action)| self.games[i].run_action(action))
            .collect();

        let mut game_ended_mask = Vec::with_capacity(self.games.len());

        for i in 0..self.games.len() {
            if self.games[i].is_game_ended().is_some() {
                let vps = self.games[i].vps();
                self.final_states[i] = Some(self.games[i].full_state());
                self.games[i] = Game::new(self.next_seed);
                self.next_seed += 1;
                game_ended_mask.push(Some(vps));
            } else {
                game_ended_mask.push(None);
            }
        }

        (rewards, game_ended_mask)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn run_one_game_until_end() {
        let mut engine = Engine::new(32, /*seed=*/ 615);
        let mut rng = ChaCha8Rng::seed_from_u64(615);

        for _ in 0..10000 {
            let actions_per_game = engine.get_actions();
            let chosen: Vec<Action> = actions_per_game
                .into_iter()
                .map(|actions| {
                    let idx = rng.random_range(0..actions.len());
                    actions.into_iter().nth(idx).unwrap()
                })
                .collect();
            let (_, game_ended_mask) = engine.run_actions(chosen);
            let game_ended = game_ended_mask.iter().find(|v| v.is_some());

            if let Some(game_ended) = game_ended {
                assert!(game_ended.unwrap().iter().any(|v| *v >= 10));
                break;
            }
        }
    }

    #[test]
    fn run_32_games_5000_steps() {
        let mut engine = Engine::new(32, /*seed=*/ 42);
        let mut rng = ChaCha8Rng::seed_from_u64(615);

        for _ in 0..5000 {
            let actions_per_game = engine.get_actions();
            let chosen: Vec<Action> = actions_per_game
                .into_iter()
                .map(|actions| {
                    let idx = rng.random_range(0..actions.len());
                    actions.into_iter().nth(idx).unwrap()
                })
                .collect();
            engine.run_actions(chosen);
        }
    }
}
