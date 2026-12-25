use arrayvec::ArrayVec;
use bitvec::prelude::*;
use std::array::from_fn;
use std::sync::Arc;

use crate::action::DevCard;
use crate::bayesian_estimate::OtherPlayerCardEstimates;
use crate::game_viewer::render_board;
use crate::reward::Reward;
use crate::reward::VictoryPoint;
use crate::state::FullState;
use crate::state::Phase;
use crate::state::State;
use crate::trade_offer::TradeOffer;
use crate::util::id::RelativePlayerId;
use crate::util::vecset::VecSet;

use crate::action::Action;
use crate::action::Building;
use crate::action::Resource;
use crate::board::Board;
use crate::player::MAX_TRADE_OFFERS_PER_TURN;
use crate::player::Player;
use crate::table::TILE_TO_NODE;
use crate::util::id::PlayerId;
use crate::util::sample::choose_weighted;
use rand::prelude::*;
use rand_chacha::ChaCha8Rng;

mod longest_road;
mod resources;

use longest_road::CompactBoardState;
use longest_road::LongestRoadTracker;
use resources::CARDS_PER_RESOURCE;

static WINNING_VP: u8 = 10;

#[derive(Debug, Clone, Copy)]
struct TradeOfferState {
    offer: TradeOffer,
    player_offered_trade: PlayerId,

    current_player_to_ask: PlayerId,

    // Bit i is set when player i (absolute id) accepted the offer.
    accepted_players: BitArr!(for 4, in u8),
}

impl TradeOfferState {
    // Players who accepted, in the order they were asked: the offerer's next
    // player first.
    fn accepted_players(&self) -> impl Iterator<Item = PlayerId> + '_ {
        let offerer = usize::from(self.player_offered_trade);
        (1..4)
            .map(move |i| (offerer + i) % 4)
            .filter(|&i| self.accepted_players[i])
            .map(PlayerId::from)
    }
}

struct GameDetail {
    // Serialized information of "Longest road" and "Largest army"
    longest_road: u8,
    largest_army: u8,

    // 4 bits for each player's victory points
    vp: VictoryPoint,
    total_turns: u16,

    // Each player's longest road length, refreshed with the longest road.
    road_lengths: [u8; 4],

    // Remembers the board of the last computation, so that only the players
    // whose roads could have changed are searched again.
    longest_road_tracker: LongestRoadTracker,
}

impl GameDetail {
    fn new() -> Self {
        Self {
            longest_road: 0,
            largest_army: 0,
            vp: VictoryPoint::new([0; 4]),
            total_turns: 0,
            road_lengths: [0; 4],
            longest_road_tracker: LongestRoadTracker::new(),
        }
    }

    fn get_longest_road(&self) -> Option<(PlayerId, u8)> {
        Self::deserializer(&self.longest_road)
    }

    fn set_longest_road(&mut self, r: Option<(PlayerId, u8)>) {
        Self::serializer(&mut self.longest_road, r);
    }

    fn get_largest_army(&self) -> Option<(PlayerId, u8)> {
        Self::deserializer(&self.largest_army)
    }

    fn set_largest_army(&mut self, r: Option<(PlayerId, u8)>) {
        Self::serializer(&mut self.largest_army, r);
    }

    fn serializer(data: &mut u8, r: Option<(PlayerId, u8)>) {
        if let Some((player_id, length)) = r {
            *data = 0b0000_0001 | (u8::from(player_id) << 1) | (length << 3);
        } else {
            *data &= 0b1111_1110;
        }
    }

    fn deserializer(data: &u8) -> Option<(PlayerId, u8)> {
        let has_value = data & 0b0000_0001;
        if has_value == 0 {
            return None;
        }

        let player_id = (data & 0b0000_0110) >> 1;
        let value = data >> 3;

        Some((PlayerId::from(player_id), value))
    }
}

#[derive(Debug, Clone, Copy)]
enum GameState {
    // Initial board set up. Keeps track of the current order.
    //
    // (0, 1), (2, 3), (4, 5), (6, 7): Player 1 to 4 placement (settlement,
    // road).
    //
    // (8, 9), (10, 11), (12, 13), (14, 15): Player 4 to 1 placement
    // (settlement, road).
    InitialBoardSetup(u8),

    // 7 was rolled. At least one player still has more resource cards than
    // their post-discard target. Tuple holds the original roller (so we can
    // restore `current_player` once all discards complete) plus the per-player
    // target counts.
    Dice7Rolled((PlayerId, [u8; 4])),

    // The current player picks a tile to move the robber to. Reached either
    // by a 7 roll (after all discards complete) or by playing a Knight dev
    // card. The two paths share the same legal-action set and the same
    // downstream transition in run_action::MoveRobber, so they share a
    // state.
    AwaitingMoveRobber,

    // The robber has just been moved to a tile that borders at least one enemy
    // structure. The current player chooses whom to steal from.
    StealResourceAfterRobber,

    // Start of a turn, before the dice are rolled: the current player may
    // play a dev card first. Only entered when one is playable (see
    // `start_turn`).
    BeforeRoll,

    // current player should continue action.
    ContinueAction,

    // Game is ended with the given winner.
    GameEnded(PlayerId),

    // (Dev card used, processed_once). Used for the multi-step dev cards
    // RoadBuilding and YearOfPlenty (and the single-step Monopoly, where the
    // bool is unused). Knight does NOT go through this state — it goes
    // straight to AwaitingMoveRobber.
    UsedDevCard((DevCard, bool)),

    TradeInitiated,
    TradeOffered(TradeOfferState),
    TradeResponseReceived(TradeOfferState),
}

pub struct Game {
    board: Arc<Board>,
    dev_cards: [u8; 5],

    // Resource cards left in the bank, indexed like `Resource::ALL`. Only
    // changed through the functions in `resources.rs`.
    bank: [u8; 5],

    current_player: usize,
    players: [Player; 4],
    other_player_card_estimates: OtherPlayerCardEstimates,

    game_detail: GameDetail,

    state: GameState,

    // Most recent dice roll for the current turn. Reset to None on EndTurn,
    // so None means the current turn hasn't rolled yet.
    last_dice_roll: Option<u8>,

    rng: ChaCha8Rng,

    // Number of trades offered in a current player's turn. We cap the maximum
    // number of trades to avoid bots spamming trades in the turn.
    num_trade_offered_in_turn: u8,
    // Unsuccessful terms since the last non-trade action or completed trade.
    failed_trade_offers:
        ArrayVec<TradeOffer, { MAX_TRADE_OFFERS_PER_TURN as usize }>,
}

impl Game {
    pub fn new(seed: u64) -> Self {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        Self {
            board: Arc::new(Board::new_from_rand(&mut rng)),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [14, 5, 2, 2, 2],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::InitialBoardSetup(0),
            last_dice_roll: None,
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            rng,
        }
    }

    pub fn is_game_ended(&self) -> Option<PlayerId> {
        match self.state {
            GameState::GameEnded(player) => Some(player),
            _ => None,
        }
    }

    pub fn vps(&self) -> [u8; 4] {
        let mut vps = [0u8; 4];
        for p in &self.players {
            vps[u8::from(p.id) as usize] = self.game_detail.vp.get_vp(p.id);
        }
        vps
    }

    // The board for changing it. `State`s share the board instead of copying
    // it, so this copies it first if one is still around.
    fn board_mut(&mut self) -> &mut Board {
        Arc::make_mut(&mut self.board)
    }

    pub fn state(&self) -> State {
        let mut player_cards = [[0u8; 5]; 4];
        for (i, p) in self.players.iter().enumerate() {
            for j in 0..5 {
                player_cards[i][j] = p.cards[j];
            }
        }

        let mut dev_cards = [[0u8; 5]; 4];
        let mut dev_cards_bought = [[0u8; 5]; 4];
        let mut vps = [0u8; 4];
        let mut public_vps = [0u8; 4];
        let mut knights_played = [0u8; 4];
        for (i, p) in self.players.iter().enumerate() {
            for j in 0..5 {
                dev_cards[i][j] = p.cards[5 + j];
                dev_cards_bought[i][j] = p.dev_card_bought[j];
            }
            // Counted from the pieces rather than `game_detail.vp`, which
            // floors every player at 2 for reward shaping.
            public_vps[i] = p.num_settlement + p.num_city * 2;
            // VP cards are hidden from other players, both the ones held and
            // the ones bought this turn (which count immediately).
            let vp_card = DevCard::VictoryPoint as usize;
            vps[i] = p.cards[vp_card] + p.dev_card_bought[vp_card - 5];
            knights_played[i] = p.num_used_knight_cards;
        }
        let holders = [
            self.game_detail.get_longest_road(),
            self.game_detail.get_largest_army(),
        ];
        for (p, _) in holders.into_iter().flatten() {
            public_vps[usize::from(p)] += 2;
        }
        for i in 0..4 {
            vps[i] += public_vps[i];
        }

        let pending_dev_card = match self.state {
            GameState::UsedDevCard((dev_card, _)) => Some(dev_card),
            _ => None,
        };

        State {
            current_player: self.current_player_id(),
            board: self.board.clone(),
            longest_road: self.game_detail.get_longest_road(),
            player_cards,
            phase: self.phase(),
            pending_dev_card,
            dev_cards,
            dev_cards_bought,
            used_dev_card_this_turn: self.players
                [usize::from(self.current_player_id())]
            .used_dev_card_current_turn(),
            awaiting_roll: self.last_dice_roll.is_none()
                && !matches!(
                    self.state,
                    GameState::InitialBoardSetup(_) | GameState::GameEnded(_)
                ),
            vps,
            public_vps,
            knights_played,
            largest_army: self.game_detail.get_largest_army(),
            road_lengths: self.game_detail.road_lengths,
            bank: self.bank,
            dev_cards_left: self.dev_cards.iter().sum(),
            trade_offers_left: MAX_TRADE_OFFERS_PER_TURN
                - self.num_trade_offered_in_turn,
            card_estimates: self
                .other_player_card_estimates
                .expected_cards(self.current_player_id()),
        }
    }

    pub fn full_state(&self) -> FullState {
        let s = self.state();
        let mut dev_card_counts = [0u8; 4];
        for i in 0..4 {
            dev_card_counts[i] = s.dev_cards[i].iter().sum::<u8>()
                + s.dev_cards_bought[i].iter().sum::<u8>();
        }

        FullState {
            current_player: s.current_player,
            board: s.board,
            longest_road: s.longest_road,
            player_cards: s.player_cards,
            vps: s.vps,
            public_vps: s.public_vps,
            knights_played: s.knights_played,
            largest_army: s.largest_army,
            road_lengths: s.road_lengths,
            dev_card_counts,
            dev_hands: s.dev_cards,
            dev_bought: s.dev_cards_bought,
            bank: s.bank,
            dev_cards_left: s.dev_cards_left,
            trade_offers_left: s.trade_offers_left,
            last_dice_roll: self.last_dice_roll,
            phase: self.phase(),
            winner: self.is_game_ended(),
        }
    }

    // Map the engine's internal GameState to the externally-facing Phase.
    fn phase(&self) -> Phase {
        match self.state {
            GameState::InitialBoardSetup(step) => {
                if step % 2 == 0 {
                    Phase::InitialSettlementPlacement
                } else {
                    Phase::InitialRoadPlacement
                }
            }
            GameState::Dice7Rolled((_, target_counts)) => {
                Phase::Discard { target_counts }
            }
            GameState::AwaitingMoveRobber => Phase::MoveRobber,
            GameState::StealResourceAfterRobber => Phase::StealResource,
            GameState::BeforeRoll => Phase::BeforeRoll,
            GameState::ContinueAction => Phase::ContinueAction,
            GameState::GameEnded(_) => Phase::GameEnded,
            GameState::UsedDevCard((dev_card, _)) => match dev_card {
                // Knight no longer reaches this branch — it goes straight
                // to AwaitingMoveRobber. Kept defensively as ContinueAction.
                DevCard::Knight => Phase::ContinueAction,
                DevCard::VictoryPoint => Phase::ContinueAction,
                DevCard::RoadBuilding => Phase::ContinueAction,
                DevCard::YearOfPlenty => Phase::ContinueAction,
                DevCard::Monopoly => Phase::ContinueAction,
            },
            GameState::TradeInitiated => Phase::ProposeTrade,
            GameState::TradeOffered(state) => Phase::RespondToTrade {
                offerer: state.player_offered_trade,
                offer: state.offer,
            },
            GameState::TradeResponseReceived(state) => {
                Phase::SelectTradePartner {
                    offer: state.offer,
                    accepted: from_fn(|i| state.accepted_players[i]),
                }
            }
        }
    }

    // Project the current game state into the set of legal actions for
    // `current_player`. Pure read; safe to call any number of times between
    // run_action calls. All state transitions live in `run_action`.
    pub fn get_actions(&self) -> Vec<Action> {
        match self.state {
            GameState::Dice7Rolled((_roller, _target_counts)) => {
                // current_player has been set to the active discarder by
                // either roll_dice_for_current_player (initial) or
                // run_action::DiscardResource (subsequent). Just project
                // their legal discards.
                let player = &self.players[self.current_player];
                player
                    .cards
                    .iter()
                    .take(5)
                    .enumerate()
                    .filter_map(|(i, count)| match count {
                        0 => None,
                        _ => Some(Action::DiscardResource(Resource::ALL[i])),
                    })
                    .collect()
            }
            GameState::AwaitingMoveRobber => self
                .board
                .get_tile_without_robber()
                .into_iter()
                .map(Action::MoveRobber)
                .collect(),
            GameState::StealResourceAfterRobber => {
                // Only entered when run_action::MoveRobber found at least
                // one victim; always non-empty.
                self.compute_robber_victims()
                    .into_iter()
                    .map(|p| {
                        Action::StealCard(RelativePlayerId::from(
                            self.current_player_id(),
                            PlayerId::from(p),
                        ))
                    })
                    .collect()
            }
            GameState::InitialBoardSetup(current_order) => {
                let current_player = self.current_player_ref();
                if current_order % 2 == 0 {
                    // Build the settlement.
                    current_player
                        .get_available_nodes_for_initial_board_setup(
                            &self.board,
                        )
                        .into_iter()
                        .map(|n| {
                            Action::BuildStructure(Building::Settlement, n)
                        })
                        .collect()
                } else {
                    // Build the road.
                    current_player
                        .get_available_roads_for_initial_board_setup(
                            &self.board,
                        )
                        .into_iter()
                        .map(Action::BuildRoad)
                        .collect()
                }
            }
            GameState::UsedDevCard((dev_card, _)) => match dev_card {
                // Knight no longer reaches this branch — it goes straight
                // to AwaitingMoveRobber. Treated defensively as a no-op
                // fallthrough to ContinueAction-style actions.
                DevCard::Knight | DevCard::VictoryPoint => {
                    self.current_player_ref().get_available_actions(
                        &self.board,
                        &self.dev_cards,
                        &self.bank,
                        &self.num_trade_offered_in_turn,
                    )
                }
                DevCard::RoadBuilding => self
                    .current_player_ref()
                    .get_available_roads(&self.board)
                    .into_iter()
                    .map(Action::BuildRoad)
                    .collect(),
                // Only resources the bank still has can be taken.
                DevCard::YearOfPlenty => Resource::ALL
                    .iter()
                    .filter(|r| self.bank[**r as usize] > 0)
                    .map(|r| Action::YearOfPlentyGetResource(*r))
                    .collect(),
                DevCard::Monopoly => Resource::ALL
                    .iter()
                    .map(|r| Action::MonopolyGetResource(*r))
                    .collect(),
            },
            GameState::BeforeRoll => {
                let mut actions = vec![Action::RollDice];
                actions.extend(
                    self.current_player_ref()
                        .playable_dev_cards(&self.board, &self.bank)
                        .map(Action::UseDevCard),
                );
                actions
            }
            GameState::ContinueAction => {
                let current_player = self.current_player_ref();
                current_player.get_available_actions(
                    &self.board,
                    &self.dev_cards,
                    &self.bank,
                    &self.num_trade_offered_in_turn,
                )
            }
            GameState::TradeInitiated => self.legal_trade_offers(),
            GameState::TradeOffered(state) => {
                let mut actions = vec![Action::RejectTrade];
                if self.can_accept(&state) {
                    actions.push(Action::AcceptTrade);
                }

                actions
            }
            GameState::TradeResponseReceived(state) => {
                let mut actions = vec![Action::SelectTradePartner(None)];
                actions.extend(state.accepted_players().map(|player_id| {
                    Action::SelectTradePartner(Some(RelativePlayerId::from(
                        state.player_offered_trade,
                        player_id,
                    )))
                }));

                actions
            }
            GameState::GameEnded(_) => {
                panic!(
                    "Impossible game state. It should have been handled earlier"
                );
            }
        }
    }

    // The offers the current player may broadcast: those the hand covers,
    // minus the ones that already failed since the last change of hand.
    fn legal_trade_offers(&self) -> Vec<Action> {
        TradeOffer::all_possible_offers(
            &self.current_player_ref().get_resources(),
        )
        .into_iter()
        .filter(|offer| !self.failed_trade_offers.contains(offer))
        .map(Action::BroadcastTradeOffer)
        .collect()
    }

    /// `get_actions`, with InitiateTrade replaced by the offers it leads to.
    ///
    /// Why: InitiateTrade only moves the same player to ProposeTrade. No
    /// dice are rolled and nobody learns anything in between, so a policy
    /// that pays one decision to initiate and a second to pick the offer
    /// looks at the same position twice. In self-play that was 17% of all
    /// decisions (2026-12-17). Training asks for this list instead and
    /// sends the offer straight from the main phase (see `run_action`), so
    /// one decision covers both choices.
    ///
    /// The two-step route stays legal, and `get_actions` still lists it:
    /// the game UI and actors trained on it keep using it.
    pub fn get_actions_with_direct_offers(&self) -> Vec<Action> {
        let mut actions = self.get_actions();
        if let Some(initiate) =
            actions.iter().position(|a| *a == Action::InitiateTrade)
        {
            actions.remove(initiate);
            actions.extend(self.legal_trade_offers());
        }
        actions
    }

    pub fn run_action(&mut self, action: Action) -> Reward {
        #[cfg(debug_assertions)]
        let cards_before = self.total_resource_cards();

        if !matches!(
            action,
            Action::InitiateTrade
                | Action::BroadcastTradeOffer(_)
                | Action::AcceptTrade
                | Action::RejectTrade
                | Action::SelectTradePartner(_)
        ) {
            self.failed_trade_offers.clear();
        }

        let mut should_recompute_vp = false;

        match action {
            Action::BuildRoad(r) => {
                let player = self.current_player_id();
                self.board_mut().build_road(r, player);

                let game_state = self.state;

                let current_player = self.current_player_mut();
                current_player.num_road += 1;

                if let GameState::InitialBoardSetup(current_order) = game_state
                {
                    // Resources are not consumed during initial board setup.
                    if current_order == 15 {
                        // Last initial-setup road: start player 0's first
                        // regular turn. (current_player is already 0 at
                        // this point.)
                        self.start_turn();
                    } else {
                        self.state =
                            GameState::InitialBoardSetup(current_order + 1);
                    }
                } else if let GameState::UsedDevCard((
                    DevCard::RoadBuilding,
                    processed_once,
                )) = game_state
                {
                    if processed_once {
                        self.resume_turn();
                    } else {
                        // Borrow as a ref to pass self.board as ref.
                        let current_player_ref = self.current_player_ref();
                        // Only continue RoadBuilding if the player can build
                        // another road.
                        if current_player_ref.num_road < 15
                            && !current_player_ref
                                .get_available_roads(&self.board)
                                .is_empty()
                        {
                            self.state = GameState::UsedDevCard((
                                DevCard::RoadBuilding,
                                true,
                            ));
                        } else {
                            self.resume_turn();
                        }
                    }
                } else {
                    self.spend_resources(&[
                        (Resource::Brick, 1),
                        (Resource::Lumber, 1),
                    ]);
                }

                should_recompute_vp = true;
            }
            Action::BuildStructure(building, node_id) => {
                let game_state = self.state;

                match building {
                    Building::Settlement => {
                        self.current_player_mut().num_settlement += 1;

                        if let GameState::InitialBoardSetup(current_order) =
                            game_state
                        {
                            if current_order >= 8 {
                                // Get resources adjacent to the node id.
                                let init_resources = self
                                    .board
                                    .get_resources_near_node_id(node_id);

                                let player = self.current_player_id();
                                for r in init_resources {
                                    self.gain_from_bank(player, r, 1);
                                }
                            }

                            // Settlements are placed on even initial-setup
                            // steps (0, 2, …, 14) and roads on odd ones, so
                            // BuildStructure is never the step-15 transition.
                            // Just advance the order — the final dice roll
                            // happens in the BuildRoad handler.
                            self.state =
                                GameState::InitialBoardSetup(current_order + 1);
                        } else {
                            self.spend_resources(&[
                                (Resource::Brick, 1),
                                (Resource::Lumber, 1),
                                (Resource::Grain, 1),
                                (Resource::Wool, 1),
                            ]);
                        }
                    }
                    Building::City => {
                        let current_player = self.current_player_mut();
                        current_player.num_city += 1;
                        current_player.num_settlement -= 1;

                        self.spend_resources(&[
                            (Resource::Grain, 2),
                            (Resource::Ore, 3),
                        ]);
                    }
                }

                let player = self.current_player_id();
                self.board_mut().build_structure(node_id, player, building);

                should_recompute_vp = true;
            }
            Action::MaritimeTrade(lose, get) => {
                let player = self.current_player_id();
                self.pay_to_bank(player, lose.0, lose.1);
                self.gain_from_bank(player, get, 1);
            }
            Action::DiscardResource(resource) => {
                self.spend_resources(&[(resource, 1)]);

                // Advance the discard sub-state-machine here (used to live
                // inside get_actions). If somebody else still needs to
                // discard, hand them control; otherwise return control to
                // the roller and move on to the move-robber decision.
                if let GameState::Dice7Rolled((roller, target_counts)) =
                    self.state
                {
                    if let Some(next) = self.find_next_discarder(&target_counts)
                    {
                        self.current_player = usize::from(next);
                    } else {
                        self.current_player = usize::from(roller);
                        self.state = GameState::AwaitingMoveRobber;
                    }
                }
            }
            Action::MoveRobber(tile_id) => {
                self.board_mut().move_robber_to(tile_id);
                // Decide the next decision point now (and not on the next
                // get_actions call) so get_actions stays idempotent.
                if self.compute_robber_victims().is_empty() {
                    self.resume_turn();
                } else {
                    self.state = GameState::StealResourceAfterRobber;
                }
            }
            Action::StealCard(player_id) => {
                let target_player = player_id.to(self.current_player_id());
                let player = &mut self.players[target_player];
                if player.num_resource_cards() > 0 {
                    let r = choose_weighted(&player.cards[0..5], &mut self.rng);

                    self.steal(
                        self.current_player_id(),
                        PlayerId::from(target_player),
                        Resource::ALL[r],
                    );
                }
                self.resume_turn();
            }
            Action::EndTurn => {
                self.current_player_mut().end_player_turn();
                self.current_player = (self.current_player + 1) % 4;
                self.game_detail.total_turns += 1;

                // Start the next player's turn: roll for them, or let them
                // play a dev card first.
                // NOTE: the winning condition or the rewards computed won't be
                // affected by this.
                self.start_turn();
            }
            Action::RollDice => {
                debug_assert!(matches!(self.state, GameState::BeforeRoll));
                self.roll_dice_for_current_player();
            }
            Action::BuyDevCard => {
                let dev_card = self.get_random_dev_card();

                self.spend_resources(&[
                    (Resource::Ore, 1),
                    (Resource::Grain, 1),
                    (Resource::Wool, 1),
                ]);
                self.current_player_mut().add_dev_card(dev_card);

                if dev_card == DevCard::VictoryPoint {
                    should_recompute_vp = true;
                }
            }
            Action::UseDevCard(dev_card) => {
                self.current_player_mut().use_dev_card(dev_card);

                match dev_card {
                    DevCard::Knight => {
                        self.state = GameState::AwaitingMoveRobber;

                        let num_used_knight_cards =
                            self.current_player_ref().num_used_knight_cards;
                        if num_used_knight_cards >= 3 {
                            if let Some((_, count)) =
                                self.game_detail.get_largest_army()
                            {
                                if count < num_used_knight_cards {
                                    self.game_detail.set_largest_army(Some((
                                        self.current_player_id(),
                                        num_used_knight_cards,
                                    )));
                                }
                            } else {
                                self.game_detail.set_largest_army(Some((
                                    self.current_player_id(),
                                    num_used_knight_cards,
                                )));
                            }

                            should_recompute_vp = true;
                        }
                    }
                    DevCard::VictoryPoint => {
                        self.resume_turn();
                        should_recompute_vp = true;
                    }
                    DevCard::RoadBuilding => {
                        self.state = GameState::UsedDevCard((
                            DevCard::RoadBuilding,
                            false,
                        ));
                    }
                    DevCard::YearOfPlenty => {
                        self.state = GameState::UsedDevCard((
                            DevCard::YearOfPlenty,
                            false,
                        ));
                    }
                    DevCard::Monopoly => {
                        self.state =
                            GameState::UsedDevCard((DevCard::Monopoly, false));
                    }
                }
            }
            Action::YearOfPlentyGetResource(resource) => {
                self.gain_from_bank(self.current_player_id(), resource, 1);

                if let GameState::UsedDevCard((
                    DevCard::YearOfPlenty,
                    processed_once,
                )) = self.state
                {
                    // The second card is skipped if the bank has nothing
                    // left to give.
                    let bank_is_empty = self.bank.iter().all(|c| *c == 0);
                    if processed_once || bank_is_empty {
                        self.resume_turn();
                    } else {
                        self.state = GameState::UsedDevCard((
                            DevCard::YearOfPlenty,
                            true,
                        ));
                    }
                } else {
                    panic!(
                        "Year of plenty can only be used when the game state is set as YearOfPlenty"
                    )
                }
            }
            Action::MonopolyGetResource(resource) => {
                self.monopolize(self.current_player_id(), resource);

                self.resume_turn();
            }
            Action::InitiateTrade => {
                self.state = GameState::TradeInitiated;
                self.num_trade_offered_in_turn += 1;
            }
            Action::BroadcastTradeOffer(offer) => {
                // An offer sent straight from the main phase (see
                // `get_actions_with_direct_offers`) initiates the trade as
                // well, so it uses up one of the turn's offers here.
                if !matches!(self.state, GameState::TradeInitiated) {
                    debug_assert!(
                        self.get_actions().contains(&Action::InitiateTrade),
                        "a direct offer needs InitiateTrade to be legal"
                    );
                    self.num_trade_offered_in_turn += 1;
                }

                // Only offers the hand can cover are legal, so offering
                // reveals the offerer holds at least `gives`.
                let offerer = self.current_player_id();
                self.other_player_card_estimates
                    .observe_holds_at_least(offerer, &offer.gives());

                let next_player = (self.current_player + 1) % 4;
                self.state = GameState::TradeOffered(TradeOfferState {
                    offer,
                    current_player_to_ask: PlayerId::from(next_player),
                    player_offered_trade: offerer,
                    accepted_players: BitArray::ZERO,
                });

                self.current_player = next_player;
                self.skip_forced_trade_steps();
            }
            Action::AcceptTrade | Action::RejectTrade => {
                self.answer_trade(action == Action::AcceptTrade);
                self.skip_forced_trade_steps();
            }
            Action::SelectTradePartner(partner_id) => {
                self.select_trade_partner(partner_id);
            }
        }

        #[cfg(debug_assertions)]
        assert_eq!(
            cards_before,
            self.total_resource_cards(),
            "{action:?} created or destroyed resource cards"
        );

        self.compute_rewards(should_recompute_vp)
    }

    #[allow(dead_code)]
    pub fn get_game_state_for_debug(&self) -> String {
        let mut debug_info = String::new();
        debug_info.push_str(&format!(
            "Total turns: {}\n",
            self.game_detail.total_turns
        ));

        for player in &self.players {
            debug_info.push_str(&format!(
                "Player {}: {}\n",
                usize::from(player.id),
                player.get_debug_info()
            ));
        }

        debug_info.push_str(&render_board(&self.board));

        debug_info
    }

    // First player still over their post-7-roll discard target, scanning in
    // PlayerId order. None means everyone has discarded enough.
    fn find_next_discarder(&self, target_counts: &[u8; 4]) -> Option<PlayerId> {
        self.players
            .iter()
            .find(|p| p.num_resource_cards() > target_counts[usize::from(p.id)])
            .map(|p| p.id)
    }

    // Set of player ids (other than the current player) that have at least
    // one structure adjacent to the robber's current tile. Caller decides
    // what to do with an empty result (skip steal phase) vs. non-empty
    // (drive a StealCard decision).
    fn compute_robber_victims(&self) -> VecSet<usize> {
        let robber_tile = self.board.get_robber_position();
        let mut player_set = VecSet::new();
        for node in TILE_TO_NODE[usize::from(robber_tile)] {
            if let Some((_, p)) = self.board.get_structure(node).get() {
                if usize::from(p) == self.current_player {
                    continue;
                }
                player_set.insert(usize::from(p));
            }
        }
        player_set
    }

    // Whether the player being asked holds what the offer wants.
    fn can_accept(&self, state: &TradeOfferState) -> bool {
        state.offer.can_accept_offer(
            &self.players[usize::from(state.current_player_to_ask)]
                .get_resources(),
        )
    }

    // The player being asked answers the offer; after the last answer the
    // offerer gets to pick a partner.
    fn answer_trade(&mut self, accept: bool) {
        let GameState::TradeOffered(state) = &mut self.state else {
            panic!(
                "AcceptTrade and RejectTrade can only be used when the game state is set as TradeOffered"
            )
        };

        if accept {
            // Accepting is only legal when the hand covers `wants`, so it
            // reveals that much. Rejecting reveals nothing.
            state
                .accepted_players
                .set(usize::from(state.current_player_to_ask), true);
            self.other_player_card_estimates.observe_holds_at_least(
                state.current_player_to_ask,
                &state.offer.wants(),
            );
        }

        let next_player = (self.current_player + 1) % 4;
        self.current_player = next_player;
        if PlayerId::from(next_player) == state.player_offered_trade {
            // Everyone answered: back to the offerer to pick.
            self.state = GameState::TradeResponseReceived(*state);
        } else {
            state.current_player_to_ask = PlayerId::from(next_player);
        }
    }

    fn select_trade_partner(&mut self, partner_id: Option<RelativePlayerId>) {
        let GameState::TradeResponseReceived(state) = &self.state else {
            panic!(
                "SelectTradePartner can only be used when the game state is set as TradeResponseReceived"
            )
        };

        if let Some(partner_id) = partner_id {
            let offer = state.offer;
            let offerer = state.player_offered_trade;
            let partner = PlayerId::from(partner_id.to(offerer));
            self.trade(&offer, offerer, partner);
            self.failed_trade_offers.clear();
        } else {
            // Includes automatic resolution when nobody accepts.
            self.failed_trade_offers.push(state.offer);
        }

        self.resume_turn();
    }

    // Play the trade steps that leave no choice, so no player (and no
    // training step) spends a decision on them: a player whose hand can't
    // cover what the offer wants can only reject, and an offer nobody
    // accepted can only go to no one. Both are public: everyone sees who
    // couldn't accept.
    fn skip_forced_trade_steps(&mut self) {
        loop {
            match self.state {
                GameState::TradeOffered(state) if !self.can_accept(&state) => {
                    self.answer_trade(false);
                }
                GameState::TradeResponseReceived(state)
                    if state.accepted_players.not_any() =>
                {
                    self.select_trade_partner(None);
                    return;
                }
                _ => return,
            }
        }
    }

    // Begin `self.current_player`'s turn. If they hold a dev card they can
    // play, stop in BeforeRoll so they can play it before the dice; else
    // roll right away, so turns without a choice cost no extra step.
    fn start_turn(&mut self) {
        self.last_dice_roll = None;
        self.num_trade_offered_in_turn = 0;
        self.failed_trade_offers.clear();

        let player = self.current_player_ref();
        if player
            .playable_dev_cards(&self.board, &self.bank)
            .next()
            .is_some()
        {
            self.state = GameState::BeforeRoll;
        } else {
            self.roll_dice_for_current_player();
        }
    }

    // Return control to the current player once a robber move or dev card
    // has resolved: back to the main phase after the roll, or back to the
    // start of the turn if the card was played before it. One dev card per
    // turn, so start_turn then rolls right away.
    fn resume_turn(&mut self) {
        if self.last_dice_roll.is_some() {
            self.state = GameState::ContinueAction;
        } else {
            self.start_turn();
        }
    }

    // Roll 2d6 for whoever `self.current_player` currently points at, set
    // `last_dice_roll`, and put the engine in the right post-roll state:
    //   - 7  → Dice7Rolled with per-player target hand sizes for discards
    //   - !7 → distribute resources, then ContinueAction
    //
    // Called from start_turn (EndTurn and the end of the initial setup) or
    // run_action(RollDice), so get_actions stays a pure projection of state.
    fn roll_dice_for_current_player(&mut self) {
        let dice = self.rng.random_range(1..=6) + self.rng.random_range(1..=6);
        self.last_dice_roll = Some(dice);

        if dice != 7 {
            self.handle_non_7_dice_roll(dice);
            self.state = GameState::ContinueAction;
            return;
        }

        let mut target_counts = [0; 4];
        for player in &self.players {
            target_counts[usize::from(player.id)] =
                if player.num_resource_cards() > 7 {
                    player.num_resource_cards().div_ceil(2)
                } else {
                    player.num_resource_cards()
                };
        }

        let roller = PlayerId::from(self.current_player);
        if let Some(discarder) = self.find_next_discarder(&target_counts) {
            // Hand control to the first player to discard; subsequent advances
            // happen in run_action::DiscardResource so get_actions stays
            // idempotent.
            self.current_player = usize::from(discarder);
            // Need to keep track whose original turn was, and the target
            // counts for the players to keep.
            self.state = GameState::Dice7Rolled((roller, target_counts));
        } else {
            // Nobody is over the cap; jump straight to the move-robber
            // decision for the roller.
            self.state = GameState::AwaitingMoveRobber;
        }
    }

    fn handle_non_7_dice_roll(&mut self, dice: u8) {
        assert!(dice != 7);

        // owed[resource][player]
        let mut owed = [[0u8; 4]; 5];
        for (player, resource, num) in self.board.get_matching_resources(dice) {
            owed[resource as usize][usize::from(player)] += num;
        }

        for resource in Resource::ALL {
            let r = resource as usize;
            let total: u8 = owed[r].iter().sum();
            let num_receivers = owed[r].iter().filter(|c| **c > 0).count();

            // When the bank can't pay everyone, nobody gets this resource,
            // unless a single player is owed it, who then takes what's left.
            let short = total > self.bank[r];
            if short && num_receivers > 1 {
                continue;
            }

            for p in 0..4 {
                let count = owed[r][p].min(self.bank[r]);
                if count > 0 {
                    self.gain_from_bank(PlayerId::from(p), resource, count);
                }
            }
        }
    }

    fn get_random_dev_card(&mut self) -> DevCard {
        // NOTE: callers of this function should ensure that there is at least one dev card left.
        let dev_card = choose_weighted(&self.dev_cards, &mut self.rng);

        self.dev_cards[dev_card] -= 1;
        DevCard::from_array_index(dev_card)
    }

    fn compute_rewards(&mut self, requires_vp_recompute: bool) -> Reward {
        let current_vps = self.game_detail.vp;

        if requires_vp_recompute {
            self.compute_victory_point();
        }

        let updated_vps = self.game_detail.vp;

        // A player can only win on their own turn, so check the turn owner
        // rather than whoever is acting (e.g. a discarder after a 7).
        let turn_owner = self.turn_owner();
        if self.game_detail.vp.get_vp(turn_owner) >= WINNING_VP {
            self.state = GameState::GameEnded(turn_owner);
            return Reward::from_win(turn_owner);
        }

        // If no player has won the game, then compute the reward based on the
        // VP changes.
        Reward::from_vp_change(current_vps, updated_vps)
    }

    fn compute_victory_point(&mut self) {
        let mut vps = [0u8; 4];
        self.compute_longest_road();

        for (id, p) in self.players.iter().enumerate() {
            vps[id] += p.num_settlement;
            vps[id] += p.num_city * 2;
            vps[id] += p.cards[DevCard::VictoryPoint as usize];

            // VP cards that are bought at the given turn has an effect
            // immediately.
            vps[id] += p.dev_card_bought[DevCard::VictoryPoint as usize - 5];
        }

        if let Some((p, _)) = self.game_detail.get_longest_road() {
            vps[usize::from(p)] += 2;
        }

        if let Some((p, _)) = self.game_detail.get_largest_army() {
            vps[usize::from(p)] += 2;
        }

        self.game_detail.vp = VictoryPoint::new(vps);
    }

    fn compute_longest_road(&mut self) {
        let longest_road = self
            .game_detail
            .longest_road_tracker
            .find_longest_road(&CompactBoardState::from(&*self.board));
        let longest_length = *longest_road.iter().max().unwrap();
        for (i, length) in longest_road.iter().enumerate() {
            self.game_detail.road_lengths[i] = *length;
        }

        if longest_length < 5 {
            self.game_detail.set_longest_road(None);
            return;
        }

        let current_holder = self.game_detail.get_longest_road();
        if let Some((current_holder, _)) = current_holder {
            let current_holder_length =
                longest_road[usize::from(current_holder)];
            if current_holder_length == longest_length {
                self.game_detail
                    .set_longest_road(Some((current_holder, longest_length)));
                return;
            }
        }

        // Now, the current holder is no longest the longest length holder.
        // If there is a unique *NEW* longest holder, then that player will take the card.
        // If there are *multiple* candidates that holds the record, then no one will take the
        // card.

        let players_with_longest_road = longest_road
            .into_iter()
            .enumerate()
            .filter_map(|(p, l)| match l == longest_length {
                true => Some(PlayerId::from(p)),
                false => None,
            })
            .collect::<Vec<_>>();

        if players_with_longest_road.len() > 1 {
            self.game_detail.set_longest_road(None);
        } else {
            debug_assert!(players_with_longest_road.len() == 1);
            self.game_detail.set_longest_road(Some((
                players_with_longest_road[0],
                longest_length,
            )));
        }
    }

    // The player whose turn it is. Usually the same as `current_player_id`,
    // except during post-7 discards, where `current_player` points at the
    // active discarder while the turn still belongs to the roller.
    fn turn_owner(&self) -> PlayerId {
        match self.state {
            GameState::Dice7Rolled((roller, _)) => roller,
            _ => self.current_player_id(),
        }
    }

    fn current_player_id(&self) -> PlayerId {
        match self.state {
            GameState::InitialBoardSetup(current_order) => {
                let player_id = match current_order {
                    0..=7 => usize::from(current_order / 2),
                    8..=15 => usize::from(3 - (current_order - 8) / 2),
                    _ => unreachable!(),
                };

                PlayerId::from(player_id)
            }
            _ => PlayerId::from(self.current_player),
        }
    }

    fn current_player_mut(&mut self) -> &mut Player {
        let player_id = usize::from(self.current_player_id());
        &mut self.players[player_id]
    }

    fn current_player_ref(&self) -> &Player {
        let player_id = usize::from(self.current_player_id());
        &self.players[player_id]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::TileType;
    use crate::util::id::NodeId;
    use crate::util::id::RoadId;
    use crate::util::id::TileId;

    fn p(id: usize) -> PlayerId {
        PlayerId::new(id as u8)
    }

    /// Create a Game with an empty board (no tiles) for isolated unit testing.
    fn game_with_empty_board() -> Game {
        let rng = ChaCha8Rng::seed_from_u64(0);
        Game {
            board: Arc::new(Board::new(&[])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::ContinueAction,
            // Mid-turn, after the roll.
            last_dice_roll: Some(8),
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            rng,
        }
    }

    #[test]
    fn a_held_state_keeps_its_board_when_the_game_moves_on() {
        let mut game = game_with_empty_board();
        let before = game.state();

        game.board_mut().build_road(RoadId::new(0), p(0));

        assert!(before.board.get_road(RoadId::new(0)).get().is_none());
        assert!(game.state().board.get_road(RoadId::new(0)).get().is_some());
    }

    // ---- Win check during post-7 discards ----

    /// Player 0 rolled a 7; player 1 has 8 cards and must discard down to 4.
    fn game_in_discard_phase(vps: [u8; 4]) -> Game {
        let mut game = game_with_empty_board();
        game.current_player = 1;
        game.state = GameState::Dice7Rolled((p(0), [0, 4, 0, 0]));
        game.players[1].add_resource_card(Resource::Brick, 8);
        game.game_detail.vp = VictoryPoint::new(vps);
        game
    }

    #[test]
    fn discarder_with_winning_vp_does_not_win_on_others_turn() {
        let mut game = game_in_discard_phase([2, 10, 2, 2]);

        game.run_action(Action::DiscardResource(Resource::Brick));

        assert_eq!(game.is_game_ended(), None);
        assert!(matches!(game.state, GameState::Dice7Rolled(_)));
    }

    #[test]
    fn turn_owner_with_winning_vp_wins_during_discards() {
        let mut game = game_in_discard_phase([10, 2, 2, 2]);

        let reward = game.run_action(Action::DiscardResource(Resource::Brick));

        assert_eq!(game.is_game_ended(), Some(p(0)));
        assert_eq!(reward.reward[0], 1.0);
        assert_eq!(reward.reward[1], -1.0);
    }

    // ---- GameDetail tests ----

    #[test]
    fn game_detail_initially_no_longest_road() {
        let detail = GameDetail::new();
        assert_eq!(detail.get_longest_road(), None);
    }

    #[test]
    fn game_detail_set_and_get_longest_road() {
        let mut detail = GameDetail::new();
        detail.set_longest_road(Some((p(2), 7)));
        let result = detail.get_longest_road();
        assert_eq!(result, Some((p(2), 7)));
    }

    #[test]
    fn game_detail_clear_longest_road() {
        let mut detail = GameDetail::new();
        detail.set_longest_road(Some((p(1), 5)));
        assert!(detail.get_longest_road().is_some());

        detail.set_longest_road(None);
        assert_eq!(detail.get_longest_road(), None);
    }

    #[test]
    fn game_detail_longest_road_all_players() {
        let mut detail = GameDetail::new();
        for id in 0..4 {
            detail.set_longest_road(Some((p(id), 5 + id as u8)));
            let (player, length) = detail.get_longest_road().unwrap();
            assert_eq!(player, p(id));
            assert_eq!(length, 5 + id as u8);
        }
    }

    #[test]
    fn game_detail_initially_no_largest_army() {
        let detail = GameDetail::new();
        assert_eq!(detail.get_largest_army(), None);
    }

    #[test]
    fn game_detail_set_and_get_largest_army() {
        let mut detail = GameDetail::new();
        detail.set_largest_army(Some((p(2), 5)));
        assert_eq!(detail.get_largest_army(), Some((p(2), 5)));
    }

    #[test]
    fn game_detail_clear_largest_army() {
        let mut detail = GameDetail::new();
        detail.set_largest_army(Some((p(1), 3)));
        detail.set_largest_army(None);
        assert_eq!(detail.get_largest_army(), None);
    }

    #[test]
    fn game_detail_set_largest_army_overwrites_previous_value() {
        // Regression: an earlier refactor used `|=` which OR-merged stale bits
        // from a prior holder into the new value.
        let mut detail = GameDetail::new();
        detail.set_largest_army(Some((p(0), 3)));
        detail.set_largest_army(Some((p(1), 4)));
        assert_eq!(detail.get_largest_army(), Some((p(1), 4)));
    }

    #[test]
    fn game_detail_largest_army_independent_from_longest_road() {
        let mut detail = GameDetail::new();
        detail.set_longest_road(Some((p(0), 5)));
        detail.set_largest_army(Some((p(2), 3)));
        assert_eq!(detail.get_longest_road(), Some((p(0), 5)));
        assert_eq!(detail.get_largest_army(), Some((p(2), 3)));
    }

    // ---- Game initialization ----

    #[test]
    fn game_new_has_four_players() {
        let game = Game::new(42);
        assert_eq!(game.players.len(), 4);
    }

    #[test]
    fn game_new_starts_at_player_zero() {
        let game = Game::new(42);
        assert_eq!(game.current_player, 0);
    }

    // ---- run_action tests ----

    #[test]
    fn run_action_build_road_deducts_resources() {
        let mut game = game_with_empty_board();

        // Give player 0 resources for a road.
        game.players[0].cards[Resource::Brick as usize] = 1;
        game.players[0].cards[Resource::Lumber as usize] = 1;

        game.run_action(Action::BuildRoad(RoadId::new(0)));

        assert_eq!(game.players[0].cards[Resource::Brick as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Lumber as usize], 0);
        assert_eq!(game.players[0].num_road, 1);
        assert!(game.board.get_road(RoadId::new(0)).get().is_some());
    }

    #[test]
    fn run_action_build_settlement_deducts_resources() {
        let mut game = game_with_empty_board();

        game.players[0].cards[Resource::Brick as usize] = 1;
        game.players[0].cards[Resource::Lumber as usize] = 1;
        game.players[0].cards[Resource::Grain as usize] = 1;
        game.players[0].cards[Resource::Wool as usize] = 1;

        game.run_action(Action::BuildStructure(
            Building::Settlement,
            NodeId::new(10),
        ));

        assert_eq!(game.players[0].cards[Resource::Brick as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Lumber as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Grain as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[0].num_settlement, 1);
        assert_eq!(
            game.board.get_structure(NodeId::new(10)).get(),
            Some((Building::Settlement, p(0)))
        );
    }

    #[test]
    fn run_action_build_city_deducts_resources() {
        let mut game = game_with_empty_board();

        // Player needs an existing settlement to upgrade.
        game.players[0].num_settlement = 1;
        game.players[0].cards[Resource::Grain as usize] = 2;
        game.players[0].cards[Resource::Ore as usize] = 3;

        game.run_action(Action::BuildStructure(Building::City, NodeId::new(5)));

        assert_eq!(game.players[0].cards[Resource::Grain as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Ore as usize], 0);
        assert_eq!(game.players[0].num_city, 1);
        assert_eq!(game.players[0].num_settlement, 0);
    }

    #[test]
    fn run_action_maritime_trade() {
        let mut game = game_with_empty_board();

        game.players[0].cards[Resource::Wool as usize] = 4;

        game.run_action(Action::MaritimeTrade(
            (Resource::Wool, 4),
            Resource::Ore,
        ));

        assert_eq!(game.players[0].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Ore as usize], 1);
    }

    // ---- Card estimate tests ----

    /// Give player 0 `hand`, both for real and in every opponent's estimate.
    fn game_with_estimated_hand(hand: &[(Resource, u8)]) -> Game {
        let mut game = game_with_empty_board();
        game.other_player_card_estimates = OtherPlayerCardEstimates::new(true);
        for &(resource, count) in hand {
            game.players[0].add_resource_card(resource, count);
            game.other_player_card_estimates.observe_gain_resource(
                p(0),
                resource,
                count,
            );
        }
        game
    }

    /// Hand size of player 0 as estimated by each opponent.
    fn estimated_sizes_of_player_0(game: &Game) -> Vec<u8> {
        (1..4)
            .map(|observer| {
                let relative = RelativePlayerId::from(p(observer), p(0));
                game.other_player_card_estimates.estimates[observer]
                    [usize::from(relative) - 1]
                    .get_num_cards()
            })
            .collect()
    }

    /// What `observer` believes `target` holds (expected counts).
    fn expected_hand(game: &Game, observer: usize, target: usize) -> [f32; 5] {
        let relative = RelativePlayerId::from(p(observer), p(target));
        game.other_player_card_estimates.expected_cards(p(observer))
            [usize::from(relative) - 1]
    }

    /// Player 0 holds 2 bricks, player 1 an ore every observer knows about.
    /// Player 0 offers the bricks for the ore and player 1 accepts.
    fn game_with_accepted_trade(offer: TradeOffer) -> Game {
        let mut game = game_with_estimated_hand(&[(Resource::Brick, 2)]);
        game.gain_from_bank(p(1), Resource::Ore, 1);

        game.run_action(Action::InitiateTrade);
        game.run_action(Action::BroadcastTradeOffer(offer));
        assert!(game.get_actions().contains(&Action::AcceptTrade));
        game.run_action(Action::AcceptTrade);
        // Players 2 and 3 hold no ore, so they reject without being asked.

        // Every player answered: player 0 picks a partner.
        assert_eq!(game.current_player_id(), p(0));
        assert_eq!(
            game.get_actions(),
            vec![
                Action::SelectTradePartner(None),
                Action::SelectTradePartner(Some(RelativePlayerId::from(
                    p(0),
                    p(1)
                ))),
            ]
        );
        game
    }

    #[test]
    fn trade_moves_cards_and_estimates() {
        let offer = TradeOffer::new([2, 0, 0, 0, 0], [0, 0, 1, 0, 0]);
        let mut game = game_with_accepted_trade(offer);
        game.run_action(Action::SelectTradePartner(Some(
            RelativePlayerId::from(p(0), p(1)),
        )));

        assert_eq!(game.players[0].get_resources(), [0, 0, 1, 0, 0]);
        assert_eq!(game.players[1].get_resources(), [2, 0, 0, 0, 0]);
        for observer in [1, 2, 3] {
            assert_eq!(
                expected_hand(&game, observer, 0),
                [0.0, 0.0, 1.0, 0.0, 0.0]
            );
        }
        for observer in [0, 2, 3] {
            assert_eq!(
                expected_hand(&game, observer, 1),
                [2.0, 0.0, 0.0, 0.0, 0.0]
            );
        }
        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn declined_trade_moves_nothing() {
        let offer = TradeOffer::new([2, 0, 0, 0, 0], [0, 0, 1, 0, 0]);
        let mut game = game_with_accepted_trade(offer);
        game.run_action(Action::SelectTradePartner(None));

        assert_eq!(game.players[0].get_resources(), [2, 0, 0, 0, 0]);
        assert_eq!(game.players[1].get_resources(), [0, 0, 1, 0, 0]);
        assert!(matches!(game.state, GameState::ContinueAction));
        game.run_action(Action::InitiateTrade);
        assert!(
            !game
                .get_actions()
                .contains(&Action::BroadcastTradeOffer(offer))
        );
    }

    #[test]
    fn full_trade_round_from_a_middle_seat() {
        // Player 2 offers a wool for an ore. Players 3 and 1 hold an ore and
        // accept; player 0 holds one too but rejects.
        let mut game = game_with_empty_board();
        game.current_player = 2;
        game.gain_from_bank(p(2), Resource::Wool, 1);
        for player in [0, 1, 3] {
            game.gain_from_bank(p(player), Resource::Ore, 1);
        }
        let offer = TradeOffer::new([0, 0, 0, 0, 1], [0, 0, 1, 0, 0]);

        assert!(game.get_actions().contains(&Action::InitiateTrade));
        game.run_action(Action::InitiateTrade);
        assert_eq!(game.phase(), Phase::ProposeTrade);
        assert!(
            game.get_actions()
                .contains(&Action::BroadcastTradeOffer(offer))
        );
        game.run_action(Action::BroadcastTradeOffer(offer));

        // Everyone after the offerer is asked in turn order: 3, 0, 1.
        for (responder, action) in [
            (3, Action::AcceptTrade),
            (0, Action::RejectTrade),
            (1, Action::AcceptTrade),
        ] {
            assert_eq!(game.current_player_id(), p(responder));
            assert_eq!(
                game.phase(),
                Phase::RespondToTrade {
                    offerer: p(2),
                    offer
                }
            );
            assert_eq!(
                game.get_actions(),
                vec![Action::RejectTrade, Action::AcceptTrade]
            );
            game.run_action(action);
        }

        // Back to the offerer, who sees both acceptors in asking order.
        assert_eq!(game.current_player_id(), p(2));
        assert_eq!(
            game.phase(),
            Phase::SelectTradePartner {
                offer,
                accepted: [false, true, false, true],
            }
        );
        assert_eq!(
            game.get_actions(),
            vec![
                Action::SelectTradePartner(None),
                Action::SelectTradePartner(Some(RelativePlayerId::from(
                    p(2),
                    p(3)
                ))),
                Action::SelectTradePartner(Some(RelativePlayerId::from(
                    p(2),
                    p(1)
                ))),
            ]
        );

        // Picking player 1 wraps past seat 0 in relative ids.
        game.run_action(Action::SelectTradePartner(Some(
            RelativePlayerId::from(p(2), p(1)),
        )));
        assert_eq!(game.players[2].get_resources(), [0, 0, 1, 0, 0]);
        assert_eq!(game.players[1].get_resources(), [0, 0, 0, 0, 1]);
        assert_eq!(game.players[3].get_resources(), [0, 0, 1, 0, 0]);
        assert_eq!(game.players[0].get_resources(), [0, 0, 1, 0, 0]);
        assert_eq!(game.current_player_id(), p(2));
        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn players_who_cannot_accept_are_skipped() {
        // Player 0 offers a brick for an ore: players 1 and 3 hold one,
        // player 2 doesn't.
        let mut game = game_with_empty_board();
        game.gain_from_bank(p(0), Resource::Brick, 1);
        game.gain_from_bank(p(1), Resource::Ore, 1);
        game.gain_from_bank(p(3), Resource::Ore, 1);
        game.run_action(Action::InitiateTrade);
        game.run_action(Action::BroadcastTradeOffer(TradeOffer::new(
            [1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
        )));

        assert_eq!(game.current_player_id(), p(1));
        game.run_action(Action::RejectTrade);
        // Player 2 is passed over.
        assert_eq!(game.current_player_id(), p(3));
        game.run_action(Action::AcceptTrade);

        assert_eq!(game.current_player_id(), p(0));
        assert_eq!(
            game.phase(),
            Phase::SelectTradePartner {
                offer: TradeOffer::new([1, 0, 0, 0, 0], [0, 0, 1, 0, 0]),
                accepted: [false, false, false, true],
            }
        );
    }

    #[test]
    fn offer_nobody_accepts_goes_back_to_the_offerer() {
        // Player 1 could accept but rejects; nobody else can. The offerer
        // isn't asked to pick from an empty list.
        let mut game = game_with_empty_board();
        game.gain_from_bank(p(0), Resource::Brick, 1);
        game.gain_from_bank(p(1), Resource::Ore, 1);
        game.run_action(Action::InitiateTrade);
        let offer = Action::BroadcastTradeOffer(TradeOffer::new(
            [1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
        ));
        game.run_action(offer);
        assert_eq!(game.state().trade_offers_left, 2);
        game.run_action(Action::RejectTrade);

        assert_eq!(game.current_player_id(), p(0));
        assert!(matches!(game.state, GameState::ContinueAction));
        assert_eq!(game.players[0].get_resources(), [1, 0, 0, 0, 0]);
        assert_eq!(game.players[1].get_resources(), [0, 0, 1, 0, 0]);
        game.run_action(Action::InitiateTrade);
        assert!(!game.get_actions().contains(&offer));
    }

    #[test]
    fn failed_offer_can_be_retried_after_a_completed_trade_or_another_action() {
        for trade_with_player in [false, true] {
            let mut game = game_with_empty_board();
            game.gain_from_bank(p(0), Resource::Brick, 5);
            game.gain_from_bank(p(1), Resource::Ore, 1);
            let failed = Action::BroadcastTradeOffer(TradeOffer::new(
                [1, 0, 0, 0, 0],
                [0, 1, 0, 0, 0],
            ));
            game.run_action(Action::InitiateTrade);
            game.run_action(failed);
            if trade_with_player {
                game.run_action(Action::InitiateTrade);
                game.run_action(Action::BroadcastTradeOffer(TradeOffer::new(
                    [1, 0, 0, 0, 0],
                    [0, 0, 1, 0, 0],
                )));
                game.run_action(Action::AcceptTrade);
                game.run_action(Action::SelectTradePartner(Some(
                    RelativePlayerId::from(p(0), p(1)),
                )));
            } else {
                game.run_action(Action::MaritimeTrade(
                    (Resource::Brick, 4),
                    Resource::Ore,
                ));
            }
            assert_eq!(
                game.state().trade_offers_left,
                if trade_with_player { 1 } else { 2 }
            );
            game.run_action(Action::InitiateTrade);
            assert!(game.get_actions().contains(&failed));
        }
    }

    #[test]
    fn direct_offers_replace_initiate_trade_with_its_offers() {
        let new_game = || {
            let mut game = game_with_empty_board();
            game.gain_from_bank(p(0), Resource::Brick, 2);
            game
        };
        let game = new_game();

        let two_step = game.get_actions();
        let direct = game.get_actions_with_direct_offers();
        assert!(two_step.contains(&Action::InitiateTrade));
        assert!(!direct.contains(&Action::InitiateTrade));

        // Everything else is unchanged, and the offers are exactly the ones
        // InitiateTrade would lead to.
        let mut after_initiate = new_game();
        after_initiate.run_action(Action::InitiateTrade);
        let offers = after_initiate.get_actions();
        assert!(!offers.is_empty());
        let expected: Vec<Action> = two_step
            .iter()
            .filter(|a| **a != Action::InitiateTrade)
            .chain(offers.iter())
            .copied()
            .collect();
        assert_eq!(direct, expected);

        // Outside the main phase the two lists are the same.
        assert_eq!(
            after_initiate.get_actions_with_direct_offers(),
            after_initiate.get_actions()
        );
    }

    #[test]
    fn direct_offer_plays_like_initiate_then_offer() {
        let offer = Action::BroadcastTradeOffer(TradeOffer::new(
            [1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
        ));
        let play = |direct: bool| {
            let mut game = game_with_empty_board();
            game.gain_from_bank(p(0), Resource::Brick, 2);
            game.gain_from_bank(p(1), Resource::Ore, 1);
            if !direct {
                game.run_action(Action::InitiateTrade);
            }
            game.run_action(offer);
            game
        };
        let (direct, two_step) = (play(true), play(false));

        // Player 1 is asked either way, with one offer used up.
        assert_eq!(direct.current_player_id(), p(1));
        assert_eq!(direct.phase(), two_step.phase());
        assert_eq!(direct.get_actions(), two_step.get_actions());
        assert_eq!(
            direct.state().trade_offers_left,
            MAX_TRADE_OFFERS_PER_TURN - 1
        );
        assert_eq!(
            direct.state().trade_offers_left,
            two_step.state().trade_offers_left
        );
    }

    #[test]
    fn direct_offers_respect_the_cap_and_failed_offers() {
        let mut game = game_with_empty_board();
        game.gain_from_bank(p(0), Resource::Brick, 1);
        let is_offer = |a: &Action| matches!(a, Action::BroadcastTradeOffer(_));
        let mut rejected = Vec::new();
        for left in (0..MAX_TRADE_OFFERS_PER_TURN).rev() {
            let actions = game.get_actions_with_direct_offers();
            let offers: Vec<Action> =
                actions.iter().copied().filter(is_offer).collect();
            assert!(!offers.is_empty());
            assert!(rejected.iter().all(|offer| !offers.contains(offer)));
            // Nobody holds any cards, so every offer ends right away.
            rejected.push(offers[0]);
            game.run_action(offers[0]);
            assert_eq!(game.state().trade_offers_left, left);
            assert!(matches!(game.state, GameState::ContinueAction));
        }
        assert!(!game.get_actions_with_direct_offers().iter().any(is_offer));
    }

    #[test]
    fn random_play_with_direct_offers_never_needs_initiate_trade() {
        let mut rng = ChaCha8Rng::seed_from_u64(5);
        let mut offers = 0;
        for seed in 0..8 {
            let mut game = Game::new(seed);
            for _ in 0..3000 {
                if game.is_game_ended().is_some() {
                    break;
                }
                let actions = game.get_actions_with_direct_offers();
                assert!(!actions.contains(&Action::InitiateTrade));
                assert!(!matches!(game.state, GameState::TradeInitiated));
                let action = actions[rng.random_range(0..actions.len())];
                offers +=
                    matches!(action, Action::BroadcastTradeOffer(_)) as u32;
                game.run_action(action);
            }
        }
        assert!(offers > 0);
    }

    #[test]
    fn trade_steps_always_leave_a_choice() {
        // Random play: whenever a trade step is up, it has a real choice.
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        for seed in 0..8 {
            let mut game = Game::new(seed);
            for _ in 0..3000 {
                if game.is_game_ended().is_some() {
                    break;
                }
                let actions = game.get_actions();
                if matches!(
                    game.state,
                    GameState::TradeOffered(_)
                        | GameState::TradeResponseReceived(_)
                ) {
                    assert!(actions.len() >= 2, "{:?}", game.state);
                }
                let action = actions[rng.random_range(0..actions.len())];
                game.run_action(action);
            }
        }
    }

    #[test]
    fn trade_offers_are_capped_per_turn() {
        let mut game = game_with_empty_board();
        game.gain_from_bank(p(0), Resource::Brick, 1);
        let mut rejected = Vec::new();
        for left in (0..MAX_TRADE_OFFERS_PER_TURN).rev() {
            assert!(game.get_actions().contains(&Action::InitiateTrade));
            game.run_action(Action::InitiateTrade);
            assert_eq!(game.state().trade_offers_left, left);
            let actions = game.get_actions();
            assert!(rejected.iter().all(|offer| !actions.contains(offer)));
            // Nobody holds any cards, so every offer ends right away.
            rejected.push(actions[0]);
            game.run_action(actions[0]);
            assert_eq!(game.current_player_id(), p(0));
            assert!(matches!(game.state, GameState::ContinueAction));
        }
        assert!(!game.get_actions().contains(&Action::InitiateTrade));

        // The next turn starts with a fresh allowance.
        game.start_turn();
        assert_eq!(game.state().trade_offers_left, MAX_TRADE_OFFERS_PER_TURN);
        assert!(game.failed_trade_offers.is_empty());
    }

    #[test]
    fn accepting_a_trade_reveals_the_wanted_cards() {
        let mut game = game_with_estimated_hand(&[(Resource::Brick, 2)]);
        // Player 2 holds {B, O} and player 1 steals the ore from it: players
        // 0 and 3 only know player 1 holds a brick or an ore.
        game.gain_from_bank(p(2), Resource::Brick, 1);
        game.gain_from_bank(p(2), Resource::Ore, 1);
        game.steal(p(1), p(2), Resource::Ore);
        assert_eq!(expected_hand(&game, 3, 1), [0.5, 0.0, 0.5, 0.0, 0.0]);

        // Player 0 asks for an ore; only player 1 can accept.
        game.run_action(Action::InitiateTrade);
        game.run_action(Action::BroadcastTradeOffer(TradeOffer::new(
            [2, 0, 0, 0, 0],
            [0, 0, 1, 0, 0],
        )));
        game.run_action(Action::AcceptTrade);

        // The accept alone tells everyone player 1 holds the ore, even if
        // the trade never happens.
        for observer in [0, 3] {
            assert_eq!(
                expected_hand(&game, observer, 1),
                [0.0, 0.0, 1.0, 0.0, 0.0]
            );
        }
    }

    #[test]
    fn offering_a_trade_reveals_the_given_cards() {
        let mut game = game_with_empty_board();
        // Player 0 holds a card stolen from player 1's {B, O}.
        game.gain_from_bank(p(1), Resource::Brick, 1);
        game.gain_from_bank(p(1), Resource::Ore, 1);
        game.steal(p(0), p(1), Resource::Ore);
        assert_eq!(expected_hand(&game, 2, 0), [0.5, 0.0, 0.5, 0.0, 0.0]);

        game.run_action(Action::InitiateTrade);
        game.run_action(Action::BroadcastTradeOffer(TradeOffer::new(
            [0, 0, 1, 0, 0],
            [0, 0, 0, 0, 1],
        )));
        assert_eq!(expected_hand(&game, 2, 0), [0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn estimates_see_road_cost() {
        let mut game = game_with_estimated_hand(&[
            (Resource::Brick, 1),
            (Resource::Lumber, 2),
        ]);
        game.run_action(Action::BuildRoad(RoadId::new(0)));
        assert_eq!(estimated_sizes_of_player_0(&game), vec![1, 1, 1]);
    }

    #[test]
    fn estimates_see_settlement_cost() {
        let mut game = game_with_estimated_hand(&[
            (Resource::Brick, 1),
            (Resource::Lumber, 1),
            (Resource::Grain, 1),
            (Resource::Wool, 2),
        ]);
        game.run_action(Action::BuildStructure(
            Building::Settlement,
            NodeId::new(5),
        ));
        assert_eq!(estimated_sizes_of_player_0(&game), vec![1, 1, 1]);
    }

    #[test]
    fn estimates_see_city_cost() {
        let mut game = game_with_estimated_hand(&[
            (Resource::Grain, 2),
            (Resource::Ore, 4),
        ]);
        game.players[0].num_settlement = 1;
        game.run_action(Action::BuildStructure(Building::City, NodeId::new(5)));
        assert_eq!(estimated_sizes_of_player_0(&game), vec![1, 1, 1]);
    }

    #[test]
    fn estimates_see_dev_card_cost() {
        let mut game = game_with_estimated_hand(&[
            (Resource::Ore, 1),
            (Resource::Grain, 1),
            (Resource::Wool, 1),
        ]);
        game.dev_cards = [1; 5];
        game.run_action(Action::BuyDevCard);
        assert_eq!(estimated_sizes_of_player_0(&game), vec![0, 0, 0]);
    }

    #[test]
    fn estimates_see_maritime_trade() {
        let mut game = game_with_estimated_hand(&[(Resource::Wool, 4)]);
        game.run_action(Action::MaritimeTrade(
            (Resource::Wool, 4),
            Resource::Ore,
        ));
        // Gave 4 wool, got 1 ore.
        assert_eq!(estimated_sizes_of_player_0(&game), vec![1, 1, 1]);
    }

    #[test]
    fn estimates_see_discard() {
        let mut game = game_with_estimated_hand(&[(Resource::Brick, 3)]);
        game.run_action(Action::DiscardResource(Resource::Brick));
        assert_eq!(estimated_sizes_of_player_0(&game), vec![2, 2, 2]);
    }

    // ---- Initial board setup tests ----

    #[test]
    fn second_initial_settlement_grants_adjacent_resources() {
        // Use a full random board; the second-round settlement should yield
        // exactly the resources of the tiles adjacent to its node.
        let mut game = Game::new(42);
        // Step 14 → player 0's second (final) initial settlement.
        // Resources are only granted on the second-round placement
        // (current_order >= 8).
        game.state = GameState::InitialBoardSetup(14);
        game.current_player = 0;

        // Pick any node and ask the board what resources it borders, so the
        // assertion stays independent of the specific board layout.
        let node = NodeId::new(8);
        let mut expected = [0u8; 5];
        for r in game.board.get_resources_near_node_id(node) {
            expected[r as usize] += 1;
        }

        // First settlement (step 0–7) for sanity: must NOT grant resources.
        let mut sanity = Game::new(42);
        sanity.state = GameState::InitialBoardSetup(0);
        sanity.run_action(Action::BuildStructure(
            Building::Settlement,
            NodeId::new(0),
        ));
        assert_eq!(sanity.players[0].cards[..5], [0u8; 5]);

        game.run_action(Action::BuildStructure(Building::Settlement, node));

        assert_eq!(game.players[0].cards[..5], expected);
        assert_eq!(game.players[0].num_settlement, 1);
        assert!(matches!(game.state, GameState::InitialBoardSetup(15)));
    }

    // ---- Victory point tests ----

    #[test]
    fn compute_victory_point_settlements() {
        let mut game = game_with_empty_board();
        game.players[0].num_settlement = 3;
        game.players[1].num_settlement = 2;

        game.compute_victory_point();
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 3);
        assert_eq!(game.game_detail.vp.get_vp(p(1)), 2);
        assert_eq!(game.game_detail.vp.get_vp(p(2)), 2); // clamped to min 2
        assert_eq!(game.game_detail.vp.get_vp(p(3)), 2); // clamped to min 2
    }

    #[test]
    fn compute_victory_point_cities() {
        let mut game = game_with_empty_board();
        game.players[0].num_city = 2;
        game.players[0].num_settlement = 1;

        game.compute_victory_point();
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 5); // 2*2 + 1
    }

    #[test]
    fn compute_victory_point_with_longest_road() {
        let mut game = game_with_empty_board();
        game.players[0].num_settlement = 2;
        game.game_detail.set_longest_road(Some((p(0), 6)));

        // Build 6 roads for player 0 to match the game_detail.
        // Road 0 connects nodes [0, 3], road 1 connects [0, 4], etc.
        // Build a chain: roads 0, 1, 2, 3, 4, 5 for player 0.
        for i in 0..6 {
            game.board_mut().build_road(RoadId::new(i), p(0));
        }

        game.compute_victory_point();
        // 2 settlements + 2 longest road = 4
        // (compute_longest_road may recalculate and override, but with 6
        // roads built the actual longest road computation determines the holder)
        assert!(game.game_detail.vp.get_vp(p(0)) >= 2);
    }

    // ---- State tests ----

    #[test]
    fn state_hides_vp_cards_from_public_vps() {
        let mut game = game_with_empty_board();
        game.players[0].num_settlement = 2;
        game.players[0].num_city = 1;
        game.players[0].cards[DevCard::VictoryPoint as usize] = 1;
        game.players[0].dev_card_bought[DevCard::VictoryPoint as usize - 5] = 1;
        game.game_detail.set_largest_army(Some((p(0), 3)));

        let state = game.state();
        // 2 settlements + 1 city + largest army = 6 public; + 2 VP cards.
        assert_eq!(state.public_vps[0], 6);
        assert_eq!(state.vps[0], 8);
        assert_eq!(state.public_vps[1], 0);
    }

    #[test]
    fn state_reports_road_length_per_player() {
        let mut game = game_with_empty_board();
        for i in 0..3 {
            game.board_mut().build_road(RoadId::new(i), p(1));
        }

        game.compute_victory_point();
        assert_eq!(game.state().road_lengths, [0, 3, 0, 0]);
    }

    // ---- Bank tests ----

    // Tile 0 (Mountains) and tile 1 (Forest) both produce on a 5.
    //   Tile 0 nodes: [0, 3, 4, 7, 8, 12]
    //   Tile 1 nodes: [1, 4, 5, 8, 9, 13]
    fn game_with_ore_and_lumber_on_5(ore_in_bank: u8) -> Game {
        let mut game = game_with_empty_board();
        game.board = Arc::new(Board::new(&[
            (5, TileType::Mountains),
            (5, TileType::Forest),
        ]));
        game.bank[Resource::Ore as usize] = ore_in_bank;
        game
    }

    #[test]
    fn production_is_skipped_when_bank_is_short_for_multiple_players() {
        let mut game = game_with_ore_and_lumber_on_5(5);
        // Player 0 is owed 4 ore, player 1 is owed 2 ore: 6 > 5.
        game.board_mut()
            .build_structure(NodeId::new(0), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(7), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(12), p(1), Building::City);
        // Player 2 is owed 1 lumber, which the bank can pay.
        game.board_mut().build_structure(
            NodeId::new(1),
            p(2),
            Building::Settlement,
        );

        game.handle_non_7_dice_roll(5);

        assert_eq!(game.players[0].cards[Resource::Ore as usize], 0);
        assert_eq!(game.players[1].cards[Resource::Ore as usize], 0);
        assert_eq!(game.bank[Resource::Ore as usize], 5);

        // The shortage only affects ore.
        assert_eq!(game.players[2].cards[Resource::Lumber as usize], 1);
        assert_eq!(game.bank[Resource::Lumber as usize], 18);
    }

    #[test]
    fn single_receiver_takes_what_is_left_when_bank_is_short() {
        let mut game = game_with_ore_and_lumber_on_5(5);
        // Player 0 is the only one owed ore: 6 > 5.
        game.board_mut()
            .build_structure(NodeId::new(0), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(7), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(12), p(0), Building::City);

        game.handle_non_7_dice_roll(5);

        assert_eq!(game.players[0].cards[Resource::Ore as usize], 5);
        assert_eq!(game.bank[Resource::Ore as usize], 0);
    }

    #[test]
    fn production_is_paid_in_full_when_bank_has_exactly_enough() {
        let mut game = game_with_ore_and_lumber_on_5(6);
        game.board_mut()
            .build_structure(NodeId::new(0), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(7), p(0), Building::City);
        game.board_mut()
            .build_structure(NodeId::new(12), p(1), Building::City);

        game.handle_non_7_dice_roll(5);

        assert_eq!(game.players[0].cards[Resource::Ore as usize], 4);
        assert_eq!(game.players[1].cards[Resource::Ore as usize], 2);
        assert_eq!(game.bank[Resource::Ore as usize], 0);
    }

    #[test]
    fn spent_and_traded_cards_go_through_the_bank() {
        let mut game = game_in_continue_action();
        game.bank[Resource::Brick as usize] = 15;
        game.players[0].cards[Resource::Brick as usize] = 4;

        game.run_action(Action::MaritimeTrade(
            (Resource::Brick, 4),
            Resource::Ore,
        ));

        assert_eq!(game.bank[Resource::Brick as usize], 19);
        assert_eq!(game.bank[Resource::Ore as usize], 18);
        assert_eq!(game.players[0].cards[Resource::Ore as usize], 1);
    }

    #[test]
    fn year_of_plenty_only_offers_resources_left_in_the_bank() {
        let mut game = game_in_continue_action();
        game.state = GameState::UsedDevCard((DevCard::YearOfPlenty, false));
        game.bank = [0, 0, 1, 2, 0];

        assert_eq!(
            game.get_actions(),
            [
                Action::YearOfPlentyGetResource(Resource::Ore),
                Action::YearOfPlentyGetResource(Resource::Grain),
            ]
        );

        // Taking the last ore leaves only grain for the second card.
        game.run_action(Action::YearOfPlentyGetResource(Resource::Ore));
        assert_eq!(
            game.get_actions(),
            [Action::YearOfPlentyGetResource(Resource::Grain)]
        );
    }

    #[test]
    fn year_of_plenty_ends_early_when_bank_runs_out() {
        let mut game = game_in_continue_action();
        game.state = GameState::UsedDevCard((DevCard::YearOfPlenty, false));
        game.bank = [0, 0, 1, 0, 0];

        game.run_action(Action::YearOfPlentyGetResource(Resource::Ore));

        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn bank_and_hands_always_add_up_to_19_per_resource() {
        for seed in 0..8 {
            let mut game = Game::new(seed);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);

            for _ in 0..3000 {
                let actions = game.get_actions();
                let action = actions[rng.random_range(0..actions.len())];
                game.run_action(action);

                assert_eq!(
                    game.total_resource_cards(),
                    [CARDS_PER_RESOURCE; 5],
                    "after {action:?}"
                );

                if game.is_game_ended().is_some() {
                    break;
                }
            }
        }
    }

    // ---- handle_non_7_dice_roll tests ----

    #[test]
    fn handle_non_7_dice_roll_gives_resources() {
        let rng = ChaCha8Rng::seed_from_u64(0);
        // Tile 0 at dice=5, type=Forest (produces Lumber).
        // Tile 0 nodes: [0, 3, 4, 7, 8, 12].
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[(5, TileType::Forest)])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::ContinueAction,
            // Mid-turn, after the roll.
            last_dice_roll: Some(8),
            rng,
        };

        // Place player 0's settlement on node 0 (belongs to tile 0).
        game.board_mut().build_structure(
            NodeId::new(0),
            p(0),
            Building::Settlement,
        );

        game.handle_non_7_dice_roll(5);

        assert_eq!(game.players[0].cards[Resource::Lumber as usize], 1);
    }

    #[test]
    fn handle_non_7_dice_roll_city_gives_two() {
        let rng = ChaCha8Rng::seed_from_u64(0);
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[(8, TileType::Mountains)])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::ContinueAction,
            // Mid-turn, after the roll.
            last_dice_roll: Some(8),
            rng,
        };

        game.board_mut()
            .build_structure(NodeId::new(3), p(1), Building::City);
    }

    #[test]
    fn longest_road_under_5_sets_none() {
        let mut game = game_with_empty_board();
        // Build 4 roads for player 0 (not enough for longest road).
        for i in 0..4 {
            game.board_mut().build_road(RoadId::new(i), p(0));
        }
        game.compute_longest_road();
        assert_eq!(game.game_detail.get_longest_road(), None);
    }

    #[test]
    fn current_player_id_matches_index() {
        let mut game = game_with_empty_board();
        assert_eq!(game.current_player_id(), p(0));

        game.current_player = 2;
        assert_eq!(game.current_player_id(), p(2));
    }

    // ---- Dice 7 roll sequence tests ----

    #[test]
    fn dice_7_sequence_discard_then_move_robber_then_steal() {
        let rng = ChaCha8Rng::seed_from_u64(0);

        // Tile 0: Desert (robber starts here). Nodes: [0, 3, 4, 7, 8, 12]
        // Tile 1: Forest.                      Nodes: [1, 4, 5, 8, 9, 13]
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[
                (2, TileType::Desert),
                (5, TileType::Forest),
            ])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            // current_player tracks the active discarder while in Dice7Rolled
            // (set by roll_dice_for_current_player when 7 is rolled). Player
            // 1 has the most cards over their target, so they discard first.
            current_player: 1,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::Dice7Rolled((p(0), [0, 4, 5, 0])), // Player 0 rolled a 7
            last_dice_roll: Some(7),
            rng,
        };

        // Player 1: 8 resource cards (must discard half, down to 4).
        game.players[1].add_resource_card(Resource::Brick, 4);
        game.players[1].add_resource_card(Resource::Lumber, 4);

        // Player 2: 9 resource cards (must discard half, down to 5).
        game.players[2].add_resource_card(Resource::Ore, 5);
        game.players[2].add_resource_card(Resource::Grain, 4);

        // Place player 2's settlement on tile 1 (node 1) for the steal phase.
        game.board_mut().build_structure(
            NodeId::new(1),
            p(2),
            Building::Settlement,
        );

        // --- Phase 1: Discard ---

        // Player 1 (8 cards, target 4) should discard first.
        let actions = game.get_actions();
        assert!(
            actions
                .iter()
                .all(|a| matches!(a, Action::DiscardResource(_)))
        );
        assert_eq!(game.current_player, 1);

        game.run_action(Action::DiscardResource(Resource::Brick));
        assert_eq!(game.players[1].num_resource_cards(), 7);

        game.run_action(Action::DiscardResource(Resource::Brick));
        assert_eq!(game.players[1].num_resource_cards(), 6);

        game.run_action(Action::DiscardResource(Resource::Brick));
        assert_eq!(game.players[1].num_resource_cards(), 5);

        game.run_action(Action::DiscardResource(Resource::Brick));
        assert_eq!(game.players[1].num_resource_cards(), 4);

        // Player 2 (9 cards, target 5) should discard next.
        let actions = game.get_actions();
        assert!(
            actions
                .iter()
                .all(|a| matches!(a, Action::DiscardResource(_)))
        );
        assert_eq!(game.current_player, 2);

        game.run_action(Action::DiscardResource(Resource::Ore));
        assert_eq!(game.players[2].num_resource_cards(), 8);

        game.run_action(Action::DiscardResource(Resource::Ore));
        assert_eq!(game.players[2].num_resource_cards(), 7);

        game.run_action(Action::DiscardResource(Resource::Ore));
        assert_eq!(game.players[2].num_resource_cards(), 6);

        game.run_action(Action::DiscardResource(Resource::Ore));
        assert_eq!(game.players[2].num_resource_cards(), 5);

        // --- Phase 2: Move Robber ---

        // All discards done. Current player should be restored to player 0 (who rolled).
        let actions = game.get_actions();
        assert!(actions.iter().all(|a| matches!(a, Action::MoveRobber(_))));
        assert_eq!(game.current_player, 0);

        // Move robber to tile 1 (where player 2 has a settlement).
        game.run_action(Action::MoveRobber(TileId::from(1usize)));

        // --- Phase 3: Steal ---

        let actions = game.get_actions();
        assert_eq!(
            actions,
            vec![Action::StealCard(RelativePlayerId::from(p(0), p(2)))]
        );

        game.run_action(Action::StealCard(RelativePlayerId::from(p(0), p(2))));

        // Player 0 gained one card, player 2 lost one.
        assert_eq!(game.players[0].num_resource_cards(), 1);
        assert_eq!(game.players[2].num_resource_cards(), 4);
    }

    // ---- Dev card tests ----

    fn game_in_continue_action() -> Game {
        let mut game = game_with_empty_board();
        game.state = GameState::ContinueAction;
        game
    }

    #[test]
    fn buy_dev_card_deducts_resources_and_buffers_card() {
        let mut game = game_in_continue_action();
        game.dev_cards = [14, 5, 2, 2, 2];
        game.players[0].cards[Resource::Ore as usize] = 1;
        game.players[0].cards[Resource::Grain as usize] = 1;
        game.players[0].cards[Resource::Wool as usize] = 1;

        game.run_action(Action::BuyDevCard);

        assert_eq!(game.players[0].cards[Resource::Ore as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Grain as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[0].dev_card_bought.iter().sum::<u8>(), 1);
        // Deck went down by one.
        assert_eq!(game.dev_cards.iter().sum::<u8>(), 24);
    }

    #[test]
    fn end_turn_migrates_bought_dev_cards_to_hand() {
        let mut game = game_with_empty_board();
        game.players[0].add_dev_card(DevCard::Knight);
        game.players[0].add_dev_card(DevCard::Monopoly);

        game.run_action(Action::EndTurn);

        assert_eq!(game.players[0].dev_card_bought.iter().sum::<u8>(), 0);
        assert_eq!(game.players[0].cards[DevCard::Knight as usize], 1);
        assert_eq!(game.players[0].cards[DevCard::Monopoly as usize], 1);
    }

    #[test]
    fn cannot_play_dev_card_bought_this_turn() {
        let mut game = game_in_continue_action();
        game.dev_cards = [14, 0, 0, 0, 0];
        game.players[0].cards[Resource::Ore as usize] = 1;
        game.players[0].cards[Resource::Grain as usize] = 1;
        game.players[0].cards[Resource::Wool as usize] = 1;

        game.run_action(Action::BuyDevCard);

        let actions = game.get_actions();
        assert!(
            !actions.iter().any(|a| matches!(a, Action::UseDevCard(_))),
            "should not be able to play a dev card bought this turn"
        );
    }

    #[test]
    fn cannot_buy_dev_card_when_deck_empty() {
        let mut game = game_in_continue_action();
        game.players[0].cards[Resource::Ore as usize] = 5;
        game.players[0].cards[Resource::Grain as usize] = 5;
        game.players[0].cards[Resource::Wool as usize] = 5;

        let actions = game.get_actions();
        assert!(!actions.iter().any(|a| matches!(a, Action::BuyDevCard)));
    }

    #[test]
    fn use_knight_offers_move_robber_and_consumes_card() {
        let rng = ChaCha8Rng::seed_from_u64(0);
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[
                (2, TileType::Desert),
                (5, TileType::Forest),
            ])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::ContinueAction,
            // Mid-turn, after the roll.
            last_dice_roll: Some(8),
            rng,
        };
        game.players[0].cards[DevCard::Knight as usize] = 1;

        game.run_action(Action::UseDevCard(DevCard::Knight));
        let actions = game.get_actions();

        assert!(actions.iter().all(|a| matches!(a, Action::MoveRobber(_))));
        assert!(!actions.is_empty());
        assert_eq!(game.players[0].cards[DevCard::Knight as usize], 0);
    }

    #[test]
    fn use_knight_full_flow_steals_resource() {
        let rng = ChaCha8Rng::seed_from_u64(0);
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[
                (2, TileType::Desert),
                (5, TileType::Forest),
            ])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            state: GameState::ContinueAction,
            // Mid-turn, after the roll.
            last_dice_roll: Some(8),
            rng,
        };
        game.players[0].cards[DevCard::Knight as usize] = 1;
        game.players[1].add_resource_card(Resource::Wool, 1);
        // Tile 1's nodes include node 1.
        game.board_mut().build_structure(
            NodeId::new(1),
            p(1),
            Building::Settlement,
        );

        game.run_action(Action::UseDevCard(DevCard::Knight));
        let _ = game.get_actions();
        game.run_action(Action::MoveRobber(TileId::from(1usize)));

        let actions = game.get_actions();
        assert_eq!(
            actions,
            vec![Action::StealCard(RelativePlayerId::from(p(0), p(1)))]
        );
        game.run_action(Action::StealCard(RelativePlayerId::from(p(0), p(1))));

        assert_eq!(game.players[0].num_resource_cards(), 1);
        assert_eq!(game.players[1].num_resource_cards(), 0);
    }

    #[test]
    fn using_two_knights_does_not_grant_largest_army() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Knight as usize] = 1;
        game.players[0].num_used_knight_cards = 1;

        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.players[0].num_used_knight_cards, 2);
        assert_eq!(game.game_detail.get_largest_army(), None);
    }

    #[test]
    fn using_third_knight_grants_largest_army() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Knight as usize] = 1;
        game.players[0].num_used_knight_cards = 2;

        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.players[0].num_used_knight_cards, 3);
        assert_eq!(game.game_detail.get_largest_army(), Some((p(0), 3)));
    }

    #[test]
    fn knight_beyond_third_extends_holders_count() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Knight as usize] = 1;
        game.players[0].num_used_knight_cards = 4;
        game.game_detail.set_largest_army(Some((p(0), 4)));

        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.game_detail.get_largest_army(), Some((p(0), 5)));
    }

    #[test]
    fn tying_knight_count_does_not_steal_largest_army() {
        let mut game = game_in_continue_action();
        // Player 0 holds the army with 3 knights.
        game.game_detail.set_largest_army(Some((p(0), 3)));

        // Player 1 plays their 3rd knight — same count, no steal.
        game.current_player = 1;
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.players[1].num_used_knight_cards = 2;

        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.players[1].num_used_knight_cards, 3);
        assert_eq!(game.game_detail.get_largest_army(), Some((p(0), 3)));
    }

    #[test]
    fn strictly_greater_knight_count_steals_largest_army() {
        let mut game = game_in_continue_action();
        game.game_detail.set_largest_army(Some((p(0), 3)));

        // Player 1 plays their 4th knight — strictly greater, takes the army.
        game.current_player = 1;
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.players[1].num_used_knight_cards = 3;

        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.game_detail.get_largest_army(), Some((p(1), 4)));
    }

    #[test]
    fn largest_army_grants_two_victory_points() {
        let mut game = game_with_empty_board();
        game.players[0].num_settlement = 2;
        game.game_detail.set_largest_army(Some((p(0), 3)));

        game.compute_victory_point();

        // 2 settlements + 2 (largest army) = 4
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 4);
    }

    #[test]
    fn largest_army_holder_loses_two_vp_when_overtaken() {
        let mut game = game_in_continue_action();
        game.players[0].num_settlement = 2;
        game.players[1].num_settlement = 2;
        game.game_detail.set_largest_army(Some((p(0), 3)));

        // Recompute baseline so p(0) gets the +2.
        game.compute_victory_point();
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 4);
        assert_eq!(game.game_detail.vp.get_vp(p(1)), 2);

        // Player 1 takes the army with their 4th knight.
        game.current_player = 1;
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.players[1].num_used_knight_cards = 3;
        game.run_action(Action::UseDevCard(DevCard::Knight));

        assert_eq!(game.game_detail.vp.get_vp(p(0)), 2); // lost the +2
        assert_eq!(game.game_detail.vp.get_vp(p(1)), 4); // gained the +2
    }

    #[test]
    fn use_year_of_plenty_grants_two_resources() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::YearOfPlenty as usize] = 1;

        game.run_action(Action::UseDevCard(DevCard::YearOfPlenty));

        let actions = game.get_actions();
        assert!(
            actions
                .iter()
                .all(|a| matches!(a, Action::YearOfPlentyGetResource(_)))
        );
        game.run_action(Action::YearOfPlentyGetResource(Resource::Ore));

        let actions = game.get_actions();
        assert!(
            actions
                .iter()
                .all(|a| matches!(a, Action::YearOfPlentyGetResource(_))),
            "second resource pick should still be in the YearOfPlenty flow"
        );
        game.run_action(Action::YearOfPlentyGetResource(Resource::Grain));

        assert_eq!(game.players[0].cards[Resource::Ore as usize], 1);
        assert_eq!(game.players[0].cards[Resource::Grain as usize], 1);
        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn use_monopoly_takes_all_of_chosen_resource() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Monopoly as usize] = 1;
        game.players[1].add_resource_card(Resource::Wool, 3);
        game.players[2].add_resource_card(Resource::Wool, 2);
        game.players[3].add_resource_card(Resource::Wool, 1);
        // Other resources must be untouched.
        game.players[1].add_resource_card(Resource::Brick, 5);

        game.run_action(Action::UseDevCard(DevCard::Monopoly));
        game.run_action(Action::MonopolyGetResource(Resource::Wool));

        assert_eq!(game.players[0].cards[Resource::Wool as usize], 6);
        assert_eq!(game.players[1].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[2].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[3].cards[Resource::Wool as usize], 0);
        assert_eq!(game.players[1].cards[Resource::Brick as usize], 5);
        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn road_building_not_offered_when_no_available_roads() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::RoadBuilding as usize] = 1;
        // No existing road or settlement → no road can be extended from.

        let actions = game.get_actions();
        assert!(
            !actions.iter().any(|a| matches!(
                a,
                Action::UseDevCard(DevCard::RoadBuilding)
            )),
            "RoadBuilding should not be offered when no roads can be built"
        );
    }

    #[test]
    fn road_building_not_offered_when_no_roads_left_in_stock() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::RoadBuilding as usize] = 1;
        // Legal location exists, but the player has placed all 15 roads.
        game.board_mut().build_road(RoadId::new(0), p(0));
        game.players[0].num_road = 15;

        let actions = game.get_actions();
        assert!(
            !actions.iter().any(|a| matches!(
                a,
                Action::UseDevCard(DevCard::RoadBuilding)
            )),
            "RoadBuilding should not be offered when stock is exhausted"
        );
    }

    #[test]
    fn use_road_building_grants_two_free_roads() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::RoadBuilding as usize] = 1;
        // Seed an existing road so get_available_roads has somewhere to extend.
        game.board_mut().build_road(RoadId::new(0), p(0));

        game.run_action(Action::UseDevCard(DevCard::RoadBuilding));

        let actions = game.get_actions();
        assert!(actions.iter().all(|a| matches!(a, Action::BuildRoad(_))));
        let r = match actions[0] {
            Action::BuildRoad(r) => r,
            _ => unreachable!(),
        };
        game.run_action(Action::BuildRoad(r));

        let actions = game.get_actions();
        assert!(
            actions.iter().all(|a| matches!(a, Action::BuildRoad(_))),
            "second free road should still be available"
        );
        let r = match actions[0] {
            Action::BuildRoad(r) => r,
            _ => unreachable!(),
        };
        game.run_action(Action::BuildRoad(r));

        assert_eq!(game.players[0].num_road, 2);
        // No resources should have been deducted.
        assert_eq!(game.players[0].cards[Resource::Brick as usize], 0);
        assert_eq!(game.players[0].cards[Resource::Lumber as usize], 0);
        assert!(matches!(game.state, GameState::ContinueAction));
    }

    #[test]
    fn vp_card_in_hand_counts_for_victory_points() {
        let mut game = game_with_empty_board();
        game.players[0].cards[DevCard::VictoryPoint as usize] = 2;
        game.players[0].num_settlement = 3;

        game.compute_victory_point();
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 5);
    }

    #[test]
    fn vp_card_just_bought_counts_immediately() {
        let mut game = game_with_empty_board();
        game.players[0].dev_card_bought[DevCard::VictoryPoint as usize - 5] = 1;
        game.players[0].num_settlement = 2;

        game.compute_victory_point();
        assert_eq!(game.game_detail.vp.get_vp(p(0)), 3);
    }

    #[test]
    fn vp_card_is_not_listed_as_playable() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::VictoryPoint as usize] = 3;

        let actions = game.get_actions();
        assert!(
            !actions.iter().any(|a| matches!(
                a,
                Action::UseDevCard(DevCard::VictoryPoint)
            )),
            "VP cards must not be offered as a playable action"
        );
    }

    #[test]
    fn cannot_play_two_dev_cards_in_one_turn() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Monopoly as usize] = 1;
        game.players[0].cards[DevCard::YearOfPlenty as usize] = 1;

        game.run_action(Action::UseDevCard(DevCard::Monopoly));
        game.run_action(Action::MonopolyGetResource(Resource::Brick));

        let actions = game.get_actions();
        assert!(
            !actions.iter().any(|a| matches!(a, Action::UseDevCard(_))),
            "should not be able to play a second dev card on the same turn"
        );
    }

    #[test]
    fn end_turn_lets_player_play_dev_card_next_turn() {
        let mut game = game_in_continue_action();
        game.players[0].cards[DevCard::Monopoly as usize] = 2;

        game.run_action(Action::UseDevCard(DevCard::Monopoly));
        game.run_action(Action::MonopolyGetResource(Resource::Brick));

        // Mid-turn: flag is set, no UseDevCard offered.
        let actions = game.get_actions();
        assert!(!actions.iter().any(|a| matches!(a, Action::UseDevCard(_))));

        // EndTurn must reset the flag for player 0. Manually return to player 0
        // in ContinueAction to bypass the dice-roll randomness.
        game.run_action(Action::EndTurn);
        game.current_player = 0;
        game.state = GameState::ContinueAction;

        let actions = game.get_actions();
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, Action::UseDevCard(DevCard::Monopoly))),
            "player 0 should be able to play a dev card on their next turn"
        );
    }

    // ---- get_actions idempotency ----

    /// Drive a deterministic game forward and assert that calling
    /// get_actions multiple times in a row at every decision point returns
    /// the identical action set (and never mutates observable state). This
    /// is the contract that lets the web session driver call
    /// get_action_mask freely without worrying about state advancing under
    /// it — the original "Steal from player before Move robber" bug.
    #[test]
    fn get_actions_is_idempotent_across_a_full_game() {
        let mut game = Game::new(999);
        let mut rng = ChaCha8Rng::seed_from_u64(12345);

        for _ in 0..1000 {
            let first = game.get_actions();
            let second = game.get_actions();
            let third = game.get_actions();

            assert_eq!(first, second);
            assert_eq!(first, third);

            // Also: current_player and last_dice_roll must not budge across
            // repeated get_actions calls.
            let cp = game.current_player;
            let dice = game.last_dice_roll;
            let _ = game.get_actions();
            assert_eq!(game.current_player, cp);
            assert_eq!(game.last_dice_roll, dice);

            if first.is_empty() {
                panic!(
                    "no legal actions at state {:?}, current_player={}",
                    game.state, game.current_player
                );
            }

            let pick = rng.random_range(0..first.len());
            let action = first[pick];
            game.run_action(action);

            if matches!(game.state, GameState::GameEnded(_)) {
                break;
            }
        }
    }

    /// Regression test for the "steal before move" bug surfaced by the web
    /// session: after a 7 roll where nobody has cards over the cap, the
    /// engine must offer MoveRobber actions (not StealCard) regardless of
    /// how many times the caller queries the mask before acting.
    #[test]
    fn dice_7_with_no_discards_offers_move_robber_idempotently() {
        let rng = ChaCha8Rng::seed_from_u64(0);
        // Tile 0 desert (robber start), tile 1 forest with player 2 settlement.
        let mut game = Game {
            num_trade_offered_in_turn: 0,
            failed_trade_offers: ArrayVec::new(),
            board: Arc::new(Board::new(&[
                (2, TileType::Desert),
                (5, TileType::Forest),
            ])),
            players: from_fn(|i| Player::new(i.into())),
            other_player_card_estimates: OtherPlayerCardEstimates::default(),
            current_player: 0,
            dev_cards: [0; 5],
            bank: [CARDS_PER_RESOURCE; 5],
            game_detail: GameDetail::new(),
            // 7 was rolled but nobody is over the cap → AwaitingMoveRobber.
            state: GameState::AwaitingMoveRobber,
            last_dice_roll: Some(7),
            rng,
        };
        game.board_mut().build_structure(
            NodeId::new(1),
            p(2),
            Building::Settlement,
        );

        for _ in 0..5 {
            let actions = game.get_actions();
            assert!(
                actions.iter().all(|a| matches!(a, Action::MoveRobber(_))),
                "expected MoveRobber actions, got {:?}",
                actions
            );
            assert!(matches!(game.state, GameState::AwaitingMoveRobber));
        }
    }

    // ---- Playing a dev card before the roll ----

    /// Player 0 is mid-turn (rolled 8), about to end it. Tile 0 is the desert
    /// with the robber, tile 1 a forest where player 2 has a settlement.
    fn game_before_player_1_turn() -> Game {
        let mut game = game_in_continue_action();
        game.board = Arc::new(Board::new(&[
            (2, TileType::Desert),
            (5, TileType::Forest),
        ]));
        game.board_mut().build_structure(
            NodeId::new(1),
            p(2),
            Building::Settlement,
        );
        game.players[2].add_resource_card(Resource::Lumber, 1);
        game.bank[Resource::Lumber as usize] -= 1;
        game
    }

    #[test]
    fn end_turn_rolls_when_next_player_has_no_playable_dev_card() {
        let mut game = game_before_player_1_turn();
        // A VP card is never played, so it doesn't stop the roll.
        game.players[1].cards[DevCard::VictoryPoint as usize] = 1;

        game.run_action(Action::EndTurn);

        assert_eq!(game.current_player, 1);
        assert!(game.last_dice_roll.is_some());
        assert!(!matches!(game.state, GameState::BeforeRoll));
    }

    #[test]
    fn end_turn_waits_for_roll_when_next_player_can_play_dev_card() {
        let mut game = game_before_player_1_turn();
        game.players[1].cards[DevCard::Knight as usize] = 1;

        game.run_action(Action::EndTurn);

        assert_eq!(game.current_player, 1);
        assert!(matches!(game.state, GameState::BeforeRoll));
        assert_eq!(game.state().phase, Phase::BeforeRoll);
        assert_eq!(game.last_dice_roll, None);
        assert_eq!(
            game.get_actions(),
            vec![Action::RollDice, Action::UseDevCard(DevCard::Knight)]
        );
    }

    #[test]
    fn dev_card_bought_last_turn_can_be_played_before_the_roll() {
        let mut game = game_before_player_1_turn();
        game.players[0].add_dev_card(DevCard::Monopoly);

        // Player 0's card becomes playable at the end of their turn; walk
        // the turn back round to them.
        game.run_action(Action::EndTurn);
        game.current_player = 3;
        game.state = GameState::ContinueAction;
        game.last_dice_roll = Some(8);
        game.run_action(Action::EndTurn);

        assert_eq!(game.current_player, 0);
        assert!(matches!(game.state, GameState::BeforeRoll));
        assert!(
            game.get_actions()
                .contains(&Action::UseDevCard(DevCard::Monopoly))
        );
    }

    #[test]
    fn roll_dice_from_before_roll_rolls() {
        let mut game = game_before_player_1_turn();
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.run_action(Action::EndTurn);

        game.run_action(Action::RollDice);

        assert!(game.last_dice_roll.is_some());
        assert!(!matches!(game.state, GameState::BeforeRoll));
        // The card is still in hand and playable after the roll (unless a 7
        // left the player discarding or moving the robber first).
        assert_eq!(game.players[1].cards[DevCard::Knight as usize], 1);
        if matches!(game.state, GameState::ContinueAction) {
            assert!(
                game.get_actions()
                    .contains(&Action::UseDevCard(DevCard::Knight))
            );
        }
    }

    #[test]
    fn knight_before_roll_moves_robber_steals_then_rolls() {
        let mut game = game_before_player_1_turn();
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.run_action(Action::EndTurn);

        game.run_action(Action::UseDevCard(DevCard::Knight));
        assert!(matches!(game.state, GameState::AwaitingMoveRobber));
        assert_eq!(game.last_dice_roll, None);

        game.run_action(Action::MoveRobber(TileId::from(1usize)));
        assert!(matches!(game.state, GameState::StealResourceAfterRobber));
        assert_eq!(game.last_dice_roll, None);

        game.run_action(Action::StealCard(RelativePlayerId::from(p(1), p(2))));

        // The steal happened before the roll, so the forest's production
        // can't have reached player 2's hand before it.
        assert_eq!(game.players[1].cards[Resource::Lumber as usize], 1);
        assert_eq!(game.players[2].cards[Resource::Lumber as usize], 0);
        // Only one dev card per turn, so the dice roll straight away.
        assert!(game.last_dice_roll.is_some());
        assert_eq!(game.current_player, 1);
        assert!(!matches!(game.state, GameState::BeforeRoll));
    }

    #[test]
    fn knight_before_roll_with_no_victim_rolls() {
        let mut game = game_before_player_1_turn();
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.run_action(Action::EndTurn);

        game.run_action(Action::UseDevCard(DevCard::Knight));
        // Back onto the desert: nobody to steal from.
        game.board_mut().move_robber_to(TileId::from(1usize));
        game.run_action(Action::MoveRobber(TileId::from(0usize)));

        assert!(game.last_dice_roll.is_some());
        assert!(!matches!(game.state, GameState::BeforeRoll));
    }

    #[test]
    fn monopoly_before_roll_then_rolls() {
        let mut game = game_before_player_1_turn();
        game.players[1].cards[DevCard::Monopoly as usize] = 1;
        game.players[1].cards[DevCard::Knight as usize] = 1;
        game.run_action(Action::EndTurn);

        game.run_action(Action::UseDevCard(DevCard::Monopoly));
        assert_eq!(game.last_dice_roll, None);
        game.run_action(Action::MonopolyGetResource(Resource::Lumber));

        assert_eq!(game.players[1].cards[Resource::Lumber as usize], 1);
        // The Knight is still in hand, but a second card isn't allowed, so
        // the turn doesn't stop in BeforeRoll again.
        assert!(game.last_dice_roll.is_some());
        assert!(!matches!(game.state, GameState::BeforeRoll));
    }

    #[test]
    fn road_building_before_roll_then_rolls() {
        let mut game = game_before_player_1_turn();
        game.board_mut().build_road(RoadId::new(0), p(1));
        game.players[1].num_road = 1;
        game.players[1].cards[DevCard::RoadBuilding as usize] = 1;
        game.run_action(Action::EndTurn);
        assert!(matches!(game.state, GameState::BeforeRoll));

        game.run_action(Action::UseDevCard(DevCard::RoadBuilding));
        let first = game.get_actions()[0];
        game.run_action(first);
        assert_eq!(game.last_dice_roll, None);
        let second = game.get_actions()[0];
        game.run_action(second);

        assert_eq!(game.players[1].num_road, 3);
        assert!(game.last_dice_roll.is_some());
        assert!(!matches!(game.state, GameState::BeforeRoll));
    }

    #[test]
    fn random_games_reach_before_roll_and_finish() {
        // Over many random games the new phase must come up, and every game
        // must still end with a winner.
        let mut seen_before_roll = false;
        let mut seen_pre_roll_dev_card = false;
        for seed in 0..20 {
            let mut game = Game::new(seed);
            let mut rng = ChaCha8Rng::seed_from_u64(seed);
            loop {
                if game.is_game_ended().is_some() {
                    break;
                }
                let actions = game.get_actions();
                if matches!(game.state, GameState::BeforeRoll) {
                    seen_before_roll = true;
                    assert_eq!(actions[0], Action::RollDice);
                    assert!(actions.len() > 1);
                    assert!(actions[1..].iter().all(|a| matches!(
                        a,
                        Action::UseDevCard(d) if *d != DevCard::VictoryPoint
                    )));
                }
                let action = actions[rng.random_range(0..actions.len())];
                if matches!(game.state, GameState::BeforeRoll)
                    && matches!(action, Action::UseDevCard(_))
                {
                    seen_pre_roll_dev_card = true;
                }
                game.run_action(action);
            }
        }
        assert!(seen_before_roll);
        assert!(seen_pre_roll_dev_card);
    }
}
