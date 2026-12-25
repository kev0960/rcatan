use crate::DevCard;
use crate::PlayerId;
use crate::board::Board;
use crate::trade_offer::TradeOffer;
use std::sync::Arc;

pub struct State {
    pub current_player: PlayerId,
    pub board: Arc<Board>,
    pub longest_road: Option<(PlayerId, u8)>,
    // Resource card counts per player: player_cards[player_id][resource_idx].
    // Only the 5 resource slots are exposed (not dev cards).
    pub player_cards: [[u8; 5]; 4],
    pub phase: Phase,
    // The multi-step dev card being resolved (RoadBuilding, YearOfPlenty,
    // Monopoly), if any. `phase` is ContinueAction while it resolves.
    pub pending_dev_card: Option<DevCard>,
    // Dev card counts per player in DevCard::ALL order: playable ones, and
    // ones bought this turn (not playable until next turn).
    pub dev_cards: [[u8; 5]; 4],
    pub dev_cards_bought: [[u8; 5]; 4],
    // Whether the current player already played a dev card this turn.
    pub used_dev_card_this_turn: bool,
    // A regular turn whose dice haven't been rolled yet: the BeforeRoll
    // phase, or a dev card played in it (and its robber move) still
    // resolving. False during the initial setup.
    pub awaiting_roll: bool,
    // Full VPs, including hidden VP cards. Only the current player's own
    // entry is public; use `public_vps` for everyone else.
    pub vps: [u8; 4],
    // VPs visible to all players: buildings, longest road and largest army.
    pub public_vps: [u8; 4],
    pub knights_played: [u8; 4],
    pub largest_army: Option<(PlayerId, u8)>,
    // Each player's longest road length.
    pub road_lengths: [u8; 4],
    // Resource cards left in the bank, indexed like `Resource::ALL`.
    pub bank: [u8; 5],
    // Dev cards left in the deck (the total only: which kinds remain is
    // hidden information).
    pub dev_cards_left: u8,
    /// Offers the turn owner may still initiate, even when another player is responding.
    pub trade_offers_left: u8,
    // The current player's estimate of the other players' hands: expected
    // count of each resource, from public information only. Rows in relative
    // order (index 0 = the next player).
    pub card_estimates: [[f32; 5]; 3],
}

// A coarse phase tag that's stable to surface to external consumers (UI,
// serialization). The engine's internal `GameState` carries a few transient
// sub-states and associated data that aren't all useful outside training.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    // Snake-order placement of starting settlements + roads. The current
    // player is exposed separately on `FullState`.
    InitialSettlementPlacement,
    InitialRoadPlacement,
    // A 7 was rolled. Players over the discard threshold are still discarding.
    // `target_counts[i]` is the post-discard hand size each player must reach.
    Discard {
        target_counts: [u8; 4],
    },
    // Discards are done. The roller picks a tile to move the robber to.
    MoveRobber,
    // Robber has been moved; choose a player to steal from.
    StealResource,
    // Start of a turn, before the dice are rolled. The current player can
    // play a dev card or roll. Only entered when a dev card is playable;
    // otherwise the dice are rolled straight away.
    BeforeRoll,
    // Normal turn after dice roll: build / trade / end turn.
    ContinueAction,
    // Trade between players. `ProposeTrade`: the current player picks the
    // offer to broadcast.
    ProposeTrade,
    // The current player (not the one whose turn it is) accepts or rejects
    // `offerer`'s offer.
    RespondToTrade {
        offerer: PlayerId,
        offer: TradeOffer,
    },
    // Everyone answered. The offerer (the current player again) picks one of
    // the players who accepted, or nobody. `accepted[i]` is for player i;
    // accepting is public.
    SelectTradePartner {
        offer: TradeOffer,
        accepted: [bool; 4],
    },
    GameEnded,
}

// Rich snapshot of the game intended for rendering / serialization (UI, REST
// responses). Includes everything in `State` plus per-player VPs, the most
// recent dice roll, the current phase, and the winner if any.
pub struct FullState {
    pub current_player: PlayerId,
    pub board: Arc<Board>,
    pub longest_road: Option<(PlayerId, u8)>,
    pub player_cards: [[u8; 5]; 4],
    // True VPs, including hidden VP cards (not the reward-shaping VP, which
    // floors every player at 2).
    pub vps: [u8; 4],
    // VPs visible to all players: buildings, longest road and largest army.
    pub public_vps: [u8; 4],
    pub knights_played: [u8; 4],
    pub largest_army: Option<(PlayerId, u8)>,
    // Each player's longest road length.
    pub road_lengths: [u8; 4],
    // Dev cards held per player (playable + bought this turn).
    pub dev_card_counts: [u8; 4],
    // Each player's dev cards by kind, indexed like `DevCard::ALL`: the
    // playable hand, and the ones bought this turn (playable from the next).
    // Hidden information: the UI shows only the human's own.
    pub dev_hands: [[u8; 5]; 4],
    pub dev_bought: [[u8; 5]; 4],
    // Resource cards left in the bank, indexed like `Resource::ALL`.
    pub bank: [u8; 5],
    // Dev cards left in the deck (the total only: which kinds remain is
    // hidden information).
    pub dev_cards_left: u8,
    /// Offers the turn owner may still initiate, even when another player is responding.
    pub trade_offers_left: u8,
    pub last_dice_roll: Option<u8>,
    pub phase: Phase,
    pub winner: Option<PlayerId>,
}
