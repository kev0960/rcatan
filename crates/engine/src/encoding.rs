//! The numeric interface a policy network sees: the action index space and
//! the state vector. Shared by the Python bindings (training, the server's
//! bot) and the WebAssembly bindings (the in-browser bot), so a trained
//! actor reads the same floats and picks the same indices in both.

use crate::Action;
use crate::Building;
use crate::DevCard;
use crate::Phase;
use crate::PlayerId;
use crate::RelativePlayerId;
use crate::Resource;
use crate::State;
use crate::TradeOffer;
use crate::port_at_node;

// Action space layout (628 total):
//   [  0,  72)  BuildRoad(road_id)
//   [ 72, 126)  BuildStructure(Settlement, node_id)
//   [126, 180)  BuildStructure(City, node_id)
//   [180, 185)  DiscardResource(resource)
//   [185, 204)  MoveRobber(tile_id)
//   [204, 208)  StealCard(relative_player_id): victim relative to the current
//               player (1 = next player, ...), the same order the state uses;
//               204 (the current player) never occurs
//   [208, 283)  MaritimeTrade  (give_resource * 15 + amount_idx * 5 + want_resource)
//               amount_idx: 0 = give 2, 1 = give 3, 2 = give 4
//   283         EndTurn
//   284         BuyDevCard
//   [285, 290)  UseDevCard(dev_card)               (DevCard::ALL order)
//   [290, 295)  YearOfPlentyGetResource(resource)
//   [295, 300)  MonopolyGetResource(resource)
//   300         RollDice (added 2026-12-04, at the end so that every older
//               index keeps its meaning)
//   Trades between players, added 2026-12-15 at the end for the same reason:
//   301         InitiateTrade
//   [302, 622)  BroadcastTradeOffer(offer), by `TradeOffer::index` (offers
//               sorted by their packed gives, then wants)
//   622         AcceptTrade
//   623         RejectTrade
//   [624, 628)  SelectTradePartner: 624 = nobody, then the partner relative
//               to the offerer (625 = next player, ...)
pub const NUM_ACTIONS: usize = 628;

const BROADCAST_TRADE_OFFER: usize = 302;
const ACCEPT_TRADE: usize = BROADCAST_TRADE_OFFER + TradeOffer::COUNT;
const REJECT_TRADE: usize = ACCEPT_TRADE + 1;
const SELECT_TRADE_PARTNER: usize = REJECT_TRADE + 1;
// `index_to_action` spells the partner slots out as 625..NUM_ACTIONS.
const _: () = assert!(
    SELECT_TRADE_PARTNER == 624 && SELECT_TRADE_PARTNER + 4 == NUM_ACTIONS
);

fn dev_card_index(d: DevCard) -> usize {
    d as usize - 5
}

pub fn action_to_index(action: &Action) -> usize {
    match action {
        Action::BuildRoad(id) => u8::from(*id) as usize,
        Action::BuildStructure(Building::Settlement, id) => {
            72 + u8::from(*id) as usize
        }
        Action::BuildStructure(Building::City, id) => {
            126 + u8::from(*id) as usize
        }
        Action::DiscardResource(r) => 180 + *r as usize,
        Action::MoveRobber(id) => 185 + u8::from(*id) as usize,
        Action::StealCard(id) => 204 + u8::from(*id) as usize,
        Action::MaritimeTrade((give_r, give_amt), want_r) => {
            let amt_idx = (*give_amt - 2) as usize;
            208 + (*give_r as usize) * 15 + amt_idx * 5 + (*want_r as usize)
        }
        Action::EndTurn => 283,
        Action::BuyDevCard => 284,
        Action::UseDevCard(d) => 285 + dev_card_index(*d),
        Action::YearOfPlentyGetResource(r) => 290 + *r as usize,
        Action::MonopolyGetResource(r) => 295 + *r as usize,
        Action::RollDice => 300,
        Action::InitiateTrade => 301,
        Action::BroadcastTradeOffer(offer) => {
            BROADCAST_TRADE_OFFER + offer.index()
        }
        Action::AcceptTrade => ACCEPT_TRADE,
        Action::RejectTrade => REJECT_TRADE,
        Action::SelectTradePartner(None) => SELECT_TRADE_PARTNER,
        Action::SelectTradePartner(Some(partner)) => {
            SELECT_TRADE_PARTNER + usize::from(*partner)
        }
    }
}

pub fn index_to_action(index: usize) -> Action {
    match index {
        0..72 => Action::BuildRoad((index as u8).into()),
        72..126 => Action::BuildStructure(
            Building::Settlement,
            ((index - 72) as u8).into(),
        ),
        126..180 => {
            Action::BuildStructure(Building::City, ((index - 126) as u8).into())
        }
        180..185 => Action::DiscardResource(Resource::ALL[index - 180]),
        185..204 => Action::MoveRobber(((index - 185) as u8).into()),
        204..208 => {
            Action::StealCard(RelativePlayerId::from_index((index - 204) as u8))
        }
        208..283 => {
            let offset = index - 208;
            let give_r = Resource::ALL[offset / 15];
            let amt_idx = (offset % 15) / 5;
            let want_r = Resource::ALL[offset % 5];
            Action::MaritimeTrade((give_r, (amt_idx + 2) as u8), want_r)
        }
        283 => Action::EndTurn,
        284 => Action::BuyDevCard,
        285..290 => Action::UseDevCard(DevCard::from_array_index(index - 285)),
        290..295 => Action::YearOfPlentyGetResource(Resource::ALL[index - 290]),
        295..300 => Action::MonopolyGetResource(Resource::ALL[index - 295]),
        300 => Action::RollDice,
        301 => Action::InitiateTrade,
        BROADCAST_TRADE_OFFER..ACCEPT_TRADE => Action::BroadcastTradeOffer(
            TradeOffer::from_index(index - BROADCAST_TRADE_OFFER),
        ),
        ACCEPT_TRADE => Action::AcceptTrade,
        REJECT_TRADE => Action::RejectTrade,
        SELECT_TRADE_PARTNER => Action::SelectTradePartner(None),
        625..NUM_ACTIONS => Action::SelectTradePartner(Some(
            RelativePlayerId::from_index((index - SELECT_TRADE_PARTNER) as u8),
        )),
        _ => panic!("invalid action index: {index}"),
    }
}

// State vector layout (2085 floats), encoded from the current player's perspective.
// "Rotated player index" = (player_id - current_player + 4) % 4, so index 0 is
// always the current player, index 1 is the next player to act, etc.
//
//   [  0,  288)  Road ownership:        72 * one-hot[4]
//   [288,  504)  Settlement ownership:  54 * one-hot[4]
//   [504,  720)  City ownership:        54 * one-hot[4]
//   [720,  725)  Current player resource counts per resource (count / 10, clipped at 1)
//   [725,  728)  Other players' total resource counts (count / 20, clipped at 1),
//                rotated so index 0 is the next player after current
//   [728,  732)  Longest road holder: one-hot[4] (all zero if nobody holds it)
//   [732, 1920)  Node features: 54 * [22]. Per node:
//                  [0, 5)   pips per resource from adjacent tiles / 15, in
//                           Resource::ALL order (pips = ways two dice roll
//                           the tile's number: 2 and 12 -> 1, 6 and 8 -> 5)
//                  [5, 15)  adjacent tiles per dice number / 2, in order
//                           2, 3, 4, 5, 6, 8, 9, 10, 11, 12
//                  15       1 if the robber is on an adjacent producing tile
//                  [16, 22) port at this node: one-hot over brick, lumber,
//                           ore, grain, wool (2:1) and 3:1; all zero if none
//   [1920, 1970) Current player's cards received per (resource, dice number):
//                5 * [10], resource-major in Resource::ALL order, same dice
//                order as above (count / 4, clipped at 1). Respects the robber,
//                so it shows what the player is paid in on each roll.
//   [1970, 1976) Ports the current player owns: multi-hot, same port order.
//   [1976, 1982) Phase: one-hot over initial settlement, initial road,
//                discard, move robber, steal, normal turn (the seventh
//                phase, before the roll, is at 2031)
//   [1982, 1985) Dev card being resolved: one-hot over road building, year of
//                plenty, monopoly (all zero if none)
//   1985         Cards the current player still has to discard / 10, clipped
//   [1986, 1991) Current player's playable dev cards / 5, clipped, in
//                DevCard::ALL order (knight, VP, road building, year of
//                plenty, monopoly)
//   [1991, 1996) Current player's dev cards bought this turn / 2, clipped
//   1996         1 if the current player already played a dev card this turn
//   [1997, 2001) VPs / 10, rotated. Index 0 is the current player's full VP
//                (including its VP cards); the others are public VPs only
//                (buildings, longest road, largest army)
//   [2001, 2005) Knights played / 7, clipped, rotated
//   [2005, 2009) Largest army holder: one-hot[4], rotated
//   [2009, 2013) Longest road length / 15, rotated
//   [2013, 2016) Other players' dev card counts (held + bought this turn) / 5,
//                clipped, rotated so index 0 is the next player after current
//   [2016, 2031) Other players' estimated resource counts: 3 * [5], rotated so
//                index 0 is the next player after current, each in
//                Resource::ALL order. Expected count / 10, clipped at 1 (the
//                current player's own counts use the same scale). Estimated
//                from public information only (see bayesian_estimate.rs).
//                Added 2026-11-07: checkpoints trained on the 2016-float
//                state read only the first 2016 floats.
//   2031         1 in the BeforeRoll phase: the turn has started, the dice
//                haven't been rolled, and the player may play a dev card
//                first. The rest of the phase one-hot is zero then.
//   2032         1 while the current turn hasn't rolled yet: BeforeRoll, or a
//                dev card played in it (and its robber move) still resolving
//   Added 2026-12-04, at the end so that checkpoints trained on the
//   2031-float state can read only the first 2031 floats.
//   [2033, 2048) Opponents' expected production per roll, 3 * [5], next
//                player first, in Resource::ALL order. Sum cards * pips / 36
//                over unblocked tiles, before bank limits, without clipping.
//   [2048, 2053) Resource cards left in the bank / 19, in Resource::ALL order
//   2053         Dev cards left in the deck / 25
//   [2054, 2066) Pieces each player has left to place, 4 * [roads / 15,
//                settlements / 5, cities / 4], rotated (index 0 = current
//                player). A settlement upgraded to a city goes back to the
//                player's stock.
//   [2066, 2085) Robber's tile: one-hot[19] by tile id (the MoveRobber
//                order), the desert included
//   Added at the end so that checkpoints trained on the
//   2033-float state can read only the first 2033 floats.
//   Trades between players, added 2026-12-15 at the end so that checkpoints
//   trained on the 2085-float state can read only the first 2085 floats.
//   During a trade the phase one-hot at [1976, 1982) and 2031 are all zero.
//   [2085, 2088) Trade phase: one-hot over propose (pick an offer), respond
//                (accept or reject), select partner; all zero otherwise
//   [2088, 2093) Cards the offerer gives / 3, in Resource::ALL order (zero
//                outside respond and select partner)
//   [2093, 2098) Cards the offerer wants / 3, same order
//   [2098, 2102) Offerer: one-hot[4], rotated (index 0 when the current
//                player is the offerer, as in select partner)
//   [2102, 2106) Players who accepted: multi-hot[4], rotated
//   [2106]       Remaining offers this turn / maximum offers per turn
pub const STATE_VEC_LEN: usize = 2107;

// Cards of each resource in the bank, dev cards in the deck, and the pieces
// each player starts with.
const BANK_PER_RESOURCE: f32 = 19.0;
const DEV_DECK_SIZE: f32 = 25.0;
const ROADS_PER_PLAYER: f32 = 15.0;
const SETTLEMENTS_PER_PLAYER: f32 = 5.0;
const CITIES_PER_PLAYER: f32 = 4.0;

// Pips for dice numbers 2..=12: the number of two-dice combinations that roll
// each number.
const PIPS: [f32; 11] = [1., 2., 3., 4., 5., 6., 5., 4., 3., 2., 1.];

// Slot of a dice number in the 10-wide per-number features (7 has none).
fn dice_slot(dice: u8) -> usize {
    if dice < 7 {
        dice as usize - 2
    } else {
        dice as usize - 3
    }
}

/// Walks over a state vector front to back, handing out one feature at a time.
struct Slots<'a> {
    rest: &'a mut [f32],
}

impl<'a> Slots<'a> {
    /// The next `n` floats, still zero.
    fn take(&mut self, n: usize) -> &'a mut [f32] {
        self.rest
            .split_off_mut(..n)
            .expect("room in the state vector")
    }

    fn push(&mut self, value: f32) {
        self.take(1)[0] = value;
    }

    fn extend<const N: usize>(&mut self, values: [f32; N]) {
        self.take(N).copy_from_slice(&values);
    }
}

/// `encode_state` into a new vector.
pub fn state_to_vec(state: State) -> Vec<f32> {
    let mut v = vec![0.0; STATE_VEC_LEN];
    encode_state(&state, &mut v);
    v
}

/// Writes the state vector (see the layout above) into `out`, which must be
/// `STATE_VEC_LEN` zeros: only the other values are written.
pub fn encode_state(state: &State, out: &mut [f32]) {
    assert_eq!(out.len(), STATE_VEC_LEN);
    debug_assert!(out.iter().all(|&x| x == 0.0));

    let current = u8::from(state.current_player);
    let rotate = |p: PlayerId| ((u8::from(p) + 4 - current) % 4) as usize;

    let mut v = Slots { rest: out };

    // Roads: 72 * one-hot[4].
    for road in &state.board.roads {
        let slots = v.take(4);
        if let Some(p) = road.get() {
            slots[rotate(p)] = 1.0;
        }
    }

    // Settlements: 54 * one-hot[4].
    for structure in &state.board.structures {
        let slots = v.take(4);
        if let Some((Building::Settlement, p)) = structure.get() {
            slots[rotate(p)] = 1.0;
        }
    }

    // Cities: 54 * one-hot[4].
    for structure in &state.board.structures {
        let slots = v.take(4);
        if let Some((Building::City, p)) = structure.get() {
            slots[rotate(p)] = 1.0;
        }
    }

    // Current player's resource breakdown.
    let current_idx = current as usize;
    for i in 0..5 {
        let count = state.player_cards[current_idx][i] as f32;
        v.push((count / 10.0).min(1.0));
    }

    // Other players' total resources, rotated (next player first).
    for offset in 1..4 {
        let p_idx = (current_idx + offset) % 4;
        let total: u8 = state.player_cards[p_idx].iter().sum();
        v.push((total as f32 / 20.0).min(1.0));
    }

    // Longest road holder: one-hot[4].
    let slots = v.take(4);
    if let Some((p, _)) = state.longest_road {
        slots[rotate(p)] = 1.0;
    }

    // Node features: 54 * [22]. Pips per resource say what a node produces
    // and how often; the per-number counts say which rolls pay out, so the
    // agent can tell spreading its numbers from stacking them.
    let robber = state.board.get_robber_position();
    for node in 0..54u8 {
        let slots = v.take(22);
        if let Some(port) = port_at_node(node.into()) {
            slots[16 + port as usize] = 1.0;
        }
        for &(tile_id, dice, resource) in
            &state.board.node_id_to_tiles[usize::from(node)]
        {
            slots[resource as usize] += PIPS[dice as usize - 2] / 15.0;
            slots[5 + dice_slot(dice)] += 0.5;
            if tile_id == robber {
                slots[15] = 1.0;
            }
        }
    }

    // Keep the current player's per-roll detail. For opponents, accumulate
    // production weighted by the number of ways to roll each dice total.
    let slots = v.take(50);
    let mut opponent_pips = [0.0f32; 15];
    for dice in (2..=12u8).filter(|&d| d != 7) {
        for (player, resource, cards) in
            state.board.get_matching_resources(dice)
        {
            let r = rotate(player);
            if r == 0 {
                slots[resource as usize * 10 + dice_slot(dice)] +=
                    cards as f32 / 4.0;
            } else {
                opponent_pips[(r - 1) * 5 + resource as usize] +=
                    cards as f32 * PIPS[dice as usize - 2];
            }
        }
    }
    for x in slots {
        *x = x.min(1.0);
    }

    // Ports the current player owns.
    let slots = v.take(6);
    for (node, structure) in state.board.structures.iter().enumerate() {
        if let Some((_, p)) = structure.get()
            && p == state.current_player
            && let Some(port) = port_at_node((node as u8).into())
        {
            slots[port as usize] = 1.0;
        }
    }

    // Phase: one-hot[6]. All zero once the game has ended.
    let phase_slot = match state.phase {
        Phase::InitialSettlementPlacement => Some(0),
        Phase::InitialRoadPlacement => Some(1),
        Phase::Discard { .. } => Some(2),
        Phase::MoveRobber => Some(3),
        Phase::StealResource => Some(4),
        Phase::ContinueAction => Some(5),
        // Encoded at the end of the state (2031 and [2085, 2088)); see the
        // layout.
        Phase::BeforeRoll
        | Phase::GameEnded
        | Phase::ProposeTrade
        | Phase::RespondToTrade { .. }
        | Phase::SelectTradePartner { .. } => None,
    };
    let slots = v.take(6);
    if let Some(slot) = phase_slot {
        slots[slot] = 1.0;
    }

    // Dev card being resolved: one-hot[3].
    let slots = v.take(3);
    match state.pending_dev_card {
        Some(DevCard::RoadBuilding) => slots[0] = 1.0,
        Some(DevCard::YearOfPlenty) => slots[1] = 1.0,
        Some(DevCard::Monopoly) => slots[2] = 1.0,
        _ => {}
    }

    // Cards the current player still has to discard.
    let to_discard = match state.phase {
        Phase::Discard { target_counts } => {
            let hand: u8 = state.player_cards[current_idx].iter().sum();
            hand.saturating_sub(target_counts[current_idx])
        }
        _ => 0,
    };
    v.push((to_discard as f32 / 10.0).min(1.0));

    // Current player's dev cards: playable, then bought this turn.
    for &count in &state.dev_cards[current_idx] {
        v.push((count as f32 / 5.0).min(1.0));
    }
    for &count in &state.dev_cards_bought[current_idx] {
        v.push((count as f32 / 2.0).min(1.0));
    }
    v.push(if state.used_dev_card_this_turn {
        1.0
    } else {
        0.0
    });

    // VPs, rotated. Only the current player's own VP cards are visible.
    for offset in 0..4 {
        let p_idx = (current_idx + offset) % 4;
        let vp = match offset {
            0 => state.vps[p_idx],
            _ => state.public_vps[p_idx],
        };
        v.push(vp as f32 / 10.0);
    }

    // Knights played, rotated.
    for offset in 0..4 {
        let p_idx = (current_idx + offset) % 4;
        v.push((state.knights_played[p_idx] as f32 / 7.0).min(1.0));
    }

    // Largest army holder: one-hot[4].
    let slots = v.take(4);
    if let Some((p, _)) = state.largest_army {
        slots[rotate(p)] = 1.0;
    }

    // Longest road length per player, rotated.
    for offset in 0..4 {
        let p_idx = (current_idx + offset) % 4;
        v.push(state.road_lengths[p_idx] as f32 / 15.0);
    }

    // Other players' dev card counts, rotated (next player first).
    for offset in 1..4 {
        let p_idx = (current_idx + offset) % 4;
        let held: u8 = state.dev_cards[p_idx].iter().sum();
        let bought: u8 = state.dev_cards_bought[p_idx].iter().sum();
        v.push(((held + bought) as f32 / 5.0).min(1.0));
    }

    // Other players' estimated resource counts, rotated (next player first).
    for row in &state.card_estimates {
        for &count in row {
            v.push((count / 10.0).min(1.0));
        }
    }

    // Before the roll: the BeforeRoll phase, then whether the dice are
    // still to be rolled this turn.
    v.push(if state.phase == Phase::BeforeRoll {
        1.0
    } else {
        0.0
    });
    v.push(if state.awaiting_roll { 1.0 } else { 0.0 });

    // Expected cards per roll for each opponent, next player first.
    v.extend(opponent_pips.map(|pips| pips / 36.0));

    // The bank and the dev card deck.
    for &count in &state.bank {
        v.push(count as f32 / BANK_PER_RESOURCE);
    }
    v.push(state.dev_cards_left as f32 / DEV_DECK_SIZE);

    // Pieces left per player, rotated.
    let mut placed = [[0u8; 3]; 4];
    for road in &state.board.roads {
        if let Some(p) = road.get() {
            placed[rotate(p)][0] += 1;
        }
    }
    for structure in &state.board.structures {
        match structure.get() {
            Some((Building::Settlement, p)) => placed[rotate(p)][1] += 1,
            Some((Building::City, p)) => placed[rotate(p)][2] += 1,
            None => {}
        }
    }
    for [roads, settlements, cities] in placed {
        v.push((ROADS_PER_PLAYER - roads as f32).max(0.0) / ROADS_PER_PLAYER);
        v.push(
            (SETTLEMENTS_PER_PLAYER - settlements as f32).max(0.0)
                / SETTLEMENTS_PER_PLAYER,
        );
        v.push(
            (CITIES_PER_PLAYER - cities as f32).max(0.0) / CITIES_PER_PLAYER,
        );
    }

    // The robber's tile.
    let slots = v.take(19);
    slots[u8::from(robber) as usize] = 1.0;

    // The trade in progress, if any.
    let (trade_slot, offer, offerer, accepted) = match state.phase {
        Phase::ProposeTrade => (Some(0), None, None, [false; 4]),
        Phase::RespondToTrade { offerer, offer } => {
            (Some(1), Some(offer), Some(offerer), [false; 4])
        }
        Phase::SelectTradePartner { offer, accepted } => {
            // Only the offerer selects a partner.
            (Some(2), Some(offer), Some(state.current_player), accepted)
        }
        _ => (None, None, None, [false; 4]),
    };
    let slots = v.take(3);
    if let Some(slot) = trade_slot {
        slots[slot] = 1.0;
    }
    let (gives, wants) =
        offer.map_or(([0; 5], [0; 5]), |offer| (offer.gives(), offer.wants()));
    v.extend(gives.map(|count| count as f32 / 3.0));
    v.extend(wants.map(|count| count as f32 / 3.0));
    let slots = v.take(4);
    if let Some(offerer) = offerer {
        slots[rotate(offerer)] = 1.0;
    }
    let slots = v.take(4);
    for (player, &did_accept) in accepted.iter().enumerate() {
        if did_accept {
            slots[rotate(PlayerId::from(player))] = 1.0;
        }
    }

    v.push(
        state.trade_offers_left as f32
            / crate::player::MAX_TRADE_OFFERS_PER_TURN as f32,
    );
    debug_assert!(v.rest.is_empty());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::NodeId;
    use crate::TileId;
    use crate::TileType;
    use crate::board::Board;
    use crate::game::Game;

    #[test]
    fn opponent_production_is_rotated_weighted_and_unclipped() {
        let mut state = Game::new(0).state();
        state.current_player = PlayerId::new(2);
        let mut board = Board::new(&[
            (6, TileType::Hills),
            (8, TileType::Hills),
            (5, TileType::Hills),
            (9, TileType::Forest),
            (4, TileType::Mountains),
            (7, TileType::Desert),
        ]);
        board.build_structure(
            NodeId::new(7),
            state.current_player,
            Building::Settlement,
        );
        // Player 3's cities touch the 6 and 8, and the 8 and 5 respectively.
        board.build_structure(NodeId::new(4), PlayerId::new(3), Building::City);
        board.build_structure(NodeId::new(9), PlayerId::new(3), Building::City);
        board.build_structure(
            NodeId::new(16),
            PlayerId::new(0),
            Building::Settlement,
        );
        board.build_structure(
            NodeId::new(23),
            PlayerId::new(1),
            Building::City,
        );
        board.move_robber_to(TileId::new(4));
        state.board = board.into();

        let v = state_to_vec(state);
        assert_eq!(v[1920 + dice_slot(6)], 0.25);
        assert_eq!(v[1930 + dice_slot(9)], 0.25);
        let mut expected = [0.0; 15];
        expected[0] = (2.0 * 5.0 + 4.0 * 5.0 + 2.0 * 4.0) / 36.0;
        expected[5 + Resource::Lumber as usize] = 4.0 / 36.0;
        // Player 1's ore is blocked by the robber.
        assert_eq!(&v[2033..2048], &expected);
    }

    #[test]
    fn robber_flag_is_set_on_the_nodes_around_its_tile() {
        let mut state = Game::new(0).state();
        let mut board = Board::new(&[(5, TileType::Fields); 2]);
        board.move_robber_to(TileId::new(1));
        state.board = board.into();

        let v = state_to_vec(state);
        for node in 0..54usize {
            let flagged = v[732 + node * 22 + 15] == 1.0;
            let near = crate::TILE_TO_NODE[1].contains(&NodeId::from(node));
            assert_eq!(flagged, near, "node {node}");
        }
    }

    #[test]
    fn every_action_index_round_trips() {
        for index in 0..NUM_ACTIONS {
            assert_eq!(action_to_index(&index_to_action(index)), index);
        }
    }

    #[test]
    fn trade_actions_sit_after_the_older_ones() {
        assert_eq!(action_to_index(&Action::InitiateTrade), 301);
        let first_offer = TradeOffer::from_index(0);
        assert_eq!(
            action_to_index(&Action::BroadcastTradeOffer(first_offer)),
            302
        );
        assert_eq!(action_to_index(&Action::AcceptTrade), 622);
        assert_eq!(action_to_index(&Action::RejectTrade), 623);
        assert_eq!(action_to_index(&Action::SelectTradePartner(None)), 624);
        assert_eq!(
            action_to_index(&Action::SelectTradePartner(Some(
                RelativePlayerId::from_index(3)
            ))),
            627
        );
    }

    fn trade_features(phase: Phase, current_player: u8) -> Vec<f32> {
        let mut state = Game::new(0).state();
        state.current_player = PlayerId::new(current_player);
        state.phase = phase;
        let v = state_to_vec(state);
        assert_eq!(v.len(), STATE_VEC_LEN);
        // The older phase encodings stay zero during a trade.
        assert!(v[1976..1982].iter().all(|&x| x == 0.0));
        assert_eq!(v[2031], 0.0);
        v[2085..2106].to_vec()
    }

    #[test]
    fn no_trade_features_outside_a_trade() {
        let v = state_to_vec(Game::new(0).state());
        assert!(v[2085..2106].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn propose_trade_sets_only_its_phase() {
        let v = trade_features(Phase::ProposeTrade, 1);
        assert_eq!(v[0..3], [1.0, 0.0, 0.0]);
        assert!(v[3..].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn respond_to_trade_encodes_offer_and_rotated_offerer() {
        // Player 2 answers player 0's offer of 2 brick for 1 ore.
        let offer = TradeOffer::new([2, 0, 0, 0, 0], [0, 0, 1, 0, 0]);
        let v = trade_features(
            Phase::RespondToTrade {
                offerer: PlayerId::new(0),
                offer,
            },
            2,
        );
        assert_eq!(v[0..3], [0.0, 1.0, 0.0]);
        assert_eq!(v[3..8], [2.0 / 3.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(v[8..13], [0.0, 0.0, 1.0 / 3.0, 0.0, 0.0]);
        // Player 0 is two seats after player 2.
        assert_eq!(v[13..17], [0.0, 0.0, 1.0, 0.0]);
        assert!(v[17..21].iter().all(|&x| x == 0.0));
    }

    #[test]
    fn select_trade_partner_encodes_rotated_acceptors() {
        let offer = TradeOffer::new([0, 0, 0, 0, 1], [0, 1, 1, 0, 0]);
        let v = trade_features(
            Phase::SelectTradePartner {
                offer,
                accepted: [true, false, true, false],
            },
            3,
        );
        assert_eq!(v[0..3], [0.0, 0.0, 1.0]);
        assert_eq!(v[3..8], [0.0, 0.0, 0.0, 0.0, 1.0 / 3.0]);
        assert_eq!(v[8..13], [0.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0]);
        // The current player is the offerer.
        assert_eq!(v[13..17], [1.0, 0.0, 0.0, 0.0]);
        // Players 0 and 2 are one and three seats after player 3.
        assert_eq!(v[17..21], [0.0, 1.0, 0.0, 1.0]);
    }
}
