use arrayvec::ArrayVec;
use once_cell::sync::Lazy;

use crate::util::vecset::VecSet;

use crate::action::Action;
use crate::action::Building;
use crate::action::DevCard;
use crate::action::Resource;
use crate::board::Board;
use crate::table::NODE_TO_CONTAINING_ROADS;
use crate::table::NODE_TO_NEARBY_NODES;
use crate::table::ROAD_TO_CONNECTED_ROADS;
use crate::table::ROAD_TO_NODES;
use crate::util::id::NodeId;
use crate::util::id::PlayerId;
use crate::util::id::RoadId;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Port {
    Brick,
    Lumber,
    Ore,
    Grain,
    Wool,
    ThreeToOne,
}

pub static MAX_TRADE_OFFERS_PER_TURN: u8 = 3;

static NODE_TO_PORTS: Lazy<[Option<Port>; 54]> =
    Lazy::new(build_node_to_ports_table);

// The port a settlement or city on `node_id` gets access to, if any. Ports are
// fixed across games.
pub fn port_at_node(node_id: NodeId) -> Option<Port> {
    NODE_TO_PORTS[usize::from(node_id)]
}

fn build_node_to_ports_table() -> [Option<Port>; 54] {
    let mut node_to_ports: [Option<Port>; 54] = [None; 54];

    for i in 0..54 {
        node_to_ports[i] = match i {
            0 | 3 | 1 | 5 | 47 | 51 | 26 | 32 => Some(Port::ThreeToOne),
            11 | 16 => Some(Port::Brick),
            33 | 38 => Some(Port::Lumber),
            42 | 46 => Some(Port::Ore),
            10 | 15 => Some(Port::Wool),
            52 | 49 => Some(Port::Grain),
            _ => None,
        };
    }

    node_to_ports
}

// The most actions `Player::get_available_actions` can return at once:
//
//    1  EndTurn
//   72  BuildRoad, one per road
//   54  BuildStructure(Settlement), one per node
//    5  BuildStructure(City), one per settlement the player can have
//    1  BuyDevCard
//    4  UseDevCard, one per playable dev card
//   75  MaritimeTrade: 5 resources to give x 5 resources to take, for each
//       of the 4:1, 3:1 and 2:1 rates
const MAX_AVAILABLE_ACTIONS: usize = 1 + 72 + 54 + 5 + 1 + 4 + 75;

pub struct Player {
    pub id: PlayerId,

    // Dev cards that are bought at the given turn.
    pub dev_card_bought: ArrayVec<u8, 5>,
    used_dev_card_current_turn: bool,

    pub cards: ArrayVec<u8, 10>,
    pub num_road: u8,
    pub num_settlement: u8,
    pub num_city: u8,
    pub num_used_knight_cards: u8,
}

impl Player {
    pub fn new(id: PlayerId) -> Self {
        Self {
            cards: ArrayVec::from([0; 10]),
            dev_card_bought: ArrayVec::from([0; 5]),
            used_dev_card_current_turn: false,
            id,
            num_road: 0,
            num_settlement: 0,
            num_city: 0,
            num_used_knight_cards: 0,
        }
    }

    pub fn used_dev_card_current_turn(&self) -> bool {
        self.used_dev_card_current_turn
    }

    pub fn get_resources(&self) -> [u8; 5] {
        self.cards[0..5].try_into().unwrap()
    }

    pub fn num_resource_cards(&self) -> u8 {
        self.cards[0]
            + self.cards[1]
            + self.cards[2]
            + self.cards[3]
            + self.cards[4]
    }

    pub fn get_debug_info(&self) -> String {
        format!(
            "brick={}, lumber={}, ore={}, grain={}, wool={}, roads={}, settlements={}, cities={}",
            self.cards[Resource::Brick as usize],
            self.cards[Resource::Lumber as usize],
            self.cards[Resource::Ore as usize],
            self.cards[Resource::Grain as usize],
            self.cards[Resource::Wool as usize],
            self.num_road,
            self.num_settlement,
            self.num_city,
        )
    }

    pub fn add_resource_card(&mut self, resource: Resource, num_cards: u8) {
        self.cards[resource as usize] += num_cards;
    }

    pub fn use_resource_card(&mut self, resource: Resource, num_cards: u8) {
        self.cards[resource as usize] -= num_cards;
    }

    pub fn add_dev_card(&mut self, dev_card: DevCard) {
        self.dev_card_bought[dev_card as usize - 5] += 1;
    }

    pub fn use_dev_card(&mut self, dev_card: DevCard) {
        self.cards[dev_card as usize] -= 1;
        self.used_dev_card_current_turn = true;

        if dev_card == DevCard::Knight {
            self.num_used_knight_cards += 1;
        }
    }

    // Find all roads where the player can build a new road.
    //   1. It should be connected to the existing roads.
    //   2. It should not be occupied.
    pub fn get_available_roads(&self, board: &Board) -> Vec<RoadId> {
        let roads_owned_by_player: Vec<_> = board
            .roads
            .iter()
            .enumerate()
            .filter(|(_, r)| r.get() == Some(self.id))
            .collect();

        // All "nodes" that is covered by the player's roads.
        let road_node_touched: VecSet<_> = roads_owned_by_player
            .iter()
            .flat_map(|&(r, _)| (*ROAD_TO_NODES)[r])
            .collect();

        // Find all roads occupied by the player, and get the list of un-occupied nearby roads.
        roads_owned_by_player
            .iter()
            // Find the roads that is connected to the road occupied by the player.
            .flat_map(|(r, _)| &(*ROAD_TO_CONNECTED_ROADS)[*r])
            // Among those connected roads, find the one that is not occupied yet.
            .filter(|r| {
                let road_index = usize::from(**r);
                if board.roads[road_index].get().is_some() {
                    return false;
                }

                let [start, end] = &(*ROAD_TO_NODES)[road_index];

                // <-- Road --> (Other Settlement) <-- New Road ? -->
                //                                     ^^^^^^^^^
                //                     Cannot connect through this node
                //
                // A node is a valid connection point if it touches one of
                // the player's roads and has no opponent structure on it.
                // The new road is legal if *either* end is a valid
                // connection point.
                let connects = |n: &NodeId| {
                    road_node_touched.contains(n)
                        && !matches!(
                            board.structure(*n).get(),
                            Some((_, p)) if p != self.id
                        )
                };

                connects(start) || connects(end)
            })
            .copied()
            .collect::<VecSet<_>>()
            .into_iter()
            .collect()
    }

    // Find all nodes that is available for building.
    pub fn get_available_nodes(&self, board: &Board) -> Vec<NodeId> {
        board
            .roads
            .iter()
            .enumerate()
            // Find roads that is owned by the player.
            .filter(|(_, r)| r.get() == Some(self.id))
            // Find the all available "nodes" connected from the roads that are not occupied yet.
            .flat_map(|(r, _)| {
                (*ROAD_TO_NODES)[r]
                    .iter()
                    .filter(|n| board.structure(**n).get().is_none())
            })
            .collect::<VecSet<_>>()
            .into_iter()
            // Now make sure there is no structure nearby.
            .filter_map(|n| {
                if (*NODE_TO_NEARBY_NODES)[usize::from(*n)]
                    .iter()
                    .all(|n| board.structure(*n).get().is_none())
                {
                    Some(*n)
                } else {
                    None
                }
            })
            .collect::<Vec<_>>()
    }

    pub fn get_available_nodes_for_initial_board_setup(
        &self,
        board: &Board,
    ) -> Vec<NodeId> {
        (0..54)
            .map(NodeId::new)
            .filter(|n| board.structure(*n).get().is_none())
            .filter(|n| {
                // For each node that is not occupied, check the nearby nodes.
                // the nearby node should not be occupied as well.
                (*NODE_TO_NEARBY_NODES)[usize::from(*n)]
                    .iter()
                    .all(|n| board.structure(*n).get().is_none())
            })
            .collect::<Vec<_>>()
    }

    pub fn get_available_roads_for_initial_board_setup(
        &self,
        board: &Board,
    ) -> Vec<RoadId> {
        for (i, s) in board.structures.iter().enumerate() {
            if let Some((_, p)) = s.get()
                && p == self.id
            {
                // Find the structure that is owned by the player that does not have a connecting
                // road yet.
                let nearby_road_occupied = &(*NODE_TO_CONTAINING_ROADS)[i]
                    .iter()
                    .any(|r| board.get_road(*r).get().is_some());

                if *nearby_road_occupied {
                    continue;
                }

                return Vec::from_iter(
                    (*NODE_TO_CONTAINING_ROADS)[i].iter().copied(),
                );
            }
        }

        vec![]
    }

    pub fn get_existing_settlements(&self, board: &Board) -> Vec<NodeId> {
        board
            .structures
            .iter()
            .enumerate()
            .filter(|(_, s)| s.get() == Some((Building::Settlement, self.id)))
            .map(|(n, _)| n.into())
            .collect()
    }

    // Dev cards the player can play right now: not one bought this turn, no
    // second card in the same turn, and never a VP card (it is not played).
    // Shared by the post-roll action list and the before-roll phase.
    pub fn playable_dev_cards<'a>(
        &'a self,
        board: &'a Board,
        bank: &'a [u8; 5],
    ) -> impl Iterator<Item = DevCard> + 'a {
        DevCard::ALL.into_iter().filter(move |&dev_card| {
            if self.used_dev_card_current_turn
                || dev_card == DevCard::VictoryPoint
                || self.cards[dev_card as usize] == 0
            {
                return false;
            }
            match dev_card {
                // Road Building is only useful if the player can build a road.
                DevCard::RoadBuilding => {
                    self.num_road < 15
                        && !self.get_available_roads(board).is_empty()
                }
                // Year of Plenty needs something in the bank to take.
                DevCard::YearOfPlenty => bank.iter().any(|c| *c != 0),
                _ => true,
            }
        })
    }

    pub fn get_available_actions(
        &self,
        board: &Board,
        dev_cards: &[u8],
        bank: &[u8; 5],
        num_trade_offered_in_turn: &u8,
    ) -> Vec<Action> {
        // Reserved for the most actions there can be, so that the vector never
        // has to grow.
        let mut actions = Vec::with_capacity(MAX_AVAILABLE_ACTIONS);
        actions.push(Action::EndTurn);

        // Check road building.
        if self.cards[Resource::Brick as usize] != 0
            && self.cards[Resource::Lumber as usize] != 0
            && self.num_road < 15
        {
            let available_roads = self.get_available_roads(board);
            actions.extend(available_roads.into_iter().map(Action::BuildRoad));
        }

        if self.num_settlement < 5
            && self.cards[Resource::Brick as usize] != 0
            && self.cards[Resource::Lumber as usize] != 0
            && self.cards[Resource::Grain as usize] != 0
            && self.cards[Resource::Wool as usize] != 0
        {
            let available_nodes = self.get_available_nodes(board);
            actions.extend(
                available_nodes
                    .into_iter()
                    .map(|n| Action::BuildStructure(Building::Settlement, n)),
            )
        }

        if self.num_city < 4
            && self.num_settlement != 0
            && self.cards[Resource::Ore as usize] >= 3
            && self.cards[Resource::Grain as usize] >= 2
        {
            let settlements = self.get_existing_settlements(board);
            actions.extend(
                settlements
                    .into_iter()
                    .map(|n| Action::BuildStructure(Building::City, n)),
            )
        }

        if self.cards[Resource::Ore as usize] != 0
            && self.cards[Resource::Grain as usize] != 0
            && self.cards[Resource::Wool as usize] != 0
            // There should be at least one dev card available to buy.
            && dev_cards.iter().sum::<u8>() > 0
        {
            actions.push(Action::BuyDevCard);
        }

        actions.extend(
            self.playable_dev_cards(board, bank).map(Action::UseDevCard),
        );

        for i in 0..5 {
            if self.cards[i] >= 4 {
                generate_maritime_trade_actions(
                    &mut actions,
                    Resource::ALL[i],
                    4,
                    bank,
                );
            }
        }

        // Check ports
        let ports = board
            .structures
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                if let Some((_, p)) = s.get()
                    && p == self.id
                {
                    if let Some(port) = NODE_TO_PORTS[i] {
                        return Some(port);
                    }
                }

                None
            })
            .collect::<VecSet<_>>();

        for port in ports {
            match port {
                Port::ThreeToOne => {
                    for resource in Resource::ALL {
                        if self.cards[resource as usize] >= 3 {
                            generate_maritime_trade_actions(
                                &mut actions,
                                resource,
                                3,
                                bank,
                            );
                        }
                    }
                }
                Port::Brick => {
                    if self.cards[Resource::Brick as usize] >= 2 {
                        generate_maritime_trade_actions(
                            &mut actions,
                            Resource::Brick,
                            2,
                            bank,
                        );
                    }
                }
                Port::Lumber => {
                    if self.cards[Resource::Lumber as usize] >= 2 {
                        generate_maritime_trade_actions(
                            &mut actions,
                            Resource::Lumber,
                            2,
                            bank,
                        );
                    }
                }
                Port::Ore => {
                    if self.cards[Resource::Ore as usize] >= 2 {
                        generate_maritime_trade_actions(
                            &mut actions,
                            Resource::Ore,
                            2,
                            bank,
                        );
                    }
                }
                Port::Grain => {
                    if self.cards[Resource::Grain as usize] >= 2 {
                        generate_maritime_trade_actions(
                            &mut actions,
                            Resource::Grain,
                            2,
                            bank,
                        );
                    }
                }
                Port::Wool => {
                    if self.cards[Resource::Wool as usize] >= 2 {
                        generate_maritime_trade_actions(
                            &mut actions,
                            Resource::Wool,
                            2,
                            bank,
                        );
                    }
                }
            }
        }

        if num_trade_offered_in_turn < &MAX_TRADE_OFFERS_PER_TURN
            && self.num_resource_cards() > 0
        {
            actions.push(Action::InitiateTrade);
        }

        debug_assert!(actions.len() <= MAX_AVAILABLE_ACTIONS);
        actions
    }

    pub fn end_player_turn(&mut self) {
        for i in 0..5 {
            self.cards[i + 5] += self.dev_card_bought[i];
            self.dev_card_bought[i] = 0;
        }

        self.used_dev_card_current_turn = false;
    }
}

fn generate_maritime_trade_actions(
    actions: &mut Vec<Action>,
    source_resource: Resource,
    amount: u8,
    bank: &[u8; 5],
) {
    for r in Resource::ALL {
        // The bank can only give out what it still has.
        if bank[r as usize] == 0 {
            continue;
        }

        actions.push(Action::MaritimeTrade((source_resource, amount), r));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn port_at_node_matches_table() {
        assert_eq!(port_at_node(NodeId::new(11)), Some(Port::Brick));
        assert_eq!(port_at_node(NodeId::new(0)), Some(Port::ThreeToOne));
        assert_eq!(port_at_node(NodeId::new(12)), None);
        let count = (0..54u8)
            .filter(|&n| port_at_node(NodeId::new(n)).is_some())
            .count();
        assert_eq!(count, 18);
    }

    fn p0() -> PlayerId {
        PlayerId::new(0)
    }
    fn p1() -> PlayerId {
        PlayerId::new(1)
    }

    #[test]
    fn new_player_has_zero_cards_and_counts() {
        let p = Player::new(p0());
        assert_eq!(p.cards[..], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(p.num_road, 0);
        assert_eq!(p.num_settlement, 0);
        assert_eq!(p.num_city, 0);
    }

    #[test]
    fn add_resource_card() {
        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Ore, 3);
        assert_eq!(p.cards[Resource::Ore as usize], 3);
        p.add_resource_card(Resource::Ore, 2);
        assert_eq!(p.cards[Resource::Ore as usize], 5);
    }

    #[test]
    fn add_dev_card() {
        let mut p = Player::new(p0());
        p.add_dev_card(DevCard::Knight);
        assert_eq!(p.cards[DevCard::Knight as usize], 0);
        assert_eq!(p.dev_card_bought[0], 1);
    }

    #[test]
    fn end_player_turn_moves_bought_dev_cards() {
        let mut p = Player::new(p0());
        p.add_dev_card(DevCard::Knight);
        assert_eq!(p.cards[DevCard::Knight as usize], 0);

        p.end_player_turn();
        assert_eq!(p.cards[DevCard::Knight as usize], 1);
        assert_eq!(p.dev_card_bought[0], 0);
    }

    #[test]
    fn use_knight_increments_num_used_knight_cards() {
        let mut p = Player::new(p0());
        p.cards[DevCard::Knight as usize] = 2;

        p.use_dev_card(DevCard::Knight);
        assert_eq!(p.num_used_knight_cards, 1);

        p.use_dev_card(DevCard::Knight);
        assert_eq!(p.num_used_knight_cards, 2);
    }

    #[test]
    fn use_non_knight_dev_card_does_not_change_knight_count() {
        let mut p = Player::new(p0());
        p.cards[DevCard::Monopoly as usize] = 1;
        p.cards[DevCard::YearOfPlenty as usize] = 1;
        p.cards[DevCard::RoadBuilding as usize] = 1;

        p.use_dev_card(DevCard::Monopoly);
        p.use_dev_card(DevCard::YearOfPlenty);
        p.use_dev_card(DevCard::RoadBuilding);

        assert_eq!(p.num_used_knight_cards, 0);
    }

    // Road 0 connects nodes [0, 3]. Connected roads are 1 and 6.
    #[test]
    fn get_available_roads_from_single_road() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let p = Player::new(p0());
        let mut roads = p.get_available_roads(&board);
        roads.sort();
        assert_eq!(roads, [RoadId::new(1), RoadId::new(6)]);
    }

    #[test]
    fn get_available_roads_blocked_by_opponent_structure() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());
        board.build_structure(NodeId::new(3), p1(), Building::Settlement);

        let p = Player::new(p0());
        let roads = p.get_available_roads(&board);
        assert_eq!(roads, [RoadId::new(1)]);
    }

    #[test]
    fn get_available_roads_blocked_by_opponent_structure2() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(57), p0());
        board.build_road(RoadId::new(51), p0());

        board.build_structure(NodeId::new(44), p1(), Building::Settlement);
        board.build_structure(NodeId::new(30), p1(), Building::Settlement);

        let p = Player::new(p0());
        let mut roads = p.get_available_roads(&board);
        roads.sort();

        assert_eq!(roads, [RoadId::new(43), RoadId::new(44), RoadId::new(58)]);
    }

    #[test]
    fn get_available_roads_blocked_by_opponent_structure3() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(27), p0());
        board.build_road(RoadId::new(28), p0());

        board.build_structure(NodeId::new(23), p1(), Building::Settlement);
        board.build_road(RoadId::new(35), p1());

        let p = Player::new(p0());
        let mut roads = p.get_available_roads(&board);
        roads.sort();

        assert_eq!(roads, [RoadId::new(20), RoadId::new(29), RoadId::new(36)]);
    }

    // Road 1 [0,4] sits between P0's road 0 [0,3] and road 7 [4,8]. Node 0
    // holds P1's settlement, so P0 can't connect through it, but node 4 is
    // free, so road 1 is still legal via node 4.
    #[test]
    fn get_available_roads_connects_through_free_end_when_other_end_blocked() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());
        board.build_road(RoadId::new(7), p0());
        board.build_structure(NodeId::new(0), p1(), Building::Settlement);

        let p = Player::new(p0());
        let mut roads = p.get_available_roads(&board);
        roads.sort();

        assert_eq!(
            roads,
            [
                RoadId::new(1),
                RoadId::new(2),
                RoadId::new(6),
                RoadId::new(12),
                RoadId::new(13),
            ]
        );
    }

    // Road 0 connects nodes [0, 3]. Both endpoints are available.
    #[test]
    fn get_available_nodes_from_single_road() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let p = Player::new(p0());
        let mut nodes = p.get_available_nodes(&board);
        nodes.sort();
        assert_eq!(nodes, [NodeId::new(0), NodeId::new(3)]);
    }

    // Node 0's nearby nodes are [3, 4]. Structure on 4 blocks node 0.
    #[test]
    fn get_available_nodes_respects_distance_rule() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());
        board.build_structure(NodeId::new(4), p0(), Building::Settlement);

        let p = Player::new(p0());
        let nodes = p.get_available_nodes(&board);
        assert_eq!(nodes, [NodeId::new(3)]);
    }

    #[test]
    fn get_existing_settlements_finds_only_own() {
        let mut board = Board::new(&[]);
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);
        board.build_structure(NodeId::new(10), p1(), Building::Settlement);
        board.build_structure(NodeId::new(20), p0(), Building::City);

        let p = Player::new(p0());
        assert_eq!(p.get_existing_settlements(&board), [NodeId::new(0)]);
    }

    #[test]
    fn initiate_trade_needs_cards_and_offers_left() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        let can_trade = |p: &Player, offered: u8| {
            p.get_available_actions(&board, &[0u8; 5], &[19; 5], &offered)
                .contains(&Action::InitiateTrade)
        };

        // Nothing to give.
        assert!(!can_trade(&p, 0));

        p.add_resource_card(Resource::Wool, 1);
        for offered in 0..MAX_TRADE_OFFERS_PER_TURN {
            assert!(can_trade(&p, offered));
        }
        assert!(!can_trade(&p, MAX_TRADE_OFFERS_PER_TURN));
    }

    #[test]
    fn get_available_actions_no_resources_only_end_turn() {
        let board = Board::new(&[]);
        let p = Player::new(p0());
        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_road_building() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 1);
        p.add_resource_card(Resource::Lumber, 1);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::BuildRoad(RoadId::new(1)),
                Action::BuildRoad(RoadId::new(6)),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_road_no_resources() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 1);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_settlement() {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 1);
        p.add_resource_card(Resource::Lumber, 1);
        p.add_resource_card(Resource::Grain, 1);
        p.add_resource_card(Resource::Wool, 1);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::BuildRoad(RoadId::new(1)),
                Action::BuildRoad(RoadId::new(6)),
                Action::BuildStructure(Building::Settlement, NodeId::new(0)),
                Action::BuildStructure(Building::Settlement, NodeId::new(3)),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_city() {
        let mut board = Board::new(&[]);
        // Node 7 is not a port — keeps this test focused on city building.
        board.build_structure(NodeId::new(7), p0(), Building::Settlement);

        let mut p = Player::new(p0());
        p.num_settlement = 1;
        p.add_resource_card(Resource::Ore, 3);
        p.add_resource_card(Resource::Grain, 2);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::BuildStructure(Building::City, NodeId::new(7)),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_city_requires_settlement() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Ore, 3);
        p.add_resource_card(Resource::Grain, 2);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_maritime_trade_4_for_1() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 4);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Brick),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Lumber),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Ore),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Grain),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Wool),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_maritime_trade_skips_resources_bank_is_out_of() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 4);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19, 0, 19, 0, 19],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Brick),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Ore),
                Action::MaritimeTrade((Resource::Brick, 4), Resource::Wool),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_year_of_plenty_needs_cards_in_bank() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.cards[DevCard::YearOfPlenty as usize] = 1;

        let playable = Action::UseDevCard(DevCard::YearOfPlenty);
        assert!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[0, 0, 1, 0, 0],
                &MAX_TRADE_OFFERS_PER_TURN
            )
            .contains(&playable)
        );
        assert!(
            !p.get_available_actions(
                &board,
                &[0u8; 5],
                &[0; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            )
            .contains(&playable)
        );
    }

    #[test]
    fn get_available_actions_no_maritime_trade_with_3() {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 3);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_road_building_dev_card_available_when_road_can_be_built()
     {
        let mut board = Board::new(&[]);
        board.build_road(RoadId::new(0), p0());

        let mut p = Player::new(p0());
        p.cards[DevCard::RoadBuilding as usize] = 1;

        let actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        assert!(actions.contains(&Action::UseDevCard(DevCard::RoadBuilding)));
    }

    #[test]
    fn get_available_actions_road_building_dev_card_not_available_when_no_road_can_be_built()
     {
        let board = Board::new(&[]);
        let mut p = Player::new(p0());
        p.cards[DevCard::RoadBuilding as usize] = 1;

        let actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        assert!(!actions.contains(&Action::UseDevCard(DevCard::RoadBuilding)));
    }

    // ---- get_available_nodes_for_initial_board_setup tests ----

    #[test]
    fn initial_board_setup_all_nodes_available_on_empty_board() {
        let board = Board::new(&[]);
        let p = Player::new(p0());

        let nodes = p.get_available_nodes_for_initial_board_setup(&board);
        assert_eq!(nodes.len(), 54);
    }

    #[test]
    fn initial_board_setup_excludes_occupied_and_nearby_nodes() {
        let mut board = Board::new(&[]);
        // Place a settlement at node 0. Node 0's nearby nodes are [3, 4].
        board.build_structure(NodeId::new(0), p1(), Building::Settlement);

        let p = Player::new(p0());
        let nodes = p.get_available_nodes_for_initial_board_setup(&board);

        // Node 0 is occupied, nodes 3 and 4 are nearby — all three excluded.
        assert!(!nodes.contains(&NodeId::new(0)));
        assert!(!nodes.contains(&NodeId::new(3)));
        assert!(!nodes.contains(&NodeId::new(4)));
        assert_eq!(nodes.len(), 54 - 3);
    }

    #[test]
    fn initial_board_setup_multiple_settlements_exclude_correctly() {
        let mut board = Board::new(&[]);
        // Node 0 nearby: [3, 4]. Node 7 nearby: [3, 11, 12].
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);
        board.build_structure(NodeId::new(7), p1(), Building::Settlement);

        let p = Player::new(p0());
        let nodes = p.get_available_nodes_for_initial_board_setup(&board);

        for n in [0, 3, 4, 7, 11, 12] {
            assert!(
                !nodes.contains(&NodeId::new(n)),
                "node {} should be excluded",
                n
            );
        }
        // Node 3 is nearby both 0 and 7, but deduplication doesn't matter for count.
        // Excluded: 0, 3, 4, 7, 11, 12 = 6 unique nodes.
        assert_eq!(nodes.len(), 54 - 6);
    }

    // ---- get_available_roads_for_initial_board_setup tests ----

    #[test]
    fn initial_road_setup_returns_roads_around_settlement() {
        let mut board = Board::new(&[]);
        // Place player 0's settlement at node 0 (containing roads: [0, 1]).
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);

        let p = Player::new(p0());
        let mut roads = p.get_available_roads_for_initial_board_setup(&board);
        roads.sort();

        assert_eq!(roads, [RoadId::new(0), RoadId::new(1)]);
    }

    #[test]
    fn initial_road_setup_skips_settlement_with_existing_road() {
        let mut board = Board::new(&[]);
        // Player 0 has two settlements: node 0 and node 10.
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);
        board.build_structure(NodeId::new(10), p0(), Building::Settlement);

        // Build a road next to node 0 — now node 0's settlement is "complete".
        board.build_road(RoadId::new(0), p0());

        let p = Player::new(p0());
        let mut roads = p.get_available_roads_for_initial_board_setup(&board);
        roads.sort();

        // Should only return roads around node 10, not node 0.
        let expected: Vec<RoadId> =
            NODE_TO_CONTAINING_ROADS[10].iter().copied().collect();
        let mut expected_sorted = expected;
        expected_sorted.sort();

        assert_eq!(roads, expected_sorted);
    }

    #[test]
    fn initial_road_setup_ignores_other_players_settlements() {
        let mut board = Board::new(&[]);
        // Player 1's settlement at node 0.
        board.build_structure(NodeId::new(0), p1(), Building::Settlement);
        // Player 0's settlement at node 10.
        board.build_structure(NodeId::new(10), p0(), Building::Settlement);

        let p = Player::new(p0());
        let mut roads = p.get_available_roads_for_initial_board_setup(&board);
        roads.sort();

        // Should only return roads around node 10 (player 0's settlement).
        let expected: Vec<RoadId> =
            NODE_TO_CONTAINING_ROADS[10].iter().copied().collect();
        let mut expected_sorted = expected;
        expected_sorted.sort();

        assert_eq!(roads, expected_sorted);
    }

    // ---- port maritime trade tests ----

    #[test]
    fn get_available_actions_2_for_1_ports_grant_trades() {
        // (node, port resource) — one node from each 2:1 port pair.
        let cases = [
            (11, Resource::Brick),
            (33, Resource::Lumber),
            (42, Resource::Ore),
            (49, Resource::Grain),
            (10, Resource::Wool),
        ];

        for (node, resource) in cases {
            let mut board = Board::new(&[]);
            board.build_structure(
                NodeId::new(node),
                p0(),
                Building::Settlement,
            );

            let mut p = Player::new(p0());
            p.add_resource_card(resource, 2);

            let mut actions = p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN,
            );
            actions.sort();
            assert_eq!(
                actions,
                [
                    Action::MaritimeTrade((resource, 2), Resource::Brick),
                    Action::MaritimeTrade((resource, 2), Resource::Lumber),
                    Action::MaritimeTrade((resource, 2), Resource::Ore),
                    Action::MaritimeTrade((resource, 2), Resource::Grain),
                    Action::MaritimeTrade((resource, 2), Resource::Wool),
                    Action::EndTurn,
                ],
                "port at node {} for {:?}",
                node,
                resource,
            );
        }
    }

    #[test]
    fn get_available_actions_2_for_1_port_requires_2_resources() {
        let mut board = Board::new(&[]);
        // Brick port at node 11.
        board.build_structure(NodeId::new(11), p0(), Building::Settlement);

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 1);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_3_to_1_port_grants_trades_for_any_resource() {
        let mut board = Board::new(&[]);
        // Node 0 has a ThreeToOne port.
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);

        let mut p = Player::new(p0());
        for r in Resource::ALL {
            p.add_resource_card(r, 3);
        }

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        let mut expected: Vec<Action> = Vec::new();
        for src in Resource::ALL {
            for want in Resource::ALL {
                expected.push(Action::MaritimeTrade((src, 3), want));
            }
        }
        expected.push(Action::EndTurn);
        assert_eq!(actions, expected);
    }

    #[test]
    fn get_available_actions_3_to_1_port_requires_3_resources() {
        let mut board = Board::new(&[]);
        board.build_structure(NodeId::new(0), p0(), Building::Settlement);

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 2);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_port_owned_by_other_player_no_benefit() {
        let mut board = Board::new(&[]);
        // Brick port at node 11, owned by p1.
        board.build_structure(NodeId::new(11), p1(), Building::Settlement);

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 2);

        assert_eq!(
            p.get_available_actions(
                &board,
                &[0u8; 5],
                &[19; 5],
                &MAX_TRADE_OFFERS_PER_TURN
            ),
            [Action::EndTurn]
        );
    }

    #[test]
    fn get_available_actions_port_with_city_grants_trade() {
        let mut board = Board::new(&[]);
        // Brick port at node 11, with a city (not just a settlement).
        board.build_structure(NodeId::new(11), p0(), Building::City);

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 2);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Brick),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Lumber),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Ore),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Grain),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Wool),
                Action::EndTurn,
            ]
        );
    }

    #[test]
    fn get_available_actions_duplicate_ports_dont_duplicate_trades() {
        let mut board = Board::new(&[]);
        // Both node 11 and node 16 are Brick ports.
        board.build_structure(NodeId::new(11), p0(), Building::Settlement);
        board.build_structure(NodeId::new(16), p0(), Building::Settlement);

        let mut p = Player::new(p0());
        p.add_resource_card(Resource::Brick, 2);

        let mut actions = p.get_available_actions(
            &board,
            &[0u8; 5],
            &[19; 5],
            &MAX_TRADE_OFFERS_PER_TURN,
        );
        actions.sort();
        assert_eq!(
            actions,
            [
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Brick),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Lumber),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Ore),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Grain),
                Action::MaritimeTrade((Resource::Brick, 2), Resource::Wool),
                Action::EndTurn,
            ]
        );
    }
}
