//! A JSON snapshot of a game for rendering: the shape the game UI reads (see
//! `packages/game/src/types.ts`, `FullState`). The Python bindings (the
//! server) and the WebAssembly bindings (the in-browser client) both send
//! exactly this, so the UI can't tell them apart.

use serde_json::Value;
use serde_json::json;

use crate::Building;
use crate::DevCard;
use crate::FullState;
use crate::Phase;
use crate::Resource;
use crate::TileType;

pub fn resource_name(r: Resource) -> &'static str {
    match r {
        Resource::Brick => "brick",
        Resource::Lumber => "lumber",
        Resource::Ore => "ore",
        Resource::Grain => "grain",
        Resource::Wool => "wool",
    }
}

fn tile_resource_name(t: TileType) -> &'static str {
    match t {
        TileType::Hills => "brick",
        TileType::Forest => "lumber",
        TileType::Mountains => "ore",
        TileType::Fields => "grain",
        TileType::Pasture => "wool",
        TileType::Desert => "desert",
    }
}

pub fn dev_card_name(d: DevCard) -> &'static str {
    match d {
        DevCard::Knight => "knight",
        DevCard::VictoryPoint => "victory_point",
        DevCard::RoadBuilding => "road_building",
        DevCard::YearOfPlenty => "year_of_plenty",
        DevCard::Monopoly => "monopoly",
    }
}

fn per_dev_card(counts: &[u8; 5]) -> Value {
    let mut m = serde_json::Map::new();
    for (i, d) in DevCard::ALL.into_iter().enumerate() {
        m.insert(dev_card_name(d).into(), counts[i].into());
    }
    Value::Object(m)
}

fn per_resource(counts: &[u8; 5]) -> Value {
    let mut m = serde_json::Map::new();
    for r in Resource::ALL {
        m.insert(resource_name(r).into(), counts[r as usize].into());
    }
    Value::Object(m)
}

/// The snapshot as a JSON value:
///   {
///     "current_player": int,
///     "phase": str,
///     "phase_data": {"target_counts": [int]}             (discard)
///                 | {"offerer": int, "gives": {brick, ...},
///                    "wants": {brick, ...}}               (respond_to_trade)
///                 | {"gives": {...}, "wants": {...},
///                    "accepted": [int]}                   (select_trade_partner;
///                                                          accepted seats)
///                 | null,
///     "last_dice_roll": int | null,
///     "winner": int | null,
///     "longest_road": {"player": int, "length": int} | null,
///     "largest_army": {"player": int, "knights": int} | null,
///     "tiles": [{tile_id, resource, dice, has_robber}], by tile id,
///     "roads": [{road_id, player}],
///     "structures": [{node_id, building, player}],
///     "players": [{id, vp, public_vp, knights_played, road_length,
///                  dev_cards, cards: {brick, lumber, ore, grain, wool},
///                  dev_hand: {knight, victory_point, road_building,
///                             year_of_plenty, monopoly},
///                  dev_bought: {same keys: bought this turn}}],
///     "bank": {brick, lumber, ore, grain, wool},
///     "dev_cards_left": int,
///     "trade_offers_left": int,
///   }
pub fn full_state_json(fs: &FullState) -> Value {
    let (phase, phase_data) = match &fs.phase {
        Phase::InitialSettlementPlacement => {
            ("initial_settlement_placement", Value::Null)
        }
        Phase::InitialRoadPlacement => ("initial_road_placement", Value::Null),
        Phase::Discard { target_counts } => {
            ("discard", json!({ "target_counts": target_counts }))
        }
        Phase::MoveRobber => ("move_robber", Value::Null),
        Phase::StealResource => ("steal_resource", Value::Null),
        Phase::BeforeRoll => ("before_roll", Value::Null),
        Phase::ContinueAction => ("continue_action", Value::Null),
        Phase::GameEnded => ("game_ended", Value::Null),
        Phase::ProposeTrade => ("propose_trade", Value::Null),
        Phase::RespondToTrade { offerer, offer } => (
            "respond_to_trade",
            json!({
                "offerer": u8::from(*offerer),
                "gives": per_resource(&offer.gives()),
                "wants": per_resource(&offer.wants()),
            }),
        ),
        Phase::SelectTradePartner { offer, accepted } => (
            "select_trade_partner",
            json!({
                "gives": per_resource(&offer.gives()),
                "wants": per_resource(&offer.wants()),
                "accepted": (0..4u8)
                    .filter(|&i| accepted[i as usize])
                    .collect::<Vec<_>>(),
            }),
        ),
    };

    // Tiles live in buckets by dice number (the desert at 7); list them by
    // tile id instead.
    let mut tiles: Vec<(u8, Value)> = Vec::with_capacity(19);
    let robber = fs.board.get_robber_position();
    for (dice_offset, bucket) in fs.board.dice_to_tiles.iter().enumerate() {
        for tile in bucket {
            let id = u8::from(tile.tile_index);
            tiles.push((
                id,
                json!({
                    "tile_id": id,
                    "resource": tile_resource_name(tile.tile_type),
                    "dice": dice_offset as u8 + 2,
                    "has_robber": tile.tile_index == robber,
                }),
            ));
        }
    }
    tiles.sort_by_key(|(id, _)| *id);

    let roads: Vec<Value> = fs
        .board
        .roads
        .iter()
        .enumerate()
        .filter_map(|(i, road)| {
            road.get()
                .map(|p| json!({ "road_id": i as u8, "player": u8::from(p) }))
        })
        .collect();

    let structures: Vec<Value> = fs
        .board
        .structures
        .iter()
        .enumerate()
        .filter_map(|(i, s)| {
            s.get().map(|(building, p)| {
                json!({
                    "node_id": i as u8,
                    "building": match building {
                        Building::Settlement => "settlement",
                        Building::City => "city",
                    },
                    "player": u8::from(p),
                })
            })
        })
        .collect();

    let players: Vec<Value> = (0..4)
        .map(|i| {
            json!({
                "id": i as u8,
                "vp": fs.vps[i],
                "public_vp": fs.public_vps[i],
                "knights_played": fs.knights_played[i],
                "road_length": fs.road_lengths[i],
                "dev_cards": fs.dev_card_counts[i],
                "cards": per_resource(&fs.player_cards[i]),
                "dev_hand": per_dev_card(&fs.dev_hands[i]),
                "dev_bought": per_dev_card(&fs.dev_bought[i]),
            })
        })
        .collect();

    json!({
        "current_player": u8::from(fs.current_player),
        "last_dice_roll": fs.last_dice_roll,
        "winner": fs.winner.map(u8::from),
        "phase": phase,
        "phase_data": phase_data,
        "longest_road": fs.longest_road.map(|(p, length)| {
            json!({ "player": u8::from(p), "length": length })
        }),
        "largest_army": fs.largest_army.map(|(p, knights)| {
            json!({ "player": u8::from(p), "knights": knights })
        }),
        "tiles": tiles.into_iter().map(|(_, t)| t).collect::<Vec<_>>(),
        "roads": roads,
        "structures": structures,
        "players": players,
        "bank": per_resource(&fs.bank),
        "dev_cards_left": fs.dev_cards_left,
        "trade_offers_left": fs.trade_offers_left,
    })
}
