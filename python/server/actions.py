"""Decode the engine's flat action index into a structured, human-readable form.

Mirrors the layout in `crates/engine_py/src/lib.rs`:
  [  0,  72)  build_road(road_id)
  [ 72, 126)  build_settlement(node_id)
  [126, 180)  build_city(node_id)
  [180, 185)  discard_resource(resource)
  [185, 204)  move_robber(tile_id)
  [204, 208)  steal_card(relative_player_id): the victim relative to the
              acting player (1 = next player, ...); decoded to an absolute
              seat in `player_id`
  [208, 283)  maritime_trade(give_resource, give_amount, want_resource)
  283         end_turn
  284         buy_dev_card
  [285, 290)  play_dev_card (DevCard::ALL order: knight, vp, road_building, yop, monopoly)
  [290, 295)  year_of_plenty_select(resource)
  [295, 300)  monopoly_select(resource)
  300         roll_dice
  301         initiate_trade
  [302, 622)  broadcast_trade_offer(gives, wants): the offer at index - 302
              in `TRADE_OFFERS`
  622         accept_trade
  623         reject_trade
  [624, 628)  select_trade_partner: 624 = nobody, then the partner relative to
              the offerer (625 = next player, ...); decoded to an absolute
              seat in `player_id`
"""

from itertools import combinations_with_replacement
from typing import TypedDict

NUM_ACTIONS = 628

RESOURCES = ["brick", "lumber", "ore", "grain", "wool"]

# DevCard::ALL order in `crates/engine/src/action.rs`.
DEV_CARDS = [
    "knight",
    "victory_point",
    "road_building",
    "year_of_plenty",
    "monopoly",
]

PLAY_DEV_CARD_KINDS = {
    "knight": "play_knight",
    "victory_point": "play_victory_point",
    "road_building": "play_road_building",
    "year_of_plenty": "play_year_of_plenty",
    "monopoly": "play_monopoly",
}

PLAY_DEV_CARD_LABELS = {
    "knight": "Play knight",
    "victory_point": "Reveal victory point",
    "road_building": "Play road building",
    "year_of_plenty": "Play year of plenty",
    "monopoly": "Play monopoly",
}


INITIATE_TRADE = 301
BROADCAST_TRADE_OFFER = 302
ACCEPT_TRADE = 622
REJECT_TRADE = 623
SELECT_TRADE_PARTNER = 624


def _trade_offers() -> list[tuple[tuple[int, ...], tuple[int, ...]]]:
    """Every offer as (gives, wants) counts in RESOURCES order, in the order
    of the engine's `TradeOffer::index`: one card for one to three others,
    or two or three cards for one other, sorted by the packed (2 bits per
    resource) gives, then wants. `Engine.trade_offers()` is the source of
    truth; test_actions.py checks this copy against it."""

    def counts(resources: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(resources.count(r) for r in range(len(RESOURCES)))

    offers = []
    for single in range(len(RESOURCES)):
        others = [r for r in range(len(RESOURCES)) if r != single]
        for size in (1, 2, 3):
            for group in combinations_with_replacement(others, size):
                offers.append((counts((single,)), counts(group)))
                if size > 1:
                    offers.append((counts(group), counts((single,))))

    def packed(side: tuple[int, ...]) -> int:
        return sum(count << (2 * i) for i, count in enumerate(side))

    return sorted(offers, key=lambda o: (packed(o[0]), packed(o[1])))


TRADE_OFFERS = _trade_offers()
assert len(TRADE_OFFERS) == ACCEPT_TRADE - BROADCAST_TRADE_OFFER


def _cards(counts: tuple[int, ...]) -> dict[str, int]:
    return {r: c for r, c in zip(RESOURCES, counts)}


def _cards_label(counts: tuple[int, ...]) -> str:
    return ", ".join(f"{c} {r}" for r, c in zip(RESOURCES, counts) if c)


class DecodedAction(TypedDict, total=False):
    index: int
    kind: str
    label: str
    # Optional payload fields, set per kind:
    road_id: int
    node_id: int
    tile_id: int
    player_id: int
    resource: str
    give_resource: str
    give_amount: int
    want_resource: str
    dev_card: str
    # broadcast_trade_offer: what the offerer gives and wants.
    gives: dict[str, int]
    wants: dict[str, int]


def decode_action(index: int, current_player: int) -> DecodedAction:
    """`current_player` is the seat taking the action, needed to turn a
    steal's relative victim into an absolute seat."""
    if not 0 <= index < NUM_ACTIONS:
        raise ValueError(f"action index out of range: {index}")

    if index < 72:
        return {
            "index": index,
            "kind": "build_road",
            "road_id": index,
            "label": f"Build road r{index:02d}",
        }
    if index < 126:
        node_id = index - 72
        return {
            "index": index,
            "kind": "build_settlement",
            "node_id": node_id,
            "label": f"Build settlement on n{node_id:02d}",
        }
    if index < 180:
        node_id = index - 126
        return {
            "index": index,
            "kind": "build_city",
            "node_id": node_id,
            "label": f"Build city on n{node_id:02d}",
        }
    if index < 185:
        resource = RESOURCES[index - 180]
        return {
            "index": index,
            "kind": "discard_resource",
            "resource": resource,
            "label": f"Discard 1 {resource}",
        }
    if index < 204:
        tile_id = index - 185
        return {
            "index": index,
            "kind": "move_robber",
            "tile_id": tile_id,
            "label": f"Move robber to t{tile_id:02d}",
        }
    if index < 208:
        player_id = (current_player + index - 204) % 4
        return {
            "index": index,
            "kind": "steal_card",
            "player_id": player_id,
            "label": f"Steal from p{player_id}",
        }
    if index < 283:
        offset = index - 208
        give_resource = RESOURCES[offset // 15]
        amt_idx = (offset % 15) // 5
        want_resource = RESOURCES[offset % 5]
        give_amount = amt_idx + 2
        return {
            "index": index,
            "kind": "maritime_trade",
            "give_resource": give_resource,
            "give_amount": give_amount,
            "want_resource": want_resource,
            "label": (
                f"Trade {give_amount} {give_resource} → 1 {want_resource}"
            ),
        }
    if index == 283:
        return {"index": 283, "kind": "end_turn", "label": "End turn"}
    if index == 284:
        return {"index": 284, "kind": "buy_dev_card", "label": "Buy dev card"}
    if index < 290:
        dev_card = DEV_CARDS[index - 285]
        return {
            "index": index,
            "kind": PLAY_DEV_CARD_KINDS[dev_card],
            "dev_card": dev_card,
            "label": PLAY_DEV_CARD_LABELS[dev_card],
        }
    if index < 295:
        resource = RESOURCES[index - 290]
        return {
            "index": index,
            "kind": "year_of_plenty_select",
            "resource": resource,
            "label": f"Take 1 {resource}",
        }
    if index == 300:
        return {"index": 300, "kind": "roll_dice", "label": "Roll dice"}
    if index == INITIATE_TRADE:
        return {"index": index, "kind": "initiate_trade", "label": "Offer a trade"}
    if BROADCAST_TRADE_OFFER <= index < ACCEPT_TRADE:
        gives, wants = TRADE_OFFERS[index - BROADCAST_TRADE_OFFER]
        return {
            "index": index,
            "kind": "broadcast_trade_offer",
            "gives": _cards(gives),
            "wants": _cards(wants),
            "label": f"Offer {_cards_label(gives)} for {_cards_label(wants)}",
        }
    if index == ACCEPT_TRADE:
        return {"index": index, "kind": "accept_trade", "label": "Accept the trade"}
    if index == REJECT_TRADE:
        return {"index": index, "kind": "reject_trade", "label": "Reject the trade"}
    if index == SELECT_TRADE_PARTNER:
        return {
            "index": index,
            "kind": "select_trade_partner",
            "label": "Trade with nobody",
        }
    if index > SELECT_TRADE_PARTNER:
        player_id = (current_player + index - SELECT_TRADE_PARTNER) % 4
        return {
            "index": index,
            "kind": "select_trade_partner",
            "player_id": player_id,
            "label": f"Trade with p{player_id}",
        }
    resource = RESOURCES[index - 295]
    return {
        "index": index,
        "kind": "monopoly_select",
        "resource": resource,
        "label": f"Take all {resource}",
    }
