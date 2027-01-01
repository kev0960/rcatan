"""Where everything sits in the engine's flat state vector and action space.

Index constants only, no layers. See `state_to_vec` and `action_to_index` in
crates/engine/src/encoding.rs and `privileged_to_vec` in
crates/engine_py/src/lib.rs for the exact layouts.
"""

NUM_NODES = 54
NUM_ROADS = 72
STATE_LEN = 2107
# The last public float is the turn owner's remaining offer allowance.
PRE_TRADE_ALLOWANCE_STATE_LEN = 2106
# The state before trades between players were appended (2026-12-15): the
# trade phase, the offer, the offerer and who accepted. Checkpoints trained on
# it still load and read only the first 2085 floats; they never trade (see
# `train.ppo.NoTradeActor`).
PRE_TRADE_STATE_LEN = 2085
# The state before the opponents' income, bank, dev deck, pieces left and
# robber tile were appended. Checkpoints trained on it (215919,
# 222940, ...) still load: their networks read only the first 2033 floats.
BEFORE_ROLL_STATE_LEN = 2033
# The state before the before-roll phase and flag were appended (2026-12-04).
# Checkpoints trained on it (155220, 091805, ...) still load: their networks
# read only the first 2031 floats.
CARD_ESTIMATE_STATE_LEN = 2031
# The state before the card estimates were appended (2026-11-07). Checkpoints
# trained on it (230211, 115058, 221927, ...) still load: their networks read
# only the first 2016 floats.
LEGACY_STATE_LEN = 2016

ROADS = slice(0, 288)  # 72 * owner one-hot[4]
SETTLEMENTS = slice(288, 504)  # 54 * owner one-hot[4]
CITIES = slice(504, 720)  # 54 * owner one-hot[4]
HAND = slice(720, 725)  # current player's resources / 10, clipped at 1
OFFER_GIVES = slice(2088, 2093)  # proposer gives / 3
OFFER_WANTS = slice(2093, 2098)  # proposer wants / 3
NODE_FEATURES = slice(732, 1920)  # 54 * [22]: production, robber, port
# Per-game values: 12, then everything from 1920 to the end of the state
# (96, plus 15 card estimates, 2 before-roll features, 15 expected production
# values for opponents, 37 for the bank, dev deck, pieces and robber, and 21
# for the trade in progress, plus the remaining offer allowance).
GLOBALS_HEAD = slice(720, 732)
GLOBALS_TAIL_START = 1920

# What tells a ProposeTrade state from the main-phase state before it (see
# `state_to_vec` and `train.ppo.DirectOfferActor`): the phase flags and the
# offer InitiateTrade already used up.
NORMAL_TURN_PHASE = 1981  # phase one-hot [1976, 1982), slot 5
PROPOSE_TRADE_PHASE = 2085  # trade phase one-hot [2085, 2088), slot 0
OFFERS_LEFT = 2106  # remaining offers this turn / MAX_TRADE_OFFERS_PER_TURN
MAX_TRADE_OFFERS_PER_TURN = 3

ROAD_DIM = 4
NODE_DIM = 4 + 4 + 22


def global_dim(state_len: int = STATE_LEN) -> int:
    """199 global features per game, including the remaining trade allowance."""
    return GLOBALS_HEAD.stop - GLOBALS_HEAD.start + state_len - GLOBALS_TAIL_START


GLOBAL_DIM = global_dim()
# Train on the full state, including the remaining trade allowance.
TRAINING_STATE_LENS = {global_dim(STATE_LEN): STATE_LEN}

# Action space layout (see `action_to_index` in crates/engine/src/encoding.rs).
NUM_ACTIONS = 628
END_TURN = 283
# The action space before trades between players (2026-12-15): [301, 628)
# are InitiateTrade, the 320 offers, AcceptTrade, RejectTrade and the 4
# SelectTradePartner choices. Actors trained on it still load; see
# `train.ppo.NoTradeActor`.
PRE_TRADE_NUM_ACTIONS = 301
INITIATE_TRADE = 301
TRADE_OFFERS = slice(302, 622)  # BroadcastTradeOffer, in Engine.trade_offers() order
NUM_TRADE_OFFERS = TRADE_OFFERS.stop - TRADE_OFFERS.start
ACCEPT_TRADE = 622
REJECT_TRADE = 623
SELECT_NO_TRADE_PARTNER = 624
# The action space before RollDice (300) was added on 2026-12-04. Actors
# trained on it still load; see `train.ppo.RollFirstActor`.
LEGACY_NUM_ACTIONS = 300
# Roads, then settlements and cities: everything else starts here.
OTHER_ACTIONS_START = 180
NUM_OTHER_ACTIONS = NUM_ACTIONS - OTHER_ACTIONS_START  # [180, 628)
# Inside those: [180, 185) discard, then [185, 204) move the robber to tile
# 0-18, then [204, 628) the rest (steal, maritime trades, end turn, dev
# cards, roll, trades between players).
ROLL_DICE = 300
NUM_TILES = 19
NUM_DISCARD_ACTIONS = 5

# Players and resources per game.
NUM_PLAYERS = 4
NUM_RESOURCES = 5

# Maritime trades: [208, 283) -> 5 give_r * 3 ratios (2,3,4) * 5 want_r = 75.
MARITIME_START = 208
NUM_MARITIME_ACTIONS = 75

NUM_DEV_TYPES = 5
PRIVILEGED_PER_OPP = 11  # true hand (5) + true dev breakdown (5) + true VP (1)
PRIVILEGED_LEN = 3 * PRIVILEGED_PER_OPP  # 33

# Exact state slices from `crates/engine/src/encoding.rs` (2,107 public floats).
# Keeping all offsets here lets you focus on architecture rather than indexing.
OPP_TOTAL_CARDS = slice(725, 728)  # 3: seats 1..3 total cards / 20, clipped
LONGEST_ROAD_HOLDER = slice(728, 732)  # 4: rotated one-hot
MY_ROLL_PRODUCTION = slice(
    1920, 1970
)  # 5 * 10: (resource, dice_slot) cards / 4, clipped
MY_RESOURCE_PORTS = slice(1970, 1975)  # 5: 2:1 ports owned by seat 0
MY_GENERIC_PORT = slice(1975, 1976)  # 1: 3:1 port owned by seat 0
PHASE = slice(1976, 1982)  # 6: initial settle/road, discard, robber, steal, main
PENDING_DEV = slice(1982, 1985)  # 3: road building, year of plenty, monopoly
TO_DISCARD = slice(1985, 1986)  # 1: cards seat 0 still must discard / 10
MY_PLAYABLE_DEVS = slice(1986, 1991)  # 5: playable dev cards / 5, clipped
MY_BOUGHT_DEVS = slice(1991, 1996)  # 5: bought this turn / 2, clipped
USED_DEV_THIS_TURN = slice(1996, 1997)  # 1: binary flag
VPS = slice(1997, 2001)  # 4: VP / 10 (seat 0 full, seats 1..3 public)
KNIGHTS_PLAYED = slice(2001, 2005)  # 4: knights / 7, clipped
LARGEST_ARMY_HOLDER = slice(2005, 2009)  # 4: rotated one-hot
ROAD_LENGTHS = slice(2009, 2013)  # 4: longest road length / 15
OPP_DEV_COUNTS = slice(2013, 2016)  # 3: seats 1..3 (held + bought) / 5, clipped
OPP_CARD_ESTIMATES = slice(2016, 2031)  # 3 * 5: Bayesian estimates / 10, clipped
BEFORE_ROLL_PHASE = slice(2031, 2032)  # 1: BeforeRoll phase flag
AWAITING_ROLL = slice(2032, 2033)  # 1: dice not yet rolled this turn
OPP_EXPECTED_PROD = slice(2033, 2048)  # 3 * 5: sum(cards * pips) / 36
BANK = slice(2048, 2053)  # 5: bank cards / 19
DEV_DECK_LEFT = slice(2053, 2054)  # 1: dev cards left / 25
PIECES_LEFT = slice(2054, 2066)  # 4 * 3: [roads/15, settlements/5, cities/4]
ROBBER_TILE = slice(2066, 2085)  # 19: one-hot tile id
TRADE_PHASE = slice(2085, 2088)  # 3: propose, respond, select_partner
OFFERER = slice(2098, 2102)  # 4: rotated one-hot
ACCEPTED = slice(2102, 2106)  # 4: rotated multi-hot
OFFERS_LEFT_SLICE = slice(2106, 2107)  # 1: remaining offers / 3
PRIVILEGED_SLICE = slice(STATE_LEN, STATE_LEN + PRIVILEGED_LEN)
