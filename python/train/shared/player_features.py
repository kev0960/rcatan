"""Per-seat player features: the flat state regrouped as one row per player."""

import torch

from train.shared.state_action_layout import (
    ACCEPTED,
    HAND,
    KNIGHTS_PLAYED,
    LARGEST_ARMY_HOLDER,
    LONGEST_ROAD_HOLDER,
    MY_BOUGHT_DEVS,
    MY_PLAYABLE_DEVS,
    MY_ROLL_PRODUCTION,
    NUM_PLAYERS,
    NUM_RESOURCES,
    OFFERER,
    OPP_CARD_ESTIMATES,
    OPP_DEV_COUNTS,
    OPP_EXPECTED_PROD,
    OPP_TOTAL_CARDS,
    PIECES_LEFT,
    PRIVILEGED_LEN,
    PRIVILEGED_PER_OPP,
    PRIVILEGED_SLICE,
    ROAD_LENGTHS,
    STATE_LEN,
    VPS,
)

PLAYER_RAW_DIM = 22  # aligned public features per seat (all 4 seats)
PLAYER_PRIV_RAW_DIM = PLAYER_RAW_DIM + PRIVILEGED_PER_OPP  # 33 for critic

# Dice pips in `encoding.rs` dice_slot order: [2, 3, 4, 5, 6, 8, 9, 10, 11, 12].
PIPS_10 = (1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0)


def extract_player_features(
    state: torch.Tensor, *, privileged: bool = False
) -> torch.Tensor:
    """Group the flat state by relative seat, starting with the acting player.

    The public rows (B, 4, 22) include estimated opponent hands and visible
    victory points. Privileged rows (B, 4, 33) append each seat's
    hand, development card breakdown and full VP. Seat 0 uses its own visible
    information, while seats 1..3 use the engine's extra 33 inputs.
    """
    b = state.shape[0]
    required = STATE_LEN + (PRIVILEGED_LEN if privileged else 0)
    if state.shape[-1] < required:
        raise ValueError(
            f"Expected at least {required} state features, got {state.shape[-1]}"
        )

    # Derived Seat-0 features aligned to the exact same units as Seats 1..3.
    my_hand = state[:, HAND]  # (B, 5), /10 clipped
    my_total_cards = (my_hand.sum(dim=-1, keepdim=True) * 0.5).clamp(max=1.0)

    # For each resource (5), 10 producing dice slots (2..12 except 7).
    my_roll_prod = state[:, MY_ROLL_PRODUCTION].view(b, NUM_RESOURCES, 10)
    pips_scale = state.new_tensor(PIPS_10) / 9.0  # (cards/4) * (pips/9) = cards*pips/36
    my_expected_prod = (my_roll_prod * pips_scale).sum(dim=-1)  # (B, 5)

    my_dev_total = (
        state[:, MY_PLAYABLE_DEVS].sum(dim=-1, keepdim=True)
        + 0.4 * state[:, MY_BOUGHT_DEVS].sum(dim=-1, keepdim=True)
    ).clamp(max=1.0)

    # Opponent slices (seats 1..3).
    opp_est = state[:, OPP_CARD_ESTIMATES].view(b, 3, NUM_RESOURCES)
    opp_totals = state[:, OPP_TOTAL_CARDS]  # (B, 3)
    opp_prod = state[:, OPP_EXPECTED_PROD].view(b, 3, NUM_RESOURCES)
    opp_dev_counts = state[:, OPP_DEV_COUNTS]  # (B, 3)

    # Players: (B, 4, 22) aligned across all 4 seats.
    player_parts = [
        torch.cat([my_hand.unsqueeze(1), opp_est], dim=1),  # 5
        torch.cat([my_total_cards, opp_totals], dim=1).unsqueeze(-1),  # 1
        torch.cat([my_expected_prod.unsqueeze(1), opp_prod], dim=1),  # 5
        state[:, VPS].unsqueeze(-1),  # 1
        state[:, KNIGHTS_PLAYED].unsqueeze(-1),  # 1
        state[:, LARGEST_ARMY_HOLDER].unsqueeze(-1),  # 1
        state[:, ROAD_LENGTHS].unsqueeze(-1),  # 1
        state[:, LONGEST_ROAD_HOLDER].unsqueeze(-1),  # 1
        state[:, PIECES_LEFT].view(b, NUM_PLAYERS, 3),  # 3
        torch.cat([my_dev_total, opp_dev_counts], dim=1).unsqueeze(-1),  # 1
        state[:, OFFERER].unsqueeze(-1),  # 1
        state[:, ACCEPTED].unsqueeze(-1),  # 1
    ]

    if privileged:
        priv = state[:, PRIVILEGED_SLICE].view(b, 3, PRIVILEGED_PER_OPP)
        my_dev_breakdown = (
            state[:, MY_PLAYABLE_DEVS] + 0.4 * state[:, MY_BOUGHT_DEVS]
        ).clamp(max=1.0)
        seat0_priv = torch.cat(
            [my_hand, my_dev_breakdown, state[:, VPS.start : VPS.start + 1]],
            dim=-1,
        )
        player_parts.append(torch.cat([seat0_priv.unsqueeze(1), priv], dim=1))  # +11
    return torch.cat(player_parts, dim=-1)
