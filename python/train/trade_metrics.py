"""Diagnostics for the sampled self-play policy before each PPO update."""

import torch

from train.network_graph import (
    ACCEPT_TRADE,
    END_TURN,
    INITIATE_TRADE,
    SELECT_NO_TRADE_PARTNER,
    TRADE_OFFERS,
)

PHASES = ("trade_initiation", "trade_proposal", "trade_response", "trade_partner", "other")
ROLLOUT_METRICS = (
    "normalized_entropy",
    *(f"{phase}_entropy" for phase in PHASES),
    *(f"{phase}_normalized_entropy" for phase in PHASES),
    "trade_initiation_rate",
    "trade_acceptance_rate",
    "trade_completion_rate",
    "trade_offers_per_turn",
    "trade_completions_per_turn",
    "trade_steps_fraction",
    "trade_proposal_entropy_share",
    "non_trade_steps",
)


@torch.no_grad()
def rollout_metrics(
    actions: torch.Tensor,
    masks: torch.Tensor,
    entropy: torch.Tensor,
    next_masks: torch.Tensor,
    offer_entropy: torch.Tensor | None = None,
) -> dict[str, float]:
    """Summarize (time, games) actions and entropy using flattened legal masks.

    A missing phase or denominator reports zero. A forced action contributes
    to step counts but has no meaningful normalized entropy.

    With direct offers (`train.ppo.DIRECT_OFFERS`) a trade offer is one row,
    not two. Pass `offer_entropy`, (time, games): each row's entropy among
    its legal offers, with `entropy` the entropy of the main-phase choice
    that counts trading as one option. The row is then counted as the two
    decisions it replaces (initiating, then choosing the offer), so every
    metric means the same as on the two-step route and runs stay comparable.
    """
    a = actions.flatten()
    h = entropy.flatten()

    def count_legal(columns: slice = slice(None)) -> torch.Tensor:
        # Converting the entire 3000 x 128 x 628 mask to float for a
        # reduction would need another 966 MB. Limit the temporary to about
        # 21 MB.
        return torch.cat(
            [
                block[:, columns].sum(dim=1, dtype=torch.float32)
                for block in masks.split(8192)
            ]
        )

    legal = count_legal()
    if offer_entropy is None:
        can_initiate = masks[:, INITIATE_TRADE]
    else:
        legal_offers = count_legal(TRADE_OFFERS)
        can_initiate = legal_offers > 0
        offered = (a >= TRADE_OFFERS.start) & (a < TRADE_OFFERS.stop)
        # The main-phase decision: every offer stands for InitiateTrade ...
        legal = legal - legal_offers + can_initiate
        # ... followed, where an offer was made, by the choice among them.
        offers = a[offered]
        a = torch.cat([torch.where(offered, INITIATE_TRADE, a), offers])
        h = torch.cat([h, offer_entropy.flatten()[offered]])
        legal = torch.cat([legal, legal_offers[offered]])
        can_initiate = torch.cat(
            [can_initiate, torch.zeros_like(offers, dtype=torch.bool)]
        )
    choice = legal > 1
    normalized = h / legal.clamp_min(2).log()
    proposal = (a >= TRADE_OFFERS.start) & (a < TRADE_OFFERS.stop)
    response = (a >= ACCEPT_TRADE) & (a < SELECT_NO_TRADE_PARTNER)
    partner = a >= SELECT_NO_TRADE_PARTNER
    other = (a < INITIATE_TRADE) & ~can_initiate

    def ratio(total, count):
        return torch.where(count > 0, total / count.clamp_min(1), 0.0)

    out = {"normalized_entropy": ratio((normalized * choice).sum(), choice.sum())}
    groups = (can_initiate, proposal, response, partner, other)
    for name, phase in zip(PHASES, groups, strict=True):
        selected = phase & choice
        count = selected.sum()
        out[f"{name}_entropy"] = ratio((h * selected).sum(), count)
        out[f"{name}_normalized_entropy"] = ratio((normalized * selected).sum(), count)

    # An offer is pending between broadcast and resolution (response or
    # partner selection). Include offers carried in, exclude those carried
    # out. This also counts offers automatically rejected on broadcast.
    offers = proposal.sum()
    pending_before = (actions[0] >= ACCEPT_TRADE).sum()
    pending_after = next_masks[:, ACCEPT_TRADE:].any(dim=1).sum()
    resolved = offers + pending_before - pending_after
    completed = (a > SELECT_NO_TRADE_PARTNER).sum()
    turns = (a == END_TURN).sum()
    out.update(
        trade_initiation_rate=ratio((a == INITIATE_TRADE).sum(), can_initiate.sum()),
        trade_acceptance_rate=ratio((a == ACCEPT_TRADE).sum(), response.sum()),
        trade_completion_rate=ratio(completed, resolved),
        trade_offers_per_turn=ratio(offers, turns),
        trade_completions_per_turn=ratio(completed, turns),
        trade_steps_fraction=(a >= INITIATE_TRADE).float().mean(),
        trade_proposal_entropy_share=(h * proposal).sum() / h.sum().clamp_min(1e-12),
        non_trade_steps=(a < INITIATE_TRADE).sum(),
    )
    # Transfer only the aggregated scalars, with a single device sync.
    values = torch.stack([out[key] for key in ROLLOUT_METRICS]).tolist()
    return dict(zip(ROLLOUT_METRICS, values, strict=True))
