use itertools::Itertools;
use once_cell::sync::Lazy;

use crate::bayesian_estimate::OtherPlayerCardEstimates;
use crate::{Resource, player::Player};

// Legal player trades are 1:1, 1:2 and 2:1. Pairs can be mixed or repeated.
// The action index also reserves 1:3 and 3:1 for checkpoint compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TradeOffer {
    pub gives: u16,
    pub wants: u16,
}

impl TradeOffer {
    pub fn new(from: [u8; 5], to: [u8; 5]) -> Self {
        fn pack(resources: [u8; 5]) -> u16 {
            let mut packed = 0;
            for (i, count) in resources.into_iter().enumerate() {
                debug_assert!(count <= 3);
                packed |= u16::from(count) << (i * 2);
            }
            packed
        }

        Self {
            gives: pack(from),
            wants: pack(to),
        }
    }

    pub fn gives(&self) -> [u8; 5] {
        let mut from = [0u8; 5];

        for i in 0..5 {
            from[i] = ((self.gives >> (i * 2)) as u8) & 0b11;
        }

        from
    }

    pub fn wants(&self) -> [u8; 5] {
        let mut to = [0u8; 5];

        for i in 0..5 {
            to[i] = ((self.wants >> (i * 2)) as u8) & 0b11;
        }

        to
    }

    /// Executes the trade: `offerer` hands `gives()` to `partner` and
    /// receives `wants()` in return.
    ///
    /// A domestic trade happens in the open, so every observer sees exactly
    /// which cards changed hands, and `estimates` is updated to match. Both
    /// players must be able to cover their side of the trade.
    pub fn do_trade(
        &self,
        offerer: &mut Player,
        partner: &mut Player,
        estimates: &mut OtherPlayerCardEstimates,
    ) {
        let gives = self.gives();
        let wants = self.wants();

        debug_assert!(
            (0..5).all(|i| offerer.cards[i] >= gives[i]),
            "{:?} cannot cover {gives:?}",
            offerer.id
        );
        debug_assert!(
            self.can_accept_offer(&partner.get_resources()),
            "{:?} cannot cover {wants:?}",
            partner.id
        );

        for resource in Resource::ALL {
            let (give, want) =
                (gives[resource as usize], wants[resource as usize]);
            if give > 0 {
                offerer.use_resource_card(resource, give);
                partner.add_resource_card(resource, give);
            }
            if want > 0 {
                partner.use_resource_card(resource, want);
                offerer.add_resource_card(resource, want);
            }
        }

        estimates.observe_trade(offerer.id, partner.id, &gives, &wants);
    }

    pub fn can_accept_offer(&self, resources: &[u8; 5]) -> bool {
        let wants = self.wants();

        for i in 0..5 {
            if wants[i] > resources[i] {
                return false;
            }
        }

        true
    }

    /// Number of indexed offers, including disabled ratios.
    pub const COUNT: usize = 320;

    /// Position of this offer among all offers, in `(gives, wants)` order of
    /// the packed counts. Stable as long as the packing doesn't change, so
    /// it can be used as an action index.
    pub fn index(&self) -> usize {
        let table = &*OFFER_INDEX;
        let gives = table.side[usize::from(self.gives)];
        let wants = table.side[usize::from(self.wants)];
        let index = table.offer[usize::from(gives)][usize::from(wants)];
        assert!(index != NO_OFFER, "unsupported trade offer {self:?}");
        usize::from(index)
    }

    /// The offer at `index` (see `index`).
    pub fn from_index(index: usize) -> Self {
        ALL_OFFERS[index]
    }

    pub fn all_possible_offers(resources: &[u8; 5]) -> Vec<Self> {
        let mut offers = Vec::new();

        // Give a single card (1:1 and 1:2).
        for offered in Resource::ALL {
            if resources[offered as usize] == 0 {
                continue;
            }

            offers.extend(RESOURCE_TO_OFFERS[offered as usize].iter().cloned());
        }

        // Give a pair the hand can cover (2:1).
        let player_resource_counts =
            ResourcePopCounts::from_resources(resources);

        for wanted in Resource::ALL {
            let mapping = &BUNDLES_BY_WANTED_RESOURCE[wanted as usize];

            for count in mapping.iter() {
                if player_resource_counts.can_cover(count) {
                    offers.push(TradeOffer::new(
                        count.to_resources(),
                        populate_resource_array(&[wanted]),
                    ));
                }
            }
        }

        offers
    }
}

// Compact representation of the resource holds to track 0~3 counts for each
// resource.
//
// Using 3 bits for each resource, # of 1s denote the count.
// e.g. 110 -> 2 resources
struct ResourcePopCounts {
    data: u16,
}

impl ResourcePopCounts {
    pub fn from_resources(resources: &[u8; 5]) -> Self {
        let mut data = 0;
        for i in 0..5 {
            data |= ((1 << std::cmp::min(resources[i], 3)) - 1) << (i * 3);
        }

        Self { data }
    }

    pub fn can_cover(&self, other: &Self) -> bool {
        (self.data & other.data) == other.data
    }

    pub fn to_resources(&self) -> [u8; 5] {
        let mut resources = [0u8; 5];
        for i in 0..5 {
            resources[i] = ((self.data >> (i * 3)) & 0b111).count_ones() as u8;
        }

        resources
    }
}

// Keep the full catalog independent of the legal ratios below. Sorting a
// smaller catalog would renumber offers in existing policies and clients.
static ALL_OFFERS: Lazy<Vec<TradeOffer>> = Lazy::new(|| {
    let mut offers = Vec::with_capacity(TradeOffer::COUNT);
    for resource in Resource::ALL {
        let single = populate_resource_array(&[resource]);
        for size in 1..=3 {
            for bundle in other_bundles(resource, size) {
                offers.push(TradeOffer::new(single, bundle));
                if size > 1 {
                    offers.push(TradeOffer::new(bundle, single));
                }
            }
        }
    }
    offers.sort_unstable();
    debug_assert_eq!(offers.len(), TradeOffer::COUNT);
    offers
});

const NO_OFFER: u16 = u16::MAX;

// Ways to pick one to three cards, the only things an offer gives or wants.
const NUM_SIDES: usize = 55;

// Where each offer is in `ALL_OFFERS`. The sides are numbered first because a
// table over both packed counts would take 2 MB.
struct OfferIndex {
    // Packed counts to the side's number, from 1. 0 is not a side of any offer.
    side: [u8; 1 << 10],
    // [gives side][wants side] to the offer's index, or `NO_OFFER`.
    offer: [[u16; NUM_SIDES + 1]; NUM_SIDES + 1],
}

static OFFER_INDEX: Lazy<OfferIndex> = Lazy::new(|| {
    let mut table = OfferIndex {
        side: [0; 1 << 10],
        offer: [[NO_OFFER; NUM_SIDES + 1]; NUM_SIDES + 1],
    };
    let mut num_sides = 0;
    for (index, offer) in ALL_OFFERS.iter().enumerate() {
        let [gives, wants] = [offer.gives, offer.wants].map(|packed| {
            let side = &mut table.side[usize::from(packed)];
            if *side == 0 {
                num_sides += 1;
                *side = num_sides;
            }
            usize::from(*side)
        });
        table.offer[gives][wants] = index as u16;
    }
    table
});

static RESOURCE_TO_OFFERS: Lazy<[Vec<TradeOffer>; 5]> = Lazy::new(|| {
    Resource::ALL.map(|resource| {
        let single = populate_resource_array(&[resource]);
        let offers_for = |size| {
            other_bundles(resource, size)
                .map(move |bundle| TradeOffer::new(single, bundle))
        };
        let mut offers = Vec::new();
        offers.extend(offers_for(1));
        offers.extend(offers_for(2));
        // offers.extend(offers_for(3)); // 1:3
        offers
    })
});

static BUNDLES_BY_WANTED_RESOURCE: Lazy<[Vec<ResourcePopCounts>; 5]> =
    Lazy::new(|| {
        Resource::ALL.map(|resource| {
            let bundles = other_bundles(resource, 2);
            // let bundles = bundles.chain(other_bundles(resource, 3)); // 3:1
            bundles
                .map(|bundle| ResourcePopCounts::from_resources(&bundle))
                .collect()
        })
    });

fn other_bundles(
    resource: Resource,
    size: usize,
) -> impl Iterator<Item = [u8; 5]> {
    Resource::ALL
        .into_iter()
        .filter(move |&r| r != resource)
        .combinations_with_replacement(size)
        .map(|bundle| populate_resource_array(&bundle))
}

fn populate_resource_array(resources: &[Resource]) -> [u8; 5] {
    let mut array = [0u8; 5];

    for resource in resources {
        array[*resource as usize] += 1;
    }

    array
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::collections::BTreeSet;

    use super::TradeOffer;

    #[test]
    fn packing_preserves_resource_positions_and_counts() {
        let from = [1, 0, 2, 0, 0];
        let to = [0, 0, 0, 0, 1];
        let offer = TradeOffer::new(from, to);
        assert_eq!(offer.gives(), from);
        assert_eq!(offer.wants(), to);
    }

    #[test]
    fn multi_card_offers_give_cards_from_the_players_hand() {
        let offers = TradeOffer::all_possible_offers(&[2, 1, 0, 0, 0]);
        let ore = [0, 0, 1, 0, 0];
        for bundle in [[2, 0, 0, 0, 0], [1, 1, 0, 0, 0]] {
            assert!(offers.contains(&TradeOffer::new(bundle, ore)));
            assert!(!offers.contains(&TradeOffer::new(ore, bundle)));
        }
    }

    #[test]
    fn empty_hand_has_no_offers() {
        assert!(TradeOffer::all_possible_offers(&[0; 5]).is_empty());
    }

    #[test]
    fn one_card_can_request_mixed_or_repeated_resources() {
        let wool = [0, 0, 0, 0, 1];
        let offers = TradeOffer::all_possible_offers(&wool);
        // Four single cards and ten pairs.
        assert_eq!(offers.len(), 14);
        assert!(offers.iter().all(|offer| offer.gives() == wool));
        for wanted in [[1, 1, 0, 0, 0], [0, 0, 0, 2, 0]] {
            assert!(offers.contains(&TradeOffer::new(wool, wanted)));
        }
    }

    #[test]
    fn extra_cards_above_two_do_not_change_available_offers() {
        assert_eq!(
            TradeOffer::all_possible_offers(&[4, 0, 1, 0, 9]),
            TradeOffer::all_possible_offers(&[2, 0, 1, 0, 2]),
        );
    }

    #[test]
    fn full_hand_has_every_legal_offer_exactly_once() {
        let mut seen = BTreeSet::new();
        let mut counts = BTreeMap::new();
        for offer in TradeOffer::all_possible_offers(&[3; 5]) {
            let from = offer.gives();
            let to = offer.wants();
            assert!(seen.insert((from, to)), "duplicate {from:?} -> {to:?}");
            assert!((0..5).all(|i| from[i] == 0 || to[i] == 0));
            let ratio = (from.iter().sum::<u8>(), to.iter().sum::<u8>());
            *counts.entry(ratio).or_insert(0) += 1;
        }
        assert_eq!(seen.len(), 120);
        assert_eq!(
            counts,
            BTreeMap::from([((1, 1), 20), ((1, 2), 50), ((2, 1), 50)])
        );
    }

    #[test]
    fn every_hand_gets_exactly_the_offers_it_can_afford() {
        let enabled: Vec<_> = (0..TradeOffer::COUNT)
            .map(TradeOffer::from_index)
            .filter(|offer| {
                offer.gives().iter().sum::<u8>() <= 2
                    && offer.wants().iter().sum::<u8>() <= 2
            })
            .collect();
        // Enumerate all 4^5 hands with zero to three of each resource.
        for id in 0..1024 {
            let hand = std::array::from_fn(|i| ((id >> (2 * i)) & 3) as u8);
            let expected: Vec<_> = enabled
                .iter()
                .copied()
                .filter(|offer| {
                    let cost = offer.gives();
                    (0..5).all(|i| cost[i] <= hand[i])
                })
                .collect();
            let mut actual = TradeOffer::all_possible_offers(&hand);
            actual.sort_unstable();
            assert_eq!(actual, expected, "hand {hand:?}");
        }
    }

    #[test]
    fn index_round_trips_every_offer() {
        for index in 0..TradeOffer::COUNT {
            assert_eq!(TradeOffer::from_index(index).index(), index);
        }
    }

    #[test]
    #[should_panic(expected = "unsupported trade offer")]
    fn index_rejects_offers_outside_the_catalog() {
        // Both sides are used by other offers, but not together.
        let brick = [1, 0, 0, 0, 0];
        TradeOffer::new(brick, brick).index();
    }

    #[test]
    fn index_is_stable() {
        // Indices are part of the action space: changing them breaks trained
        // checkpoints.
        let brick = [1, 0, 0, 0, 0];
        let lumber = [0, 1, 0, 0, 0];
        assert_eq!(TradeOffer::new(brick, lumber).index(), 0);
        assert_eq!(
            TradeOffer::from_index(TradeOffer::COUNT - 1),
            TradeOffer::new([0, 0, 0, 0, 3], [0, 0, 0, 1, 0]),
        );
    }
}
