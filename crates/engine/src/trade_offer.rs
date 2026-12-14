use itertools::Itertools;
use once_cell::sync::Lazy;

use crate::Resource;

// To minimize the action space expansion, we only support the following trade
// offers:
//
// 1:1, 1:2, 2:1,
// 1:3, 3:1
//
// Resources can be heterogenous in the group.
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

    pub fn can_accept_offer(&self, resources: &[u8; 5]) -> bool {
        let wants = self.wants();

        for i in 0..5 {
            if wants[i] > resources[i] {
                return false;
            }
        }

        true
    }

    pub fn all_possible_offers(resources: &[u8; 5]) -> Vec<Self> {
        let mut offers = Vec::new();

        // Build the case for the 1:1, 1:2, 1:3 offers.
        for offered in Resource::ALL {
            if resources[offered as usize] == 0 {
                continue;
            }

            offers.extend(RESOURCE_TO_OFFERS[offered as usize].iter().cloned());
        }

        // Build the case for the 2:1 and 3:1 offers.
        let player_resource_counts =
            ResourcePopCounts::from_resources(resources);

        for wanted in Resource::ALL {
            let mapping = &RESOURCE_TO_2_OR_3_OTHER_RESOURCES[wanted as usize];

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

pub static RESOURCE_TO_OFFERS: Lazy<[Vec<TradeOffer>; 5]> =
    Lazy::new(build_resource_to_offers);

pub static RESOURCE_TO_2_OR_3_OTHER_RESOURCES: Lazy<
    [Vec<ResourcePopCounts>; 5],
> = Lazy::new(build_resource_to_2_or_3_other_resources);

fn build_resource_to_offers() -> [Vec<TradeOffer>; 5] {
    let mut offers_per_resource = [vec![], vec![], vec![], vec![], vec![]];

    for resource in Resource::ALL {
        let offers = &mut offers_per_resource[resource as usize];
        let wanted_resources = Resource::ALL
            .iter()
            .cloned()
            .filter(|&r| r != resource)
            .collect::<Vec<_>>();

        // Giving the 1 "resource" and get 1 other resource.
        for want in &wanted_resources {
            offers.push(TradeOffer::new(
                populate_resource_array(&[resource]),
                populate_resource_array(&[*want]),
            ));
        }

        // Giving the 1 "resource" and get 2 other resources.
        for combination in
            wanted_resources.iter().combinations_with_replacement(2)
        {
            offers.push(TradeOffer::new(
                populate_resource_array(&[resource]),
                populate_resource_array(
                    &combination.iter().map(|&r| *r).collect::<Vec<_>>(),
                ),
            ));
        }

        // Giving the 1 "resource" and get 3 other resources.
        for combination in
            wanted_resources.iter().combinations_with_replacement(3)
        {
            offers.push(TradeOffer::new(
                populate_resource_array(&[resource]),
                populate_resource_array(
                    &combination.iter().map(|&r| *r).collect::<Vec<_>>(),
                ),
            ));
        }
    }

    offers_per_resource
}

fn build_resource_to_2_or_3_other_resources() -> [Vec<ResourcePopCounts>; 5] {
    let mut counts_per_resource = [vec![], vec![], vec![], vec![], vec![]];

    for resource in Resource::ALL {
        let counts = &mut counts_per_resource[resource as usize];
        let wanted_resources = Resource::ALL
            .iter()
            .cloned()
            .filter(|&r| r != resource)
            .collect::<Vec<_>>();

        // Giving the 1 "resource" and get 2 other resources.
        for combination in
            wanted_resources.iter().combinations_with_replacement(2)
        {
            counts.push(ResourcePopCounts::from_resources(
                &populate_resource_array(
                    &combination.iter().map(|&r| *r).collect::<Vec<_>>(),
                ),
            ));
        }

        // Giving the 1 "resource" and get 3 other resources.
        for combination in
            wanted_resources.iter().combinations_with_replacement(3)
        {
            counts.push(ResourcePopCounts::from_resources(
                &populate_resource_array(
                    &combination.iter().map(|&r| *r).collect::<Vec<_>>(),
                ),
            ));
        }
    }

    counts_per_resource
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
        assert_eq!(offer.get_from(), from);
        assert_eq!(offer.get_to(), to);
    }

    #[test]
    fn multi_card_offers_give_cards_from_the_players_hand() {
        let offers = TradeOffer::all_possible_offers(&[2, 1, 0, 0, 0]);
        let ore = [0, 0, 1, 0, 0];
        for bundle in [[2, 0, 0, 0, 0], [2, 1, 0, 0, 0]] {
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
        // Four single cards, ten pairs and twenty triples.
        assert_eq!(offers.len(), 34);
        assert!(offers.iter().all(|offer| offer.gives() == wool));
        for wanted in [[1, 1, 0, 0, 0], [0, 0, 0, 3, 0], [1, 1, 1, 0, 0]] {
            assert!(offers.contains(&TradeOffer::new(wool, wanted)));
        }
    }

    #[test]
    fn extra_cards_above_three_do_not_change_available_offers() {
        assert_eq!(
            TradeOffer::all_possible_offers(&[4, 0, 1, 0, 9]),
            TradeOffer::all_possible_offers(&[3, 0, 1, 0, 3]),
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
        assert_eq!(seen.len(), 320);
        assert_eq!(
            counts,
            BTreeMap::from([
                ((1, 1), 20),
                ((1, 2), 50),
                ((1, 3), 100),
                ((2, 1), 50),
                ((3, 1), 100),
            ])
        );
    }

    #[test]
    fn every_hand_gets_exactly_the_offers_it_can_afford() {
        let mut all = TradeOffer::all_possible_offers(&[3; 5]);
        all.sort_unstable();
        // Enumerate all 4^5 hands with zero to three of each resource.
        for id in 0..1024 {
            let hand = std::array::from_fn(|i| ((id >> (2 * i)) & 3) as u8);
            let expected: Vec<_> = all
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
}
