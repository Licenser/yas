use super::{
    Buffers, Cut, LAYERS, PASSES, Room, Seat, beside_copies, into_first, locked_per_table_byte,
    longest_pass, making_way, place_routers, room_in_both, seats, seats_within,
};
use crate::experts::limits::MOST_ARRIVING;
use crate::experts::matrices::Matrices;
use crate::experts::{ExpertId, Owner};
use crate::gpu::{Bytes, Slot, each_architecture};
use crate::matrix::Matrix;
use crate::model_files::{NumberFormat, fixture};
use crate::quant::WeightType;
use crate::weights::Weights;
use half::bf16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::sample::select;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// The bytes of an expert of three matrices of `size` MiB each.
fn mib(size: usize) -> Matrices<Bytes> {
    let size = Bytes::mib(size);
    Matrices::gated(size, size, size)
}

/// The seats of experts of `sizes` MiB a matrix, the hottest first, on cards of `rooms` MiB, the
/// second of each lent between long passes, with `ram` MiB for those on cards too.
fn seated(sizes: &[usize], rooms: &[(usize, usize)], ram: usize) -> Vec<Seat> {
    let order: Vec<Owner> = (0..sizes.len()).map(|id| (0, ExpertId(id))).collect();
    let rooms: Vec<Room> = (rooms.iter())
        .map(|&(bytes, lent)| Room {
            bytes: Bytes::mib(bytes),
            lent: Bytes::mib(lent),
        })
        .collect();
    let sizes = |(_, id): Owner| mib(sizes[id.0]);
    seats(&order, sizes, &rooms, Bytes(0), Bytes::mib(ram))
}

/// Where each of `seats` is: the card, or the number of cards for memory.
fn places(seats: &[Seat], cards: usize) -> Vec<usize> {
    seats
        .iter()
        .map(|seat| seat.card.unwrap_or(cards))
        .collect()
}

proptest! {
    /// On any machine every expert has a place, no card takes more than its room beside the page
    /// tables of the memory locked for it, and memory holds experts of the cards up to the bytes
    /// given, and only where an expert may still move forward.
    #[test]
    fn every_expert_has_a_place_that_holds_it(
        sizes in vec(1_usize..4, 0..40),
        rooms in vec(0_usize..120, 0..4),
        ram in 0_usize..60,
    ) {
        let lent: Vec<(usize, usize)> = rooms.iter().map(|&room| (room, 0)).collect();
        let seats = seated(&sizes, &lent, ram);
        prop_assert!(seats.iter().all(|seat| seat.card.is_some() || seat.memory));
        let bytes = |i: usize| 3 * Bytes::mib(sizes[i]).0;
        let locked: usize = (0..seats.len()).filter(|&i| seats[i].memory).map(bytes).sum();
        for (card, &room) in rooms.iter().enumerate() {
            let here = (0..seats.len()).filter(|&i| seats[i].card == Some(card));
            let spans: usize = here.map(|i| Slot::span(mib(sizes[i]).each()).0).sum();
            if spans > 0 {
                prop_assert!(spans + locked / locked_per_table_byte() <= Bytes::mib(room).0);
            }
        }
        let twice = (0..seats.len()).filter(|&i| seats[i].memory && seats[i].card.is_some());
        let twice: usize = twice.map(bytes).sum();
        prop_assert!(twice <= Bytes::mib(ram).0);
        if seats.iter().all(|seat| seat.card == Some(0)) {
            prop_assert_eq!(twice, 0);
        }
    }

    /// Of experts alike in size none lies in a faster place than a hotter one, and no card has room
    /// for one in a place after it.
    #[test]
    fn the_hottest_take_the_fastest_places(
        experts in 0_usize..40,
        rooms in vec(0_usize..120, 0..4),
        ram in 0_usize..60,
    ) {
        let lent: Vec<(usize, usize)> = rooms.iter().map(|&room| (room, 0)).collect();
        let places = places(&seated(&vec![1; experts], &lent, ram), rooms.len());
        prop_assert!(places.is_sorted());
        let mut tables = experts * 3 + ram;
        for (card, &room) in rooms.iter().enumerate() {
            let here = places.iter().filter(|&&place| place == card).count();
            tables -= 3 * here;
            if places.iter().any(|&place| place > card) {
                let after = Bytes::mib(tables - 3).0.div_ceil(locked_per_table_byte());
                prop_assert!(Bytes::mib(3 * (here + 1)).0 + after > Bytes::mib(room).0);
            }
        }
    }
}

/// The hottest experts that lent memory of a card holds copies of stay in memory, and the next
/// cards take those after them first, and them where room is left.
#[test]
fn a_later_card_takes_the_experts_after_those_in_lent_memory() {
    // Each expert takes 3 MiB; the cards have 1 MiB more than their experts, for page tables.
    for (room, held) in [(7, vec![4, 5]), (31, vec![1, 2, 3, 4, 5, 6, 7])] {
        let seats = seated(&[1; 8], &[(4, 10), (room, 0)], 0);
        let on: Vec<usize> = (0..8).filter(|&i| seats[i].card == Some(1)).collect();
        assert_eq!(seats[0].card, Some(0));
        assert_eq!(on, held, "{room} MiB");
        assert!(seats[1..4].iter().all(|seat| seat.memory), "{room} MiB");
    }
}

/// The coldest experts of each card are in memory too, as many as its share of the bytes given
/// holds, so that hotter ones may take their slots at once.
#[test]
fn the_coldest_of_each_card_are_in_memory_too() {
    let seats = seated(&[1; 12], &[(13, 0), (13, 0)], 12);
    let both: Vec<usize> = (0..12)
        .filter(|&i| seats[i].memory && seats[i].card.is_some())
        .collect();
    assert_eq!(places(&seats, 2), [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]);
    assert_eq!(both, [2, 3, 6, 7]);
}

proptest! {
    /// Experts that make way take what was set or what a few passes need of each size on each card, no more than
    /// there are on the cards, and no more than they leave free beside those that no card has room
    /// for; within a limit what it leaves beside those, but what a few passes need and half of it holds.
    #[test]
    fn experts_that_make_way_leave_as_much_free(
        each in vec(1_usize..1 << 30, 1..6),
        alike in 1_usize..8,
        rooms in vec(0_usize..1 << 34, 0..4),
        free in 0_usize..1 << 36,
        most in proptest::option::of(0_usize..1 << 35),
    ) {
        let mut each = each;
        each.sort_unstable();
        each.dedup();
        let sizes = each.repeat(alike);
        let (all, held) = (sizes.iter().sum::<usize>(), rooms.iter().sum::<usize>());
        let few = PASSES * MOST_ARRIVING * each.iter().sum::<usize>() * rooms.len();
        let cards: Vec<Room> = (rooms.iter())
            .map(|&bytes| Room { bytes: Bytes(bytes), lent: Bytes(0) })
            .collect();
        let given = |free| making_way(sizes.iter().copied().map(Bytes), &cards, free, most.map(Bytes)).0;
        let wanted = most.unwrap_or(few).min(held).min(all);
        prop_assert_eq!(given((None, None)), wanted);
        let left = free.saturating_sub(all.saturating_sub(held));
        prop_assert_eq!(given((Some(Bytes(free)), None)), wanted.min(left / 2));
        let within = given((None, Some(Bytes(free))));
        prop_assert_eq!(within, wanted.min(left.max(few.min(free / 2))));
    }
}

proptest! {
    /// Memory holds no more than it may, wherever what no card has room for leaves it that much: of the
    /// cards' experts as many fewer as it takes, and as many as were asked for where they fit.
    #[test]
    fn experts_of_the_cards_leave_memory_first(
        experts in 0_usize..40,
        rooms in vec(0_usize..60, 0..4),
        ram in 0_usize..60,
        dense in 0_usize..20,
        most in 0_usize..160,
    ) {
        let order: Vec<Owner> = (0..experts).map(|id| (0, ExpertId(id))).collect();
        let rooms: Vec<Room> = (rooms.iter())
            .map(|&room| Room { bytes: Bytes::mib(room), lent: Bytes(0) })
            .collect();
        let within = |ram, most| {
            seats_within(&order, |_| mib(1), &rooms, Bytes::mib(dense), Bytes::mib(ram), most)
        };
        let holds = |seats: &[Seat]| dense + 3 * seats.iter().filter(|seat| seat.memory).count();
        let (asked, given) = within(ram, None);
        prop_assert_eq!(given, Bytes::mib(ram));
        let alone = holds(&within(0, None).0);
        let (seats, given) = within(ram, Some(Bytes::mib(most)));
        prop_assert!(holds(&seats) <= most.max(alone));
        if holds(&asked) <= most {
            prop_assert_eq!((seats, given), (asked, Bytes::mib(ram)));
        }
    }
}

proptest! {
    /// Where memory may hold all experts that no card has room for, none stays on disk for the sake of
    /// experts that lie on a card too, of however many sizes the experts are.
    #[test]
    fn none_stays_on_disk_for_a_second_copy(
        sizes in vec(1_usize..12, 1..60),
        rooms in vec(0_usize..200, 1..4),
        spare in 1_usize..200,
    ) {
        let order: Vec<Owner> = (0..sizes.len()).map(|id| (0, ExpertId(id))).collect();
        let rooms: Vec<Room> = (rooms.iter())
            .map(|&room| Room { bytes: Bytes::mib(room), lent: Bytes(0) })
            .collect();
        let experts = |(_, id): Owner| mib(sizes[id.0]);
        let whole = |&size: &usize| Bytes::mib(3 * size);
        let alone = seats(&order, experts, &rooms, Bytes(0), Bytes(0));
        let off = (alone.iter().zip(&sizes)).filter(|(seat, _)| seat.memory);
        let limit = Bytes(off.map(|(_, size)| whole(size).0).sum::<usize>() + Bytes::mib(spare).0);
        let ram = making_way(sizes.iter().map(whole), &rooms, (None, Some(limit)), None);
        let (seats, _) = seats_within(&order, experts, &rooms, Bytes(0), ram, Some(limit));
        prop_assert!(seats.iter().all(|seat| seat.memory || seat.card.is_some()));
    }
}

proptest! {
    /// Of several layers' experts the coldest that no card holds stay on disk until memory holds no
    /// more than it may, or every one left has no more places of its size than a few layers
    /// fill; of experts alike in size none on disk is hotter than one that memory alone holds.
    #[test]
    fn the_coldest_stay_on_disk(
        layers in vec(1_usize..4, 1..14),
        each in 1_usize..5,
        rooms in vec(0_usize..40, 0..3),
        ram in 0_usize..30,
        most in 0_usize..200,
    ) {
        let order: Vec<Owner> = (0..each)
            .flat_map(|id| (0..layers.len()).map(move |row| (row, ExpertId(id))))
            .collect();
        let rooms: Vec<Room> = (rooms.iter())
            .map(|&room| Room { bytes: Bytes::mib(room), lent: Bytes(0) })
            .collect();
        let sizes = |(row, _): Owner| mib(layers[row]);
        let ram = Bytes::mib(ram);
        let (seats, _) = seats_within(&order, sizes, &rooms, Bytes(0), ram, Some(Bytes::mib(most)));
        let size = |i: usize| layers[order[i].0];
        let all = 0..order.len();
        let places = |of: usize| all.clone().filter(|&i| seats[i].memory && size(i) == of).count();
        let alone = |i: &usize| seats[*i] == Seat { card: None, memory: true };
        let on_disk: Vec<usize> = all.clone().filter(|&i| seats[i] == Seat::default()).collect();
        let held: usize = all.clone().filter(|&i| seats[i].memory).map(|i| 3 * size(i)).sum();
        if held > most {
            prop_assert!(all.clone().filter(alone).all(|i| places(size(i)) <= LAYERS * each));
        }
        for i in on_disk {
            prop_assert!(places(size(i)) >= LAYERS * each);
            prop_assert!(all.clone().filter(alone).all(|j| size(j) != size(i) || j < i));
        }
    }
}

/// Memory holds the coldest of every size of a card's experts, as long as the bytes given last, so
/// that experts of each size find a place there.
#[test]
fn experts_of_each_size_on_a_card_are_in_memory_too() {
    let sizes = [1, 1, 2, 2, 3, 1, 1, 1];
    for (ram, held) in [
        (3, vec![6, 7]),
        (9, vec![3, 6, 7]),
        (18, vec![3, 4, 6, 7]),
        (21, vec![3, 4, 5, 6, 7]),
    ] {
        let seats = seated(&sizes, &[(35, 0)], ram);
        assert_eq!(places(&seats, 1), [0, 0, 0, 0, 0, 0, 0, 1]);
        let both: Vec<usize> = (0..8).filter(|&i| seats[i].memory).collect();
        assert_eq!(both, held, "{ram} MiB");
    }
}

/// Layers by the MiB of each matrix of their experts and how many these are, with all experts in some
/// order of heat.
fn layers() -> impl Strategy<Value = (Vec<usize>, Vec<Owner>)> {
    vec((1_usize..5, 1_usize..12), 1..6).prop_flat_map(|layers| {
        let (sizes, counts): (Vec<usize>, Vec<usize>) = layers.into_iter().unzip();
        let of = |(row, count)| (0..count).map(move |id| (row, ExpertId(id)));
        let all: Vec<Owner> = counts.into_iter().enumerate().flat_map(of).collect();
        (Just(sizes), Just(all).prop_shuffle())
    })
}

proptest! {
    /// Beside the memory for copies, which takes no more than whole layers would, the card leaves off
    /// no more of any layer than that memory holds; with experts of one size it leaves off just that.
    #[test]
    fn copies_have_room_for_what_the_card_leaves_off(
        (sizes, order) in layers(),
        room in 0_usize..400,
    ) {
        let expert = |(row, _): Owner| mib(sizes[row]);
        let bytes = |&expert: &Owner| (expert.0, Bytes(3 * Bytes::mib(sizes[expert.0]).0));
        let seat = |copies: Buffers| {
            let bytes = Bytes(Bytes::mib(room).0.saturating_sub(copies.size().0));
            let rooms = [Room { bytes, lent: Bytes(0) }];
            seats(&order, expert, &rooms, Bytes(0), Bytes(0))
        };
        let off = |seats: &Vec<Seat>| {
            let off = order.iter().zip(seats).filter(|(_, seat)| seat.card.is_none());
            Buffers::of(off.map(|(expert, _)| bytes(expert)))
        };
        let whole = Buffers::of(order.iter().map(bytes));
        let (seated, buffers) = beside_copies(whole, seat, off);
        prop_assert_eq!(&seated, &seat(buffers));
        prop_assert!(buffers.size() <= whole.size());
        for row in 0..sizes.len() {
            let here = order.iter().zip(&seated).filter(|(of, _)| of.0 == row);
            let off = here.filter(|(_, seat)| seat.card.is_none());
            let off: Vec<usize> = off.map(|(expert, _)| bytes(expert).1.0).collect();
            let largest = Bytes(off.iter().copied().max().unwrap_or(0));
            let routed = room_in_both([buffers.routed; 2], largest);
            prop_assert!(off.iter().sum::<usize>() <= buffers.ahead.0 + routed.0);
            prop_assert!(largest <= buffers.ahead);
        }
        if sizes.iter().all(|&size| size == sizes[0]) {
            prop_assert_eq!(buffers, off(&seated));
        }
    }
}

proptest! {
    /// Experts that two memories are said to have room for fit into them, whatever their sizes and order: as many as
    /// find room into the first, the others into the second.
    #[test]
    fn experts_fit_into_both_memories(
        sizes in vec(1_usize..100, 0..40),
        memories in [0_usize..900, 0..900],
    ) {
        let memories = memories.map(Bytes);
        let largest = Bytes(sizes.iter().copied().max().unwrap_or(0));
        let room = room_in_both(memories, largest);
        let count = into_first(sizes.iter().copied().map(Bytes), room);
        let experts = &sizes[..count];
        let (first, second) = experts.split_at(into_first(experts.iter().copied().map(Bytes), memories[0]));
        prop_assert!(first.iter().sum::<usize>() <= memories[0].0);
        prop_assert!(second.iter().sum::<usize>() <= memories[1].0);
    }
}

proptest! {
    /// A pass grows as long as memory holds the experts that leave the cards for it in half of what it
    /// has left beside the others, and within its limit.
    #[test]
    fn passes_are_as_long_as_the_experts_find_places(
        experts in 0_usize..3000,
        card in 0_usize..3000,
        free in proptest::option::of(0_usize..6000),
        limit in proptest::option::of(0_usize..6000),
        (least, longer, token) in (1_usize..50, 0_usize..200, 1_usize..20),
    ) {
        let most = least + longer;
        let cards = |tokens: usize| Bytes(card.saturating_sub(tokens * token));
        let off = |tokens: usize| experts.saturating_sub(cards(tokens).0);
        let given = (free.map(Bytes), limit.map(Bytes));
        let tokens = longest_pass(least..=most, Bytes(experts), cards, given);
        prop_assert!((least..=most).contains(&tokens));
        let holds = |tokens: usize| {
            let leave = off(tokens) - off(least);
            let beside = |of: usize| of.saturating_sub(off(least));
            leave == 0
                || free.is_none_or(|free| leave <= beside(free) / 2)
                    && limit.is_none_or(|limit| leave <= beside(limit))
        };
        prop_assert!(holds(tokens));
        prop_assert!(tokens == most || !holds(tokens + 1));
    }
}

proptest! {
    // Each case starts kernels on the GPU.
    #![proptest_config(ProptestConfig::with_cases(16))]

    /// An f32 router goes onto the GPU in BF16 where that has all its values, and as it is beside one:
    /// either gives the floats of its f32 rows, however many tokens it scores and whichever way its
    /// products are cut, and neither is read from the files again.
    #[test]
    fn routers_score_in_bf16_as_in_f32(
        gpu in select(each_architecture().iter().collect::<Vec<_>>()),
        (rows, cols) in (1_usize..600, prop_oneof![1_usize..300, select(vec![512_usize, 2048])]),
        tokens in prop_oneof![4 => 1_usize..10, 3 => 10_usize..80, 1 => 1024_usize..1032],
        cut in select(vec![Cut::Rows, Cut::Columns]),
        seed in any::<u64>(),
    ) {
        let rng = &mut StdRng::seed_from_u64(seed);
        let mut values = |n: usize| -> Vec<f32> {
            (0..n).map(|_| rng.random_range(-1.0..1.0)).collect()
        };
        let x = gpu.upload(&values(tokens * cols)).unwrap();
        let halved: Vec<f32> = (values(rows * cols).into_iter())
            .map(|value| bf16::from_f32(value).to_f32())
            .collect();
        let mut between = halved.clone();
        *between.last_mut().unwrap() = 1.0 + f32::EPSILON;
        let dims = [cols, rows].map(|n| u64::try_from(n).unwrap());
        let files = [("halved", &halved), ("between", &between)].map(|(name, values)| {
            let bytes = values.iter().flat_map(|value| value.to_le_bytes()).collect();
            fixture::spec(name, NumberFormat::F32, &dims, bytes)
        });
        let gguf = fixture::model(&[], &files);
        let stored = ["halved", "between"].map(|name| {
            Matrix::new(NumberFormat::F32, &dims, gguf.tensor(name).unwrap().mapped().unwrap()).unwrap()
        });
        let mut routers = stored.map(Weights::Mapped);
        place_routers(&gguf, gpu, &mut routers, cut).unwrap();
        prop_assert_eq!(gguf.read_in_place(), Bytes(0));
        for ((router, stored), kind) in (routers.iter().zip(stored)).zip([WeightType::BF16, WeightType::F32]) {
            prop_assert_eq!(router.matrix_on(gpu).unwrap().kind(), Some(kind));
            let whole = Weights::Gpu(gpu, cut.of(gpu, gpu.matrix(&stored).unwrap()));
            let [got, want] = [router, &whole].map(|weights| -> Vec<u32> {
                let out = gpu.download(&weights.apply_on_gpu(gpu, &x).unwrap()).unwrap();
                out.iter().map(|value| value.to_bits()).collect()
            });
            prop_assert_eq!(got, want);
        }
    }
}
