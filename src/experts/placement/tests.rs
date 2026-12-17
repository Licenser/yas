use super::{ExpertPlace, LOCKED_PER_TABLE_BYTE, Spots, placement, plan_dense, plan_experts};
use crate::deepseek41::config::Config;
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::load::Loader;
use crate::experts::ExpertId;
use crate::experts::profile::Profile;
use crate::gguf::GgmlType;
use crate::gpu::{Arena, Bytes, Gpu};
use crate::matrix::Matrix;
use crate::weights::Weights;
use crate::weights::plan::{Placed, Plan, Planned, Readers};
use proptest::collection::vec;
use proptest::prelude::*;
use std::sync::LazyLock;

/// The tiny model's routed experts of its first two layers, in order.
fn experts(tiny: &Reference) -> Vec<[Matrix<'_>; 3]> {
    let loader = Loader::new(tiny.gguf(), tiny.config());
    let layer = |layer| {
        let mut moe = loader.moe(layer).unwrap();
        let (_, routed) = moe.weights_mut();
        let matrices = routed.map(|expert| expert.map(|weights| weights.mapped().unwrap()));
        matrices.collect::<Vec<_>>()
    };
    (0..2).flat_map(layer).collect()
}

/// Which of `gpus` the weights `planned` placed were read onto, if any.
fn gpu_of(placed: &mut Placed, planned: Planned, gpus: &[Gpu]) -> Option<usize> {
    match placed.take(planned) {
        Weights::Gpu(gpu, _) => gpus.iter().position(|g| std::ptr::eq(g, gpu)),
        Weights::Host(_) => None,
        Weights::Mapped(_) => panic!("planned weights are read"),
    }
}

/// Which of `gpus` each expert `planned` placed was read onto, if any.
fn gpus_of(placed: &mut Placed, planned: Vec<[Planned; 3]>, gpus: &[Gpu]) -> Vec<Option<usize>> {
    let expert = |expert: [Planned; 3]| {
        let [gate, up, down] = expert.map(|planned| gpu_of(placed, planned, gpus));
        assert!(gate == up && up == down, "an expert's matrices go together");
        gate
    };
    planned.into_iter().map(expert).collect()
}

/// Where `planned` put each expert's matrices, its copies on a later GPU aside.
fn matrices(planned: Vec<ExpertPlace>) -> Vec<[Planned; 3]> {
    planned.into_iter().map(|p| p.matrices).collect()
}

/// The tiny model's config, read once.
static TINY: LazyLock<Config> = LazyLock::new(|| Reference::open("tiny.gguf").config());

proptest! {
    /// Without a profile, routed experts take GPU memory from the last on; with one, the largest
    /// shares of their layers' picks first, the later of two equal ones before the other.
    #[test]
    fn the_hottest_experts_take_the_gpu_first(picks in vec(0_u32..100, 64)) {
        let config = &*TINY;
        let experts = config.moe.experts;
        let owners: Vec<(usize, ExpertId)> = (0..config.layers.len())
            .flat_map(|layer| (0..experts).map(move |e| (layer, ExpertId(e))))
            .collect();
        let last_first: Vec<usize> = (0..owners.len()).rev().collect();
        prop_assert_eq!(placement(None, &owners), last_first);
        let bytes: Vec<u8> = picks.iter().flat_map(|p| p.to_le_bytes()).collect();
        let profile = Profile::from_bytes(&bytes, experts).unwrap();
        let order = placement(Some(&profile), &owners);
        let mut every = order.clone();
        every.sort_unstable();
        prop_assert_eq!(every, (0..owners.len()).collect::<Vec<_>>());
        let share = |i: &usize| profile.share(owners[*i].0, owners[*i].1);
        prop_assert!(order.is_sorted_by(|a, b| (share(a), a) >= (share(b), b)));
    }
}

/// Routed experts fill each GPU in turn, in their order; a later GPU's stay in memory as well.
#[test]
fn routed_experts_fill_each_gpu_in_turn() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    // A routed expert of the tiny model is three BF16 matrices.
    let expert = 3 * config.dim * config.moe.hidden * 2;
    let experts = experts(&tiny);
    let mut plan = Plan::new(tiny.gguf());
    let mut rooms = [
        (&gpus[0], Bytes(expert + expert / 2)),
        (&gpus[1], Bytes(2 * expert + expert / 4)),
    ];
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    let planned = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0))
        .unwrap()
        .places;
    let left = rooms.map(|(_, room)| room);
    assert_eq!(left, [Bytes(expert / 2), Bytes(expert / 4)]);
    let last = experts.len() - 3;
    let (mut held, mut cached) = (vec![None; experts.len()], vec![None; experts.len()]);
    held[last + 2] = Some(0);
    cached[last..last + 2].copy_from_slice(&[Some(1), Some(1)]);
    let (matrices, copies): (Vec<_>, Vec<_>) = (planned.into_iter())
        .map(|p| (p.matrices, p.cached))
        .unzip();
    let mut placed = plan.read(Readers::default()).unwrap();
    assert_eq!(gpus_of(&mut placed, matrices, &gpus), held);
    let copies: Vec<Option<usize>> = (copies.into_iter())
        .map(|copy| copy.and_then(|(_, copy)| gpus_of(&mut placed, vec![copy], &gpus)[0]))
        .collect();
    assert_eq!(copies, cached);
}

/// A later GPU takes the experts after those the first keeps copies of in the memory lent to it,
/// and those too where it has room left.
#[test]
fn a_later_gpu_takes_the_experts_after_those_in_lent_memory() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len()))).0;
    let order: Vec<usize> = (0..experts.len()).collect();
    for (room, cached) in [
        (2, vec![4, 5]),
        (experts.len(), (1..experts.len()).collect()),
    ] {
        let mut plan = Plan::new(tiny.gguf());
        let mut rooms = [
            (&gpus[0], Bytes(span + span / 2)),
            (&gpus[1], Bytes(room * span + span / 2)),
        ];
        let lent = Bytes(3 * span + span / 2);
        let spots = plan_experts(&mut plan, &experts, &order, &mut rooms, lent, Bytes(0)).unwrap();
        let places = spots.places.iter().enumerate();
        let on: Vec<usize> = (places.filter(|(_, place)| place.cached.is_some()))
            .map(|(i, _)| i)
            .collect();
        assert_eq!(on, cached, "room for {room}");
    }
}

/// The first GPU's experts lie back to back in one arena of their size, which the plan gives;
/// copies on a later GPU lie in memory of their own.
#[test]
fn the_first_gpus_experts_lie_back_to_back_in_one_arena() {
    let ordinal = Gpu::roomiest().unwrap();
    let gpus = [Gpu::new(ordinal).unwrap(), Gpu::new(ordinal).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len()))).0;
    let mut plan = Plan::new(tiny.gguf());
    let mut rooms = [
        (&gpus[0], Bytes(3 * span + span / 2)),
        (&gpus[1], Bytes(span + span / 2)),
    ];
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    let Spots {
        places: planned,
        arena,
        ..
    } = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0)).unwrap();
    let arena = arena.unwrap();
    let mut placed = plan.read(Readers::default()).unwrap();
    let mut ranges = Vec::new();
    for place in planned {
        let on = place.matrices.map(|planned| placed.take(planned));
        if let [
            Weights::Gpu(_, gate),
            Weights::Gpu(_, up),
            Weights::Gpu(_, down),
        ] = &on
        {
            ranges.push(arena.range([gate, up, down]).unwrap());
        }
        if let Some((_, copy)) = place.cached {
            let copy = copy.map(|planned| placed.take(planned));
            let [
                Weights::Gpu(_, gate),
                Weights::Gpu(_, up),
                Weights::Gpu(_, down),
            ] = &copy
            else {
                panic!("a copy on the later GPU");
            };
            assert_eq!(arena.range([gate, up, down]), None);
        }
    }
    assert_eq!(ranges, [0..span, span..2 * span, 2 * span..3 * span]);
    assert_eq!(arena.holes().free(), Bytes(0));
}

/// An expert goes to a GPU only with room left for the page tables each GPU keeps of the memory
/// locked for them: what is planned in memory, and the experts that stay there.
#[test]
fn experts_leave_room_for_the_page_tables_of_locked_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let dense = tiny.matrix("blk.0.attn_q_a.weight");
    let experts = experts(&tiny);
    let size = |expert: &[Matrix; 3]| expert.iter().map(|m| m.bytes().len()).sum::<usize>();
    let two = size(&experts[0]) + size(&experts[1]);
    let stays = dense.bytes().len() + experts.iter().map(size).sum::<usize>() - two;
    let tables = stays.div_ceil(LOCKED_PER_TABLE_BYTE);
    for (room, on_gpu) in [(two + tables - 1, 1), (two + tables, 2)] {
        let mut plan = Plan::new(tiny.gguf());
        plan.memory(dense);
        let mut rooms = [(&gpus[0], Bytes(room))];
        let order: Vec<usize> = (0..experts.len()).rev().collect();
        let planned = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), Bytes(0))
            .unwrap()
            .places;
        let mut placed = plan.read(Readers::default()).unwrap();
        let placed = gpus_of(&mut placed, matrices(planned), &gpus);
        assert_eq!(
            placed.iter().flatten().count(),
            on_gpu,
            "a room of {room} bytes"
        );
    }
}

/// Weights of a type without a GPU kernel go into memory and take none of the GPU's room.
#[test]
fn weights_of_a_type_without_a_gpu_kernel_go_into_memory() {
    let gpus = [Gpu::new(Gpu::roomiest().unwrap()).unwrap()];
    let tiny = Reference::open("tiny.gguf");
    let bf16 = tiny.matrix("blk.0.attn_q_a.weight");
    let dims = [bf16.cols(), bf16.rows()].map(|n| u64::try_from(n).unwrap());
    // F16 takes the BF16 tensor's bytes, and only the CPU decodes it.
    let f16 = Matrix::new(GgmlType::F16, &dims, bf16.bytes()).unwrap();
    let mut plan = Plan::new(tiny.gguf());
    let dense = [f16, bf16].map(|matrix| plan_dense(&mut plan, Some(&gpus[0]), matrix).unwrap());
    let mut rooms = [(&gpus[0], Bytes(usize::MAX))];
    let planned = plan_experts(
        &mut plan,
        &[[f16; 3], [bf16; 3]],
        &[1, 0],
        &mut rooms,
        Bytes(0),
        Bytes(0),
    )
    .unwrap()
    .places;
    assert_eq!(rooms[0].1, Bytes(usize::MAX - 3 * bf16.bytes().len()));
    let mut placed = plan.read(Readers::default()).unwrap();
    let dense = dense.map(|planned| gpu_of(&mut placed, planned, &gpus));
    assert_eq!(dense, [None, Some(0)]);
    assert_eq!(
        gpus_of(&mut placed, matrices(planned), &gpus),
        [None, Some(0)]
    );
}

/// The last of the first GPU's experts, by order, stay in memory too, as many as the memory given
/// for them holds, with room for copies of as many; those before lie in the arena.
#[test]
fn the_last_experts_on_the_gpu_stay_in_memory_too() {
    let gpu = Gpu::new(Gpu::roomiest().unwrap()).unwrap();
    let tiny = Reference::open("tiny.gguf");
    let experts = experts(&tiny);
    let expert: usize = experts[0].iter().map(|m| m.bytes().len()).sum();
    let span = Arena::span(experts[0].map(|m| Bytes(m.bytes().len())));
    let order: Vec<usize> = (0..experts.len()).rev().collect();
    for both in [0, 3, experts.len()] {
        let mut plan = Plan::new(tiny.gguf());
        let mut rooms = [(&gpu, Bytes(1 << 30))];
        let ram = Bytes(both * expert + expert / 2);
        let spots = plan_experts(&mut plan, &experts, &order, &mut rooms, Bytes(0), ram).unwrap();
        assert_eq!(spots.standing, Bytes(both * span.0));
        let mut placed = plan.read(Readers::default()).unwrap();
        let on = gpus_of(
            &mut placed,
            matrices(spots.places),
            std::slice::from_ref(&gpu),
        );
        let want = (0..experts.len()).map(|i| (i >= both).then_some(0));
        assert_eq!(on, want.collect::<Vec<_>>(), "{both} in memory too");
    }
}
