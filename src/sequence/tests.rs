use super::{
    GROUP_ROOM, LEAST_GROWTH, MARKS, Part, Parts, STEP, Sequence, Walk, room_for, window_slots,
};
use crate::gpu::{Bytes, Gpu, GpuError, each_architecture};
use crate::tokens::{Position, TokenCount, TokenId};
use half::f16;
use proptest::collection::vec;
use proptest::prelude::*;
use proptest::test_runner::TestCaseError;
use std::cell::Cell;
use std::iter;

/// Numbers of a row, positions of a window and of a group, and the most a sequence holds. A step's
/// pass is up to four times as long as the window.
const WIDTH: usize = 3;
const REACH: usize = 4;
const RATIO: usize = 4;
const MOST: usize = 2000;

/// The copies to host memory a thread made: pieces, and wholes of what a part or a mark lacked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Steps {
    pub(crate) pieces: usize,
    pub(crate) wholes: usize,
}

thread_local! {
    static STEPS: Cell<Steps> = const { Cell::new(Steps { pieces: 0, wholes: 0 }) };
}

/// Counts a copy of `step`.
pub(super) fn count(step: super::Step) {
    let mut steps = STEPS.get();
    match step {
        super::Step::Piece(_) => steps.pieces += 1,
        super::Step::Whole => steps.wholes += 1,
    }
    STEPS.set(steps);
}

/// The copies that this thread made since it last asked.
pub(crate) fn steps() -> Steps {
    STEPS.take()
}

/// One part of each kind, filled by tokens alone, so that what they hold tells which were read.
struct Toy {
    tokens: usize,
    each: Part<f32>,
    groups: Part<f16>,
    window: Part<f32>,
    group: Part<f16>,
    state: Part<f32>,
    again: Part<f32>,
}

impl Toy {
    fn new() -> Self {
        Self {
            tokens: 0,
            each: Part::rows(WIDTH, 1),
            groups: Part::rows(1, RATIO),
            window: Part::window(WIDTH, REACH),
            group: Part::group(WIDTH, RATIO),
            state: Part::state(2),
            again: Part::state_read_again(2),
        }
    }
}

/// The notes count the tokens read.
impl Parts for Toy {
    type Notes = usize;

    const BACK: usize = STEP;

    fn notes(&self) -> &usize {
        &self.tokens
    }

    fn notes_mut(&mut self) -> &mut usize {
        &mut self.tokens
    }

    fn walk(&mut self, next: usize, walk: &mut Walk) -> Result<(), GpuError> {
        walk.part(&mut self.each, next)?;
        walk.part(&mut self.groups, next)?;
        walk.part(&mut self.window, next)?;
        walk.part(&mut self.group, next)?;
        walk.part(&mut self.state, next)?;
        walk.part(&mut self.again, next)
    }
}

fn float(n: usize) -> f32 {
    f32::from(u16::try_from(n).unwrap())
}

/// The row of `token` at `position`.
fn row(token: TokenId, position: usize) -> Vec<f32> {
    let token = token.0 as usize;
    (0..WIDTH)
        .map(|i| float((token * 31 + position * 7 + i) % 2000))
        .collect()
}

/// The state after `tokens`.
fn state(tokens: &[TokenId]) -> Vec<f32> {
    let sum = tokens.iter().map(|token| token.0 as usize).sum::<usize>();
    vec![float(sum % 2000), float(tokens.len())]
}

fn halves(values: &[f32]) -> Vec<f16> {
    values.iter().copied().map(f16::from_f32).collect()
}

/// Has `sequence`, which read `before`, read `tokens` in one pass, taken back inside later where
/// `back`.
fn read(
    sequence: &mut Sequence<Toy>,
    gpu: Option<&Gpu>,
    before: &[TokenId],
    tokens: &[TokenId],
    back: bool,
) {
    let start = before.len();
    let all = [before, tokens].concat();
    sequence.begin(gpu, tokens, back).unwrap();
    let toy = sequence.parts_mut();
    toy.tokens += tokens.len();
    let rows: Vec<Vec<f32>> = (tokens.iter().zip(start..))
        .map(|(token, position)| row(*token, position))
        .collect();
    let flat = rows.concat();
    let first = u32::try_from(start).unwrap();
    let done = start / RATIO..all.len() / RATIO;
    // What a group makes of its rows, read where the part holds them joined.
    let made = |joined: &[f16]| {
        let sums = joined.chunks(RATIO * WIDTH);
        sums.take(done.len())
            .map(|rows| f16::from_f32(rows.iter().map(|v| v.to_f32()).sum::<f32>() % 2000.0))
            .collect::<Vec<f16>>()
    };
    if let Some(gpu) = gpu {
        let put = |part: &mut Part<f32>, at: usize, values: &[f32]| {
            gpu.upload_at(values, part.on_gpu_mut(), at * WIDTH)
                .unwrap();
        };
        put(&mut toy.each, start, &flat);
        // As a model's kernel, the last rows that have a slot each.
        let before = rows.len().saturating_sub(window_slots(REACH));
        for (position, row) in (start..).zip(&rows).skip(before) {
            let slot = toy.window.slot(position).start / WIDTH;
            put(&mut toy.window, slot, row);
        }
        let mut joined = toy
            .group
            .joined(gpu, Position(first), tokens.len())
            .unwrap();
        let (to, at) = joined.pass();
        gpu.upload_at(&halves(&flat), to, at).unwrap();
        let sums = made(&gpu.download_view(&joined.rows(joined.whole())).unwrap());
        joined.keep(gpu).unwrap();
        gpu.upload_at(&sums, toy.groups.on_gpu_mut(), done.start)
            .unwrap();
    } else {
        toy.each.on_host_mut()[start * WIDTH..all.len() * WIDTH].copy_from_slice(&flat);
        for (position, row) in (start..).zip(&rows) {
            let span = toy.window.slot(position);
            toy.window.on_host_mut()[span].copy_from_slice(row);
        }
        let joined = toy.group.joined_on_host(Position(first), tokens.len());
        let held = joined.len() - flat.len();
        joined[held..].copy_from_slice(&halves(&flat));
        let sums = made(joined);
        toy.group.leave_on_host(Position::after(all.len()));
        toy.groups.on_host_mut()[done.clone()].copy_from_slice(&sums);
    }
    write(&mut toy.state, gpu, &state(&all));
    write(&mut toy.again, gpu, &state(&all));
    sequence.read_to(Position::after(all.len()));
}

/// Writes `values` to the first numbers of `part`, wherever they lie.
fn write(part: &mut Part<f32>, gpu: Option<&Gpu>, values: &[f32]) {
    match gpu {
        Some(gpu) => gpu.upload_at(values, part.on_gpu_mut(), 0).unwrap(),
        None => part.on_host_mut().copy_from_slice(values),
    }
}

/// The numbers of `part`, wherever they lie.
fn numbers<T: super::Number>(part: &Part<T>, gpu: Option<&Gpu>) -> Vec<T> {
    match gpu {
        Some(gpu) => gpu.download(part.on_gpu()).unwrap(),
        None => part.on_host().to_vec(),
    }
}

/// Asserts that `sequence` holds what reading `tokens` leaves, in room bounded by their count.
fn assert_holds(
    sequence: &Sequence<Toy>,
    gpu: Option<&Gpu>,
    tokens: &[TokenId],
) -> Result<(), TestCaseError> {
    prop_assert_eq!(sequence.next().0 as usize, tokens.len());
    let toy = sequence.parts();
    prop_assert_eq!(toy.tokens, tokens.len());
    if tokens.is_empty() {
        return Ok(());
    }
    let all: Vec<Vec<f32>> = (tokens.iter().zip(0..))
        .map(|(token, position)| row(*token, position))
        .collect();
    let len = all.len();
    prop_assert_eq!(&numbers(&toy.each, gpu)[..len * WIDTH], &all.concat()[..]);
    let sums: Vec<f16> = (all.as_chunks::<RATIO>().0.iter())
        .map(|rows| f16::from_f32(rows.concat().iter().sum::<f32>() % 2000.0))
        .collect();
    prop_assert_eq!(&numbers(&toy.groups, gpu)[..len / RATIO], &sums[..]);
    let window = numbers(&toy.window, gpu);
    let held: Vec<f32> = (toy.window.held_slots(len - 1))
        .flat_map(|slot| window[slot].to_vec())
        .collect();
    prop_assert_eq!(held, all[len.saturating_sub(REACH)..].concat());
    let group = numbers(&toy.group, gpu);
    prop_assert_eq!(
        &group[toy.group.held(len, true)],
        &halves(&all[len - len % RATIO..].concat())[..]
    );
    prop_assert_eq!(numbers(&toy.state, gpu), state(tokens));
    prop_assert_eq!(numbers(&toy.again, gpu), state(tokens));
    // Rows take room for a quarter more than the most tokens held, the others a fixed amount.
    prop_assert!(numbers(&toy.group, gpu).len() <= (RATIO + GROUP_ROOM) * WIDTH);
    prop_assert!(numbers(&toy.each, gpu).len() <= room_for(MOST, MOST) * WIDTH);
    Ok(())
}

/// What happens to a conversation between its passes and in them.
#[derive(Clone, Debug)]
enum Event {
    /// A pass over so many tokens.
    Read(usize),
    /// A pass of a step, taken back after this share of its tokens once so many pieces of a copy were made.
    Step(usize, f64, usize),
    Mark,
    /// Back to the last mark at or before this share of the tokens read.
    Rewind(f64),
    /// So many pieces of its copy in host memory made, of as many bytes at most.
    Copy(usize, Bytes),
    /// To host memory and back.
    Away,
}

fn event() -> impl Strategy<Value = Event> {
    prop_oneof![
        3 => prop_oneof![Just(1), 2_usize..9, 60_usize..160].prop_map(Event::Read),
        3 => (2..=STEP, 0.0..1.0, 0_usize..6)
            .prop_map(|(tokens, kept, pieces)| Event::Step(tokens, kept, pieces)),
        3 => Just(Event::Mark),
        1 => (0.0..1.2).prop_map(Event::Rewind),
        2 => (0_usize..12, 1_usize..2000).prop_map(|(pieces, most)| Event::Copy(pieces, Bytes(most))),
        1 => Just(Event::Away),
    ]
}

/// The position `share` of the way to `end`.
fn at(end: usize, share: f64) -> usize {
    (0..=2 * end)
        .take_while(|at| {
            f64::from(u32::try_from(*at).unwrap()) <= share * f64::from(u32::try_from(end).unwrap())
        })
        .last()
        .unwrap_or(0)
}

/// Runs `events` on a sequence on `gpu`, or in host memory, asserting after each that it holds what
/// a sequence that read only the tokens left to it would.
fn lives(events: &[Event], gpu: Option<&Gpu>) -> Result<(), TestCaseError> {
    let most = TokenCount(u32::try_from(MOST).unwrap());
    let fresh = || Sequence::new(Toy::new(), most).on(gpu);
    let mut sequence = fresh();
    let (mut tokens, mut marks, mut ids) = (Vec::new(), Vec::<usize>::new(), (0..).map(TokenId));
    for event in events {
        match *event {
            Event::Read(count) => {
                let new: Vec<TokenId> = ids.by_ref().take(count).collect();
                read(&mut sequence, gpu, &tokens, &new, false);
                let start = Position::after(tokens.len());
                tokens.extend(new);
                prop_assert_eq!(
                    sequence.cut(gpu, start).unwrap(),
                    None,
                    "nothing kept for it"
                );
            }
            Event::Step(count, kept, pieces) => {
                let new: Vec<TokenId> = ids.by_ref().take(count).collect();
                read(&mut sequence, gpu, &tokens, &new, true);
                for _ in 0..pieces {
                    sequence.save_piece(gpu, Bytes(100)).unwrap();
                }
                let kept = at(count, kept).clamp(1, count - 1);
                let to = Position::after(tokens.len() + kept);
                let left = sequence.cut(gpu, to).unwrap();
                prop_assert_eq!(left.as_deref(), Some(&new[..kept]), "the tokens kept");
                // What each pass replaces goes back by the model's own means, or from before it.
                let toy = sequence.parts_mut();
                prop_assert_eq!(numbers(&toy.again, gpu), state(&tokens));
                tokens.extend(&new[..kept]);
                toy.tokens += kept;
                write(&mut toy.state, gpu, &state(&tokens));
                write(&mut toy.again, gpu, &state(&tokens));
            }
            Event::Mark => {
                let new = marks.last().copied().unwrap_or(0) != tokens.len();
                prop_assert_eq!(sequence.mark(gpu).unwrap(), new, "one mark a position");
                if new {
                    marks.push(tokens.len());
                    marks.drain(..marks.len().saturating_sub(MARKS));
                }
            }
            Event::Rewind(share) => {
                let to = at(tokens.len(), share);
                let back = marks.iter().copied().rfind(|mark| *mark <= to);
                let got = sequence.rewind(gpu, Position::after(to));
                prop_assert_eq!(got.unwrap().map(|at| at.0 as usize), back);
                if let Some(back) = back {
                    tokens.truncate(back);
                    marks.retain(|mark| *mark <= back);
                }
            }
            Event::Copy(pieces, most) => {
                let mut left = pieces;
                while left > 0
                    && let Some(copied) = sequence.save_piece(gpu, most).unwrap()
                {
                    prop_assert!(copied.0 <= most.0.max(size_of::<f32>()));
                    left -= 1;
                }
                prop_assert!(pieces == 0 || sequence.saving(), "under way or done");
                if left > 0 {
                    prop_assert_eq!(sequence.copied(), sequence.copy_bytes());
                }
            }
            Event::Away => {
                let bytes = sequence.copy_bytes();
                let saved = sequence.save(gpu).unwrap();
                prop_assert_eq!(saved.marks(), sequence.marks());
                prop_assert_eq!(saved.bytes(), bytes);
                prop_assert_eq!(&saved, &sequence.save(gpu).unwrap(), "as copied at once");
                sequence = fresh();
                sequence.load(gpu, saved).unwrap();
            }
        }
        let positions = sequence.marks().into_iter().map(|at| at.0 as usize);
        prop_assert_eq!(positions.collect::<Vec<_>>(), marks.clone());
        assert_copies(&mut sequence, gpu)?;
        assert_holds(&sequence, gpu, &tokens)?;
    }
    Ok(())
}

/// Asserts that each part and mark in a copy under way is the first bytes of what `sequence` holds.
fn assert_copies(sequence: &mut Sequence<Toy>, gpu: Option<&Gpu>) -> Result<(), TestCaseError> {
    let Some(copy) = sequence.copy.take_if(|copy| copy.current) else {
        return Ok(());
    };
    let whole = sequence.save(gpu).unwrap();
    let begun = |(whole, copy): (&Vec<u8>, &Vec<u8>)| whole.starts_with(copy);
    prop_assert_eq!(
        (whole.next, whole.notes),
        (copy.saved.next, copy.saved.notes)
    );
    prop_assert!(whole.parts.iter().zip(&copy.saved.parts).all(begun));
    for saved in &copy.saved.marks {
        let mark = whole.marks.iter().find(|mark| mark.at == saved.at);
        prop_assert!(
            mark.is_some_and(|mark| begun((&mark.held, &saved.held)) && mark.notes == saved.notes)
        );
    }
    sequence.copy = Some(copy);
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(48))]

    /// Whatever passes a sequence reads, takes back, marks, goes back over or spends in host memory,
    /// it holds what one that read the tokens left to it would.
    #[test]
    fn a_sequence_holds_what_its_tokens_leave(events in vec(event(), 1..40)) {
        lives(&events, None)?;
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// The same on a GPU of each architecture.
    #[test]
    fn a_sequence_on_a_gpu_holds_what_its_tokens_leave(events in vec(event(), 1..12)) {
        for gpu in each_architecture() {
            lives(&events, Some(gpu))?;
        }
    }

    /// Rows get a quarter more room than they must hold, or so many positions more where that is
    /// less, but no more than a sequence holds at most; so growing copies each row a few times.
    #[test]
    fn rows_grow_by_a_share_within_the_most(positions in 0_usize..100_000, most in 0_usize..100_000) {
        let room = room_for(positions, most);
        prop_assert!(room >= positions);
        prop_assert!(room <= (positions + (positions / 4).max(LEAST_GROWTH)));
        prop_assert!(room <= most.max(positions));
        prop_assert!(room == most.max(positions) || room >= positions + positions / 4);
    }
}

proptest! {
    /// A sequence says that it needs all that its rows come to when they grow to hold what it is to
    /// read, in one pass or in several; nothing for a step that it has room for; and of what a pass
    /// takes with its states and marks, only what it does not hold yet.
    #[test]
    fn it_needs_the_rows_it_grows_to(
        held in 1_usize..400,
        more in 1_usize..MOST - 400,
        pass in 1_usize..300,
        takes in 0_usize..10_000,
    ) {
        let mut sequence = Sequence::new(Toy::new(), TokenCount(MOST.try_into().unwrap()));
        let tokens: Vec<TokenId> = (0..).map(TokenId).take(held).collect();
        read(&mut sequence, None, &[], &tokens, false);
        let (room, before) = (sequence.room(), sequence.bytes().0);
        let rows = |sequence: &Sequence<Toy>| {
            let toy = sequence.parts();
            [size_of_val(toy.each.on_host()), size_of_val(toy.groups.on_host())]
        };
        let reads = Position::after(held)..Position::after(held + more);
        let needs = sequence.needs(&reads, Bytes(0), more > pass).0;
        let with = sequence.needs(&reads, Bytes(takes), more > pass).0;
        let beside = before - rows(&sequence).iter().sum::<usize>();
        if needs == 0 && more <= STEP {
            prop_assert_eq!(with, 0);
        } else {
            prop_assert_eq!(with, needs + takes.saturating_sub(beside));
        }
        let mut grown = [0; 2];
        for end in (held..held + more).step_by(pass).skip(1).chain([held + more]) {
            let from = rows(&sequence);
            sequence.make_room(None, Position::after(end)).unwrap();
            for ((grown, from), to) in grown.iter_mut().zip(from).zip(rows(&sequence)) {
                if to > from {
                    // Rows lie beside those they grow from, the first of which it held before.
                    *grown = to + if *grown > 0 { from } else { 0 };
                }
            }
        }
        prop_assert!(needs >= grown.iter().sum(), "{needs} bytes for {grown:?}");
        prop_assert!(needs == 0 || sequence.room() > room || held + more + STEP > room);
    }
}

proptest! {
    /// The room a pass counts on holds it and a step after it, whose rows take no more than it says;
    /// a sequence that stays as it is for both keeps its room and takes nothing.
    #[test]
    fn a_pass_and_a_step_after_it_grow_no_further_than_counted(
        held in 1_usize..1500,
        pass in 1_usize..700,
        step in 0..=STEP,
    ) {
        let mut sequence = Sequence::new(Toy::new(), TokenCount(MOST.try_into().unwrap()));
        let tokens: Vec<TokenId> = (0..).map(TokenId).take(held).collect();
        read(&mut sequence, None, &[], &tokens, false);
        let (room, end) = (sequence.room(), Position::after(held + pass));
        let (counted, stays) = (sequence.room_to(end), sequence.stays(pass));
        let takes = sequence.takes(end, Bytes(0), false).0;
        prop_assert_eq!(stays, (counted == room).then_some(room));
        let rows = |sequence: &Sequence<Toy>| {
            let toy = sequence.parts();
            size_of_val(toy.each.on_host()) + size_of_val(toy.groups.on_host())
        };
        let mut grown = 0;
        let after = (held + pass + step).min(MOST.max(held + pass));
        for end in [held + pass, after] {
            let from = rows(&sequence);
            sequence.make_room(None, Position::after(end)).unwrap();
            grown += if rows(&sequence) > from { rows(&sequence) } else { 0 };
        }
        prop_assert!(sequence.room() <= counted);
        prop_assert!(grown <= takes, "{grown} bytes of {takes}");
        prop_assert!(stays.is_none() || takes == 0);
    }
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(12))]

    /// Where rows grow in place, a pass takes as much more memory as the sequence said, however many passes follow.
    #[test]
    fn rows_that_grow_in_place_take_what_was_counted(
        held in 1_usize..1500,
        more in 1_usize..(MOST - 1500),
        again in any::<bool>(),
    ) {
        for gpu in each_architecture().iter().filter(|gpu| gpu.page().is_some()) {
            let most = TokenCount(u32::try_from(MOST).unwrap());
            let mut sequence = Sequence::new(Toy::new(), most).on(Some(gpu));
            let tokens: Vec<TokenId> = (0..).map(TokenId).take(held).collect();
            read(&mut sequence, Some(gpu), &[], &tokens, false);
            let (end, before) = (Position::after(held + more), sequence.bytes().0);
            let takes = sequence.takes(end, Bytes(0), again).0;
            let room = sequence.room_to(end);
            sequence.make_room(Some(gpu), Position::after((held + more + STEP).min(MOST))).unwrap();
            prop_assert_eq!(sequence.bytes().0 - before, takes);
            prop_assert_eq!(sequence.room(), room);
            prop_assert!(room <= held + more + STEP + LEAST_GROWTH);
        }
    }
}

/// A copy made after another takes the rows that the first holds as they are there, up to where the
/// sequence went back since, and copies the others.
#[test]
fn a_later_copy_copies_the_rows_added_since() {
    let mut sequence = Sequence::new(Toy::new(), TokenCount(1 << 20));
    let tokens: Vec<TokenId> = (0..40).map(TokenId).collect();
    read(&mut sequence, None, &[], &tokens[..10], false);
    sequence.mark(None).unwrap();
    read(&mut sequence, None, &tokens[..10], &tokens[10..30], false);
    while sequence.save_piece(None, Bytes(50)).unwrap().is_some() {}
    assert_eq!(
        sequence.rewind(None, Position(12)).unwrap(),
        Some(Position(10))
    );
    read(&mut sequence, None, &tokens[..10], &tokens[20..40], false);
    // What another copy of the first rows would show.
    let each = &sequence.parts().each;
    let row = |position: usize| each.span(position, WIDTH);
    let (same, added, held) = (row(9), row(10), each.on_host().to_vec());
    for span in [&same, &added] {
        sequence.parts_mut().each.on_host_mut()[span.clone()].fill(-1.0);
    }
    let saved = sequence.save(None).unwrap();
    let mut back = Sequence::new(Toy::new(), TokenCount(1 << 20));
    back.load(None, saved).unwrap();
    let copied = back.parts().each.on_host();
    assert_eq!(copied[same.clone()], held[same], "as in the first copy");
    assert_eq!(copied[added], [-1.0; WIDTH], "copied with the second");
}

proptest! {
    /// A copy that a pass broke off at any piece goes on from the rows and the marks it holds: they are not copied
    /// again, what the pass wrote over is, and it ends as one made at once.
    #[test]
    fn a_copy_broken_off_goes_on_from_what_still_holds(
        (first, more) in (1_usize..200, 1_usize..60),
        most in 1_usize..500,
        broken in 0_usize..400,
    ) {
        let mut sequence = Sequence::new(Toy::new(), TokenCount(MOST.try_into().unwrap()));
        let tokens: Vec<TokenId> = (0..).map(TokenId).take(first + more).collect();
        read(&mut sequence, None, &[], &tokens[..first], false);
        sequence.mark(None).unwrap();
        let piece = |sequence: &mut Sequence<Toy>| sequence.save_piece(None, Bytes(most)).unwrap();
        for _ in 0..broken {
            piece(&mut sequence);
        }
        // The parts before the window grow and marks stay; the others are written over.
        let kept = sequence.copy.as_ref().map_or(0, |copy| {
            let rows = copy.saved.parts.iter().take(2);
            rows.chain(copy.saved.marks.iter().map(|mark| &mark.held)).map(Vec::len).sum()
        });
        read(&mut sequence, None, &tokens[..first], &tokens[first..], false);
        let whole = sequence.copy_bytes().0;
        let mut copied = 0;
        while let Some(bytes) = piece(&mut sequence) {
            copied += bytes.0;
        }
        prop_assert_eq!(copied, whole - kept);
        let saved = sequence.save(None).unwrap();
        prop_assert_eq!(saved, sequence.save(None).unwrap());
    }
}

proptest! {
    /// However far pieces of any size got when a prompt comes to wait for a copy, all that each part and mark lacks
    /// is copied at once, and the bytes are those of a copy that no piece began.
    #[test]
    fn a_prompt_has_the_rest_of_each_part_copied_at_once(
        count in 1_usize..200,
        most in 1_usize..500,
        pieces in 0_usize..200,
    ) {
        let tokens: Vec<TokenId> = (0..).map(TokenId).take(count).collect();
        let marked = || {
            let mut sequence = Sequence::new(Toy::new(), TokenCount(MOST.try_into().unwrap()));
            read(&mut sequence, None, &[], &tokens, false);
            sequence.mark(None).unwrap();
            sequence
        };
        steps();
        let whole = marked().save(None).unwrap();
        let held = |saved: &super::Saved<usize>| -> Vec<usize> {
            let marks = saved.marks.iter().map(|mark| mark.held.len());
            saved.parts.iter().map(Vec::len).chain(marks).collect()
        };
        let filled = held(&whole).iter().filter(|&&bytes| bytes > 0).count();
        prop_assert_eq!(steps(), Steps { pieces: 0, wholes: filled });

        let mut sequence = marked();
        let mut made = 0;
        while made < pieces && sequence.save_piece(None, Bytes(most)).unwrap().is_some() {
            made += 1;
        }
        prop_assert_eq!(steps(), Steps { pieces: made, wholes: 0 });
        let begun = sequence.copy.as_ref().map_or_default(|copy| held(&copy.saved));
        let begun = begun.into_iter().chain(iter::repeat(0));
        let lacking = held(&whole).into_iter().zip(begun).filter(|(all, some)| some < all).count();
        prop_assert_eq!(sequence.save(None).unwrap(), whole);
        prop_assert_eq!(steps(), Steps { pieces: 0, wholes: lacking });
    }
}

proptest! {
    /// Where every gap between passes is too short to copy what a pass replaces, the rows and marks that stay are
    /// copied all the same, so that a prompt never waits for more than that and the rows of the last pass.
    #[test]
    fn what_stays_is_copied_in_gaps_of_any_length(
        first in 30_usize..200,
        gap in 20_usize..400,
        most in 1_usize..100,
    ) {
        let mut sequence = Sequence::new(Toy::new(), TokenCount(MOST.try_into().unwrap()));
        let tokens: Vec<TokenId> = (0..).map(TokenId).take(first + 400).collect();
        read(&mut sequence, None, &[], &tokens[..first], false);
        sequence.mark(None).unwrap();
        let row = WIDTH * size_of::<f32>() + size_of::<f16>();
        let window = (window_slots(REACH) * WIDTH + 2 * 2) * size_of::<f32>();
        let replaced = window + RATIO * WIDTH * size_of::<f16>();
        let mut stays = sequence.copy_bytes().0;
        for at in first..tokens.len() {
            read(&mut sequence, None, &tokens[..at], &tokens[at..=at], false);
            let mut copied = 0;
            while copied < gap
                && let Some(bytes) = sequence.save_piece(None, Bytes(most.min(gap - copied))).unwrap()
            {
                copied += bytes.0;
            }
            stays = stays.saturating_sub(gap - row);
        }
        prop_assume!(stays == 0);
        let mut lacks = 0;
        while let Some(bytes) = sequence.save_piece(None, Bytes(usize::MAX)).unwrap() {
            lacks += bytes.0;
        }
        prop_assert!(lacks <= replaced + row, "{lacks} bytes of {:?}", sequence.copy_bytes());
    }
}

/// The first piece into new memory has few bytes, however many it may have; the ones after it, all they may.
#[test]
fn a_copy_begins_new_memory_with_few_bytes() {
    let values = super::Values::Host(vec![7_u8; 3 << 20]);
    let mut saved = Vec::new();
    let mut piece = |most: usize| {
        let step = super::Step::Piece(Bytes(most));
        values.save(None, 0..3 << 20, step, &mut saved).unwrap()
    };
    assert_eq!(piece(1 << 21), Bytes::mib(1));
    assert_eq!(piece(1 << 20), Bytes::mib(1));
    assert_eq!(piece(usize::MAX), Bytes::mib(1));
    assert_eq!(piece(usize::MAX), Bytes(0));
}

/// The memory of marks that a sequence went back over is given back a mark a piece.
#[test]
fn memory_of_marks_let_go_is_given_back_one_by_one() {
    let mut sequence = Sequence::new(Toy::new(), TokenCount(1 << 20));
    let tokens: Vec<TokenId> = (0..60).map(TokenId).collect();
    for at in 0..4 {
        read(
            &mut sequence,
            None,
            &tokens[..at * 10],
            &tokens[at * 10..at * 10 + 10],
            false,
        );
        sequence.mark(None).unwrap();
    }
    while sequence.save_piece(None, Bytes(50)).unwrap().is_some() {}
    sequence.rewind(None, Position(12)).unwrap();
    let mut spare = Vec::new();
    while sequence.save_piece(None, Bytes(50)).unwrap().is_some() {
        spare.push(sequence.copy.as_ref().unwrap().spare.len());
    }
    spare.dedup();
    assert_eq!(spare, [3, 2, 1, 0]);
}

/// Once a sequence lets go of a mark, the copy of its next one lies in the memory of that mark's copy.
#[test]
fn a_marks_copy_takes_the_memory_of_one_let_go() {
    let mut sequence = Sequence::new(Toy::new(), TokenCount(1 << 20));
    let tokens: Vec<TokenId> = (0..60).map(TokenId).collect();
    let marked = |sequence: &mut Sequence<Toy>, at: usize| {
        read(sequence, None, &tokens[..at], &tokens[at..=at], false);
        sequence.mark(None).unwrap();
        while sequence.save_piece(None, Bytes(50)).unwrap().is_some() {}
    };
    for at in 0..MARKS {
        marked(&mut sequence, at);
    }
    // Room that no other copy of a mark has tells the memory.
    let room = 100_000;
    let first = &mut sequence.copy.as_mut().unwrap().saved.marks[0].held;
    first.reserve(room);
    marked(&mut sequence, MARKS);
    let marks = &sequence.copy.as_ref().unwrap().saved.marks;
    let roomy = marks.iter().map(|mark| mark.held.capacity() >= room);
    let last: Vec<bool> = (1..=MARKS).map(|n| n == MARKS).collect();
    assert_eq!(roomy.collect::<Vec<_>>(), last);
}

/// A sequence's marks take as much memory however often it marks, and what is gone with a sequence's
/// tokens is counted no more.
#[test]
fn the_bytes_count_the_parts_and_marks() {
    let mut sequence = Sequence::new(Toy::new(), TokenCount(1 << 20));
    assert_eq!(sequence.bytes().0, 0, "nothing before the first pass");
    let tokens: Vec<TokenId> = (0..40).map(TokenId).collect();
    read(&mut sequence, None, &[], &tokens, false);
    let rows = room_for(tokens.len(), 1 << 20);
    let halves = (rows.div_ceil(RATIO) + (RATIO + GROUP_ROOM) * WIDTH) * size_of::<f16>();
    let floats = (rows * WIDTH + window_slots(REACH) * WIDTH + 2 * 2) * size_of::<f32>();
    assert_eq!(sequence.bytes().0, halves + floats);
    sequence.mark(None).unwrap();
    // The window and the states; the group ends with the tokens, and rows stay where they are.
    let mark = (window_slots(REACH) * WIDTH + 2 * 2) * size_of::<f32>();
    assert_eq!(sequence.bytes().0, halves + floats + mark);
    let saved = sequence.save(None).unwrap();
    let held = (tokens.len() * WIDTH) * size_of::<f32>() + tokens.len() / RATIO * size_of::<f16>();
    assert_eq!(
        saved.bytes().0,
        held + 2 * mark,
        "what it holds, without room"
    );
}
