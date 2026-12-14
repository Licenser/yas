use super::{
    Conversation, ENDS, Event, Job, Learned, LearnedError, Reply, START, Trailer, answer, serve,
};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::model::draft::{DraftCounts, Drafter, Drafting, Verify};
use crate::deepseek41::moe::{Picks, SINGLE};
use crate::deepseek41::profile::Profile;
use crate::replay::greedy;
use crate::stats::Measured;
use crate::tokenizer::fixture::TOKENIZER;
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::json;
use std::fs;
use std::slice;
use std::sync::mpsc::sync_channel;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

/// Every event sent so far.
fn sent(mut events: UnboundedReceiver<Event>) -> Vec<Event> {
    let mut sent = Vec::new();
    while let Ok(event) = events.try_recv() {
        sent.push(event);
    }
    sent
}

/// A job's events with the finish's count of kept tokens taken out, and that count.
fn apart(mut events: Vec<Event>) -> (Vec<Event>, Option<TokenCount>) {
    let kept = match events.last_mut() {
        Some(Event::Finish { kept, .. }) => Some(std::mem::take(kept)),
        _ => None,
    };
    (events, kept)
}

/// The context the tiny model's jobs are answered in.
const CONTEXT: TokenCount = TokenCount(64);

/// The model of `tiny` on the host.
fn host(tiny: &Reference) -> Model<'_> {
    let (gguf, config) = (tiny.gguf(), tiny.config());
    Model::load(gguf, config, &[], Readers::default(), CONTEXT, None).unwrap()
}

/// A job that asks for up to `most` tokens after `prompt`, and the receiver of its events.
fn asking(prompt: Vec<TokenId>, most: u32) -> (Job, UnboundedReceiver<Event>) {
    let request = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "max_completion_tokens": most,
    });
    let (reply, events) = unbounded_channel();
    let job = Job {
        request: serde_json::from_value(request).unwrap(),
        prompt,
        reply: Reply(reply),
    };
    (job, events)
}

/// Has the engine answer `jobs` in turn from one queue.
fn served(model: &mut Model, jobs: Vec<Job>) {
    let (sender, queue) = sync_channel(jobs.len());
    for job in jobs {
        sender.send(job).unwrap();
    }
    drop(sender);
    serve(queue, model, &TOKENIZER, CONTEXT, None, None, |_, _| {});
}

/// The events of a job that asks for up to `most` tokens after `prompt`, answered in a
/// conversation of its own; the picks it counted are taken.
fn alone(model: &mut Model, prompt: Vec<TokenId>, most: u32) -> Vec<Event> {
    let (job, events) = asking(prompt, most);
    let mut fresh = Conversation::new(model, None);
    answer(job, model, &mut fresh, &TOKENIZER, CONTEXT, None);
    let _ = model.take_picks();
    sent(events)
}

/// How many tokens each layer of `model` ran since its picks were last taken, a token fed alone
/// counted as `SINGLE`; a token picks `used` experts.
fn ran(model: &Model, used: usize) -> Vec<usize> {
    let layers = model.take_picks();
    let picked = |picks: &Vec<Picks>| picks.iter().map(|picks| picks.0 as usize).sum::<usize>();
    layers.iter().map(|picks| picked(picks) / used).collect()
}

/// The engine tells what each answer came to, in turn: the prompt's tokens, how many of them the
/// model held and how many it read, the tokens it went on from, and those the answer sampled.
#[test]
fn each_answer_is_told_with_what_it_came_to() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let fed = greedy(&model, &first, TokenCount(1));
    let second = [first.clone(), fed, (7..10).map(TokenId).collect()].concat();
    let (opening, _events) = asking(first, 2);
    let (turn, _more) = asking(second, 1);
    let (sender, queue) = sync_channel(2);
    sender.send(opening).unwrap();
    sender.send(turn).unwrap();
    drop(sender);

    let mut told = Vec::new();
    serve(
        queue,
        &mut model,
        &TOKENIZER,
        CONTEXT,
        None,
        None,
        |answered, _| {
            let Measured {
                prompt,
                kept,
                read,
                decode,
                finish,
                ..
            } = answered.into();
            let tokens = [read, decode].map(|stretch| stretch.map(|stretch| stretch.tokens.0));
            let sampled = finish.map(|(_, sampled)| sampled.0);
            told.push((prompt.0, kept.0, tokens, sampled));
        },
    );
    // The first answer feeds the first of its two tokens; the second prompt goes on after it.
    let expected = [
        (5, 0, [Some(5), Some(1)], Some(2)),
        (9, 6, [Some(3), None], Some(1)),
    ];
    assert_eq!(told, expected);
}

/// A prompt that goes on after what the model has read, another prompt and its answer, is read
/// from there on, answered as in a new sequence, and told how many of its tokens were kept.
#[test]
fn a_prompt_that_extends_the_conversation_is_read_from_its_end() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let added: Vec<TokenId> = (7..10).map(TokenId).collect();
    // An answer's last token is sampled and never fed.
    let fed = greedy(&model, &first, TokenCount(1));
    let second = [first.clone(), fed.clone(), added.clone()].concat();
    let expected = alone(&mut model, second.clone(), 1);

    let (opening, _events) = asking(first.clone(), 2);
    let (turn, events) = asking(second, 1);
    served(&mut model, vec![opening, turn]);
    // The model held the first prompt and the token its answer fed.
    let kept = TokenCount(6);
    assert_eq!(apart(sent(events)), (expected, Some(kept)));
    // Each prompt is read in one pass; the first answer feeds a token alone.
    let read = first.len() + added.len() + SINGLE.0 as usize;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
}

/// The same prompt again reads nothing, after an answer that fed a token or none, gets the
/// answer it got first, and is told that all its tokens were kept.
#[test]
fn the_same_prompt_again_reads_nothing() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let prompt = || (2..7).map(TokenId).collect::<Vec<_>>();
    let once = alone(&mut model, prompt(), 1);
    let (jobs, answers): (Vec<Job>, Vec<_>) = [
        asking(prompt(), 2),
        asking(prompt(), 1),
        asking(prompt(), 2),
    ]
    .into_iter()
    .unzip();
    served(&mut model, jobs);
    let answers: Vec<Vec<Event>> = answers.into_iter().map(sent).collect();
    let whole = Some(TokenCount(5));
    assert_eq!(apart(answers[1].clone()), (once, whole));
    assert_eq!(apart(answers[2].clone()), (answers[0].clone(), whole));
    assert!(
        matches!(answers[0].last(), Some(Event::Finish { prompt, kept, completion, .. })
            if (*prompt, *kept, *completion) == (TokenCount(5), TokenCount(0), TokenCount(2))),
        "{:?}",
        answers[0]
    );
    // The first job reads the prompt; it and the last feed a token of their answers.
    let read = prompt().len() + 2 * SINGLE.0 as usize;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
}

/// A prompt that parts from the conversation in its last message is read from the end of the
/// prompt before it, answered as in a new sequence, and told that the tokens up to there were kept.
#[test]
fn a_prompt_with_another_last_message_is_read_from_the_prompt_before() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let fed = greedy(&model, &first, TokenCount(1));
    let message = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
    let (asked, edit) = (message(7..10), message(10..12));
    let turn = |message: &[TokenId]| [&first[..], &fed[..], message].concat();
    let expected = alone(&mut model, turn(&edit), 1);

    let (opening, _events) = asking(first.clone(), 2);
    let (before, _events) = asking(turn(&asked), 1);
    let (after, events) = asking(turn(&edit), 1);
    served(&mut model, vec![opening, before, after]);
    let kept = TokenCount(5);
    assert_eq!(apart(sent(events)), (expected, Some(kept)));
    // The edited prompt is read from the first one's end: the fed token and its message.
    let read = first.len() + asked.len() + fed.len() + edit.len() + SINGLE.0 as usize;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
}

/// The tokens of the ids `raw`.
fn ids(raw: &[u32]) -> Vec<TokenId> {
    raw.iter().copied().map(TokenId).collect()
}

/// Three prompts of a conversation, each ending in a trailer the next goes on without. Token 2
/// begins a message, a trailer and an answer, and token 1 ends an answer.
fn trailed() -> [Vec<TokenId>; 3] {
    let first = [2, 10, 2, 20, 2];
    let second = [2, 10, 2, 30, 1, 2, 12, 2, 21, 2];
    let third = [2, 10, 2, 30, 1, 2, 12, 2, 31, 1, 2, 13, 2, 22, 2];
    [ids(&first), ids(&second), ids(&third)]
}

/// How much of what its sequence read a prompt starts with.
#[derive(Clone, Copy, Debug)]
enum Kept {
    /// The prompt before.
    Prompt,
    /// All of it, the fed answer too.
    All,
    /// So many of its first tokens, at most all.
    Start(usize),
}

/// A prompt that starts with what its `Kept` says and goes on with the first tokens; its answer
/// feeds the second.
type Step = (Kept, Vec<TokenId>, Vec<TokenId>);

/// The bits of `logits`.
fn bits(logits: &[f32]) -> Vec<u32> {
    logits.iter().copied().map(f32::to_bits).collect()
}

/// How many tokens of a prompt its sequence held, and where its read marked a trailer's start.
type Read = (usize, Option<Position>);

/// Has one conversation of `model` read the prompts of `steps` in turn, its answers decoded with
/// the drafts of `drafter`, and gives how each was read: from a start of the prompt its sequence
/// held, on to a new sequence's logits.
fn follows(
    model: &Model,
    drafter: Option<&Drafter>,
    steps: &[Step],
) -> Result<Vec<Read>, TestCaseError> {
    let drafts =
        drafter.map(|drafter| (drafter, Drafting::new(drafter, Verify::Fixed(3), CONTEXT)));
    let mut conversation = Conversation::new(model, drafts);
    let (mut before, mut reads) = (0, Vec::new());
    for (kept, tail, answer) in steps {
        let read = &conversation.read;
        let keep = match *kept {
            Kept::Prompt => before,
            Kept::All => read.len(),
            Kept::Start(count) => count.min(read.len()),
        };
        let prompt = [&read[..keep], tail].concat();
        if prompt.is_empty() {
            continue;
        }
        let (held, marks) = conversation.resume(&prompt, model, &TOKENIZER);
        let held = held.0 as usize;
        prop_assert_eq!(&conversation.read[..], &prompt[..held]);
        let logits = conversation.feed(&prompt[held..], model, marks);
        let fresh = model.forward(&prompt, &mut model.sequence());
        prop_assert_eq!(bits(&logits), bits(&fresh), "{:?} from {}", prompt, held);
        prop_assert!(conversation.marked.len() <= ENDS);
        for token in answer {
            conversation.feed(slice::from_ref(token), model, marks);
        }
        conversation.settle(model, DraftCounts::default());
        before = prompt.len();
        reads.push((held, marks.trailer));
    }
    Ok(reads)
}

/// Prompts read in one pass each, from the tokens their sequences held.
fn whole(helds: &[usize]) -> Vec<Read> {
    helds.iter().map(|&held| (held, None)).collect()
}

/// Whatever prompts follow one another in a conversation, each is answered as in a new sequence:
/// a kept sequence, its marks and their logits change no logits, nor do answers decoded with
/// drafts. A prompt that parts from the conversation is read from the latest mark it shares, and
/// one that ends at a mark reads nothing. Only a conversation whose prompts hold a trailer has
/// them marked in front of it.
#[test]
fn a_kept_conversation_reads_each_prompt_as_a_new_sequence_would() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let model = host(&tiny);
    let config = tiny.config();
    let drafter = Drafter::load(
        draft.gguf(),
        &config,
        model.vocab(),
        Readers::default(),
        None,
    );
    let drafter = drafter.unwrap();
    for drafter in [None, Some(&drafter)] {
        follows_each(&model, drafter);
    }
    let kept = prop_oneof![
        Just(Kept::Prompt),
        Just(Kept::All),
        (0..12_usize).prop_map(Kept::Start)
    ];
    // Few token values, an answer's end and a control token among them, so prompts share starts
    // and hold trailers by chance too.
    let some = |most| vec((1..5_u32).prop_map(TokenId), 0..most);
    let steps = vec((kept, some(4), some(3)), 2..5);
    proptest!(ProptestConfig::with_cases(3), |(steps in steps, drafted: bool)| {
        follows(&model, drafted.then_some(&drafter), &steps)?;
    });
}

/// The prompts of `a_kept_conversation_reads_each_prompt_as_a_new_sequence_would`, read by a
/// conversation of `model` whose answers `drafter` drafts.
fn follows_each(model: &Model, drafter: Option<&Drafter>) {
    let follows = |steps: &[Step]| follows(model, drafter, steps);
    let tokens = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
    let none = Vec::new;
    // Each prompt goes on without the trailer before; then the third again, and the third with
    // another last message, read from in front of the second's trailer.
    let [first, second, third] = trailed();
    let trailers = [
        (Kept::Start(0), first, ids(&[30])),
        (Kept::Start(0), second, ids(&[31])),
        (Kept::Start(0), third, none()),
        (Kept::Start(15), none(), none()),
        (Kept::Start(11), ids(&[14, 2, 23, 2]), none()),
    ];
    let marked = |at| Some(Position(at));
    let reads = [
        (0, None),
        (0, marked(7)),
        (7, marked(12)),
        (15, marked(12)),
        (7, None),
    ];
    assert_eq!(follows(&trailers).unwrap(), reads);
    // The prompt again after an answer of three tokens, two prompts that go on, one that parts in
    // the last message, and the first again.
    let parting = [
        (Kept::All, tokens(2..4), tokens(4..7)),
        (Kept::Start(2), none(), none()),
        (Kept::All, tokens(7..8), none()),
        (Kept::All, tokens(8..10), tokens(10..11)),
        (Kept::Start(4), tokens(20..21), none()),
        (Kept::Start(2), none(), none()),
    ];
    assert_eq!(follows(&parting).unwrap(), whole(&[0, 2, 2, 3, 3, 2]));
    // A fourth mark takes the first one's place: the third prompt again, then the first.
    let many = [
        (Kept::All, tokens(2..3), none()),
        (Kept::All, tokens(3..4), none()),
        (Kept::All, tokens(4..5), none()),
        (Kept::All, tokens(5..6), none()),
        (Kept::Start(3), none(), none()),
        (Kept::Start(1), none(), none()),
    ];
    assert_eq!(follows(&many).unwrap(), whole(&[0, 1, 2, 3, 3, 0]));
}

/// A prompt that ends at a mark whose logits are gone has a token left to read.
#[test]
fn a_prompt_that_ends_at_a_mark_without_its_logits_is_read_from_before_it() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
    let mut conversation = Conversation::new(&model, None);
    let (_, marks) = conversation.resume(&prompt, &model, &TOKENIZER);
    let first = conversation.feed(&prompt, &model, marks);
    conversation.marked.clear();
    let (held, marks) = conversation.resume(&prompt, &model, &TOKENIZER);
    let held = held.0 as usize;
    assert!(held < prompt.len(), "{held}");
    let again = conversation.feed(&prompt[held..], &model, marks);
    assert_eq!(bits(&again), bits(&first));
}

/// An answer's draft counts are those its decoding added to the conversation's: the counts of two
/// answers in turn, each of which read drafts, add up to the conversation's, field by field.
#[test]
fn an_answers_draft_counts_are_those_its_decoding_added() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let model = host(&tiny);
    let config = tiny.config();
    let drafter = Drafter::load(
        draft.gguf(),
        &config,
        model.vocab(),
        Readers::default(),
        None,
    );
    let drafter = drafter.unwrap();
    let drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)));
    let tokens = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
    // Each turn's message goes on after the conversation, the answer before it included.
    let turns = [
        (tokens(3..6), tokens(6..9)),
        (tokens(9..11), tokens(11..14)),
    ];
    let [first, second] = turns.map(|(message, answer)| {
        let prompt = [&conversation.read[..], &message[..]].concat();
        let (held, marks) = conversation.resume(&prompt, &model, &TOKENIZER);
        let before = conversation.counts();
        conversation.feed(&prompt[held.0 as usize..], &model, marks);
        for token in &answer {
            conversation.feed(slice::from_ref(token), &model, marks);
        }
        conversation.settle(&model, before)
    });
    assert!(
        first.read > 0 && second.read > 0,
        "drafts read in each answer: {first:?} {second:?}"
    );
    let sum = DraftCounts {
        steps: first.steps + second.steps,
        read: first.read + second.read,
        drafted: first.drafted + second.drafted,
        kept: first.kept + second.kept,
    };
    assert_eq!(sum, conversation.counts());
}

/// A prompt that parts within the prompt before it shows whether the conversation's prompts hold
/// a trailer, and one that goes on after it that they hold none; the same prompt again shows
/// nothing.
#[test]
fn where_a_prompt_parts_shows_whether_prompts_hold_a_trailer() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let [first, second, _] = trailed();
    let read = [&first[..], &ids(&[30])].concat();
    let shown = |known: Option<Trailer>, prompt: &[TokenId]| {
        let mut conversation = Conversation::new(&model, None);
        conversation.read.clone_from(&read);
        conversation.marked.push((Position(5), Vec::new()));
        conversation.trailer = known;
        let shared = (read.iter().zip(prompt))
            .take_while(|(read, token)| read == token)
            .count();
        conversation.notice(shared, prompt, &TOKENIZER);
        conversation.trailer
    };
    let (found, other) = (Some(Trailer(1)), Some(Trailer(2)));
    assert_eq!(shown(None, &second), found);
    assert_eq!(shown(other, &second), found);
    assert_eq!(shown(other, &first), other);
    assert_eq!(shown(None, &first), None);
    let after = |start: &[TokenId], turn: &[u32]| [start, &ids(turn)].concat();
    assert_eq!(shown(found, &after(&read, &[1, 2, 12, 2])), None);
    assert_eq!(shown(found, &after(&first, &[31, 1, 2, 12, 2])), None);
    assert_eq!(shown(found, &ids(&[2, 11, 2, 20, 2])), None);
}

/// The token that begins a user's message.
const USER: TokenId = TokenId(738);
/// The token that begins an answer.
const ASSISTANT: TokenId = TokenId(739);
/// A control token, for the one that begins a message of a role the test vocabulary lacks.
const SYSTEM: TokenId = TokenId(2);
/// `</think>`, a token matched whole in text, which follows the one that begins an answer.
const ANSWERING: TokenId = TokenId(741);

/// How a client adds a trailer to a prompt.
#[derive(Clone, Copy, Debug)]
enum Form {
    /// As a message of its own after the last one.
    After,
    /// At the end of the last message.
    Joined,
    /// As a message of its own in front of the last one.
    InFront,
    /// It adds none.
    Absent,
}

/// A turn's message, the trailer of the prompt that ends with it, and its answer.
type Turn = (Vec<TokenId>, Vec<TokenId>, Vec<TokenId>);

/// The prompt that ends with the last of `turns`, its trailer added in `form`, and where the
/// trailer starts in it: at the control token of its own, or the one of the message it joins.
fn prompted(turns: &[Turn], form: Form) -> (Vec<TokenId>, usize) {
    let (last, before) = turns.split_last().unwrap();
    let mut prompt = vec![TOKENIZER.bos()];
    for (message, _, answer) in before {
        prompt.push(USER);
        prompt.extend(message);
        prompt.extend([ASSISTANT, ANSWERING]);
        prompt.extend(answer);
        prompt.push(TOKENIZER.eos());
    }
    let (message, trailer, _) = last;
    let mut start = prompt.len();
    match form {
        Form::After => {
            prompt.push(USER);
            prompt.extend(message);
            start = prompt.len();
            prompt.push(SYSTEM);
            prompt.extend(trailer);
        }
        Form::Joined => {
            prompt.push(USER);
            prompt.extend(message);
            prompt.extend(trailer);
        }
        Form::InFront => {
            prompt.push(SYSTEM);
            prompt.extend(trailer);
            prompt.push(USER);
            prompt.extend(message);
        }
        Form::Absent => {
            prompt.push(USER);
            prompt.extend(message);
        }
    }
    prompt.extend([ASSISTANT, ANSWERING]);
    (prompt, start)
}

/// The trailer `prompt` went on without, of the tokens `before` it.
fn taken(before: &[TokenId], prompt: &[TokenId]) -> Option<Trailer> {
    let shared = (before.iter().zip(prompt))
        .take_while(|(before, token)| before == token)
        .count();
    Trailer::taken(before, shared, prompt, &TOKENIZER)
}

/// A few turns of a few tokens of text each.
fn turns() -> impl Strategy<Value = Vec<Turn>> {
    let text = || vec((3..9_u32).prop_map(TokenId), 1..4);
    vec((text(), text(), text()), 2..5)
}

fn form() -> impl Strategy<Value = Form> {
    prop_oneof![Just(Form::After), Just(Form::Joined), Just(Form::InFront)]
}

proptest! {
    /// However a client adds a trailer, the prompt that goes on without it shows where the
    /// trailers of the conversation's prompts start: a mark there is among the tokens the next
    /// prompt shares.
    #[test]
    fn a_trailer_is_found_where_it_starts(turns in turns(), form in form()) {
        let (before, _) = prompted(&turns[..turns.len() - 1], form);
        let (prompt, start) = prompted(&turns, form);
        let found = taken(&before, &prompt).and_then(|found| found.start(&prompt, &TOKENIZER));
        prop_assert_eq!(found, Some(start), "{:?} then {:?}", before, prompt);
    }

    /// A prompt that changes the last turn goes on by no turn, and one that changes a turn before
    /// it parts from more than a trailer: neither shows one.
    #[test]
    fn a_changed_turn_shows_no_trailer(
        turns in turns(),
        changed in any::<prop::sample::Index>(),
        form in form(),
    ) {
        let (before, _) = prompted(&turns, form);
        let mut other = turns.clone();
        other[changed.index(turns.len())].0[0] = TokenId(9);
        let (prompt, _) = prompted(&other, form);
        prop_assert_eq!(taken(&before, &prompt), None, "{:?} then {:?}", before, prompt);
    }
}

/// The same prompt again, and a prompt that goes on after all of the one before it, part from no
/// trailer.
#[test]
fn a_prompt_that_keeps_the_prompt_before_shows_no_trailer() {
    let turn = |message: u32| (ids(&[message]), ids(&[7]), ids(&[8]));
    let (before, _) = prompted(&[turn(3)], Form::After);
    assert_eq!(taken(&before, &before), None);
    let after = [
        &before[..],
        &[TokenId(8), TOKENIZER.eos(), USER, TokenId(4)],
    ]
    .concat();
    assert_eq!(taken(&before, &after), None);
}

/// A prompt that ends with other control tokens than the tail it went on without holds no such
/// trailer: one without a message of the trailer's role, and another conversation, of more
/// turns, that parts within the first message of a prompt of one turn.
#[test]
fn a_prompt_that_ends_unlike_the_tail_it_went_on_without_shows_no_trailer() {
    let turn = |message: u32| (ids(&[message]), ids(&[7]), ids(&[8]));
    let turns = [turn(3), turn(4)];
    for form in [Form::After, Form::InFront] {
        let (before, _) = prompted(&turns[..1], form);
        let (prompt, _) = prompted(&turns, Form::Absent);
        assert_eq!(taken(&before, &prompt), None, "{form:?}");
    }
    let (bos, eos) = (TOKENIZER.bos(), TOKENIZER.eos());
    let text = TokenId;
    let before = [bos, SYSTEM, text(3), USER, text(4), ASSISTANT, ANSWERING];
    let mut prompt = vec![bos, SYSTEM, text(5), USER, text(4), ASSISTANT, ANSWERING];
    prompt.extend([text(6), eos, USER, text(7), ASSISTANT, ANSWERING]);
    assert_eq!(taken(&before, &prompt), None);
}

/// A profile of layers of `experts` experts with the counts `picks`.
fn profile(picks: &[u32], experts: usize) -> Profile {
    let bytes: Vec<u8> = picks.iter().flat_map(|picks| picks.to_le_bytes()).collect();
    Profile::from_bytes(&bytes, experts).unwrap()
}

/// A learned profile starts from its file and places the experts; without a file the shipped
/// profile places them, and its counts within `START` start the learned one.
#[test]
fn a_learned_profile_starts_from_its_file_or_else_the_shipped_profile() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("learned.bin");
    let (learned, placing) = Learned::open(&path, None, 2).unwrap();
    assert_eq!((learned.profile, placing), (profile(&[], 2), None));

    let shipped = profile(&[3 * START.0, START.0, 5, 7], 2);
    let (learned, placing) = Learned::open(&path, Some(shipped.clone()), 2).unwrap();
    let start = profile(&[3 * START.0 / 4, START.0 / 4, 5, 7], 2);
    assert_eq!((learned.profile, placing), (start, Some(shipped.clone())));

    let found = profile(&[1, 2], 2);
    found.write(&path).unwrap();
    let (learned, placing) = Learned::open(&path, Some(shipped), 2).unwrap();
    assert_eq!((learned.profile, placing), (found.clone(), Some(found)));
}

#[test]
fn a_learned_profiles_file_of_part_of_a_layer_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("learned.bin");
    fs::write(&path, [0; 7]).unwrap();
    let opened = Learned::open(&path, None, 2);
    assert!(matches!(opened, Err(LearnedError::Profile(_))));
}

/// A job whose answer has up to six tokens, and the receiver of its events.
fn job() -> (Job, UnboundedReceiver<Event>) {
    asking((2..7).map(TokenId).collect(), 6)
}

/// The learned profile's file holds each answer's picks once its job is answered, alone or from
/// the queue.
#[test]
fn each_answers_picks_are_in_the_learned_profiles_file() {
    let tiny = Reference::open("tiny.gguf");
    let (config, context) = (tiny.config(), TokenCount(64));
    let experts = config.moe.experts;
    let mut model =
        Model::load(tiny.gguf(), config, &[], Readers::default(), context, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("learned.bin");
    let (mut learned, _) = Learned::open(&path, None, experts).unwrap();
    let (unlearned, _events) = job();
    let mut fresh = Conversation::new(&model, None);
    answer(unlearned, &mut model, &mut fresh, &TOKENIZER, context, None);
    let picks = model.take_picks();
    assert!(picks.iter().flatten().any(|picks| *picks != Picks(0)));
    let mut learnt = profile(&[], experts);
    let mut answered = || {
        for (layer, picks) in picks.iter().enumerate() {
            learnt.add(layer, picks);
        }
        let written = Profile::from_bytes(&fs::read(&path).unwrap(), experts).unwrap();
        assert_eq!(written, learnt);
    };
    let (alone, _events) = job();
    let mut fresh = Conversation::new(&model, None);
    let learning = Some(&mut learned);
    answer(alone, &mut model, &mut fresh, &TOKENIZER, context, learning);
    answered();
    let (jobs, queue) = sync_channel(1);
    let (queued, _events) = job();
    jobs.send(queued).unwrap();
    drop(jobs);
    serve(
        queue,
        &mut model,
        &TOKENIZER,
        context,
        Some(learned),
        None,
        |_, _| {},
    );
    answered();
}

/// The model a watcher is given has the answer's picks in its shares since the load, also once
/// the learned profile took them.
#[test]
fn a_watcher_is_given_the_model_with_the_answers_picks() {
    let tiny = Reference::open("tiny.gguf");
    let (config, context) = (tiny.config(), TokenCount(64));
    let (layers, experts) = (config.layers.len(), config.moe.experts);
    let mut model =
        Model::load(tiny.gguf(), config, &[], Readers::default(), context, None).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let (learned, _) = Learned::open(&dir.path().join("learned.bin"), None, experts).unwrap();
    assert_eq!(model.picked(), vec![vec![0.0; experts]; layers]);
    let (jobs, queue) = sync_channel(1);
    let (queued, _events) = job();
    jobs.send(queued).unwrap();
    drop(jobs);
    let mut seen = Vec::new();
    serve(
        queue,
        &mut model,
        &TOKENIZER,
        context,
        Some(learned),
        None,
        |_, model| seen.push(model.picked()),
    );
    let [picked] = &seen[..] else {
        panic!("one answer, told once: {seen:?}");
    };
    assert_eq!(picked.len(), layers);
    for (layer, shares) in picked.iter().enumerate() {
        let all: f64 = shares.iter().sum();
        assert!((all - 1.0).abs() < 1e-9, "layer {layer} shares {all}");
    }
}
