use super::{Conversation, ENDS, Event, Job, Learned, LearnedError, Reply, START, answer, serve};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::moe::{Picks, SINGLE};
use crate::deepseek41::profile::Profile;
use crate::replay::greedy;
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
    serve(queue, model, &TOKENIZER, CONTEXT, None);
}

/// The events of a job that asks for up to `most` tokens after `prompt`, answered in a
/// conversation of its own; the picks it counted are taken.
fn alone(model: &mut Model, prompt: Vec<TokenId>, most: u32) -> Vec<Event> {
    let (job, events) = asking(prompt, most);
    let mut fresh = Conversation::new(model);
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

/// A prompt that goes on after what the model has read, another prompt and its answer, is read
/// from there on, and answered as in a new sequence.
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
    assert_eq!(sent(events), expected);
    // Each prompt is read in one pass; the first answer feeds a token alone.
    let read = first.len() + added.len() + SINGLE.0 as usize;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
}

/// The same prompt again reads nothing, after an answer that fed a token or none, and gets the
/// answer it got first.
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
    assert_eq!(answers[1], once);
    assert_eq!(answers[2], answers[0]);
    assert!(
        matches!(answers[0].last(), Some(Event::Finish { prompt, completion, .. })
            if *prompt == TokenCount(5) && *completion == TokenCount(2)),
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
/// prompt before it, and answered as in a new sequence.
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
    assert_eq!(sent(events), expected);
    // The edited prompt is read from the first one's end: the fed token and its message.
    let read = first.len() + asked.len() + fed.len() + edit.len() + SINGLE.0 as usize;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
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

/// Has one conversation of `model` read the prompts of `steps` in turn and gives how many tokens
/// of each its sequence held: a start of the prompt, read on to a new sequence's logits.
fn follows(model: &Model, steps: &[Step]) -> Result<Vec<usize>, TestCaseError> {
    let mut conversation = Conversation::new(model);
    let (mut before, mut helds) = (0, Vec::new());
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
        let held = conversation.resume(&prompt, model).0 as usize;
        prop_assert_eq!(&conversation.read[..], &prompt[..held]);
        let end = Position(u32::try_from(prompt.len()).unwrap());
        let logits = conversation.feed(&prompt[held..], model, end);
        let fresh = model.forward(&prompt, &mut model.sequence());
        prop_assert_eq!(bits(&logits), bits(&fresh), "{:?} from {}", prompt, held);
        prop_assert!(conversation.marked.len() <= ENDS);
        for token in answer {
            conversation.feed(slice::from_ref(token), model, end);
        }
        before = prompt.len();
        helds.push(held);
    }
    Ok(helds)
}

/// Whatever prompts follow one another in a conversation, each is answered as in a new sequence:
/// a kept sequence, its marks and their logits change no logits. A prompt that parts from the
/// conversation is read from the latest mark it shares, and one that ends at a mark reads nothing.
#[test]
fn a_kept_conversation_reads_each_prompt_as_a_new_sequence_would() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let tokens = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
    let none = Vec::new;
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
    assert_eq!(follows(&model, &parting).unwrap(), [0, 2, 2, 3, 3, 2]);
    // A fourth mark takes the first one's place: the third prompt again, then the first.
    let many = [
        (Kept::All, tokens(2..3), none()),
        (Kept::All, tokens(3..4), none()),
        (Kept::All, tokens(4..5), none()),
        (Kept::All, tokens(5..6), none()),
        (Kept::Start(3), none(), none()),
        (Kept::Start(1), none(), none()),
    ];
    assert_eq!(follows(&model, &many).unwrap(), [0, 1, 2, 3, 3, 0]);
    let kept = prop_oneof![
        Just(Kept::Prompt),
        Just(Kept::All),
        (0..12_usize).prop_map(Kept::Start)
    ];
    // Few token values, so prompts share starts by chance too.
    let some = |most| vec((2..6_u32).prop_map(TokenId), 0..most);
    proptest!(ProptestConfig::with_cases(3), |(steps in vec((kept, some(4), some(3)), 2..5))| {
        follows(&model, &steps)?;
    });
}

/// A prompt that ends at a mark whose logits are gone has a token left to read.
#[test]
fn a_prompt_that_ends_at_a_mark_without_its_logits_is_read_from_before_it() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
    let end = Position(5);
    let mut conversation = Conversation::new(&model);
    let first = conversation.feed(&prompt, &model, end);
    conversation.marked.clear();
    let held = conversation.resume(&prompt, &model).0 as usize;
    assert!(held < prompt.len(), "{held}");
    let again = conversation.feed(&prompt[held..], &model, end);
    assert_eq!(bits(&again), bits(&first));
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
    let mut fresh = Conversation::new(&model);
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
    let mut fresh = Conversation::new(&model);
    let learning = Some(&mut learned);
    answer(alone, &mut model, &mut fresh, &TOKENIZER, context, learning);
    answered();
    let (jobs, queue) = sync_channel(1);
    let (queued, _events) = job();
    jobs.send(queued).unwrap();
    drop(jobs);
    serve(queue, &mut model, &TOKENIZER, context, Some(learned));
    answered();
}
