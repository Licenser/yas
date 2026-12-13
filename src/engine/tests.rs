use super::{Conversation, Event, Job, Learned, LearnedError, Reply, START, answer, serve};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::moe::{Picks, SINGLE};
use crate::deepseek41::profile::Profile;
use crate::replay::greedy;
use crate::tokenizer::fixture::TOKENIZER;
use crate::tokens::{TokenCount, TokenId};
use crate::weights::plan::Readers;
use serde_json::json;
use std::fs;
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
    let (alone, expected) = asking(second.clone(), 1);
    let mut fresh = Conversation::new(&model);
    answer(alone, &mut model, &mut fresh, &TOKENIZER, CONTEXT, None);
    let _ = model.take_picks();

    let (opening, _events) = asking(first.clone(), 2);
    let (turn, events) = asking(second, 1);
    served(&mut model, vec![opening, turn]);
    assert_eq!(sent(events), sent(expected));
    let read = first.len() + fed.len() * SINGLE.0 as usize + added.len();
    let used = tiny.config().moe.used;
    for (layer, picks) in model.take_picks().iter().enumerate() {
        let picked: usize = picks.iter().map(|picks| picks.0 as usize).sum();
        assert_eq!(picked, read * used, "layer {layer}");
    }
}

/// A prompt that does not go on after what the model has read, being a start of it, the same or
/// another, is answered in a new sequence: it gets the answer it got first.
#[test]
fn a_prompt_that_parts_from_the_conversation_is_answered_in_a_new_sequence() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let prompt = || (2..7).map(TokenId).collect();
    let other = (3..6).map(TokenId).collect();
    let (jobs, answers): (Vec<Job>, Vec<_>) = [
        asking(prompt(), 2),
        asking(prompt(), 1),
        asking(prompt(), 2),
        asking(other, 1),
        asking(prompt(), 2),
    ]
    .into_iter()
    .unzip();
    served(&mut model, jobs);
    let answers: Vec<Vec<Event>> = answers.into_iter().map(sent).collect();
    assert_eq!(answers[2], answers[0]);
    assert_eq!(answers[4], answers[0]);
    assert!(
        matches!(answers[0].last(), Some(Event::Finish { prompt, completion, .. })
            if *prompt == TokenCount(5) && *completion == TokenCount(2)),
        "{:?}",
        answers[0]
    );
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
