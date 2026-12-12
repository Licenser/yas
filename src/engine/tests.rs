use super::{Event, Job, Learned, LearnedError, Reply, START, answer, serve};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::deepseek41::moe::Picks;
use crate::deepseek41::profile::Profile;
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

/// Jobs are answered in turn, each in a sequence of its own: the same job twice gets the same
/// answer, which a sequence carried over from the first would change.
#[test]
fn each_job_is_answered_in_a_sequence_of_its_own() {
    let tiny = Reference::open("tiny.gguf");
    let pass = TokenCount(64);
    let model = Model::load(
        tiny.gguf(),
        tiny.config(),
        &[],
        Readers::default(),
        pass,
        None,
    );
    let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
    let request = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "max_completion_tokens": 6,
    });
    let (jobs, queue) = sync_channel(2);
    let answers = [(); 2].map(|()| {
        let (reply, events) = unbounded_channel();
        let request = serde_json::from_value(request.clone()).unwrap();
        let prompt = prompt.clone();
        let reply = Reply(reply);
        jobs.send(Job {
            request,
            prompt,
            reply,
        })
        .unwrap();
        events
    });
    drop(jobs);
    serve(queue, &mut model.unwrap(), &TOKENIZER, TokenCount(64), None);
    let [first, second] = answers.map(sent);
    assert_eq!(first, second);
    assert!(
        matches!(first.last(), Some(Event::Finish { prompt, completion, .. })
            if *prompt == TokenCount(5) && completion.0 > 1),
        "{first:?}"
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
    let request = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "max_completion_tokens": 6,
    });
    let (reply, events) = unbounded_channel();
    let job = Job {
        request: serde_json::from_value(request).unwrap(),
        prompt: (2..7).map(TokenId).collect(),
        reply: Reply(reply),
    };
    (job, events)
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
    answer(unlearned, &mut model, &TOKENIZER, context, None);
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
    answer(alone, &mut model, &TOKENIZER, context, Some(&mut learned));
    answered();
    let (jobs, queue) = sync_channel(1);
    let (queued, _events) = job();
    jobs.send(queued).unwrap();
    drop(jobs);
    serve(queue, &mut model, &TOKENIZER, context, Some(learned));
    answered();
}
