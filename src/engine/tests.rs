use super::{Event, Job, Reply, serve};
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model;
use crate::tokenizer::fixture::TOKENIZER;
use crate::tokens::{TokenCount, TokenId};
use crate::weights::plan::Readers;
use serde_json::json;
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
    serve(queue, &model.unwrap(), &TOKENIZER, TokenCount(64), None);
    let [first, second] = answers.map(sent);
    assert_eq!(first, second);
    assert!(
        matches!(first.last(), Some(Event::Finish { prompt, completion, .. })
            if *prompt == TokenCount(5) && completion.0 > 1),
        "{first:?}"
    );
}
