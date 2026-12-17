use super::ahead::Copying;
use super::between::{Work, next};
use super::learned::START;
use super::queue::queue;
use super::rest::{Tested, room};
use super::{
    Conversation, Desk, ENDS, Event, Holding, Idle, Job, Learned, LearnedError, Offer, Queue,
    Reply, Rest, SPACING, Slots, Spacing, Teller, Trailer, answer, chosen, leaving, position,
    serve,
};
use crate::calls::CallLog;
use crate::chat::ChatTemplate;
use crate::deepseek41::fixture::Reference;
use crate::deepseek41::model::Model as DeepSeek;
use crate::deepseek41::model::draft::{
    Breaker, DraftCounts, Drafter, Drafting, Due, Trial, Verify,
};
use crate::experts::profile::Profile;
use crate::experts::{DECODED, Picks};
use crate::gguf;
use crate::gpu::Bytes;
use crate::model::Model;
use crate::openai::Timings;
use crate::payoff::Phase;
use crate::prompt::form::Form;
use crate::replay::greedy;
use crate::stats::{Board, Heat};
use crate::tokenizer::Tokenizer;
use crate::tokenizer::fixture::{TOKENIZER, metadata, tokenizer};
use crate::tokens::{Position, TokenCount, TokenId};
use crate::weights::plan::Readers;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::num::NonZeroUsize;
use std::sync::mpsc::TrySendError;
use std::sync::{Arc, LazyLock};
use std::time::Duration;
use std::{fs, slice, thread};
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};

/// Every event sent so far, the finish without its timings, which differ from run to run.
fn sent(mut events: UnboundedReceiver<Event>) -> Vec<Event> {
    let mut sent = Vec::new();
    while let Ok(mut event) = events.try_recv() {
        if let Event::Finish { timings, .. } = &mut event {
            *timings = Timings::default();
        }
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

/// What the engine holds for the tiny model's jobs, `slots` conversations at once.
fn holding(slots: usize) -> Holding {
    holding_saved(slots, Bytes(0))
}

/// [`holding`], with up to `saved` of host memory for conversations that leave the GPU.
fn holding_saved(slots: usize, saved: Bytes) -> Holding {
    Holding {
        context: CONTEXT,
        slots: Slots(NonZeroUsize::new(slots).unwrap()),
        saved,
    }
}

/// The model of `tiny` on the host.
fn host(tiny: &Reference) -> Model<'_> {
    let (gguf, config) = (tiny.gguf(), tiny.config());
    let model = DeepSeek::load(gguf, config, &[], Readers::default(), CONTEXT, None).unwrap();
    Model::DeepSeek(Box::new(model))
}

/// The [`DeepSeek`] model that `model` holds.
fn deepseek<'m, 'a>(model: &'m Model<'a>) -> &'m DeepSeek<'a> {
    let Model::DeepSeek(model) = model else {
        panic!("a DeepSeek model");
    };
    model
}

/// The form of a model whose turns open with token 2 and end with token 1, those of answers with
/// the text of `role` after token 2.
fn turns_as(role: &str) -> Arc<Form> {
    let turns = "{% for m in messages %}{{ '<｜▁pad▁｜>' + m.content + eos_token }}{% endfor %}";
    let answer = format!("m.role == 'assistant' and '{role}' or ''");
    let turns = turns.replace("m.content", &format!("({answer}) + m.content"));
    let template = ChatTemplate::new(turns, "", "<｜end▁of▁sentence｜>").unwrap();
    Arc::new(Form::of(&template, Arc::new(tokenizer())))
}

/// A form whose answers open as every other turn does.
static FORM: LazyLock<Arc<Form>> = LazyLock::new(|| turns_as(""));

/// The token after the one that opens a turn in an answer's of [`ROLES`].
const ANSWERER: TokenId = TokenId(3);

/// A form whose turns all open and end alike, as Qwen4's do: only [`ANSWERER`] tells an answer's.
static ROLES: LazyLock<Arc<Form>> = LazyLock::new(|| {
    let role = TOKENIZER.bytes(ANSWERER).unwrap();
    turns_as(str::from_utf8(role).unwrap())
});

/// A job that asks for up to `most` tokens after `prompt`, and the receiver of its events.
fn asking(prompt: Vec<TokenId>, most: u32) -> (Job, UnboundedReceiver<Event>) {
    asking_for(prompt, most, &json!({}))
}

/// [`asking`], with the fields of `extra` in the request.
fn asking_for(prompt: Vec<TokenId>, most: u32, extra: &Value) -> (Job, UnboundedReceiver<Event>) {
    let mut request = json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "temperature": 0,
        "max_completion_tokens": most,
    });
    let extra = extra.as_object().unwrap().clone();
    request.as_object_mut().unwrap().extend(extra);
    let (reply, events) = unbounded_channel();
    let job = Job {
        request: serde_json::from_value(request).unwrap(),
        text: String::new(),
        prompt,
        users: Vec::new(),
        form: Arc::clone(&FORM),
        reply: Reply(reply),
    };
    (job, events)
}

/// Penalties that keep the tiny model from most tokens it has read.
static PENALTIES: LazyLock<Value> = LazyLock::new(
    || json!({"presence_penalty": 2, "frequency_penalty": 2, "repetition_penalty": 3}),
);

/// The queue of an engine whose clients have sent `jobs` and gone.
fn queued(jobs: Vec<Job>) -> Queue<Job> {
    let (entry, queue) = queue(jobs.len());
    for job in jobs {
        entry.offer(job).unwrap();
    }
    queue
}

/// What tells `board`, of no GPUs.
fn telling(board: &Arc<Board>) -> Teller<'static> {
    Teller::new(Arc::clone(board), &[])
}

/// What tells a board nobody reads.
fn untold() -> Teller<'static> {
    telling(&Arc::default())
}

/// The latest answers `board` counted, as the page reads them, oldest first.
fn recent(board: &Board) -> Vec<Value> {
    let mut stats = serde_json::to_value(board.stats()).unwrap();
    serde_json::from_value(stats["recent"].take()).unwrap()
}

/// Has the engine answer `jobs` in turn from one queue.
fn served(model: &mut Model, jobs: Vec<Job>) {
    let queue = queued(jobs);
    serve(
        queue,
        model,
        &TOKENIZER,
        holding(1),
        None,
        None,
        None,
        None,
        untold(),
    );
}

/// The events of a job that asks for up to `most` tokens after `prompt`, answered in a
/// conversation of its own; the picks it counted are taken.
fn alone(model: &mut Model, prompt: Vec<TokenId>, most: u32) -> Vec<Event> {
    let (job, events) = asking(prompt, most);
    let mut fresh = Conversation::new(model, None, None);
    answer(
        job,
        model,
        &mut fresh,
        &mut Idle::default(),
        &TOKENIZER,
        CONTEXT,
        None,
    );
    let _ = model.take_picks();
    sent(events)
}

/// How many tokens each layer of `model` ran since its picks were last taken, in passes of a few
/// tokens, whose picks count as `DECODED`; a token picks `used` experts.
fn ran(model: &Model, used: usize) -> Vec<usize> {
    let layers = model.take_picks();
    let picked = |picks: &Vec<Picks>| picks.iter().map(|picks| picks.0 as usize).sum::<usize>();
    let each = used * DECODED.0 as usize;
    layers.iter().map(|picks| picked(picks) / each).collect()
}

/// The engine tells what each answer came to, in turn: the prompt's tokens, how many of them the
/// model held and how many it read, the tokens it went on from, and those the answer sampled.
#[test]
fn each_answer_is_told_with_what_it_came_to() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let fed = greedy(deepseek(&model), &first, TokenCount(1));
    let second = [first.clone(), fed, (7..10).map(TokenId).collect()].concat();
    let (opening, _events) = asking(first, 2);
    let (turn, _more) = asking(second, 1);
    let queue = queued(vec![opening, turn]);

    let board = Arc::default();
    serve(
        queue,
        &mut model,
        &TOKENIZER,
        holding(1),
        None,
        None,
        None,
        None,
        telling(&board),
    );
    // The first answer feeds the first of its two tokens; the second prompt goes on after it.
    let told: Vec<_> = (recent(&board).iter())
        .map(|answer| {
            ["prompt", "kept", "read", "decoded", "answer"]
                .map(|count| answer[count].as_u64().unwrap())
        })
        .collect();
    assert_eq!(told, [[5, 0, 5, 1, 2], [9, 6, 3, 0, 1]]);
}

/// The call log gets a line for each answer, in turn: the prompt's text, how many of its tokens the
/// model held, and the answer as the model holds it, every token it sampled but the last.
#[test]
fn each_answer_is_logged_with_what_the_model_holds() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let fed = greedy(deepseek(&model), &first, TokenCount(1));
    let second = [first.clone(), fed.clone(), (7..10).map(TokenId).collect()].concat();
    let (mut opening, _events) = asking(first, 2);
    let (mut turn, _more) = asking(second, 1);
    opening.text = "the first prompt".into();
    turn.text = "the second prompt".into();
    let queue = queued(vec![opening, turn]);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("calls.jsonl");
    let log = CallLog::open(&path, Arc::new(tokenizer())).unwrap();

    serve(
        queue,
        &mut model,
        &TOKENIZER,
        holding(1),
        None,
        Some(log),
        None,
        None,
        untold(),
    );
    let lines: Vec<serde_json::Value> = (fs::read_to_string(&path).unwrap().lines())
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let held = |line: &serde_json::Value| line["answer_ids"].as_array().unwrap().len();
    let told = |line: &serde_json::Value| {
        (
            line["prompt"].clone(),
            line["kept"].clone(),
            held(line),
            line["finish"].clone(),
        )
    };
    assert_eq!(
        lines.iter().map(told).collect::<Vec<_>>(),
        [
            (json!("the first prompt"), json!(0), 1, json!("length")),
            (json!("the second prompt"), json!(6), 0, json!("length")),
        ]
    );
    assert_eq!(lines[0]["answer_ids"], json!([fed[0].0]));
    assert!(lines[0]["decode_ms"].is_number() && lines[1]["decode_ms"].is_null());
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
    let fed = greedy(deepseek(&model), &first, TokenCount(1));
    let second = [first.clone(), fed.clone(), added.clone()].concat();
    let expected = alone(&mut model, second.clone(), 1);

    let (opening, _events) = asking(first.clone(), 2);
    let (turn, events) = asking(second, 1);
    served(&mut model, vec![opening, turn]);
    // The model held the first prompt and the token its answer fed.
    let kept = TokenCount(6);
    assert_eq!(apart(sent(events)), (expected, Some(kept)));
    // Each prompt is read in one pass; the first answer feeds a token alone.
    let read = first.len() + added.len() + 1;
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
    let read = prompt().len() + 2;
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
    let fed = greedy(deepseek(&model), &first, TokenCount(1));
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
    let read = first.len() + asked.len() + fed.len() + edit.len() + 1;
    let config = tiny.config();
    assert_eq!(
        ran(&model, config.moe.used),
        vec![read; config.layers.len()]
    );
}

/// A request's penalties weigh a copy of the logits kept at its prompt's end: the same prompt
/// without them gets the answer it gets alone.
#[test]
fn penalties_leave_the_logits_kept_for_the_next_prompt() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let prompt = ids(&[2, 3, 4, 5, 6]);
    let once = alone(&mut model, prompt.clone(), 4);
    let (penalized, _events) = asking_for(prompt.clone(), 1, &PENALTIES);
    let (plain, events) = asking(prompt, 4);
    served(&mut model, vec![penalized, plain]);
    assert_eq!(apart(sent(events)), (once, Some(TokenCount(5))));
}

/// The tokens of the ids `raw`.
fn ids(raw: &[u32]) -> Vec<TokenId> {
    raw.iter().copied().map(TokenId).collect()
}

/// How many tokens of each of `prompts` the model held when the engine, keeping `slots`
/// conversations on the GPU, answered them in turn with up to two tokens each, decoded with the
/// drafts of `drafter`.
fn kept_in_slots(
    model: &mut Model,
    drafter: Option<&Drafter>,
    prompts: &[&[TokenId]],
    slots: usize,
) -> Vec<u32> {
    kept_in(model, drafter, prompts, holding(slots))
}

/// [`kept_in_slots`] for an engine that holds as `holding` says.
fn kept_in(
    model: &mut Model,
    drafter: Option<&Drafter>,
    prompts: &[&[TokenId]],
    holding: Holding,
) -> Vec<u32> {
    let (jobs, events): (Vec<Job>, Vec<_>) = (prompts.iter())
        .map(|prompt| asking(prompt.to_vec(), 2))
        .unzip();
    answered(model, jobs, drafter, holding);
    let kept = |events| apart(sent(events)).1.expect("a finished answer").0;
    events.into_iter().map(kept).collect()
}

/// Has the engine, holding as `holding` says, answer `jobs` in turn, decoded with the drafts of
/// `drafter`.
fn answered(model: &mut Model, jobs: Vec<Job>, drafter: Option<&Drafter>, holding: Holding) {
    let queue = queued(jobs);
    let drafts = drafter.map(|drafter| {
        (
            drafter,
            Drafting::new(drafter, Verify::Fixed(3), CONTEXT),
            None,
        )
    });
    serve(
        queue,
        model,
        &TOKENIZER,
        holding,
        None,
        None,
        drafts,
        None,
        untold(),
    );
}

/// Interleaved conversations each go on in their own while the GPU keeps enough of them: a prompt
/// goes to the conversation it goes on in, a new one takes a free slot, and with every slot taken
/// the least recently used conversation makes way; decoded with drafts or without.
#[test]
fn interleaved_conversations_each_go_on_in_their_own_slot() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let (a, b, c) = (
        ids(&[2, 3, 4, 5, 6]),
        ids(&[7, 8, 9, 10]),
        ids(&[11, 12, 13]),
    );
    // Each answer feeds the first of its two tokens.
    let next = |model: &Model, prompt: &[TokenId], added: &[u32]| {
        [
            prompt,
            &greedy(deepseek(model), prompt, TokenCount(1)),
            &ids(added),
        ]
        .concat()
    };
    let (a2, b2) = (next(&model, &a, &[14, 15]), next(&model, &b, &[16]));
    let turns = [&a[..], &b, &a2, &b2];
    let three = [&a[..], &b, &c, &b2, &a2];
    let mut kept = |drafter, prompts, slots| kept_in_slots(&mut model, drafter, prompts, slots);
    assert_eq!(kept(Some(&drafter), &turns[..], 2), [0, 0, 6, 5]);
    assert_eq!(kept(None, &turns, 1), [0, 0, 0, 0]);
    assert_eq!(kept(None, &three, 2), [0, 0, 0, 5, 0]);
}

/// A conversation that left the GPU for host memory goes on from there as if it had stayed, in
/// place of the least recently used one on the GPU, which takes its place in host memory; host
/// memory too small for a conversation keeps none. Decoded with drafts or without.
#[test]
fn a_conversation_that_left_the_gpu_goes_on_from_host_memory() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let (a, b, c) = (
        ids(&[2, 3, 4, 5, 6]),
        ids(&[7, 8, 9, 10]),
        ids(&[11, 12, 13]),
    );
    let next = |model: &Model, prompt: &[TokenId], added: &[u32]| {
        [
            prompt,
            &greedy(deepseek(model), prompt, TokenCount(1)),
            &ids(added),
        ]
        .concat()
    };
    let (a2, b2) = (next(&model, &a, &[14, 15]), next(&model, &b, &[16]));
    let turns = [&a[..], &b, &a2, &b2];
    let three = [&a[..], &b, &c, &b2, &a2];
    let roomy = |slots| holding_saved(slots, Bytes::mib(64));
    let small = holding_saved(1, Bytes(1));
    let mut kept = |drafter, prompts, holding| kept_in(&mut model, drafter, prompts, holding);
    assert_eq!(kept(None, &turns[..], roomy(1)), [0, 0, 6, 5]);
    assert_eq!(kept(Some(&drafter), &three, roomy(2)), [0, 0, 0, 5, 6]);
    assert_eq!(kept(None, &turns, small), [0, 0, 0, 0]);
}

/// Conversations that open alike, as prompts of one template do up to the first message, each go on
/// in their own, on the GPU or from host memory.
#[test]
fn conversations_that_open_alike_each_go_on_in_their_own() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let first = [
        ids(&[0, 2, 10, 11, 1, 2, 3]),
        ids(&[0, 2, 20, 21, 22, 1, 2, 3]),
    ];
    let second = first.each_ref().map(|prompt| {
        let fed = greedy(deepseek(&model), prompt, TokenCount(1));
        [&prompt[..], &fed, &ids(&[1, 2, 12, 1, 2, 3])].concat()
    });
    let held = first.each_ref().map(|prompt| prompt.len() + 1);
    for holding in [holding(2), holding_saved(1, Bytes::mib(64))] {
        let (jobs, events): (Vec<Job>, Vec<_>) = (first.iter().map(|prompt| (prompt, at(&[1]))))
            .chain((second.iter().zip(held)).map(|(prompt, held)| {
                let turn = u32::try_from(held + 1).unwrap();
                (prompt, at(&[1, turn]))
            }))
            .map(|(prompt, users)| {
                let (job, events) = asking(prompt.clone(), 2);
                (Job { users, ..job }, events)
            })
            .unzip();
        answered(&mut model, jobs, None, holding);
        let kept = events.into_iter().map(|events| apart(sent(events)).1);
        let kept: Vec<usize> = kept.map(|kept| kept.unwrap().0 as usize).collect();
        assert_eq!(kept, [0, 0, held[0], held[1]], "{holding:?}");
    }
}

/// The prompt of turn `turn` of a conversation whose prompts hold a trailer longer than the rest,
/// its text changed each turn, in front of the last message or after it; where the prompt's user
/// turns start, and where its trailer does. Token 2 begins a message, a trailer and an answer.
fn long_trailed(turn: u32, in_front: bool) -> (Vec<TokenId>, Vec<Position>, u32) {
    let (mut prompt, mut users) = (ids(&[0, 2, 5, 6]), Vec::new());
    for past in 0..turn {
        users.push(position(prompt.len()));
        prompt.extend(ids(&[2, 10 + past, 2, 30 + past, 1]));
    }
    let message = ids(&[2, 10 + turn]);
    let trailer = [&ids(&[2, 20 + turn])[..], &[TokenId(50); 40]].concat();
    let start = if in_front {
        let start = position(prompt.len());
        prompt.extend(trailer);
        users.push(position(prompt.len()));
        prompt.extend(message);
        start
    } else {
        users.push(position(prompt.len()));
        prompt.extend(message);
        let start = position(prompt.len());
        prompt.extend(trailer);
        start
    };
    prompt.push(TokenId(2));
    (prompt, users, start.0)
}

/// A prompt goes on in the conversation whose trailer it went on without, however little of that
/// conversation it keeps: the second prompt shows the trailer, and each later one keeps all in
/// front of the trailer of the one before.
#[test]
fn prompts_with_a_long_trailer_go_on_in_their_conversation() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    for in_front in [true, false] {
        for holding in [holding(4), holding_saved(1, Bytes::mib(64))] {
            let prompts = [0, 1, 2, 3].map(|turn| long_trailed(turn, in_front));
            let (second, third) = (prompts[1].2, prompts[2].2);
            let (jobs, events): (Vec<Job>, Vec<_>) = (prompts.into_iter())
                .map(|(prompt, users, _)| {
                    let (job, events) = asking(prompt, 2);
                    (Job { users, ..job }, events)
                })
                .unzip();
            answered(&mut model, jobs, None, holding);
            let kept = events.into_iter().map(|events| apart(sent(events)).1);
            let kept: Vec<u32> = kept.map(|kept| kept.unwrap().0).collect();
            assert_eq!(kept, [0, 0, second, third], "in front: {in_front}");
        }
    }
}

/// A prompt goes on in a conversation where it starts with the prompt before, or parts from it in
/// the last of several user turns or at its trailer; in a first one, conversations that share their
/// instructions part too. One that takes the place of a conversation it does not go on in has that one saved.
#[test]
fn a_conversation_is_saved_where_a_prompt_does_not_go_on_in_it() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let start = [0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3];
    let later = [&start[..], &[40, 1, 2, 12, 13, 1, 2, 3]].concat();
    let (one, two) = ((&start[..], at(&[6])), (&later[..], at(&[6, 14])));
    let other = [0, 5, 6, 7, 8, 9, 2, 30, 31, 1, 2, 3];
    let edited = [&later[..15], &[14, 1, 2, 3]].concat();
    let first = [0, 5, 6, 2, 20, 50, 50, 2, 10, 2];
    let second = [0, 5, 6, 2, 10, 2, 30, 1, 2, 21, 50, 50, 2, 11, 2];
    let third = [&second[..8], &[2, 11, 2, 31, 1, 2, 22, 50, 50, 2, 12, 2]].concat();
    let (trailed, again) = ((&first[..], at(&[7])), (&second[..], at(&[3, 12])));
    let slot = Slots(NonZeroUsize::MIN);
    for ((read, users), prompt, saved) in [
        (&one, &start[..], 0),
        (&one, &later, 0),
        (&one, &other, 1),
        (&two, &edited, 0),
        (&two, &other, 1),
        (&trailed, &second, 1),
        (&again, &third, 0),
    ] {
        let mut conversation = Conversation::new(&model, None, None);
        conversation.spacing = CLOSE;
        let (_, marks) = conversation.resume(&ids(read), users, &model, &FORM);
        conversation.feed(&ids(read), Phase::Answer, &model, &marks);
        conversation.feed(&ids(&[40]), Phase::Answer, &model, &marks);
        let mut idle = Idle::new(Bytes::mib(64));
        idle.put(conversation, &model);
        let taken = idle.take(&ids(prompt), &model, slot, &FORM);
        assert!(taken.is_some(), "the one slot");
        assert_eq!(idle.host.len(), saved, "{prompt:?} after {read:?}");
    }
}

/// A conversation of `model` that has read `tokens` with marks at `users`.
fn having_read(model: &Model, tokens: &[u32], users: &[u32]) -> Conversation<'static, 'static> {
    let mut conversation = Conversation::new(model, None, None);
    conversation.spacing = CLOSE;
    let (_, marks) = conversation.resume(&ids(tokens), &at(users), model, &FORM);
    conversation.feed(&ids(tokens), Phase::Answer, model, &marks);
    conversation
}

/// Whatever part of a conversation was copied between answers when a prompt has it leave, it leaves
/// whole: put back it has its marks and reads on as if it had stayed.
#[test]
fn a_conversation_copied_in_part_leaves_whole() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let read = [0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3];
    let mut stayed = having_read(&model, &read, &[6]).sequence;
    let marks = model.marks(&stayed);
    assert_eq!(marks.len(), 2, "marks to copy");
    let expected = model.forward(&ids(&[40]), &mut stayed);
    for slices in 0.. {
        let mut idle = Idle::new(Bytes::mib(64));
        idle.put(having_read(&model, &read, &[6]), &model);
        let model = &mut model;
        let mut desk = Desk { model, idle };
        let copied = (0..slices).all(|_| Copying.slice(&mut desk));
        let Desk { model, mut idle } = desk;
        idle.leave(model, 1);
        let [(saved, _)] = &idle.host[..] else {
            panic!("one conversation saved");
        };
        let mut sequence = model.restore(&saved.sequence).unwrap();
        assert_eq!(model.marks(&sequence), marks);
        assert_eq!(model.forward(&ids(&[40]), &mut sequence), expected);
        if !copied {
            assert_eq!(slices, 1 + marks.len() + 1, "one slice too many");
            break;
        }
    }
}

/// The copy of a conversation that a prompt goes on in is out of date: it is dropped between
/// answers, and the conversation is copied anew after the answer.
#[test]
fn a_copy_is_made_anew_once_its_conversation_has_read_on() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let read = [0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3];
    let mut idle = Idle::new(Bytes::mib(64));
    idle.put(having_read(&model, &read, &[6]), &model);
    let mut desk = Desk {
        model: &mut model,
        idle,
    };
    while Copying.slice(&mut desk) {}
    let copied = desk.idle.taken();
    assert!(copied > Bytes(0));

    let on = [&read[..], &[40, 1, 2, 12]].concat();
    let slot = Slots(NonZeroUsize::MIN);
    let taken = desk.idle.take(&ids(&on), desk.model, slot, &FORM);
    let conversation = taken.unwrap();
    assert!(desk.idle.host.is_empty(), "the prompt goes on in it");
    assert_eq!(
        desk.idle.taken(),
        copied,
        "nothing is dropped on the prompt's time"
    );
    assert!(Copying.slice(&mut desk));
    assert_eq!(desk.idle.taken(), Bytes(0));
    assert!(!Copying.slice(&mut desk));

    desk.idle.put(conversation, desk.model);
    while Copying.slice(&mut desk) {}
    assert_eq!(desk.idle.taken(), copied);
}

/// Copies made ahead take only room that saved conversations leave, and make room for one that a
/// prompt has leave the GPU before a saved one does.
#[test]
fn copies_made_ahead_take_no_saved_conversations_room() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let read = |first: u32| having_read(&model, &[0, first, 6, 7, 8, 9, 2, 10], &[6]);
    let [one, two, three] = [20, 21, 22].map(read);
    let firsts = |idle: &Idle| -> Vec<u32> {
        (idle.host.iter())
            .map(|(saved, _)| saved.read[1].0)
            .collect()
    };
    let mut desk = Desk {
        model: &mut model,
        idle: Idle::new(Bytes::mib(64)),
    };
    desk.idle.put(one, desk.model);
    desk.idle.leave(desk.model, 1);
    let each = desk.idle.taken().0;
    desk.idle.room = Bytes(2 * each + each / 2);

    desk.idle.put(two, desk.model);
    while Copying.slice(&mut desk) {}
    let both = desk.idle.taken();
    assert!(both > Bytes(each), "the second is copied");
    desk.idle.put(three, desk.model);
    while Copying.slice(&mut desk) {}
    assert_eq!(desk.idle.taken(), both, "no room for the third");

    let three = desk.idle.gpu.pop().unwrap();
    desk.idle
        .shelve(desk.model, &three.conversation, three.ahead);
    assert_eq!(firsts(&desk.idle), [20, 22]);
    assert_eq!(desk.idle.taken(), Bytes(2 * each));
    desk.idle.leave(desk.model, 1);
    assert_eq!(firsts(&desk.idle), [22, 21]);
}

/// What a kept conversation offers a prompt that shows no trailer: it keeps `keeps` of its tokens,
/// holds `holds`, and the prompt goes on in it where `continues`.
fn offer(keeps: usize, holds: usize, continues: bool) -> Offer {
    Offer {
        keeps,
        holds,
        trailed: false,
        continues,
    }
}

/// A prompt goes to the conversation it goes on in: the one that keeps the most of those it keeps
/// at least half of, continues or shows the trailer of; else to a free slot; else to the one that keeps the most, or the
/// least recently used.
#[test]
fn a_prompt_goes_to_the_conversation_it_goes_on_in() {
    let half = [offer(3, 10, false), offer(6, 10, false), offer(5, 8, false)];
    assert_eq!(chosen(&half, 4), Some(1));
    let continued = [offer(2, 10, false), offer(0, 10, true)];
    assert_eq!(chosen(&continued, 4), Some(1));
    assert_eq!(chosen(&[offer(4, 10, false)], 2), None);
    let trailed = Offer {
        trailed: true,
        ..offer(0, 10, false)
    };
    assert_eq!(chosen(&[trailed, offer(4, 10, false)], 4), Some(0));
    let full = [offer(0, 10, false), offer(4, 10, false)];
    assert_eq!(chosen(&full, 2), Some(1));
    assert_eq!(
        chosen(&[offer(0, 10, false), offer(0, 3, false)], 2),
        Some(0)
    );
    let even = [offer(6, 10, false), offer(6, 10, false)];
    assert_eq!(chosen(&even, 2), Some(1));
}

/// Offers of kept conversations, least recently used first: each keeps at most what it holds.
fn offers() -> impl Strategy<Value = Vec<Offer>> {
    let one = (0..20_usize, 0..=20_usize, any::<bool>(), any::<bool>()).prop_map(
        |(holds, keeps, trailed, continues)| Offer {
            trailed,
            ..offer(keeps.min(holds), holds, continues)
        },
    );
    vec(one, 0..6)
}

proptest! {
    /// A prompt goes to a kept conversation, or to a new one only in a free slot, so the GPU holds
    /// at most `slots` conversations; with one slot it goes to the one conversation there is.
    #[test]
    fn a_new_conversation_takes_only_a_free_slot(offers in offers(), slots in 1..5_usize) {
        match chosen(&offers, slots) {
            Some(index) => prop_assert!(index < offers.len()),
            None => prop_assert!(offers.len() < slots),
        }
        if slots == 1 && !offers.is_empty() {
            prop_assert_eq!(chosen(&offers[..1], 1), Some(0));
        }
    }

    /// The least recently used conversations leave the GPU, as few as bring what the others hold
    /// within the room.
    #[test]
    fn the_least_recently_used_leave_until_the_others_fit(
        held in vec(0..100_usize, 0..6),
        room in 0..300_usize,
    ) {
        let held: Vec<Bytes> = held.into_iter().map(Bytes).collect();
        let leave = leaving(&held, Bytes(room));
        let others = |from: usize| held[from..].iter().map(|bytes| bytes.0).sum::<usize>();
        prop_assert!(others(leave) <= room);
        prop_assert!(leave == 0 || others(leave - 1) > room);
    }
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
    follows_marking(model, drafter, steps, SPACING, |_| Vec::new())
}

/// [`follows`] where the user turns of each prompt start where `users` says, and the conversation
/// marks in front of them as `spacing` says.
fn follows_marking(
    model: &Model,
    drafter: Option<&Drafter>,
    steps: &[Step],
    spacing: Spacing,
    users: impl Fn(&[TokenId]) -> Vec<Position>,
) -> Result<Vec<Read>, TestCaseError> {
    let drafts =
        drafter.map(|drafter| (drafter, Drafting::new(drafter, Verify::Fixed(3), CONTEXT)));
    let mut conversation = Conversation::new(model, drafts, None);
    conversation.spacing = spacing;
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
        let offered = conversation.offer(&prompt, &model.marks(&conversation.sequence), &FORM);
        let (held, marks) = conversation.resume(&prompt, &users(&prompt), model, &FORM);
        let held = held.0 as usize;
        prop_assert_eq!(
            offered.keeps,
            held,
            "the tokens a conversation offers to keep"
        );
        prop_assert_eq!(&conversation.read[..], &prompt[..held]);
        let logits = conversation.feed(&prompt[held..], Phase::Answer, model, &marks);
        let fresh = model.forward(&prompt, &mut model.sequence());
        prop_assert_eq!(bits(&logits), bits(&fresh), "{:?} from {}", prompt, held);
        prop_assert!(conversation.marked.len() <= ENDS);
        for token in answer {
            conversation.feed(slice::from_ref(token), Phase::Answer, model, &marks);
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
        deepseek(&model).vocab(),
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
    // User turns that open at every token 2, marked in front of when a few tokens apart.
    let opened = |prompt: &[TokenId]| -> Vec<Position> {
        (0..)
            .zip(prompt)
            .filter(|&(_, &token)| token == TokenId(2))
            .map(|(at, _)| Position(at))
            .collect()
    };
    let near = Spacing {
        front: 1,
        rest: 1,
        apart: 2,
    };
    let steps = vec((kept, some(6), some(3)), 2..5);
    proptest!(ProptestConfig::with_cases(4), |(steps in steps, drafted: bool, turns: bool)| {
        let drafter = drafted.then_some(&drafter);
        if turns {
            follows_marking(&model, drafter, &steps, near, opened)?;
        } else {
            follows(&model, drafter, &steps)?;
        }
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

/// Marks in front of user turns as close together as the tiny model's prompts need.
const CLOSE: Spacing = Spacing {
    front: 2,
    rest: 2,
    apart: 100,
};

/// A prompt, where its user turns start, and the answer fed after it.
type Asked = (Vec<TokenId>, Vec<Position>, Vec<TokenId>);

/// Has one conversation of `model` in the form [`ROLES`], marking in front of user turns as
/// `spacing` says, read each prompt of `asked` and feed its answer, and gives how many tokens of each its sequence held; each
/// prompt is answered as in a new sequence.
fn held(model: &Model, spacing: Spacing, asked: &[Asked]) -> Vec<usize> {
    let mut conversation = Conversation::new(model, None, None);
    conversation.spacing = spacing;
    let mut helds = Vec::new();
    for (prompt, users, answer) in asked {
        let (held, marks) = conversation.resume(prompt, users, model, &ROLES);
        let held = held.0 as usize;
        assert_eq!(&conversation.read[..], &prompt[..held]);
        let logits = conversation.feed(&prompt[held..], Phase::Answer, model, &marks);
        let fresh = model.forward(prompt, &mut model.sequence());
        assert_eq!(bits(&logits), bits(&fresh), "{prompt:?} from {held}");
        for token in answer {
            conversation.feed(slice::from_ref(token), Phase::Answer, model, &marks);
        }
        helds.push(held);
    }
    helds
}

/// The positions `raw`.
fn at(raw: &[u32]) -> Vec<Position> {
    raw.iter().copied().map(Position).collect()
}

/// Three prompts of a client that ends each with a block of instructions in a user turn of its own,
/// its last word changed each time, with where their user turns start and the answers fed after
/// the first two, in the form [`ROLES`].
fn instructed() -> [Asked; 3] {
    let first = [0, 2, 10, 11, 1, 2, 20, 21, 1, 2, 30, 31, 32, 33, 1, 2, 3];
    let mut second = vec![0, 2, 10, 11, 1, 2, 20, 21, 1, 2, 3, 40, 41, 1];
    second.extend([2, 22, 23, 1, 2, 30, 31, 32, 34, 1, 2, 3]);
    let mut third = second[..18].to_vec();
    third.extend([2, 3, 42, 1, 2, 24, 1, 2, 30, 31, 32, 35, 1, 2, 3]);
    [
        (ids(&first), at(&[5, 9]), ids(&[40, 41, 1])),
        (ids(&second), at(&[5, 14, 18]), ids(&[42, 1])),
        (ids(&third), at(&[5, 14, 22, 25]), Vec::new()),
    ]
}

/// A client that ends each prompt with a block of instructions in a user turn of its own, its text
/// changing a little each time, has the next prompt read from in front of the block; where the
/// block is short, from the prompt after the one that showed it replaced. A prompt that edits the
/// last message of the one before is read from in front of the message, where the message is short
/// and an edit has shown it replaced.
#[test]
fn a_prompt_is_read_from_in_front_of_the_user_turn_it_replaces() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let long = Spacing { rest: 100, ..CLOSE };
    assert_eq!(held(&model, CLOSE, &instructed()), [0, 9, 18]);
    assert_eq!(held(&model, long, &instructed()), [0, 0, 18]);
    let first = [0, 2, 10, 11, 1, 2, 20, 21, 1, 2, 3];
    let asked = [40, 41, 1, 2, 22, 23, 1, 2, 3];
    let edited = [40, 41, 1, 2, 25, 26, 27, 1, 2, 3];
    let after = |tail: &[u32]| ids(&[&first[..], tail].concat());
    let asked = [
        (ids(&first), at(&[5]), ids(&[40, 41, 1])),
        (after(&asked), at(&[5, 14]), ids(&[42, 1])),
        (after(&edited), at(&[5, 14]), Vec::new()),
    ];
    assert_eq!(held(&model, long, &asked), [0, 14, 14]);
    let edits = [24, 25, 26].map(|word| {
        let turn = [40, 41, 1, 2, 22, word, 1, 2, 3];
        (after(&turn), at(&[5, 14]), Vec::new())
    });
    assert_eq!(held(&model, long, &edits), [0, 0, 14]);
}

/// A read marks in front of the last user turn it reads, where the turn leaves `rest` tokens or the
/// conversation's prompts replace it, or where the read starts when the turn is closer than
/// `front`; and in front of earlier turns `apart` from the read's start, from each other and from
/// the last, the latest that `spare` allows.
#[test]
fn a_read_marks_in_front_of_its_last_user_turn_and_of_earlier_ones_apart() {
    let spacing = Spacing {
        front: 4,
        rest: 6,
        apart: 10,
    };
    let users = at(&[2, 5, 15, 22, 30]);
    assert_eq!(spacing.marks(&users, 0, 40, false, 3), at(&[15, 30]));
    assert_eq!(spacing.marks(&users, 0, 40, false, 0), at(&[30]));
    assert_eq!(spacing.marks(&users, 16, 40, false, 3), at(&[30]));
    assert_eq!(spacing.marks(&users, 30, 40, false, 3), at(&[30]));
    assert_eq!(spacing.marks(&at(&[2, 12]), 10, 30, false, 3), at(&[10]));
    assert_eq!(spacing.marks(&at(&[2]), 0, 30, false, 3), at(&[]));
    assert_eq!(spacing.marks(&at(&[20]), 0, 25, false, 3), at(&[]));
    assert_eq!(spacing.marks(&at(&[20]), 0, 25, true, 3), at(&[20]));
    assert_eq!(spacing.marks(&at(&[5]), 10, 25, true, 3), at(&[]));
    assert_eq!(spacing.marks(&[], 4, 25, true, 3), at(&[]));
}

proptest! {
    /// A read's marks in front of user turns lie in what it reads, in order, each at a turn's start
    /// or where the read starts; they are at most `spare` and one, and `apart` apart but for the
    /// last.
    #[test]
    fn a_reads_marks_lie_at_turns_in_what_it_reads(
        starts in vec(0..200_u32, 0..12),
        read in 0..200_usize,
        rest in 0..50_usize,
        replaces in any::<bool>(),
        spare in 0..4_usize,
    ) {
        let spacing = Spacing { front: 8, rest: 20, apart: 30 };
        let mut users = at(&starts);
        users.sort_unstable();
        users.dedup();
        let end = 200 + rest;
        let marks = spacing.marks(&users, read, end, replaces, spare);
        let read_at = Position(u32::try_from(read).unwrap());
        prop_assert!(marks.iter().all(|at| *at >= read_at && at.0 as usize <= end));
        prop_assert!(marks.windows(2).all(|pair| pair[0] < pair[1]));
        prop_assert!(marks.iter().all(|at| users.contains(at) || *at == read_at));
        prop_assert!(marks.len() <= spare + 1);
        let spaced = &marks[..marks.len().saturating_sub(1)];
        prop_assert!(spaced.windows(2).all(|pair| pair[1].0 - pair[0].0 >= 30));
    }
}

/// A prompt that ends at a mark whose logits are gone has a token left to read.
#[test]
fn a_prompt_that_ends_at_a_mark_without_its_logits_is_read_from_before_it() {
    let tiny = Reference::open("tiny.gguf");
    let model = host(&tiny);
    let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
    let mut conversation = Conversation::new(&model, None, None);
    let (_, marks) = conversation.resume(&prompt, &[], &model, &FORM);
    let first = conversation.feed(&prompt, Phase::Answer, &model, &marks);
    conversation.marked.clear();
    let (held, marks) = conversation.resume(&prompt, &[], &model, &FORM);
    let held = held.0 as usize;
    assert!(held < prompt.len(), "{held}");
    let again = conversation.feed(&prompt[held..], Phase::Answer, &model, &marks);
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
        deepseek(&model).vocab(),
        Readers::default(),
        None,
    );
    let drafter = drafter.unwrap();
    let drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    let tokens = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
    // Each turn's message goes on after the conversation, the answer before it included.
    let turns = [
        (tokens(3..6), tokens(6..9)),
        (tokens(9..11), tokens(11..14)),
    ];
    let [first, second] = turns.map(|(message, answer)| {
        let prompt = [&conversation.read[..], &message[..]].concat();
        let (held, marks) = conversation.resume(&prompt, &[], &model, &FORM);
        let before = conversation.counts();
        conversation.feed(&prompt[held.0 as usize..], Phase::Answer, &model, &marks);
        for token in &answer {
            conversation.feed(slice::from_ref(token), Phase::Answer, &model, &marks);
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

/// Each pick of a penalized answer sees the picks in front of it, those of its own step too: with
/// drafts the answer is the one without them, and it is another than without penalties.
#[test]
fn a_penalized_answer_is_the_same_with_drafts() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let prompt = ids(&[2, 3, 4, 5, 6]);
    let mut answered = |drafts, extra: &Value| {
        let mut conversation = Conversation::new(&model, drafts, None);
        let (job, _events) = asking_for(prompt.clone(), 24, extra);
        answer(
            job,
            &mut model,
            &mut conversation,
            &mut Idle::default(),
            &TOKENIZER,
            CONTEXT,
            None,
        );
        (conversation.counts().read, conversation.read)
    };
    let (_, alone) = answered(None, &PENALTIES);
    let drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
    let (read, with_drafts) = answered(Some((&drafter, drafting)), &PENALTIES);
    assert!(read > 0, "drafts read");
    assert_eq!(with_drafts, alone);
    assert_ne!(answered(None, &json!({})).1, alone);
}

/// `<think>` in [`thinker`]'s vocabulary.
const BEGIN: TokenId = TokenId(6);
/// `</think>` in [`thinker`]'s vocabulary.
const END: TokenId = TokenId(40);

/// The fixture's tokenizer with `<think>` at [`BEGIN`] and `</think>` at [`END`], which the tiny
/// model's vocabulary holds.
fn thinker() -> Tokenizer {
    let metadata = metadata(|pairs| {
        for (key, value) in pairs {
            if let (
                "tokenizer.ggml.tokens" | "tokenizer.ggml.token_type",
                gguf::Value::Array(tokens),
            ) = (*key, value)
            {
                tokens.swap(BEGIN.0 as usize, THINKING.0 as usize);
                tokens.swap(END.0 as usize, ANSWERING.0 as usize);
            }
        }
    });
    Tokenizer::from_metadata(&metadata).unwrap()
}

/// The token a limit ends the reasoning with stands where the pick would: the drafts read past it
/// are dropped, and the answer is the one without drafts.
#[test]
fn a_limit_ends_the_reasoning_with_drafts_as_without() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let tokenizer = Arc::new(thinker());
    let template = ChatTemplate::new(String::new(), "", "").unwrap();
    let form = Arc::new(Form::of(&template, Arc::clone(&tokenizer)));
    let prompt = [&ids(&[2, 3, 4, 5])[..], &[BEGIN]].concat();
    let mut answered = |drafts, most: usize| {
        // The biases keep the model from ending its reasoning or its answer itself.
        let extra = json!({
            "chat_template_kwargs": {"enable_thinking": true},
            "reasoning_budget_tokens": most,
            "logit_bias": {"1": -100, "40": -100},
        });
        let mut conversation = Conversation::new(&model, drafts, None);
        let (job, _events) = asking_for(prompt.clone(), 16, &extra);
        let form = Arc::clone(&form);
        answer(
            Job { form, ..job },
            &mut model,
            &mut conversation,
            &mut Idle::default(),
            &tokenizer,
            CONTEXT,
            None,
        );
        (conversation.counts(), conversation.read)
    };
    for most in [1, 3] {
        let (_, alone) = answered(None, most);
        let ends = alone.iter().position(|&token| token == END);
        assert_eq!(ends, Some(prompt.len() + most), "{alone:?}");
        let drafting = Drafting::new(&drafter, Verify::Fixed(3), CONTEXT);
        let (counts, with_drafts) = answered(Some((&drafter, drafting)), most);
        assert!(counts.kept < counts.drafted, "drafts dropped: {counts:?}");
        assert_eq!(with_drafts, alone, "a limit of {most}");
    }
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
        let mut conversation = Conversation::new(&model, None, None);
        conversation.read.clone_from(&read);
        conversation.marked.push((Position(5), Vec::new()));
        conversation.trailer = known;
        let shared = (read.iter().zip(prompt))
            .take_while(|(read, token)| read == token)
            .count();
        conversation.notice(shared, prompt, &FORM);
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

/// The token that begins a user's message in DeepSeek-V4.1's layout.
const USER: TokenId = TokenId(738);
/// The token that begins an answer there.
const ASSISTANT: TokenId = TokenId(739);
/// The token that begins a message of a role the test vocabulary lacks there, and any turn in the
/// layout of [`ROLES`].
const OTHER: TokenId = TokenId(2);
/// `<think>`, a token matched whole in text.
const THINKING: TokenId = TokenId(740);
/// `</think>`, a token matched whole in text, which follows the one that begins an answer.
const ANSWERING: TokenId = TokenId(741);

/// How a model's prompts lay out their turns.
#[derive(Debug)]
struct Layout {
    form: Arc<Form>,
    /// What opens a user's turn, one of another role, and an answer's.
    user: Vec<TokenId>,
    other: Vec<TokenId>,
    answer: Vec<TokenId>,
    /// What ends a turn that is no answer.
    end: Vec<TokenId>,
}

/// DeepSeek-V4.1's layout, where a token of its own opens each turn and only answers have an end,
/// and Qwen4's, where every turn opens and ends alike.
static LAYOUTS: LazyLock<[Layout; 2]> = LazyLock::new(|| {
    let deepseek = include_str!("../chat/testdata/deepseek-v4.1.jinja");
    let template = ChatTemplate::new(deepseek.into(), "", "<｜end▁of▁sentence｜>").unwrap();
    [
        Layout {
            form: Arc::new(Form::of(&template, Arc::new(tokenizer()))),
            user: vec![USER],
            other: vec![OTHER],
            answer: vec![ASSISTANT, ANSWERING],
            end: Vec::new(),
        },
        Layout {
            form: Arc::clone(&ROLES),
            user: ids(&[2, 10]),
            other: ids(&[2, 11]),
            answer: vec![OTHER, ANSWERER, ANSWERING],
            end: vec![TOKENIZER.eos()],
        },
    ]
});

/// How a client adds a trailer to a prompt.
#[derive(Clone, Copy, Debug)]
enum Adding {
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

/// The prompt that ends with the last of `turns` in `layout`, its trailer added as `adding` says,
/// and where the trailer starts in it: at the control token of its own, or the one of the message
/// it joins.
fn prompted(turns: &[Turn], adding: Adding, layout: &Layout) -> (Vec<TokenId>, usize) {
    let (last, before) = turns.split_last().unwrap();
    let turn = |open: &[TokenId], parts: &[&Vec<TokenId>]| {
        let text = parts.iter().copied().flatten();
        let turn = open.iter().chain(text).chain(&layout.end);
        turn.copied().collect::<Vec<_>>()
    };
    let mut prompt = vec![TOKENIZER.bos().unwrap()];
    for (message, _, answer) in before {
        prompt.extend(turn(&layout.user, &[message]));
        prompt.extend(&layout.answer);
        prompt.extend(answer);
        prompt.push(TOKENIZER.eos());
    }
    let (message, trailer, _) = last;
    let mut start = prompt.len();
    match adding {
        Adding::After => {
            prompt.extend(turn(&layout.user, &[message]));
            start = prompt.len();
            prompt.extend(turn(&layout.other, &[trailer]));
        }
        Adding::Joined => prompt.extend(turn(&layout.user, &[message, trailer])),
        Adding::InFront => {
            prompt.extend(turn(&layout.other, &[trailer]));
            prompt.extend(turn(&layout.user, &[message]));
        }
        Adding::Absent => prompt.extend(turn(&layout.user, &[message])),
    }
    prompt.extend(&layout.answer);
    (prompt, start)
}

/// The trailer `prompt` went on without, of the tokens `before` it in `layout`.
fn taken(before: &[TokenId], prompt: &[TokenId], layout: &Layout) -> Option<Trailer> {
    let shared = (before.iter().zip(prompt))
        .take_while(|(before, token)| before == token)
        .count();
    Trailer::taken(before, shared, prompt, &layout.form)
}

/// A few turns of a few tokens of text each.
fn turns() -> impl Strategy<Value = Vec<Turn>> {
    let text = || vec((4..9_u32).prop_map(TokenId), 1..4);
    vec((text(), text(), text()), 2..5)
}

fn adding() -> impl Strategy<Value = Adding> {
    prop_oneof![
        Just(Adding::After),
        Just(Adding::Joined),
        Just(Adding::InFront)
    ]
}

fn layout() -> impl Strategy<Value = &'static Layout> {
    (0..LAYOUTS.len()).prop_map(|index| &LAYOUTS[index])
}

proptest! {
    /// However a client adds a trailer, the prompt that goes on without it shows where the
    /// trailers of the conversation's prompts start: a mark there is among the tokens the next
    /// prompt shares.
    #[test]
    fn a_trailer_is_found_where_it_starts(
        turns in turns(),
        adding in adding(),
        layout in layout(),
    ) {
        let (before, _) = prompted(&turns[..turns.len() - 1], adding, layout);
        let (prompt, start) = prompted(&turns, adding, layout);
        let found = taken(&before, &prompt, layout);
        let found = found.and_then(|found| found.start(&prompt, &layout.form));
        prop_assert_eq!(found, Some(start), "{:?} then {:?}", before, prompt);
    }

    /// A prompt that changes the last turn goes on by no turn, and one that changes a turn before
    /// it parts from more than a trailer: neither shows one.
    #[test]
    fn a_changed_turn_shows_no_trailer(
        turns in turns(),
        changed in any::<prop::sample::Index>(),
        adding in adding(),
        layout in layout(),
    ) {
        let (before, _) = prompted(&turns, adding, layout);
        let mut other = turns.clone();
        other[changed.index(turns.len())].0[0] = TokenId(9);
        let (prompt, _) = prompted(&other, adding, layout);
        prop_assert_eq!(taken(&before, &prompt, layout), None, "{:?} then {:?}", before, prompt);
    }
}

/// The end of a message may be other tokens where a trailer joined it, as a full stop in front of
/// its line breaks is.
#[test]
fn a_trailer_that_shares_a_token_with_its_message_is_found() {
    let turn = |message: &[u32], trailer: u32| (ids(message), ids(&[trailer]), ids(&[8]));
    for layout in &*LAYOUTS {
        // Token 6 stands for the full stop, token 7 for it with line breaks.
        let (before, _) = prompted(&[turn(&[4, 5, 7], 20)], Adding::Joined, layout);
        let turns = [turn(&[4, 5, 6], 20), turn(&[4, 7], 21)];
        let (prompt, start) = prompted(&turns, Adding::Joined, layout);
        let found = taken(&before, &prompt, layout);
        let found = found.and_then(|found| found.start(&prompt, &layout.form));
        assert_eq!(found, Some(start), "{layout:?}");
    }
}

/// The same prompt again, and a prompt that goes on after all of the one before it, part from no
/// trailer.
#[test]
fn a_prompt_that_keeps_the_prompt_before_shows_no_trailer() {
    let turn = |message: u32| (ids(&[message]), ids(&[7]), ids(&[8]));
    for layout in &*LAYOUTS {
        let (before, _) = prompted(&[turn(4)], Adding::After, layout);
        assert_eq!(taken(&before, &before, layout), None);
        let next = [&layout.user[..], &ids(&[5]), &layout.end].concat();
        let after = [&before[..], &[TokenId(8), TOKENIZER.eos()], &next].concat();
        assert_eq!(taken(&before, &after, layout), None);
    }
}

/// Another conversation, of more turns, that parts within the first message of a prompt of one
/// turn shows no trailer, nor does one that parts within the message in front of it.
#[test]
fn another_conversation_shows_no_trailer() {
    let turn = |message: &[u32], trailer: u32| (ids(message), ids(&[trailer]), ids(&[8]));
    for layout in &*LAYOUTS {
        let (before, _) = prompted(&[turn(&[4, 5, 6], 7)], Adding::Absent, layout);
        let turns = [turn(&[5, 5, 5, 5, 5, 5], 7), turn(&[6], 7)];
        let (prompt, _) = prompted(&turns, Adding::Absent, layout);
        assert_eq!(taken(&before, &prompt, layout), None, "{layout:?}");
        let (before, _) = prompted(&[turn(&[4], 20)], Adding::InFront, layout);
        let instructions = [&layout.other[..], &[TokenId(21); 6], &layout.end].concat();
        let bos = [TOKENIZER.bos().unwrap()];
        let prompt = [&bos[..], &instructions, &prompt[1..]].concat();
        assert_eq!(taken(&before, &prompt, layout), None, "{layout:?}");
    }
}

/// A prompt that ends with other control tokens than the tail it went on without holds no such
/// trailer, as one without a message of the trailer's role does where each role has its token.
#[test]
fn a_prompt_that_ends_unlike_the_tail_it_went_on_without_shows_no_trailer() {
    let turn = |message: u32| (ids(&[message]), ids(&[7]), ids(&[8]));
    let turns = [turn(4), turn(5)];
    let layout = &LAYOUTS[0];
    for adding in [Adding::After, Adding::InFront] {
        let (before, _) = prompted(&turns[..1], adding, layout);
        let (prompt, _) = prompted(&turns, Adding::Absent, layout);
        assert_eq!(taken(&before, &prompt, layout), None, "{adding:?}");
    }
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

/// Once serving ends, the learned profile's file holds the picks of all answers, also of one that a
/// waiting job followed at once.
#[test]
fn every_answers_picks_are_in_the_learned_profiles_file() {
    let tiny = Reference::open("tiny.gguf");
    let experts = tiny.config().moe.experts;
    let mut model = host(&tiny);
    let mut served = |count: usize, learned| {
        let (jobs, _events): (_, Vec<_>) = (0..count).map(|_| job()).unzip();
        let queue = queued(jobs);
        let holding = holding(1);
        serve(
            queue,
            &mut model,
            &TOKENIZER,
            holding,
            learned,
            None,
            None,
            None,
            untold(),
        );
        model.take_picks()
    };
    for count in [1, 2] {
        let picks = served(count, None);
        assert!(picks.iter().flatten().any(|picks| *picks != Picks(0)));
        let mut learnt = profile(&[], experts);
        for (layer, picks) in picks.iter().enumerate() {
            learnt.add(layer, picks);
        }
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("learned.bin");
        let (learned, _) = Learned::open(&path, None, experts).unwrap();
        let left = served(count, Some(learned));
        assert!(left.iter().flatten().all(|picks| *picks == Picks(0)));
        let written = Profile::from_bytes(&fs::read(&path).unwrap(), experts).unwrap();
        assert_eq!(written, learnt, "{count} answers");
    }
}

/// What `board` holds of the experts: how often it was told, each layer's count of them, and what
/// the layer's picks in the session sum to.
fn told(board: &Board) -> (u64, Vec<usize>, Vec<u64>) {
    let experts = serde_json::to_value(board.experts(Some(Heat::Session))).unwrap();
    let layers: Vec<&Vec<Value>> = (experts["layers"].as_array().unwrap().iter())
        .map(|rows| rows.as_array().unwrap())
        .collect();
    let counted = |rows: &&Vec<Value>| {
        let held = |row: &Value| row["experts"].as_array().unwrap().len();
        rows.iter().map(held).sum()
    };
    let shared = |rows: &&Vec<Value>| {
        rows.iter()
            .map(|row| row["share_ppm"].as_u64().unwrap())
            .sum()
    };
    (
        experts["version"].as_u64().unwrap(),
        layers.iter().map(counted).collect(),
        layers.iter().map(shared).collect(),
    )
}

/// The board is told of the experts after the load, and then only after an answer that followed a
/// look, with its picks, which the learned profile may have taken before. A job that comes while
/// they are collected drops what was, and they are told after its answer.
#[test]
fn the_experts_are_told_between_answers_while_somebody_looks() {
    let tiny = Reference::open("tiny.gguf");
    let config = tiny.config();
    let (layers, experts) = (config.layers.len(), config.moe.experts);
    let mut model = host(&tiny);
    let board = Arc::default();
    let mut teller = telling(&board);
    let mut desk = Desk {
        model: &mut model,
        idle: Idle::default(),
    };
    while teller.slice(&mut desk) {}
    let none = vec![0; layers];
    let some = vec![1_000_000; layers];
    let all = vec![experts; layers];
    assert_eq!(told(&board), (1, all.clone(), none));

    let answers = |teller: &mut Teller, desk: &mut Desk| {
        let (job, _events) = job();
        let conversation = &mut Conversation::new(desk.model, None, None);
        let idle = &mut desk.idle;
        let answered = answer(
            job,
            desk.model,
            conversation,
            idle,
            &TOKENIZER,
            CONTEXT,
            None,
        );
        let _ = desk.model.take_picks();
        teller.board.record((&answered).into());
    };
    answers(&mut teller, &mut desk);
    // The slice that tells the memory, then the one that asks the model where its experts are.
    let _ = board.stats();
    assert!(teller.slice(&mut desk) && teller.slice(&mut desk));
    teller.give_way();
    answers(&mut teller, &mut desk);
    while teller.slice(&mut desk) {}
    assert_eq!(told(&board), (2, all, some));

    while teller.slice(&mut desk) {}
    answers(&mut teller, &mut desk);
    while teller.slice(&mut desk) {}
    answers(&mut teller, &mut desk);
    assert!(!teller.slice(&mut desk), "nobody has looked since");
}

/// A rule that reads every draft of a block, under which counts that read a draft pay.
const PAYING: Verify = Verify::Gated {
    least: 0.0,
    sure: 0.0,
};

/// A rule that reads every draft of a block, under which no counts pay.
const FAILING: Verify = Verify::Gated {
    least: 100.0,
    sure: 0.0,
};

/// What an answer of 64 steps that read no drafts counted.
const UNREAD: DraftCounts = DraftCounts {
    steps: 64,
    read: 0,
    drafted: 0,
    kept: 0,
};

/// The tokens of an answer long enough to be judged.
const JUDGED: TokenCount = TokenCount(64);

/// The tiny model's drafter.
fn spark<'a>(tiny: &Reference, draft: &'a Reference, model: &Model) -> Drafter<'a> {
    let config = tiny.config();
    let drafter = Drafter::load(
        draft.gguf(),
        &config,
        deepseek(model).vocab(),
        Readers::default(),
        None,
    );
    drafter.unwrap()
}

/// A breaker under `verify` by `limits`, its drafter in.
fn breaker(limits: &str, verify: Verify) -> Breaker {
    Breaker::new(limits.parse().unwrap(), verify).expect("a gated rule")
}

/// Has `rest`, whose limits send a drafter out after one failed answer, send the drafter of
/// `drafts` out as the end of an answer of 64 tokens that read no drafts does.
fn leave(rest: &mut Rest, drafts: &mut (&Drafter, Drafting)) {
    rest.answered(Some(drafts), UNREAD, JUDGED, Position(0));
    assert!(drafts.1.ring().is_some(), "the drafting rests");
}

/// Answers a job that asks for up to `most` tokens after `prompt` in `conversation` of `model`,
/// whose drafter `rest` weighs; gives its events.
fn turn(
    model: &mut Model,
    conversation: &mut Conversation<'_, '_>,
    rest: &mut Rest,
    prompt: Vec<TokenId>,
    most: u32,
) -> Vec<Event> {
    let (job, events) = asking(prompt, most);
    answer(
        job,
        model,
        conversation,
        &mut Idle::default(),
        &TOKENIZER,
        CONTEXT,
        Some(rest),
    );
    sent(events)
}

/// A prompt that goes on after what `conversation` read, with `token`.
fn after(conversation: &Conversation<'_, '_>, token: u32) -> Vec<TokenId> {
    [&conversation.read[..], &[TokenId(token)]].concat()
}

/// Runs the test of `rest` over the ring of `drafts` in `model` to its end, asserting that each
/// slice makes a step at most; gives how it ended.
fn tested(rest: &mut Rest, model: &Model, drafts: &mut (&Drafter, Drafting)) -> Tested {
    let mut steps = 0;
    for _ in 0..256 {
        let ended = rest.step(model, Some(drafts));
        let now = match (&ended, &rest.test) {
            (Some(ended), _) => ended.counts.steps,
            (None, Some(test)) => test.trial.counts().steps,
            (None, None) => panic!("a test runs until it ends"),
        };
        assert!(
            now <= steps + 1,
            "a step a slice at most: {steps} then {now}"
        );
        steps = now;
        if let Some(ended) = ended {
            return ended;
        }
    }
    panic!("a test ends within 256 slices");
}

/// A job that waits is taken before the next slice of a running test, and drops it unweighed; with
/// no job waiting the test runs to its end, over the conversation answered last.
#[test]
fn a_waiting_job_comes_before_a_slice_and_drops_the_test() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let drafting = Drafting::new(&drafter, FAILING, CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    let mut rest = Rest::new(breaker("1:1:64", FAILING));
    leave(&mut rest, conversation.drafts.as_mut().unwrap());
    let prompt = (2..9).map(TokenId).collect();
    turn(&mut model, &mut conversation, &mut rest, prompt, 6);
    assert!(rest.test.is_some(), "a test after the answer");
    let before = rest.breaker.clone();
    let mut idle = Idle::default();
    idle.put(conversation, &model);
    let model = &mut model;
    let mut desk = Desk { model, idle };
    let (waiting, _events) = job();
    let queue = queued(vec![waiting]);
    assert!(next(&queue, &mut [&mut rest], &mut desk).is_some());
    assert!(rest.test.is_none(), "the test dropped");
    assert_eq!(rest.breaker, before, "the breaker not told");

    let drafts = desk.idle.latest().unwrap().drafts.as_mut();
    rest.answered(drafts, UNREAD, JUDGED, Position(7));
    assert!(rest.test.is_some(), "a test is due again");
    while rest.slice(&mut desk) {}
    assert!(rest.test.is_none(), "the test ended");
    assert_ne!(rest.breaker, before, "the breaker told");
}

/// An answer that sends the drafter out rests the drafting: the answers decoded while it is out
/// read no drafts, and its ring keeps their tokens after the prompt's last window.
#[test]
fn a_drafter_that_leaves_rests_and_its_answers_read_no_drafts() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let drafting = Drafting::new(&drafter, FAILING, CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    // A first wait longer than the answer, so no test starts.
    let mut rest = Rest::new(breaker("1:64:64", FAILING));
    leave(&mut rest, conversation.drafts.as_mut().unwrap());
    let prompt: Vec<TokenId> = (2..9).map(TokenId).collect();
    let (job, _events) = asking(prompt.clone(), 6);
    let rest = Some(&mut rest);
    let answered = answer(
        job,
        &mut model,
        &mut conversation,
        &mut Idle::default(),
        &TOKENIZER,
        CONTEXT,
        rest,
    );
    assert_eq!(answered.drafted, TokenCount(0), "drafts read at rest");
    assert_eq!(conversation.counts().read, 0, "steps that read drafts");
    let held = conversation.read.len();
    assert!(held > prompt.len() + 1, "an answer of more tokens than one");
    let (_, drafting) = conversation.drafts.as_ref().unwrap();
    let ring = drafting.ring().expect("a ring at rest");
    let at: Vec<Position> = ring.rows().iter().map(|row| row.at).collect();
    let window = drafter.reads(usize::MAX);
    let want: Vec<Position> = (prompt.len() - window..held).map(position).collect();
    assert_eq!(at, want, "the prompt's last window and the answer's tokens");
}

/// While the drafter is out, an answer gives the breaker the tokens it decoded past the prompt,
/// and the answer whose tokens reach the wait starts a test at its start. A job taken
/// in the middle of a test drops it, so a test starts again at the start of the job's answer: run
/// to where the ring has no step left, it counts what a trial from there counts.
#[test]
fn an_answer_whose_tokens_reach_the_wait_starts_a_test_at_its_start() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let drafting = Drafting::new(&drafter, FAILING, CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    let mut rest = Rest::new(breaker("1:6:64", FAILING));
    leave(&mut rest, conversation.drafts.as_mut().unwrap());
    // A prompt shorter than a window: the ring holds the sequence from its start.
    let first: Vec<TokenId> = (2..5).map(TokenId).collect();
    let mut want = rest.breaker.clone();
    turn(&mut model, &mut conversation, &mut rest, first.clone(), 6);
    let decoded = conversation.read.len() - first.len();
    assert_eq!(
        decoded, 5,
        "short of the wait, but not with the prompt's tokens"
    );
    assert_eq!(want.answered(DraftCounts::default(), TokenCount(5)), None);
    assert_eq!(rest.breaker, want, "the breaker given the tokens decoded");
    assert!(rest.test.is_none(), "no test short of the wait");
    let second = after(&conversation, 9);
    turn(&mut model, &mut conversation, &mut rest, second, 6);
    assert!(rest.test.is_some(), "a test once the tokens reach the wait");
    let ended = rest.step(&model, conversation.drafts.as_mut());
    assert!(ended.is_none(), "the test goes on: {ended:?}");
    let third = after(&conversation, 10);
    let start = position(third.len());
    let (job, _events) = asking(third, 6);
    rest.give_way();
    assert!(rest.test.is_none(), "the test dropped");
    let weighing = Some(&mut rest);
    answer(
        job,
        &mut model,
        &mut conversation,
        &mut Idle::default(),
        &TOKENIZER,
        CONTEXT,
        weighing,
    );
    assert!(rest.test.is_some(), "a test again after the job's answer");
    let got = tested(&mut rest, &model, conversation.drafts.as_mut().unwrap());
    let (drafter, drafting) = conversation.drafts.as_ref().unwrap();
    let ring = drafting.ring().unwrap();
    let mut trial = Trial::new(drafter, FAILING, ring, start);
    while trial.slice(drafter, deepseek(&model), ring) {}
    assert_eq!(
        got.counts,
        trial.counts(),
        "the test from the answer's start"
    );
    assert!(
        got.counts.steps > 0 && !got.back,
        "steps, no verdict: {got:?}"
    );
}

/// A test ends with the steps of a verdict, a slice a step once its windows are full, and the
/// breaker weighs it once: one that does not pay leaves the drafting at rest, its next step
/// reading no drafts.
#[test]
fn a_test_that_does_not_pay_leaves_the_drafting_at_rest() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let mut drafts = (&drafter, Drafting::new(&drafter, FAILING, CONTEXT));
    let mut rest = Rest::new(breaker("1:1:64", FAILING));
    leave(&mut rest, &mut drafts);
    // Chunks the ring keeps whole, so it holds every token from the sequence's start.
    let tokens: Vec<TokenId> = (2..22).map(TokenId).collect();
    let backbone = deepseek(&model);
    let mut sequence = backbone.sequence();
    for chunk in tokens.chunks(drafter.reads(usize::MAX)) {
        drafts.1.read(&drafter, backbone, &mut sequence, chunk);
    }
    rest.answered(Some(&mut drafts), UNREAD, TokenCount(1), Position(1));
    let mut want = rest.breaker.clone();
    let got = tested(&mut rest, &model, &mut drafts);
    let steps = (got.counts.steps, got.slices);
    assert_eq!(steps, (Breaker::TEST, Breaker::TEST), "a slice a step");
    assert!(
        !want.tested(got.counts),
        "a test that does not pay: {got:?}"
    );
    assert_eq!((&rest.breaker, got.back), (&want, false), "weighed once");
    assert!(drafts.1.ring().is_some(), "the drafting rests");
    let read = drafts.1.counts().read;
    drafts
        .1
        .next(&drafter, backbone, &mut sequence, TokenId(3), Phase::Answer);
    assert_eq!(drafts.1.counts().read, read, "no drafts read at rest");
}

/// Answers come to the same tokens with a breaker as without one, across the drafter leaving, a
/// test at rest and its coming back: a test that pays ends with the steps of a verdict and wakes
/// the drafting, and the next answer reads drafts again.
#[test]
fn answers_are_the_same_across_leaving_a_test_and_coming_back() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let drafting = Drafting::new(&drafter, PAYING, CONTEXT);
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    let mut rest = Rest::new(breaker("1:1:64", PAYING));
    let mut turns = Vec::new();
    let first: Vec<TokenId> = (2..7).map(TokenId).collect();
    let events = turn(&mut model, &mut conversation, &mut rest, first.clone(), 3);
    turns.push((first, 3, events));
    assert!(conversation.counts().read > 0, "drafts read awake");
    leave(&mut rest, conversation.drafts.as_mut().unwrap());
    let second = after(&conversation, 9);
    let events = turn(&mut model, &mut conversation, &mut rest, second.clone(), 20);
    turns.push((second, 20, events));
    let got = tested(&mut rest, &model, conversation.drafts.as_mut().unwrap());
    assert!(
        got.counts.steps == Breaker::TEST && got.back,
        "a test that pays: {got:?}"
    );
    let read = conversation.counts().read;
    let third = after(&conversation, 10);
    let events = turn(&mut model, &mut conversation, &mut rest, third.clone(), 3);
    turns.push((third, 3, events));
    assert!(conversation.counts().read > read, "drafts read again");
    for (prompt, most, events) in turns {
        let plain = alone(&mut model, prompt.clone(), most);
        assert_eq!(apart(events).0, apart(plain).0, "{prompt:?}");
    }
}

/// The breaker weighs an answer by that answer's own counts: an answer of 64 tokens that read no
/// drafts sends the drafter out, though the answer before it read drafts that pay.
#[test]
fn the_breaker_weighs_an_answer_by_its_own_counts() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    // Room for an answer long enough to be judged.
    let context = TokenCount(80);
    let (gguf, config) = (tiny.gguf(), tiny.config());
    let model = DeepSeek::load(gguf, config, &[], Readers::default(), context, None).unwrap();
    let mut model = Model::DeepSeek(Box::new(model));
    let drafter = spark(&tiny, &draft, &model);
    // Drafts are read up to the first answer's end, so the next answer's steps read none.
    let drafting = Drafting::new(&drafter, PAYING, TokenCount(6));
    let mut conversation = Conversation::new(&model, Some((&drafter, drafting)), None);
    let mut rest = Rest::new(breaker("1:1:64", PAYING));
    let (job, _events) = asking((2..5).map(TokenId).collect(), 3);
    let weighing = Some(&mut rest);
    answer(
        job,
        &mut model,
        &mut conversation,
        &mut Idle::default(),
        &TOKENIZER,
        context,
        weighing,
    );
    assert!(conversation.counts().read > 0, "drafts read");
    assert!(!rest.breaker.out(), "a short answer is not judged");
    let prompt = after(&conversation, 9);
    let (job, _events) = asking(prompt.clone(), 66);
    let weighing = Some(&mut rest);
    answer(
        job,
        &mut model,
        &mut conversation,
        &mut Idle::default(),
        &TOKENIZER,
        context,
        weighing,
    );
    let decoded = conversation.read.len() - prompt.len();
    assert!(
        decoded >= JUDGED.0 as usize,
        "a judged answer: {decoded} tokens"
    );
    assert!(
        rest.breaker.out(),
        "an answer that read no drafts sends the drafter out"
    );
}

/// A drafter that leaves over one conversation's answer rests in the others too, and once a test
/// over one brings it back the others read its drafts again and answer as on their own.
#[test]
fn a_drafter_rests_and_comes_back_in_every_conversation() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let opened = |model: &Model| {
        let drafting = Drafting::new(&drafter, PAYING, CONTEXT);
        Conversation::new(model, Some((&drafter, drafting)), None)
    };
    let (mut first, mut second) = (opened(&model), opened(&model));
    // A first wait of a token, so the first answer at rest starts a test.
    let mut rest = Rest::new(breaker("1:1:64", PAYING));
    let [opening, other] = [(2..7), (7..11)].map(|ids| ids.map(TokenId).collect::<Vec<_>>());
    turn(&mut model, &mut first, &mut rest, opening, 2);
    leave(&mut rest, first.drafts.as_mut().unwrap());

    turn(&mut model, &mut second, &mut rest, other, 20);
    assert_eq!(second.counts().drafted, 0, "the other rests too");
    let ended = tested(&mut rest, &model, second.drafts.as_mut().unwrap());
    assert!(ended.back, "the drafter is back: {ended}");

    let (before, prompt) = (first.counts().drafted, after(&first, 20));
    let events = turn(&mut model, &mut first, &mut rest, prompt.clone(), 4);
    assert!(first.counts().drafted > before, "the first drafts again");
    assert_eq!(apart(events).0, apart(alone(&mut model, prompt, 4)).0);
}

/// An answer beside no drafter leaves the breaker as it was, though it is out and would count the
/// answer's tokens.
#[test]
fn a_breaker_beside_no_drafter_stays_as_it_was() {
    let tiny = Reference::open("tiny.gguf");
    let mut model = host(&tiny);
    let mut conversation = Conversation::new(&model, None, None);
    let mut rest = Rest::new(breaker("1:64:64", FAILING));
    assert_eq!(rest.breaker.answered(UNREAD, JUDGED), Some(Due::Leave));
    let before = rest.breaker.clone();
    let prompt = (2..7).map(TokenId).collect();
    turn(&mut model, &mut conversation, &mut rest, prompt, 3);
    assert_eq!(rest.breaker, before);
    assert!(rest.test.is_none(), "no test");
}

/// Serving with a drafter at rest answers each job as without one, a job that waits taking the
/// place of the test the answer before it started, and ends once every handle on the engine has
/// gone, with a test running.
#[test]
fn serving_with_a_drafter_at_rest_answers_as_without_one() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let mut drafting = Drafting::new(&drafter, FAILING, CONTEXT);
    drafting.rest(room(&drafter));
    let mut out = breaker("1:1:64", FAILING);
    assert_eq!(out.answered(UNREAD, JUDGED), Some(Due::Leave));
    let prompts: [Vec<TokenId>; 2] = [(2..7), (3..9)].map(|ids| ids.map(TokenId).collect());
    let (jobs, answers): (Vec<Job>, Vec<_>) = (prompts.iter())
        .map(|prompt| asking(prompt.clone(), 4))
        .unzip();
    let queue = queued(jobs);
    let drafts = Some((&drafter, drafting, Some(out)));
    let board = Arc::default();
    serve(
        queue,
        &mut model,
        &TOKENIZER,
        holding(1),
        None,
        None,
        drafts,
        None,
        telling(&board),
    );
    assert_eq!(recent(&board).len(), 2, "each job answered");
    for (prompt, events) in prompts.into_iter().zip(answers) {
        let plain = alone(&mut model, prompt, 4);
        assert_eq!(apart(sent(events)).0, apart(plain).0);
    }
}

/// Serving runs the test an answer started while no job waits, a slice at a time: one that pays
/// brings the drafter back, so the answer after it reads drafts.
#[test]
fn serving_runs_a_test_between_jobs_until_the_drafter_is_back() {
    let (tiny, draft) = (Reference::open("tiny.gguf"), Reference::open("draft.gguf"));
    let mut model = host(&tiny);
    let drafter = spark(&tiny, &draft, &model);
    let mut drafting = Drafting::new(&drafter, PAYING, CONTEXT);
    drafting.rest(room(&drafter));
    let mut out = breaker("1:1:64", PAYING);
    assert_eq!(out.answered(UNREAD, JUDGED), Some(Due::Leave));
    // A queue without room hands a job over only to an engine that waits for one, its test ended.
    let (entry, queue) = queue(0);
    let board = Arc::default();
    thread::scope(|scope| {
        let clients = scope.spawn(move || {
            let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
            [20, 2].map(|most| {
                let (mut job, events) = asking(prompt.clone(), most);
                let mut tries = 0;
                while let Err(TrySendError::Full(back)) = entry.offer(job) {
                    job = back;
                    tries += 1;
                    assert!(
                        tries < 4000,
                        "the engine waits for a job once its test ended"
                    );
                    thread::sleep(Duration::from_millis(1));
                }
                events
            })
        });
        let drafts = Some((&drafter, drafting, Some(out)));
        serve(
            queue,
            &mut model,
            &TOKENIZER,
            holding(1),
            None,
            None,
            drafts,
            None,
            telling(&board),
        );
        // The clients stay until each answer has ended.
        let _events = clients.join().unwrap();
    });
    let read: Vec<_> = (recent(&board).iter())
        .map(|answer| answer["drafted"].as_u64().unwrap())
        .collect();
    assert_eq!(read[0], 0, "drafts read at rest");
    assert!(read[1] > 0, "drafts read again: {read:?}");
}
