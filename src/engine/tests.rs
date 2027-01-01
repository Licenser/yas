use super::ahead::{Copying, copy_piece};
use super::between::{Work, next};
use super::learned::START;
use super::queue::{Entry, queue};
use super::teller::STANDS;
use super::unused::Unused;
use super::{
    Conversation, Counted, Desk, ENDS, Encoding, Event, Holding, Idle, Job, Learned, Offer, Queue,
    Reply, SPACING, Slots, Spacing, Teller, Trailer, answer, chosen, goes_again, leaving,
    saved_room, serve, trial,
};
use crate::calls::CallLog;
use crate::chat::ChatTemplate;
use crate::drafting::DraftCounts;
use crate::experts::profile::Profile;
use crate::experts::{ExpertId, Picks};
use crate::generate::Answered;
use crate::gpu::{Bytes, GpuError, full, full_after, own_of_each_architecture};
use crate::grammar::answer::demanded;
use crate::logits::{Logits, Needs};
use crate::lookup::given::Given;
use crate::model::Network;
use crate::model::fixture::{
    BEGIN, CONTEXT, END, QWEN4, Tiny, deepseek41, deepseek41_files, drafts_of, each_of, ids,
    on_each, on_each_counting, thinker,
};
use crate::model::{Drafting, Model};
use crate::openai::{FinishReason, Timings};
use crate::payoff::{Chooser, Phase, Plan};
use crate::prompt::Prompt;
use crate::prompt::form::Form;
use crate::prompt::pictures::tests as picture;
use crate::prompt::pictures::{PictureId, Sight};
use crate::qwen4::config::Config;
use crate::qwen4::fixture::{LEVELS, VOCAB, among, tiny};
use crate::replay::greedy;
use crate::sequence::tests::{Steps, steps};
use crate::stats::{Board, ConversationCount, Heat};
use crate::tokenizer::fixture::{TOKENIZER, tokenizer};
use crate::tokens::{PictureTokens, Position, TokenCount, TokenId};
use crate::vision::Encoder;
use crate::vision::config::Config as Sizes;
use crate::vision::fixture::tiny_for;
use proptest::collection::vec;
use proptest::prelude::*;
use serde_json::{Value, json};
use std::num::NonZeroUsize;
use std::sync::{Arc, LazyLock};
use std::time::Instant;
use std::{fs, iter, slice};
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

/// What the engine holds for the tiny model's jobs, `slots` conversations at once.
fn holding(slots: usize) -> Holding {
    holding_saved(slots, Bytes(0))
}

/// [`holding`], with up to `saved` of host memory for conversations that leave the GPU.
fn holding_saved(slots: usize, saved: Bytes) -> Holding {
    Holding {
        context: CONTEXT,
        slots: Slots(NonZeroUsize::new(slots).unwrap()),
        saved: Some(saved),
        files: Bytes(0),
    }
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

/// The prompt of `tokens` whose user turns start at `users`.
fn prompt_of(tokens: &[TokenId], users: &[Position]) -> Prompt {
    Prompt {
        tokens: tokens.to_vec(),
        users: users.to_vec(),
        ..Prompt::default()
    }
}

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
    let request = serde_json::from_value(request).unwrap();
    let job = Job {
        held: demanded(&request, &FORM).unwrap().0,
        request,
        prompt: Prompt {
            tokens: prompt,
            ..Prompt::default()
        },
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
        &[],
        None,
        None,
    );
}

/// The events of a job that asks for up to `most` tokens after `prompt`, answered in a
/// conversation of its own; the picks it counted are taken.
fn alone(model: &mut Model, prompt: Vec<TokenId>, most: u32) -> Vec<Event> {
    let (job, events) = asking(prompt, most);
    let mut fresh = Conversation::new(model, None);
    answer(
        job,
        model,
        &mut fresh,
        &mut Idle::default(),
        &TOKENIZER,
        CONTEXT,
        &mut untold(),
    );
    let _ = model.places().take_picks();
    sent(events)
}

/// The engine tells what each answer came to, in turn: the prompt's tokens, how many of them the
/// model held and how many it read, the tokens it went on from, and those the answer sampled.
#[test]
fn each_answer_is_told_with_what_it_came_to() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let first: Vec<TokenId> = (2..7).map(TokenId).collect();
        let fed = greedy(model, &first, TokenCount(1));
        let second = [first.clone(), fed, (7..10).map(TokenId).collect()].concat();
        let (opening, _events) = asking(first, 2);
        let (turn, _more) = asking(second, 1);
        let queue = queued(vec![opening, turn]);

        let board = Arc::default();
        serve(
            queue,
            model,
            &TOKENIZER,
            holding(1),
            None,
            None,
            None,
            None,
            telling(&board),
            &[],
            None,
            None,
        );
        // The first answer feeds the first of its two tokens; the second prompt goes on after it.
        let told: Vec<_> = (recent(&board).iter())
            .map(|answer| {
                ["prompt", "kept", "read", "decoded", "answer"]
                    .map(|count| answer[count].as_u64().unwrap())
            })
            .collect();
        assert_eq!(told, [[5, 0, 5, 1, 2], [9, 6, 3, 0, 1]]);
    });
}

/// The call log gets a line for each answer, in turn: the prompt's text, how many of its tokens the
/// model held, and the answer as the model holds it, every token it sampled but the last.
#[test]
fn each_answer_is_logged_with_what_the_model_holds() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let first: Vec<TokenId> = (2..7).map(TokenId).collect();
        let fed = greedy(model, &first, TokenCount(1));
        let second = [first.clone(), fed.clone(), (7..10).map(TokenId).collect()].concat();
        let (mut opening, _events) = asking(first, 2);
        let (mut turn, _more) = asking(second, 1);
        opening.prompt.text = "the first prompt".into();
        turn.prompt.text = "the second prompt".into();
        let queue = queued(vec![opening, turn]);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("calls.jsonl");
        let log = CallLog::open(&path, Arc::new(tokenizer())).unwrap();

        serve(
            queue,
            model,
            &TOKENIZER,
            holding(1),
            None,
            None,
            Some(log),
            None,
            untold(),
            &[],
            None,
            None,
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
    });
}

/// A prompt that goes on after what the model has read, another prompt and its answer, is read
/// from there on, answered as in a new sequence, and told how many of its tokens were kept.
#[test]
fn a_prompt_that_extends_the_conversation_is_read_from_its_end() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let first: Vec<TokenId> = (2..7).map(TokenId).collect();
        let added: Vec<TokenId> = (7..10).map(TokenId).collect();
        // An answer's last token is sampled and never fed.
        let fed = greedy(model, &first, TokenCount(1));
        let second = [first.clone(), fed.clone(), added.clone()].concat();
        let expected = alone(model, second.clone(), 1);

        let (opening, _events) = asking(first.clone(), 2);
        let (turn, events) = asking(second, 1);
        served(model, vec![opening, turn]);
        // The model held the first prompt and the token its answer fed.
        let kept = TokenCount(6);
        assert_eq!(apart(sent(events)), (expected, Some(kept)));
        // Each prompt is read in one pass; the first answer feeds a token alone.
        let read = first.len() + added.len() + 1;
        assert!(tiny.ran().is_none_or(|ran| ran == read));
    });
}

/// The same prompt again reads nothing, after an answer that fed a token or none, gets the
/// answer it got first, and is told that all its tokens were kept.
#[test]
fn the_same_prompt_again_reads_nothing() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let prompt = || (2..7).map(TokenId).collect::<Vec<_>>();
        let once = alone(model, prompt(), 1);
        let (jobs, answers): (Vec<Job>, Vec<_>) = [
            asking(prompt(), 2),
            asking(prompt(), 1),
            asking(prompt(), 2),
        ]
        .into_iter()
        .unzip();
        served(model, jobs);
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
        assert!(tiny.ran().is_none_or(|ran| ran == read));
    });
}

/// A prompt that parts from the conversation in its last message is read from the end of the
/// prompt before it, answered as in a new sequence, and told that the tokens up to there were kept.
#[test]
fn a_prompt_with_another_last_message_is_read_from_the_prompt_before() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let first: Vec<TokenId> = (2..7).map(TokenId).collect();
        let fed = greedy(model, &first, TokenCount(1));
        let message = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
        let (asked, edit) = (message(7..10), message(10..12));
        let turn = |message: &[TokenId]| [&first[..], &fed[..], message].concat();
        let expected = alone(model, turn(&edit), 1);

        let (opening, _events) = asking(first.clone(), 2);
        let (before, _events) = asking(turn(&asked), 1);
        let (after, events) = asking(turn(&edit), 1);
        served(model, vec![opening, before, after]);
        let kept = TokenCount(5);
        assert_eq!(apart(sent(events)), (expected, Some(kept)));
        // The edited prompt is read from the first one's end: the fed token and its message.
        let read = first.len() + asked.len() + fed.len() + edit.len() + 1;
        assert!(tiny.ran().is_none_or(|ran| ran == read));
    });
}

/// A request's penalties weigh a copy of the logits kept at its prompt's end: the same prompt
/// without them gets the answer it gets alone.
#[test]
fn penalties_leave_the_logits_kept_for_the_next_prompt() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let prompt = ids(&[2, 3, 4, 5, 6]);
        let once = alone(model, prompt.clone(), 4);
        let (penalized, _events) = asking_for(prompt.clone(), 1, &PENALTIES);
        let (plain, events) = asking(prompt, 4);
        served(model, vec![penalized, plain]);
        assert_eq!(apart(sent(events)), (once, Some(TokenCount(5))));
    });
}

/// How many tokens of each of `prompts` the model held when the engine, keeping `slots`
/// conversations on the GPU, answered them in turn with up to two tokens each, decoded with drafts
/// or without.
fn kept_in_slots(
    tiny: &mut Tiny,
    with_drafts: bool,
    prompts: &[&[TokenId]],
    slots: usize,
) -> Vec<u32> {
    kept_in(tiny, with_drafts, prompts, holding(slots))
}

/// [`kept_in_slots`] for an engine that holds as `holding` says.
fn kept_in(
    tiny: &mut Tiny,
    with_drafts: bool,
    prompts: &[&[TokenId]],
    holding: Holding,
) -> Vec<u32> {
    let (jobs, events): (Vec<Job>, Vec<_>) = (prompts.iter())
        .map(|prompt| asking(prompt.to_vec(), 2))
        .unzip();
    answered(tiny, jobs, with_drafts, holding);
    let kept = |events| apart(sent(events)).1.expect("a finished answer").0;
    events.into_iter().map(kept).collect()
}

/// Has the engine, holding as `holding` says, answer `jobs` in turn, decoded with drafts or without.
fn answered(tiny: &mut Tiny, jobs: Vec<Job>, with_drafts: bool, holding: Holding) {
    let drafts = drafts_of(&tiny.model, tiny.drafter.as_ref(), with_drafts);
    serve(
        queued(jobs),
        &mut tiny.model,
        &TOKENIZER,
        holding,
        None,
        None,
        None,
        drafts.as_ref(),
        untold(),
        &[],
        None,
        None,
    );
}

/// Interleaved conversations each go on in their own while the GPU keeps enough of them: a prompt
/// goes to the conversation it goes on in, a new one takes a free slot, and with every slot taken
/// the least recently used conversation makes way; decoded with drafts or without.
#[test]
fn interleaved_conversations_each_go_on_in_their_own_slot() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let (a, b, c) = (
            ids(&[2, 3, 4, 5, 6]),
            ids(&[7, 8, 9, 10]),
            ids(&[11, 12, 13]),
        );
        // Each answer feeds the first of its two tokens.
        let next = |model: &Model, prompt: &[TokenId], added: &[u32]| {
            [prompt, &greedy(model, prompt, TokenCount(1)), &ids(added)].concat()
        };
        let (a2, b2) = (next(model, &a, &[14, 15]), next(model, &b, &[16]));
        let turns = [&a[..], &b, &a2, &b2];
        let three = [&a[..], &b, &c, &b2, &a2];
        let mut kept =
            |with_drafts, prompts, slots| kept_in_slots(tiny, with_drafts, prompts, slots);
        assert_eq!(kept(true, &turns[..], 2), [0, 0, 6, 5]);
        assert_eq!(kept(false, &turns, 1), [0, 0, 0, 0]);
        assert_eq!(kept(false, &three, 2), [0, 0, 0, 5, 0]);
    });
}

/// Conversations of either model stay on a GPU that has the memory for them, where host memory
/// keeps none: each goes on in its own.
#[test]
fn conversations_stay_on_a_gpu_with_room_for_them() {
    let check = |tiny: &mut Tiny| {
        let [a, b] = [ids(&[2, 3, 4, 5, 6]), ids(&[7, 8, 9, 10])];
        // Each answer feeds the first of its two tokens.
        let next = |prompt: &[TokenId]| {
            [
                prompt,
                &greedy(&tiny.model, prompt, TokenCount(1)),
                &ids(&[14]),
            ]
            .concat()
        };
        let (a2, b2) = (next(&a), next(&b));
        assert_eq!(
            kept_in_slots(tiny, false, &[&a, &b, &a2, &b2], 2),
            [0, 0, 6, 5]
        );
    };
    let files = deepseek41_files();
    for gpu in own_of_each_architecture() {
        check(&mut deepseek41(&files, slice::from_ref(&gpu)));
    }
    each_of(&QWEN4, check);
}

/// A conversation that left the GPU for host memory goes on from there as if it had stayed, in
/// place of the least recently used one on the GPU, which takes its place in host memory; host
/// memory too small for a conversation keeps none. Decoded with drafts or without.
#[test]
fn a_conversation_that_left_the_gpu_goes_on_from_host_memory() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let (a, b, c) = (
            ids(&[2, 3, 4, 5, 6]),
            ids(&[7, 8, 9, 10]),
            ids(&[11, 12, 13]),
        );
        let next = |model: &Model, prompt: &[TokenId], added: &[u32]| {
            [prompt, &greedy(model, prompt, TokenCount(1)), &ids(added)].concat()
        };
        let (a2, b2) = (next(model, &a, &[14, 15]), next(model, &b, &[16]));
        let turns = [&a[..], &b, &a2, &b2];
        let three = [&a[..], &b, &c, &b2, &a2];
        let roomy = |slots| holding_saved(slots, Bytes::mib(64));
        let small = holding_saved(1, Bytes(1));
        let mut kept = |with_drafts, prompts, holding| kept_in(tiny, with_drafts, prompts, holding);
        assert_eq!(kept(false, &turns[..], roomy(1)), [0, 0, 6, 5]);
        assert_eq!(kept(true, &three, roomy(2)), [0, 0, 0, 5, 6]);
        assert_eq!(kept(false, &turns, small), [0, 0, 0, 0]);
    });
}

/// Conversations that open alike, as prompts of one template do up to the first message, each go on
/// in their own, on the GPU or from host memory.
#[test]
fn conversations_that_open_alike_each_go_on_in_their_own() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let first = [
            ids(&[0, 2, 10, 11, 1, 2, 3]),
            ids(&[0, 2, 20, 21, 22, 1, 2, 3]),
        ];
        let second = first.each_ref().map(|prompt| {
            let fed = greedy(model, prompt, TokenCount(1));
            [&prompt[..], &fed, &ids(&[1, 2, 12, 1, 2, 3])].concat()
        });
        let held = first.each_ref().map(|prompt| prompt.len() + 1);
        for holding in [holding(2), holding_saved(1, Bytes::mib(64))] {
            let (jobs, events): (Vec<Job>, Vec<_>) =
                (first.iter().map(|prompt| (prompt, at(&[1]))))
                    .chain((second.iter().zip(held)).map(|(prompt, held)| {
                        let turn = u32::try_from(held + 1).unwrap();
                        (prompt, at(&[1, turn]))
                    }))
                    .map(|(prompt, users)| {
                        let (mut job, events) = asking(prompt.clone(), 2);
                        job.prompt.users = users;
                        (job, events)
                    })
                    .unzip();
            answered(tiny, jobs, false, holding);
            let kept = events.into_iter().map(|events| apart(sent(events)).1);
            let kept: Vec<usize> = kept.map(|kept| kept.unwrap().0 as usize).collect();
            assert_eq!(kept, [0, 0, held[0], held[1]], "{holding:?}");
        }
    });
}

/// Agents that share their instructions and part in a short message, each in a slot of its own, have them read
/// twice: the second shows them shared, and the read from then on starts in front of the message.
#[test]
fn instructions_that_several_conversations_share_are_read_twice() {
    on_each(|tiny| {
        let front = u32::try_from(SPACING.front).unwrap();
        let shared = (0..front + 20).map(|i| 4 + i % 23);
        let instructions: Vec<u32> = [0, 2].into_iter().chain(shared).chain([1]).collect();
        let turn = u32::try_from(instructions.len()).unwrap();
        let (jobs, events): (Vec<Job>, Vec<_>) = [30, 31, 32, 33]
            .map(|word| {
                let prompt = [&instructions[..], &[2, word, 1, 2, 3]].concat();
                let (mut job, events) = asking(ids(&prompt), 2);
                job.prompt.users = at(&[turn]);
                (job, events)
            })
            .into_iter()
            .unzip();
        let holding = Holding {
            context: TokenCount(2 * turn),
            ..holding(3)
        };
        answered(tiny, jobs, false, holding);
        let kept = events.into_iter().map(|events| apart(sent(events)).1);
        let kept: Vec<u32> = kept.map(|kept| kept.unwrap().0).collect();
        assert_eq!(kept, [0, 0, turn, turn]);
    });
}

/// The prompt of turn `turn` of a conversation whose prompts hold a trailer longer than the rest,
/// its text changed each turn, in front of the last message or after it; where the prompt's user
/// turns start, and where its trailer does. Token 2 begins a message, a trailer and an answer.
fn long_trailed(turn: u32, in_front: bool) -> (Vec<TokenId>, Vec<Position>, u32) {
    let (mut prompt, mut users) = (ids(&[0, 2, 5, 6]), Vec::new());
    for past in 0..turn {
        users.push(Position::after(prompt.len()));
        prompt.extend(ids(&[2, 10 + past, 2, 30 + past, 1]));
    }
    let message = ids(&[2, 10 + turn]);
    let trailer = [&ids(&[2, 20 + turn])[..], &[TokenId(50); 40]].concat();
    let start = if in_front {
        let start = Position::after(prompt.len());
        prompt.extend(trailer);
        users.push(Position::after(prompt.len()));
        prompt.extend(message);
        start
    } else {
        users.push(Position::after(prompt.len()));
        prompt.extend(message);
        let start = Position::after(prompt.len());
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
    on_each(|tiny| {
        for in_front in [true, false] {
            for holding in [holding(4), holding_saved(1, Bytes::mib(64))] {
                let prompts = [0, 1, 2, 3].map(|turn| long_trailed(turn, in_front));
                let (second, third) = (prompts[1].2, prompts[2].2);
                let (jobs, events): (Vec<Job>, Vec<_>) = (prompts.into_iter())
                    .map(|(prompt, users, _)| {
                        let (mut job, events) = asking(prompt, 2);
                        job.prompt.users = users;
                        (job, events)
                    })
                    .unzip();
                answered(tiny, jobs, false, holding);
                let kept = events.into_iter().map(|events| apart(sent(events)).1);
                let kept: Vec<u32> = kept.map(|kept| kept.unwrap().0).collect();
                assert_eq!(kept, [0, 0, second, third], "in front: {in_front}");
            }
        }
    });
}

/// A prompt goes on in a conversation where it starts with the prompt before, or parts from it in
/// the last of several user turns or at its trailer; in a first one, conversations that share their
/// instructions part too. One that takes the place of a conversation it does not go on in has that one saved.
#[test]
fn a_conversation_is_saved_where_a_prompt_does_not_go_on_in_it() {
    on_each(|tiny| {
        let model = &mut tiny.model;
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
            let mut conversation = Conversation::new(model, None);
            conversation.spacing = CLOSE;
            let (_, marks) = conversation.resume(&prompt_of(&ids(read), users), model, &FORM);
            conversation
                .feed(&ids(read), Phase::Answer, Needs::All, model, &marks)
                .unwrap();
            conversation
                .feed(&ids(&[40]), Phase::Answer, Needs::All, model, &marks)
                .unwrap();
            let mut idle = Idle::new(holding_saved(1, Bytes::mib(64)));
            idle.put(conversation, model);
            let taken = idle.take(&prompt_of(&ids(prompt), &[]), model, slot, &FORM);
            assert!(taken.is_some(), "the one slot");
            assert_eq!(idle.host.len(), saved, "{prompt:?} after {read:?}");
        }
    });
}

/// A conversation of `model` that has read `tokens` with marks at `users`.
fn having_read(model: &Model, tokens: &[u32], users: &[u32]) -> Conversation<'static, 'static> {
    let mut conversation = Conversation::new(model, None);
    conversation.spacing = CLOSE;
    let (_, marks) = conversation.resume(&prompt_of(&ids(tokens), &at(users)), model, &FORM);
    conversation
        .feed(&ids(tokens), Phase::Answer, Needs::All, model, &marks)
        .unwrap();
    conversation
}

/// The kept conversations tell the memory they hold: one on the GPU the bytes it holds there, and
/// once it has left them, the bytes it takes in host memory as one saved.
#[test]
fn kept_conversations_tell_the_memory_they_hold() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let mut idle = Idle::new(holding_saved(1, Bytes::mib(64)));
        let none = idle.held();
        assert_eq!(
            (none.on_gpu, none.saved),
            (ConversationCount(0), ConversationCount(0))
        );
        assert_eq!((none.gpu, none.host), (Bytes(0), Bytes(0)));
        let conversation = having_read(model, &[0, 5, 6, 7, 8, 9, 2, 10], &[6]);
        let on_gpu = model.holds(&conversation.sequence);
        idle.put(conversation, model);
        let held = idle.held();
        assert_eq!((held.on_gpu, held.gpu), (ConversationCount(1), on_gpu));
        assert_eq!((held.saved, held.host), (ConversationCount(0), Bytes(0)));
        idle.leave(model, 1);
        let saved = idle.host[0].1;
        let held = idle.held();
        assert_eq!((held.on_gpu, held.gpu), (ConversationCount(0), Bytes(0)));
        assert_eq!((held.saved, held.host), (ConversationCount(1), saved));
        assert!(
            saved.0 > 0 && saved <= held.room,
            "{saved:?} in {:?}",
            held.room
        );
    });
}

/// Whatever part of a conversation was copied between answers when a prompt has it leave, it leaves
/// whole: put back it has its marks and reads on as if it had stayed.
#[test]
fn a_conversation_copied_in_part_leaves_whole() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let read = [0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3];
        let mut stayed = having_read(model, &read, &[6]).sequence;
        let marks = model.marks(&stayed);
        assert_eq!(marks.len(), 2, "marks to copy");
        let expected = model.forward(&ids(&[40]), &mut stayed).unwrap();
        for slices in 0.. {
            let mut idle = Idle::new(holding_saved(1, Bytes::mib(64)));
            idle.put(having_read(model, &read, &[6]), model);
            let model = &mut *model;
            let mut desk = Desk { model, idle };
            let mut copying = Copying::new();
            let copied = (0..slices).all(|_| copying.slice(&mut desk));
            let Desk { model, mut idle } = desk;
            idle.leave(model, 1);
            let (saved, _) = idle.host.pop().expect("one conversation saved");
            let mut sequence = model.restore(saved.sequence).unwrap();
            assert_eq!(model.marks(&sequence), marks);
            assert_eq!(model.forward(&ids(&[40]), &mut sequence).unwrap(), expected);
            if !copied {
                assert!(slices > 1 + marks.len(), "a part or a mark a slice");
                break;
            }
        }
    });
}

/// Copies made ahead in pieces of a given size while clients send a job in every other piece, and go once all are made.
struct Interrupted {
    most: Bytes,
    jobs: Option<Entry<usize>>,
    pieces: usize,
}

impl Work<Desk<'_, '_, '_, '_>> for Interrupted {
    fn slice(&mut self, desk: &mut Desk) -> bool {
        if copy_piece(desk, self.most).is_none() {
            self.jobs = None;
            return false;
        }
        self.pieces += 1;
        if let Some(jobs) = self.jobs.as_ref().filter(|_| self.pieces.is_multiple_of(2)) {
            jobs.offer(self.pieces).unwrap();
        }
        true
    }

    fn give_way(&mut self) {}
}

/// A conversation that rests in its only slot, and the size of a piece that no large part of its copy fits in.
fn resting<'m, 'g>(model: &'m mut Model<'g>) -> (Desk<'m, 'g, 'static, 'static>, Bytes) {
    let mut idle = Idle::new(holding_saved(1, Bytes::mib(64)));
    let mut read = having_read(model, &[0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3], &[6]);
    let most = Bytes(read.sequence.copy_bytes().0 / 100);
    idle.put(read, model);
    (Desk { model, idle }, most)
}

/// A job that comes while a piece of a copy is made is taken right after that piece, also inside a part; the copy goes
/// on after the job from where it stood, so that it takes no more pieces than one made without a break.
#[test]
fn a_job_waits_for_one_piece_of_a_copy() {
    on_each(|tiny| {
        let (mut desk, most) = resting(&mut tiny.model);
        let parts = iter::from_fn(|| copy_piece(&mut desk, Bytes(usize::MAX))).count();
        let copied = desk.idle.taken();
        desk.idle.gpu[0].conversation.sequence.drop_copy();
        let whole = iter::from_fn(|| copy_piece(&mut desk, most)).count();
        assert!(whole > parts, "{whole} pieces of {parts} parts and marks");
        desk.idle.gpu[0].conversation.sequence.drop_copy();

        let (entry, queue) = queue(1);
        let mut interrupted = Interrupted {
            most,
            jobs: Some(entry),
            pieces: 0,
        };
        let mut jobs = 0;
        while let Some(sent) = next(&queue, &mut [&mut interrupted], &mut desk) {
            assert_eq!(
                interrupted.pieces, sent,
                "no piece between a job and its answer"
            );
            jobs += 1;
        }
        assert_eq!((interrupted.pieces, jobs), (whole, whole / 2));
        assert_eq!(desk.idle.taken(), copied);
    });
}

/// A conversation is copied in pieces as long as no prompt waits, and at once where one takes its place: all of it
/// where no piece was made, else what the pieces left, also inside a part.
#[test]
fn a_copy_is_made_at_once_where_a_prompt_waits_for_it() {
    let files = deepseek41_files();
    let mut tiny = deepseek41(&files, &[]);
    let mut after = |pieces: usize| {
        let (mut desk, most) = resting(&mut tiny.model);
        steps();
        let made = iter::from_fn(|| copy_piece(&mut desk, most))
            .take(pieces)
            .count();
        assert_eq!(
            steps(),
            Steps {
                pieces: made,
                wholes: 0
            },
            "none waits"
        );
        let slot = Slots(NonZeroUsize::MIN);
        desk.idle
            .take(&prompt_of(&ids(&[0, 20, 21]), &[]), desk.model, slot, &FORM)
            .unwrap();
        let Steps { pieces, wholes } = steps();
        assert_eq!(pieces, 0, "a prompt waits");
        (made, wholes, desk.idle.host[0].1)
    };
    let (_, parts, bytes) = after(0);
    let (all, none, same) = after(usize::MAX);
    assert_eq!((none, same), (0, bytes));
    assert!(all > parts, "{all} pieces of {parts} parts and marks");
    let mut before = parts;
    for pieces in 1..all {
        let (made, wholes, same) = after(pieces);
        assert_eq!((made, same), (pieces, bytes));
        assert!((1..=before).contains(&wholes), "{wholes} left of {before}");
        before = wholes;
    }
}

/// A copy that is brought up to date counts all the memory it takes from its first piece on, so that no other copy
/// begins in it.
#[test]
fn copies_stay_in_their_room_while_one_is_brought_up_to_date() {
    let files = deepseek41_files();
    let mut tiny = deepseek41(&files, &[]);
    let model = &mut tiny.model;
    let read = |last: &[u32]| {
        having_read(
            model,
            &[&[0, 5, 6, 7, 8, 9, 2, 10, 11, 12, 13, 14], last].concat(),
            &[6],
        )
    };
    let (mut first, mut other) = (read(&[]), read(&[15, 16]));
    let beside = other.sequence.copy_bytes();
    while model
        .save_piece(&mut first.sequence, Bytes::mib(1))
        .unwrap()
        .is_some()
    {}
    let held = first.sequence.copied();
    model.forward(&ids(&[40]), &mut first.sequence).unwrap();
    let mut desk = Desk {
        model,
        idle: Idle::new(holding_saved(2, Bytes::mib(64))),
    };
    desk.idle.put(other, desk.model);
    desk.idle.put(first, desk.model);
    let most = Bytes(held.0 + beside.0 - 64);
    desk.idle.most = Some(most);
    let mut copying = Copying::new();
    while copying.slice(&mut desk) {
        assert!(
            desk.idle.taken() <= most,
            "{:?} of {most:?}",
            desk.idle.taken()
        );
    }
    assert!(desk.idle.taken() > held, "the first is brought up to date");
}

/// A copy under way comes to its end before another begins, also where that conversation leaves the GPU first.
#[test]
fn a_copy_under_way_ends_before_another_begins() {
    let files = deepseek41_files();
    let mut tiny = deepseek41(&files, &[]);
    let model = &mut tiny.model;
    let long = having_read(
        model,
        &[0, 5, 6, 7, 8, 9, 2, 10, 11, 12, 13, 14, 15, 16],
        &[6],
    );
    let mut short = having_read(model, &[0, 5, 6, 7, 8], &[]);
    let fits = short.sequence.copy_bytes();
    let mut desk = Desk {
        model,
        idle: Idle::new(holding_saved(2, fits)),
    };
    desk.idle.put(long, desk.model);
    desk.idle.put(short, desk.model);
    let mut copying = Copying::new();
    assert!(copying.slice(&mut desk), "the short one has room");
    desk.idle.most = Some(Bytes::mib(64));
    let saving = |desk: &Desk| {
        desk.idle
            .gpu
            .iter()
            .map(|on| on.conversation.sequence.saving())
            .collect::<Vec<_>>()
    };
    while saving(&desk) == [false, true] && copying.slice(&mut desk) {}
    let short = &mut desk.idle.gpu[1].conversation.sequence;
    assert_eq!(
        desk.model.save_piece(short, Bytes::mib(1)).unwrap(),
        None,
        "it is whole"
    );
    assert_eq!(saving(&desk), [true, true], "the long one begins");
}

/// Where no bound is set, conversations take half of what the model's files leave free, and where
/// that is little still 8 GiB, or half of what is free; one that is set counts alone.
#[test]
fn saved_conversations_leave_the_models_files_their_room() {
    let gib = Bytes::gib;
    let room = |free, files| saved_room(Bytes(0), Some(gib(free)), None, gib(files));
    assert_eq!(room(100, 0), gib(50), "no tables");
    assert_eq!(room(100, 40), gib(30), "tables that fit");
    assert_eq!(room(100, 90), gib(8), "tables that fit but leave little");
    assert_eq!(room(100, 150), gib(8), "tables that do not fit");
    assert_eq!(
        room(10, 150),
        gib(5),
        "tables that do not fit, and little memory"
    );
    let set = |most| saved_room(Bytes(0), Some(gib(100)), Some(most), gib(150));
    assert_eq!([0, 20, 80].map(|most| set(gib(most))), [0, 20, 50].map(gib));
}

proptest! {
    /// Without a bound, conversations never take more than they leave free, nor less for what they
    /// take already.
    #[test]
    fn saved_conversations_leave_as_much_free(
        (taken, free, files) in (0_usize..1 << 40, 0_usize..1 << 40, 0_usize..1 << 40),
        more in 0_usize..1 << 40,
    ) {
        let room = |taken, free| saved_room(Bytes(taken), Some(Bytes(free)), None, Bytes(files));
        let now = room(taken, free);
        prop_assert!(now.0 <= taken + free - now.0);
        let more = more.min(free);
        prop_assert_eq!(room(taken + more, free - more), now);
    }
}

/// The copy of a conversation stays with it while a prompt goes on in it, and is brought up to date
/// after the answer.
#[test]
fn a_copy_stays_with_the_conversation_that_reads_on() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let read = [0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3];
        let mut idle = Idle::new(holding_saved(1, Bytes::mib(64)));
        idle.put(having_read(model, &read, &[6]), model);
        let mut desk = Desk { model, idle };
        let mut copying = Copying::new();
        while copying.slice(&mut desk) {}
        let copied = desk.idle.taken();
        assert!(copied > Bytes(0));

        let on = [&read[..], &[40, 1, 2, 12]].concat();
        let slot = Slots(NonZeroUsize::MIN);
        let taken = desk
            .idle
            .take(&prompt_of(&ids(&on), &[]), desk.model, slot, &FORM);
        let mut conversation = taken.unwrap();
        assert!(desk.idle.host.is_empty(), "the prompt goes on in it");
        assert_eq!(desk.idle.taken(), copied, "counted while it answers");
        assert!(!copying.slice(&mut desk), "no conversation rests");

        let Conversation { sequence, .. } = &mut conversation;
        desk.model
            .forward(&ids(&on[read.len()..]), sequence)
            .unwrap();
        assert!(!sequence.saving(), "out of date");
        let whole = sequence.copy_bytes();
        desk.idle.put(conversation, desk.model);
        assert_eq!(desk.idle.taken(), copied);
        while copying.slice(&mut desk) {}
        assert_eq!(desk.idle.taken(), whole);
    });
}

/// Copies made ahead take only room that saved conversations leave, and make room for one that a
/// prompt has leave the GPU before a saved one does.
#[test]
fn copies_made_ahead_take_no_saved_conversations_room() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let read = |first: u32| having_read(model, &[0, first, 6, 7, 8, 9, 2, 10], &[6]);
        let [one, two, three] = [20, 21, 22].map(read);
        let firsts = |idle: &Idle| -> Vec<u32> {
            (idle.host.iter())
                .map(|(saved, _)| saved.read[1].0)
                .collect()
        };
        let mut desk = Desk {
            model,
            idle: Idle::new(holding_saved(1, Bytes::mib(64))),
        };
        desk.idle.put(one, desk.model);
        desk.idle.leave(desk.model, 1);
        let each = desk.idle.taken().0;
        desk.idle.most = Some(Bytes(2 * each + each / 2));

        let mut copying = Copying::new();
        desk.idle.put(two, desk.model);
        while copying.slice(&mut desk) {}
        let both = desk.idle.taken();
        assert!(both > Bytes(each), "the second is copied");
        desk.idle.put(three, desk.model);
        while copying.slice(&mut desk) {}
        assert_eq!(desk.idle.taken(), both, "no room for the third");

        let mut three = desk.idle.gpu.pop().unwrap();
        desk.idle.shelve(desk.model, &mut three.conversation);
        assert_eq!(firsts(&desk.idle), [20, 22]);
        assert_eq!(desk.idle.taken(), Bytes(2 * each));
        desk.idle.leave(desk.model, 1);
        assert_eq!(firsts(&desk.idle), [22, 21]);
    });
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

    /// The least recently used conversations leave the GPU, as few as free the memory that lacks, or
    /// all of them where they hold less.
    #[test]
    fn the_least_recently_used_leave_until_the_memory_is_there(
        held in vec(0..100_usize, 0..6),
        lacks in 0..300_usize,
    ) {
        let held: Vec<Bytes> = held.into_iter().map(Bytes).collect();
        let leave = leaving(&held, Bytes(lacks));
        let freed = |count: usize| held[..count].iter().map(|bytes| bytes.0).sum::<usize>();
        prop_assert!(freed(leave) >= lacks || leave == held.len());
        prop_assert!(leave == 0 || freed(leave - 1) < lacks);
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

/// Has one conversation of the model read the prompts of `steps` in turn, its answers decoded with
/// drafts or without, and gives how each was read: from a start of the prompt its sequence
/// held, on to a new sequence's logits.
fn follows(tiny: &Tiny, with_drafts: bool, steps: &[Step]) -> Result<Vec<Read>, TestCaseError> {
    follows_marking(tiny, with_drafts, steps, SPACING, |_| Vec::new())
}

/// [`follows`] where the user turns of each prompt start where `users` says, and the conversation
/// marks in front of them as `spacing` says.
fn follows_marking(
    tiny: &Tiny,
    with_drafts: bool,
    steps: &[Step],
    spacing: Spacing,
    users: impl Fn(&[TokenId]) -> Vec<Position>,
) -> Result<Vec<Read>, TestCaseError> {
    let model = &tiny.model;
    let mut conversation =
        Conversation::new(model, drafts_of(model, tiny.drafter.as_ref(), with_drafts));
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
        let asked = prompt_of(&prompt, &users(&prompt));
        let offered = conversation.offer(&asked, &model.marks(&conversation.sequence), &FORM);
        let (held, marks) = conversation.resume(&asked, model, &FORM);
        let held = held.0 as usize;
        prop_assert_eq!(
            offered.keeps,
            held,
            "the tokens a conversation offers to keep"
        );
        prop_assert_eq!(&conversation.read[..], &prompt[..held]);
        let logits = conversation
            .feed(&prompt[held..], Phase::Answer, Needs::All, model, &marks)
            .unwrap();
        let fresh = model.forward(&prompt, &mut model.sequence()).unwrap();
        tiny.assert_agree(logits.all(), &fresh, &format!("{prompt:?} from {held}"));
        prop_assert!(conversation.marked.len() <= ENDS);
        for token in answer {
            conversation
                .feed(
                    slice::from_ref(token),
                    Phase::Answer,
                    Needs::All,
                    model,
                    &marks,
                )
                .unwrap();
        }
        conversation.settle(model, DraftCounts::default()).unwrap();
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
    on_each(|tiny| {
        for with_drafts in [false, true] {
            follows_each(tiny, with_drafts);
        }
        // Rounded otherwise, a token may pick other experts, which no bound on its logits holds.
        if tiny.exact() {
            follows_any(tiny);
        }
    });
}

/// Has a conversation of `tiny` read any prompts that follow one another.
fn follows_any(tiny: &Tiny) {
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
    proptest!(ProptestConfig::with_cases(4), |(steps in steps, with_drafts: bool, turns: bool)| {
        if turns {
            follows_marking(tiny, with_drafts, &steps, near, opened)?;
        } else {
            follows(tiny, with_drafts, &steps)?;
        }
    });
}

/// The prompts of `a_kept_conversation_reads_each_prompt_as_a_new_sequence_would`, read by a
/// conversation of `tiny` whose answers are decoded with drafts or without.
fn follows_each(tiny: &Tiny, with_drafts: bool) {
    let follows = |steps: &[Step]| follows(tiny, with_drafts, steps);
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

/// Has one conversation of `tiny` in the form [`ROLES`], marking in front of user turns as
/// `spacing` says, read each prompt of `asked` and feed its answer, and gives how many tokens of
/// each its sequence held; a model of exact logits answers each prompt as in a new sequence.
fn held(tiny: &Tiny, spacing: Spacing, asked: &[Asked]) -> Vec<usize> {
    let model = &tiny.model;
    let mut conversation = Conversation::new(model, None);
    conversation.spacing = spacing;
    let mut helds = Vec::new();
    for (prompt, users, answer) in asked {
        let (held, marks) = conversation.resume(&prompt_of(prompt, users), model, &ROLES);
        let held = held.0 as usize;
        assert_eq!(&conversation.read[..], &prompt[..held]);
        let logits = conversation
            .feed(&prompt[held..], Phase::Answer, Needs::All, model, &marks)
            .unwrap();
        if tiny.exact() {
            let fresh = model.forward(prompt, &mut model.sequence()).unwrap();
            tiny.assert_agree(logits.all(), &fresh, &format!("{prompt:?} from {held}"));
        }
        for token in answer {
            conversation
                .feed(
                    slice::from_ref(token),
                    Phase::Answer,
                    Needs::All,
                    model,
                    &marks,
                )
                .unwrap();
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
    on_each(|tiny| {
        let long = Spacing { rest: 100, ..CLOSE };
        assert_eq!(held(tiny, CLOSE, &instructed()), [0, 9, 18]);
        assert_eq!(held(tiny, long, &instructed()), [0, 0, 18]);
        let first = [0, 2, 10, 11, 1, 2, 20, 21, 1, 2, 3];
        let asked = [40, 41, 1, 2, 22, 23, 1, 2, 3];
        let edited = [40, 41, 1, 2, 25, 26, 27, 1, 2, 3];
        let after = |tail: &[u32]| ids(&[&first[..], tail].concat());
        let asked = [
            (ids(&first), at(&[5]), ids(&[40, 41, 1])),
            (after(&asked), at(&[5, 14]), ids(&[42, 1])),
            (after(&edited), at(&[5, 14]), Vec::new()),
        ];
        assert_eq!(held(tiny, long, &asked), [0, 14, 14]);
        let edits = [24, 25, 26].map(|word| {
            let turn = [40, 41, 1, 2, 22, word, 1, 2, 3];
            (after(&turn), at(&[5, 14]), Vec::new())
        });
        assert_eq!(held(tiny, long, &edits), [0, 0, 14]);
    });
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
    on_each(|tiny| {
        let model = &mut tiny.model;
        let prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
        let mut conversation = Conversation::new(model, None);
        let (_, marks) = conversation.resume(&prompt_of(&prompt, &[]), model, &FORM);
        let first = conversation
            .feed(&prompt, Phase::Answer, Needs::All, model, &marks)
            .unwrap();
        conversation.marked.clear();
        let (held, marks) = conversation.resume(&prompt_of(&prompt, &[]), model, &FORM);
        let held = held.0 as usize;
        assert!(held < prompt.len(), "{held}");
        let again = conversation
            .feed(&prompt[held..], Phase::Answer, Needs::All, model, &marks)
            .unwrap();
        assert_eq!(bits(again.all()), bits(first.all()));
    });
}

/// An answer's draft counts are those its decoding added to the conversation's: the counts of two
/// answers in turn, each of which read drafts, add up to the conversation's, field by field.
#[test]
fn an_answers_draft_counts_are_those_its_decoding_added() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let mut conversation =
            Conversation::new(model, drafts_of(model, tiny.drafter.as_ref(), true));
        let tokens = |ids: std::ops::Range<u32>| ids.map(TokenId).collect::<Vec<_>>();
        // Each turn's message goes on after the conversation, the answer before it included.
        let turns = [
            (tokens(3..6), tokens(6..9)),
            (tokens(9..11), tokens(11..14)),
        ];
        let [first, second] = turns.map(|(message, answer)| {
            let prompt = [&conversation.read[..], &message[..]].concat();
            let (held, marks) = conversation.resume(&prompt_of(&prompt, &[]), model, &FORM);
            let before = conversation.counts();
            conversation
                .feed(
                    &prompt[held.0 as usize..],
                    Phase::Answer,
                    Needs::All,
                    model,
                    &marks,
                )
                .unwrap();
            for token in &answer {
                conversation
                    .feed(
                        slice::from_ref(token),
                        Phase::Answer,
                        Needs::All,
                        model,
                        &marks,
                    )
                    .unwrap();
            }
            conversation.settle(model, before).unwrap()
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
    });
}

/// Each pick of a penalized answer sees the picks in front of it, those of its own step too: with
/// drafts the answer is the one without them, and it is another than without penalties.
#[test]
fn a_penalized_answer_is_the_same_with_drafts() {
    on_each(|tiny| {
        let (model, drafter) = (&mut tiny.model, tiny.drafter.as_ref());
        let prompt = ids(&[2, 3, 4, 5, 6]);
        let mut answered = |with_drafts, extra: &Value| {
            let mut conversation = Conversation::new(model, drafts_of(model, drafter, with_drafts));
            let (job, _events) = asking_for(prompt.clone(), 24, extra);
            answer(
                job,
                model,
                &mut conversation,
                &mut Idle::default(),
                &TOKENIZER,
                CONTEXT,
                &mut untold(),
            );
            (conversation.counts().read, conversation.read)
        };
        let (_, alone) = answered(false, &PENALTIES);
        let (read, with_drafts) = answered(true, &PENALTIES);
        assert!(read > 0, "drafts read");
        assert_eq!(with_drafts, alone);
        assert_ne!(answered(false, &json!({})).1, alone);
    });
}

/// An answer in the form its request demands is the one without drafts, and a value of the schema. None of its
/// values holds white space, which a model of random weights writes up to the limit.
#[test]
fn a_demanded_form_holds_with_drafts_as_without() {
    let values = ["aabbababba", "abbabaabab", "babaabbaab", "bbaabababa"];
    let schema = json!({"enum": values});
    let format = json!({"type": "json_schema", "json_schema": {"name": "a", "schema": schema}});
    let demanding = json!({"response_format": format});
    on_each(|tiny| {
        let (model, drafter) = (&mut tiny.model, tiny.drafter.as_ref());
        let prompt = ids(&[2, 3, 4, 5, 4, 5]);
        let mut answered = |with_drafts| {
            let mut conversation = Conversation::new(model, drafts_of(model, drafter, with_drafts));
            let (job, events) = asking_for(prompt.clone(), 50, &demanding);
            answer(
                job,
                model,
                &mut conversation,
                &mut Idle::default(),
                &TOKENIZER,
                CONTEXT,
                &mut untold(),
            );
            (conversation.counts().read, conversation.read, sent(events))
        };
        let (_, alone, events) = answered(false);
        let (read, with_drafts, told) = answered(true);
        assert!(read > 0, "drafts read");
        assert_eq!((with_drafts, told), (alone, events.clone()));
        let texts = events.iter().map(|event| match event {
            Event::Text(text) => text.as_str(),
            Event::Finish { reason, .. } if *reason == FinishReason::Stop => "",
            other => panic!("{other:?}"),
        });
        let value: String = serde_json::from_str(&texts.collect::<String>()).unwrap();
        assert!(values.contains(&value.as_str()), "{value}");
    });
}

/// Where the form leaves no choice the answer is read ahead.
#[test]
fn an_answer_without_a_choice_takes_fewer_passes() {
    let whole = "abababababababab";
    let schema = json!({"type": "json_schema", "json_schema": {"schema": {"const": whole}}});
    on_each(|tiny| {
        let (model, drafter) = (&mut tiny.model, tiny.drafter.as_ref());
        let mut conversation = Conversation::new(model, drafts_of(model, drafter, true));
        let demanding = json!({"response_format": schema});
        let (job, events) = asking_for(ids(&[2, 3, 4, 5]), 50, &demanding);
        answer(
            job,
            model,
            &mut conversation,
            &mut Idle::default(),
            &TOKENIZER,
            CONTEXT,
            &mut untold(),
        );
        let texts = sent(events).into_iter().filter_map(|event| match event {
            Event::Text(text) => Some(text),
            _ => None,
        });
        assert_eq!(texts.collect::<String>(), format!("\"{whole}\""));
        let counts = conversation.counts();
        assert!(counts.kept > 0, "{counts:?}");
    });
}

/// The token a limit ends the reasoning with stands where the pick would: the drafts read past it
/// are dropped, and the answer is the one without drafts.
#[test]
fn a_limit_ends_the_reasoning_with_drafts_as_without() {
    on_each(|tiny| {
        let (model, drafter) = (&mut tiny.model, tiny.drafter.as_ref());
        let tokenizer = Arc::new(thinker());
        let template = ChatTemplate::new(String::new(), "", "").unwrap();
        let form = Arc::new(Form::of(&template, Arc::clone(&tokenizer)));
        let prompt = [&ids(&[2, 3, 4, 5])[..], &[BEGIN]].concat();
        let mut answered = |with_drafts, most: usize| {
            // The biases keep the model from ending its reasoning or its answer itself.
            let extra = json!({
                "chat_template_kwargs": {"enable_thinking": true},
                "reasoning_budget_tokens": most,
                "logit_bias": {"1": -100, "40": -100},
            });
            let mut conversation = Conversation::new(model, drafts_of(model, drafter, with_drafts));
            let (job, _events) = asking_for(prompt.clone(), 16, &extra);
            let form = Arc::clone(&form);
            answer(
                Job { form, ..job },
                model,
                &mut conversation,
                &mut Idle::default(),
                &tokenizer,
                CONTEXT,
                &mut untold(),
            );
            (conversation.counts(), conversation.read)
        };
        for most in [1, 3] {
            let (_, alone) = answered(false, most);
            let ends = alone.iter().position(|&token| token == END);
            assert_eq!(ends, Some(prompt.len() + most), "{alone:?}");
            let (counts, with_drafts) = answered(true, most);
            assert!(counts.kept < counts.drafted, "drafts dropped: {counts:?}");
            assert_eq!(with_drafts, alone, "a limit of {most}");
        }
    });
}

/// A prompt that parts within the prompt before it shows whether the conversation's prompts hold
/// a trailer, and one that goes on after it that they hold none; the same prompt again shows
/// nothing.
#[test]
fn where_a_prompt_parts_shows_whether_prompts_hold_a_trailer() {
    on_each(|tiny| {
        let model = &mut tiny.model;
        let [first, second, _] = trailed();
        let read = [&first[..], &ids(&[30])].concat();
        let shown = |known: Option<Trailer>, prompt: &[TokenId]| {
            let mut conversation = Conversation::new(model, None);
            conversation.read.clone_from(&read);
            conversation.marked.push((Position(5), Vec::new()));
            conversation.trailer = known;
            let shared = (read.iter().zip(prompt))
                .take_while(|(read, token)| read == token)
                .count();
            conversation.notice(shared, &prompt_of(prompt, &[]), &FORM);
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
    });
}

/// A prompt whose second user turn holds `picture`, where one is given, as tokens that are alike for every
/// picture; a third user turn follows where it is `later`.
fn showing(picture: Option<u8>, later: bool) -> Prompt {
    let tokens = [
        0, 5, 2, 10, 1, 2, 4, 4, 4, 11, 1, 2, 3, 40, 1, 2, 12, 1, 2, 3,
    ];
    let (tokens, users) = if later {
        (&tokens[..], &[2, 5, 15][..])
    } else {
        (&tokens[..13], &[2, 5][..])
    };
    let mut prompt = prompt_of(&ids(tokens), &at(users));
    if let Some(picture) = picture {
        prompt
            .pictures
            .put(Position(6)..Position(9), PictureId([picture; 32]));
    }
    prompt
}

/// A conversation of `model` that has read `prompt` with marks at its user turns.
fn having_seen(model: &Model, prompt: &Prompt) -> Conversation<'static, 'static> {
    let mut conversation = Conversation::new(model, None);
    conversation.spacing = CLOSE;
    let (_, marks) = conversation.resume(prompt, model, &FORM);
    (conversation.feed(&prompt.tokens, Phase::Answer, Needs::All, model, &marks)).unwrap();
    conversation
}

/// A conversation is read again from the turn of a picture that the prompt holds another of, or none, though
/// their tokens are the same, on the GPU as in host memory; and no trailer is seen in that.
#[test]
fn a_prompt_with_another_picture_is_read_from_in_front_of_it() {
    on_each(|tiny| {
        let model = &tiny.model;
        for (seen, asked, same) in [
            (Some(1), Some(1), true),
            (Some(1), Some(2), false),
            (Some(1), None, false),
            (None, Some(1), false),
        ] {
            for later in [false, true] {
                let mut conversation = having_seen(model, &showing(seen, false));
                let prompt = showing(asked, later);
                let saved = conversation.save(model).unwrap();
                let offered = saved.offer(&prompt, &saved.sequence.marks(), &FORM).keeps;
                let (held, _) = conversation.resume(&prompt, model, &FORM);
                let what = format!("{asked:?} after {seen:?}, later: {later}");
                assert_eq!(held, TokenCount(if same { 13 } else { 5 }), "{what}");
                assert_eq!(offered, held.0 as usize, "{what}");
                assert_eq!(conversation.trailer, None, "{what}");
            }
        }
    });
}

/// Of conversations alike but for a picture, a prompt goes on in the one that shows its own, and only a prompt
/// with a picture they show opens as one of them.
#[test]
fn a_prompt_goes_on_in_the_conversation_that_shows_its_picture() {
    on_each(|tiny| {
        let model = &tiny.model;
        let mut idle = Idle::new(holding(2));
        for picture in [1, 2] {
            idle.put(having_seen(model, &showing(Some(picture), true)), model);
        }
        let opens =
            [Some(1), Some(2), Some(3), None].map(|shown| idle.opens_as(&showing(shown, true)));
        assert_eq!(opens, [true, true, false, false]);
        let slots = Slots(NonZeroUsize::new(2).unwrap());
        for picture in [1, 2, 1] {
            let prompt = showing(Some(picture), true);
            let taken = idle.take(&prompt, model, slots, &FORM).unwrap();
            assert_eq!(taken.shared(&prompt), prompt.tokens.len(), "{picture}");
            idle.put(taken, model);
        }
    });
}

/// How many tokens of `prompt` the `conversation` of `model` has read, and the logits after the others, its pictures
/// encoded as `idle` does.
fn asked<'d, 'a>(
    idle: &mut Idle<'d, 'a>,
    conversation: &mut Conversation<'d, 'a>,
    prompt: &Prompt,
    model: &Model,
) -> (TokenCount, Vec<f32>) {
    let (held, marks) = conversation.resume(prompt, model, &FORM);
    idle.show(conversation, prompt, model);
    let tokens = &prompt.tokens[held.0 as usize..];
    let logits = conversation.feed(tokens, Phase::Answer, Needs::All, model, &marks);
    (held, logits.unwrap().into_all())
}

/// The tokens of a picture enter the model as the rows that the encoder makes of it, also where a conversation is read
/// again from its start. They are made once for a conversation, which sends the picture again with each prompt.
#[test]
fn a_conversation_has_its_pictures_encoded_once() {
    let files = deepseek41_files();
    let tiny = deepseek41(&files, &[]);
    let model = &tiny.model;
    let encoder = tiny_for(u32::try_from(files[0].config().dim).unwrap());
    let config = Sizes::from_metadata(encoder.metadata()).unwrap();
    let tokens = PictureTokens {
        row: TokenId(4),
        ends: None,
    };
    let sight = Sight::new(config.clone(), tokens);
    // A prompt with a picture `width` pixels wide, and `later` after it.
    let prompt = |width: u32, later: &[u32]| {
        let shown = vec![
            sight
                .look(&picture::sent(&picture::png(width, 24)))
                .unwrap(),
        ];
        let tokens = ids(&[&[0, 5, 2, 10, 1, 2, 4, 11, 1, 2, 3], later].concat());
        let (tokens, pictures) = sight.place(&tokens, &shown).unwrap();
        Prompt {
            tokens,
            pictures,
            shown,
            ..Prompt::default()
        }
    };
    let mut idle = Idle::new(holding(1));
    idle.encoding = Some(Encoding::new(&encoder, &config, None));
    let fresh = || Conversation::new(model, None);

    // As the rows of the encoder, given by hand.
    let (first, other) = (prompt(40, &[]), prompt(24, &[]));
    let mut conversation = fresh();
    let (_, answer) = asked(&mut idle, &mut conversation, &first, model);
    let mut by_hand = Encoder::open(&encoder).unwrap();
    by_hand.read(&encoder).unwrap();
    let [shown] = &first.shown[..] else {
        unreachable!("one picture")
    };
    let mut given = Given::default();
    let rows = by_hand.rows(&shown.patches(&config));
    given.give_in(
        shown.grid,
        first.pictures.places().next().unwrap(),
        rows.into(),
    );
    let mut plain = fresh();
    let (_, marks) = plain.resume(&first, model, &FORM);
    plain.sequence.give(given);
    let want = plain.feed(&first.tokens, Phase::Answer, Needs::All, model, &marks);
    assert_eq!(answer, want.unwrap().into_all());
    assert_ne!(answer, asked(&mut idle, &mut fresh(), &other, model).1);

    // The next prompt goes on without the encoder, and so does a read from the start.
    let next = prompt(40, &[40, 1, 2, 12, 1, 2, 3]);
    let (_, whole) = asked(&mut idle, &mut fresh(), &next, model);
    idle.encoding = None;
    let (held, went_on) = asked(&mut idle, &mut conversation, &next, model);
    assert_eq!(held, TokenCount::of(first.tokens.len()));
    tiny.assert_agree(&went_on, &whole, "the next prompt");
    conversation.restart(model);
    let (_, marks) = conversation.resume(&next, model, &FORM);
    let again = conversation.feed(&next.tokens, Phase::Answer, Needs::All, model, &marks);
    tiny.assert_agree(&again.unwrap().into_all(), &whole, "read again");
}

/// The token that begins a user's message in DeepSeek-V4.1's layout.
const USER: TokenId = TokenId(738);
/// The token that begins an answer there.
const ASSISTANT: TokenId = TokenId(739);
/// The token that begins a message of a role the test vocabulary lacks there, and any turn in the
/// layout of [`ROLES`].
const OTHER: TokenId = TokenId(2);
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

/// The picks of `layers` layers of `experts` experts of a model without a drafter.
fn counted(layers: usize, experts: usize) -> Counted {
    Counted {
        model: "model".into(),
        layers,
        experts,
        drafter: None,
    }
}

/// Without a file the shipped profile places the experts, and its counts within `START` start the learned one.
#[test]
fn a_learned_profile_starts_from_the_shipped_one() {
    let dir = tempfile::tempdir().unwrap();
    let open = |shipped| Learned::open(dir.path(), counted(2, 2), shipped).unwrap();
    let (learned, placing) = open(None);
    assert_eq!((learned.profile, placing), (profile(&[], 2), None));
    let shipped = profile(&[3 * START.0, START.0, 5, 7], 2);
    let (learned, placing) = open(Some(shipped.clone()));
    let start = profile(&[3 * START.0 / 4, START.0 / 4, 5, 7], 2);
    assert_eq!((learned.profile, placing), (start, Some(shipped)));
}

/// A job whose answer has up to six tokens, and the receiver of its events.
fn job() -> (Job, UnboundedReceiver<Event>) {
    asking((2..7).map(TokenId).collect(), 6)
}

/// Once serving ends, the learned profile's file holds the picks of all answers beside those it had,
/// also of one that a waiting job followed at once, and those of what drafts in rows of their own.
#[test]
fn every_answers_picks_are_in_the_learned_profiles_file() {
    on_each_counting(|tiny| {
        let Tiny { model, drafter, .. } = tiny;
        let experts = model.places().places()[0].len();
        let dir = tempfile::tempdir().unwrap();
        let layers = model.places().places().len();
        let open = |shipped| Learned::open(dir.path(), counted(layers, experts), shipped).unwrap();
        for count in [1, 2] {
            let (learned, _) = open(None);
            let (jobs, _events): (_, Vec<_>) = (0..count).map(|_| job()).unzip();
            let drafting = Drafting::of(model, drafter.as_ref(), ALL, CONTEXT).unwrap();
            serve(
                queued(jobs),
                model,
                &TOKENIZER,
                holding(1),
                Some(learned),
                None,
                None,
                Some(&drafting),
                untold(),
                &[],
                None,
                None,
            );
            let places = model.places();
            let left = places.take_picks();
            assert!(left.iter().flatten().all(|picks| *picks == Picks(0)));
            // The file places the experts, whatever profile is shipped.
            let written = open(Some(profile(&[], experts))).1.unwrap();
            for (layer, mut picked) in places.picked().into_iter().enumerate() {
                assert!(picked.iter().sum::<f64>() > 0.0, "picks in layer {layer}");
                // A row of the file has a count for each expert of the model's layers.
                picked.resize(experts, 0.0);
                let share = |id| written.share(layer, ExpertId(id));
                let shares: Vec<f64> = (0..experts).map(share).collect();
                assert_eq!(shares, picked, "layer {layer}, {count} answers");
            }
        }
    });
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
    on_each_counting(told_while_somebody_looks);
}

/// While an answer runs the board is told of the experts at its first step, and then again once somebody has looked and
/// what it holds has stood for a while.
#[test]
fn the_experts_are_told_during_an_answer_while_somebody_looks() {
    on_each_counting(told_during_an_answer);
}

/// Checks that of the experts of `tiny`, of which an answer with drafts picks in every layer.
fn told_during_an_answer<'d, 'a>(tiny: &'d mut Tiny<'a>) {
    let Tiny { model, drafter, .. } = tiny;
    let drafter: Option<&'d Network<'a>> = drafter.as_ref();
    let board = Arc::default();
    let mut teller = telling(&board);
    let (job, _events) = asking(ids(&[3, 1, 5]), 6);
    let drafting = Drafting::of(model, drafter, ALL, CONTEXT);
    let conversation = &mut Conversation::new(model, drafting);
    let idle = &mut Idle::default();
    answer(
        job,
        model,
        conversation,
        idle,
        &TOKENIZER,
        CONTEXT,
        &mut teller,
    );
    let version = || serde_json::to_value(board.stats()).unwrap()["experts_version"].as_u64();
    assert_eq!(version(), Some(1), "nobody has looked since the first step");

    let now = Instant::now() + STANDS;
    teller.during(model.places(), now);
    assert_eq!(version(), Some(1), "nobody has looked");
    let _ = board.experts(None);
    teller.during(model.places(), now);
    assert_eq!(told(&board).0, 2);
    teller.during(model.places(), now + STANDS / 2);
    assert_eq!(version(), Some(2), "told a moment ago");
    teller.during(model.places(), now + STANDS);
    let (version, held, picked) = told(&board);
    assert_eq!((version, picked), (3, vec![1_000_000; held.len()]));
    let _ = model.places().take_picks();
}

/// After each answer the ways experts go that it left unused are timed once more, each in a slice of its
/// own, and then no more until the next.
#[test]
fn ways_left_unused_are_timed_after_each_answer() {
    on_each_counting(|tiny| {
        let mut desk = Desk {
            model: &mut tiny.model,
            idle: Idle::default(),
        };
        let mut unused = Unused::new();
        for _ in ["the load", "an answer"] {
            assert!(unused.slice(&mut desk));
            while unused.slice(&mut desk) {}
            assert!(!unused.slice(&mut desk));
            unused.give_way();
        }
    });
}

/// Every step of an answer without drafts goes by a plan, of the first after the load as well and where the next
/// job already waits.
#[test]
fn answers_go_by_plans_from_their_first_step_on() {
    let gguf = tiny(LEVELS, VOCAB);
    let config = Config::from_metadata(gguf.metadata()).unwrap();
    let experts = config.layers.len() * config.moe.experts;
    for gpu in own_of_each_architecture() {
        let among = || among(&gguf, slice::from_ref(&gpu), false, experts / 2, 0);
        for jobs in 1..4 {
            let mut model = Model::Qwen4(Box::new(among()));
            trial::run(&model, TokenId(0)).unwrap();
            let asked = (1..=jobs).map(|job| asking(ids(&[3, job, 5]), 12));
            let (jobs, mut events): (Vec<Job>, Vec<_>) = asked.unzip();
            served(&mut model, jobs);
            let last = sent(events.pop().unwrap()).pop();
            let Some(Event::Finish { completion, .. }) = last else {
                panic!("{last:?}");
            };
            let planning = serde_json::to_value(model.places().planning()).unwrap();
            assert_eq!(planning["steps"], completion.0 - 1);
        }
    }
}

/// [`the_experts_are_told_between_answers_while_somebody_looks`] with the model of `tiny`.
fn told_while_somebody_looks<'d, 'a>(tiny: &'d mut Tiny<'a>) {
    let Tiny { model, drafter, .. } = tiny;
    let drafter: Option<&'d Network<'a>> = drafter.as_ref();
    let all: Vec<usize> = model.places().places().iter().map(Vec::len).collect();
    let layers = all.len();
    let board = Arc::default();
    let mut teller = telling(&board);
    let mut desk = Desk {
        model,
        idle: Idle::default(),
    };
    while teller.slice(&mut desk) {}
    let none = vec![0; layers];
    let some = vec![1_000_000; layers];
    assert_eq!(told(&board), (1, all.clone(), none));

    let answers = |teller: &mut Teller, desk: &mut Desk<'_, 'a, 'd, 'a>| {
        let (job, _events) = job();
        let drafting = Drafting::of(desk.model, drafter, ALL, CONTEXT);
        let conversation = &mut Conversation::new(desk.model, drafting);
        let idle = &mut desk.idle;
        let mut elsewhere = untold();
        let answered = answer(
            job,
            desk.model,
            conversation,
            idle,
            &TOKENIZER,
            CONTEXT,
            &mut elsewhere,
        );
        let _ = desk.model.places().take_picks();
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

/// Reads every draft of a block at every step.
const ALL: Chooser = Chooser::Always(Plan::Chances {
    read: 0.0,
    make: 0.0,
});

/// Answers a job that asks for up to `most` tokens after `prompt` in `conversation` of `model`; gives what the
/// answer came to and its events.
fn turn(
    model: &mut Model,
    conversation: &mut Conversation<'_, '_>,
    prompt: Vec<TokenId>,
    most: u32,
) -> (Answered, Vec<Event>) {
    let (job, events) = asking(prompt, most);
    let idle = &mut Idle::default();
    let answered = answer(
        job,
        model,
        conversation,
        idle,
        &TOKENIZER,
        CONTEXT,
        &mut untold(),
    );
    (answered, sent(events))
}

/// A prompt that goes on after what `conversation` read, with `token`.
fn after(conversation: &Conversation<'_, '_>, token: u32) -> Vec<TokenId> {
    [&conversation.read[..], &[TokenId(token)]].concat()
}

/// Has a read of the next pass of `model` give up waiting.
fn give_up(model: &mut Model) {
    match model {
        Model::Qwen4(model) => model.give_up(),
        _ => unreachable!("a Qwen4 model"),
    }
}

/// A step that found a GPU full is taken again for as long as memory is freed for it, and one whose read gave up
/// waiting once; one that failed for another reason is not, and has no memory freed.
#[test]
fn a_step_goes_again_while_memory_is_freed_for_it() {
    for freed in 0..4 {
        let (mut left, mut gave_up, mut taken) = (freed, false, 0);
        let mut make_way = || {
            let some = left > 0;
            left -= usize::from(some);
            some
        };
        while goes_again(&full(), &mut gave_up, &mut make_way) {
            taken += 1;
            assert_eq!(
                goes_again(&GpuError::GaveUp, &mut gave_up, || unreachable!()),
                taken == 1
            );
        }
        assert_eq!(taken, freed);
    }
    let other = GpuError::Shape(String::new());
    assert!(!goes_again(&other, &mut false, || unreachable!()));
}

/// Wherever in a turn the GPUs are full and stay so, the turn ends as too long, or at its length once its answer
/// began, and the conversation then reads the prompt as a new one does: with drafts and without.
#[test]
fn full_gpus_end_a_turn_and_no_more() {
    let prompt = ids(&[0, 5, 6, 7, 8, 9, 2, 10, 11, 1, 2, 3]);
    let read = |tiny: &Tiny, conversation: &mut Conversation| {
        let (_, marks) = conversation.resume(&prompt_of(&prompt, &[]), &tiny.model, &FORM);
        let left = &prompt[conversation.read.len()..];
        let logits = conversation.feed(left, Phase::Answer, Needs::All, &tiny.model, &marks);
        logits.unwrap().all().to_vec()
    };
    let check = |tiny: &mut Tiny| {
        for with_drafts in [true, false] {
            let new = |tiny: &Tiny| {
                let drafts = drafts_of(&tiny.model, None, with_drafts);
                Conversation::new(&tiny.model, drafts)
            };
            let want = read(tiny, &mut new(tiny));
            let mut allocations = 0;
            loop {
                let mut conversation = new(tiny);
                let ((answered, events), full) = full_after(allocations, || {
                    turn(&mut tiny.model, &mut conversation, prompt.clone(), 6)
                });
                let what = format!("full after {allocations}, drafts {with_drafts}");
                if let [Event::TooLong { prompt: told, .. }] = &events[..] {
                    assert!(full, "{what}");
                    assert_eq!(*told, TokenCount::of(prompt.len()), "{what}");
                } else {
                    let (reason, tokens) = answered.finish.expect(&what);
                    assert_eq!(reason, FinishReason::Length, "{what}");
                    let whole = tokens.0 == 6;
                    assert!(whole || full && tokens.0 > 0, "{what}: {tokens:?}");
                }
                tiny.assert_agree(&read(tiny, &mut conversation), &want, &what);
                if !full {
                    break;
                }
                allocations += 1 + allocations / 4;
            }
        }
    };
    each_of(&QWEN4, check);
    on_each_counting(check);
}

/// An answer goes on where a read of its prompt gave up, before the conversation has a mark and
/// after, as if none had: with drafts and without.
#[test]
fn an_answer_goes_on_after_a_read_that_gave_up() {
    each_of(&QWEN4, |tiny| {
        let Tiny { model, drafter, .. } = tiny;
        for drafts in [true, false] {
            let drafting = || Drafting::of(model, drafter.as_ref(), ALL, CONTEXT);
            let drafting = drafts.then(drafting).flatten();
            let mut conversation = Conversation::new(model, drafting);
            let mut prompt: Vec<TokenId> = (2..7).map(TokenId).collect();
            for next in [9, 11] {
                give_up(model);
                let (answered, events) = turn(model, &mut conversation, prompt.clone(), 6);
                let plain = alone(model, prompt, 6);
                assert_eq!(apart(events).0, apart(plain).0, "{drafts}");
                assert_eq!(answered.drafted.0 > 0, drafts);
                prompt = after(&conversation, next);
            }
        }
    });
}

/// Where a read gives up inside an answer, the conversation goes back to its prompt's end and gives
/// the logits a conversation gives whose reads all ran, there and after the next token.
#[test]
fn a_conversation_reads_its_answer_again_after_a_read_that_gave_up() {
    each_of(&QWEN4, |tiny| {
        let prompt = ids(&[0, 5, 6, 7, 8]);
        for (with_drafts, answered) in [(true, 1), (true, 4), (false, 1), (false, 4)] {
            let [(mut whole, marks), (mut conversation, _)] = [(); 2].map(|()| {
                let drafts = drafts_of(&tiny.model, tiny.drafter.as_ref(), with_drafts);
                let mut conversation = Conversation::new(&tiny.model, drafts);
                let (_, marks) = conversation.resume(&prompt_of(&prompt, &[]), &tiny.model, &FORM);
                let read =
                    conversation.feed(&prompt, Phase::Answer, Needs::All, &tiny.model, &marks);
                read.unwrap();
                (conversation, marks)
            });
            let answer = ids(&[20, 33, 21, 34, 22][..=answered]);
            let want: Vec<Logits> = (answer.chunks(1))
                .map(|token| whole.feed(token, Phase::Answer, Needs::All, &tiny.model, &marks))
                .collect::<Result<_, _>>()
                .unwrap();

            let (before, [last, next]) = answer.split_last_chunk().unwrap();
            for token in before.chunks(1) {
                (conversation.feed(token, Phase::Answer, Needs::All, &tiny.model, &marks)).unwrap();
            }
            give_up(&mut tiny.model);
            let spoiled =
                conversation.feed(&[*last], Phase::Answer, Needs::All, &tiny.model, &marks);
            assert!(matches!(spoiled, Err(GpuError::GaveUp)), "{spoiled:?}");
            let again = conversation.undo(&tiny.model);
            assert_eq!(again, answer[..answered], "the tokens after the prompt");
            assert_eq!(conversation.read, prompt);
            for (tokens, want) in [&again[..], &[*next]]
                .into_iter()
                .zip(&want[answered - 1..])
            {
                let got = conversation.feed(tokens, Phase::Answer, Needs::All, &tiny.model, &marks);
                tiny.assert_agree(
                    got.unwrap().all(),
                    want.all(),
                    &format!("{with_drafts} {tokens:?}"),
                );
            }
        }
    });
}
