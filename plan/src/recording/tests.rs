use super::{Draft, Recording, RecordingError, Run, Step, Took};
use crate::model::{LayerType, Model};
use crate::units::{
    Belief, Bytes, Chance, Cycle, ExpertId, ExpertIndex, Experts, Layer, Layers, Picks, Seconds,
    Tokens,
};

/// A model of 2 layers of 4 experts, of which each token picks 2.
fn model() -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(4),
        expert_bytes: vec![Bytes::mib(1); 2],
        own_bytes: Vec::new(),
        picks: Picks(2),
        chances: vec![Chance(1.0); 8],
        types: Vec::new(),
        own: Vec::new(),
    }
}

/// An answer whose prompt of three tokens is read in one pass, and whose two tokens follow; the
/// tracer ends with an empty line.
const ANSWER: &str = "\
Attaching 10 probes...
answer 3
pass 3 0
layer 0 3
0 1 3 7
layer 1 3
1 2 3 7
token 9 1
pass 1 3
layer 0 1
0 3 1 1
0 1 1 1
layer 1 1
1 0 1 1
1 2 1 1
token 8 0
pass 1 4
layer 1 1
1 1 1 1
1 3 1 1
layer 0 1
0 0 1 1
0 2 1 1
done

";

#[test]
fn the_tokens_of_answers_are_kept_and_prompts_left_out() {
    let recording = Recording::parse(ANSWER, &model()).unwrap();
    assert_eq!(recording.tokens().0, 2);
    let picks = |cycle, layer| recording.picks(Cycle(cycle), Layer(layer)).to_vec();
    let experts = |ids: [u32; 2]| ids.map(ExpertIndex).to_vec();
    assert_eq!(picks(0, 0), experts([3, 1]));
    assert_eq!(picks(0, 1), experts([0, 2]));
    // Layers may tell their picks in any order.
    assert_eq!(picks(1, 0), experts([0, 2]));
    assert_eq!(picks(1, 1), experts([1, 3]));
}

#[test]
fn a_recording_that_lost_picks_is_refused() {
    let lost = ANSWER.replace("1 0 1 1\n", "");
    let short = RecordingError::Picks {
        token: Cycle(0),
        layer: Layer(1),
        got: 1,
    };
    assert_eq!(Recording::parse(&lost, &model()), Err(short));
}

#[test]
fn a_recording_of_another_model_is_refused() {
    let other = ANSWER.replace("0 3 1 1", "0 4 1 1");
    let unknown = RecordingError::Unknown(ExpertId::new(0, 4));
    assert_eq!(Recording::parse(&other, &model()), Err(unknown));
}

#[test]
fn a_line_that_tells_nothing_is_refused_once_an_answer_began() {
    let broken = ANSWER.replace("1 2 1 1", "1 2");
    assert_eq!(
        Recording::parse(&broken, &model()),
        Err(RecordingError::Line(15))
    );
    assert_eq!(
        Recording::parse("nothing\n", &model()),
        Err(RecordingError::Empty)
    );
}

/// The model of [`model`] with a drafter's layer after its own.
fn drafting() -> Model {
    Model {
        layers: Layers(3),
        expert_bytes: vec![Bytes::mib(1); 3],
        own_bytes: Vec::new(),
        chances: vec![Chance(1.0); 12],
        types: vec![LayerType::Once, LayerType::Once, LayerType::Looped],
        own: Vec::new(),
        ..model()
    }
}

/// An answer of the tokens 5, 6, 7 and 8: a step from 5 makes the drafts 6 and 1 and reads both, of which
/// 6 hits, and a step from 7 goes without the drafter.
const DRAFTED: &str = "\
answer 3
token 5 1
draft
layer 2 1
2 0 1 1
2 1 1 1
layer 2 1
2 0 1 1
2 3 1 1
drafted
guess 6 900000
guess 1 250000
pass 3 3
layer 0 3
0 0 3 7
0 1 1 1
0 2 2 6
layer 1 3
1 3 3 7
1 0 1 4
1 1 2 3
step 9000000 2000000
token 6 0
token 7 0
pass 1 5
layer 0 1
0 0 1 1
0 3 1 1
layer 1 1
1 0 1 1
1 3 1 1
step 5000000 0
done
";

#[test]
fn a_step_tells_its_drafts_and_what_each_of_its_tokens_picked() {
    let recording = Recording::parse(DRAFTED, &drafting()).unwrap();
    assert_eq!(recording.tokens(), Tokens(3));
    let experts = |ids: [u32; 2]| ids.map(ExpertIndex).to_vec();
    let picks = |cycle, layer| recording.picks(Cycle(cycle), Layer(layer)).to_vec();
    assert_eq!(
        [picks(0, 0), picks(0, 1)],
        [experts([0, 1]), experts([3, 1])]
    );
    assert_eq!(
        [picks(1, 0), picks(1, 1)],
        [experts([0, 2]), experts([3, 1])]
    );
    assert_eq!(picks(2, 0), experts([0, 3]));
    assert_eq!(picks(0, 2), []);
    assert_eq!(
        [0, 1].map(|at| recording.thinking(Cycle(at))),
        [true, false]
    );

    let step = recording.step(Cycle(0)).unwrap();
    let draft = |belief, hit| Draft {
        belief: Belief(belief),
        hit,
    };
    assert_eq!(step.drafts, [draft(0.9, true), draft(0.25, false)]);
    let missed = recording.picks_of(step, Layer(1)).nth(2).unwrap();
    assert_eq!(missed, experts([3, 0]));
    let run = |ids: [u32; 2]| Run {
        layer: Layer(2),
        tokens: Tokens(1),
        picks: ids.map(|id| (ExpertIndex(id), Tokens(1))).to_vec(),
    };
    assert_eq!(step.runs, [run([0, 1]), run([0, 3])]);
    let took = Took {
        all: Seconds::ms(9.0),
        further: Seconds::ms(2.0),
    };
    assert_eq!(step.took, Some(took));

    // The second token was read by the step before, and the third begins one.
    assert_eq!(recording.step(Cycle(1)), None);
    assert!(recording.step(Cycle(2)).unwrap().drafts.is_empty());
}

#[test]
fn a_draft_past_the_end_of_its_answer_is_no_hit() {
    let next = DRAFTED.replace("answer 3\ntoken 5 1", "answer 3\ntoken 1 1");
    let both = Recording::parse(
        &(DRAFTED.replace("guess 1 ", "guess 7 ") + &next),
        &drafting(),
    );
    let both = both.unwrap();
    let hits = |cycle| {
        both.step(Cycle(cycle))
            .unwrap()
            .drafts
            .iter()
            .map(|draft| draft.hit)
            .collect::<Vec<_>>()
    };
    assert_eq!([hits(0), hits(3)], [[true, true], [true, false]]);
    // The last step of the first answer drafts what the second one begins with.
    let last = "token 7 0\ndraft\ndrafted\nguess 5 900000\npass";
    let ahead = DRAFTED.replace("token 7 0\npass", last) + DRAFTED;
    let ahead = Recording::parse(&ahead, &drafting()).unwrap();
    assert!(!ahead.step(Cycle(2)).unwrap().drafts[0].hit);
}

#[test]
fn a_recording_that_lost_a_pass_or_a_drafters_picks_is_refused() {
    let lost = DRAFTED.replace("pass 3 3", "pass 1 3");
    let unread = Err(RecordingError::Unread(Cycle(1)));
    assert_eq!(Recording::parse(&lost, &drafting()), unread);
    let short = RecordingError::Drafter {
        layer: Layer(2),
        tokens: Tokens(1),
        got: 1,
    };
    let lost = DRAFTED.replace("2 3 1 1\n", "");
    assert_eq!(Recording::parse(&lost, &drafting()), Err(short));
}

/// A drafter's layers may pick another number of experts than the model's own.
#[test]
fn a_drafters_layers_pick_as_many_as_they_do() {
    let fewer = DRAFTED.replace("2 1 1 1\n", "").replace("2 3 1 1\n", "");
    let recording = Recording::parse(&fewer, &drafting()).unwrap();
    let runs = &recording.step(Cycle(0)).unwrap().runs;
    assert!(
        runs.iter()
            .all(|run| run.picks == [(ExpertIndex(0), Tokens(1))])
    );
}

/// A layer whose experts all lie on its card may tell no picks; one that tells some tells all.
#[test]
fn a_layer_may_tell_no_picks_at_all() {
    let lines = ANSWER
        .lines()
        .filter(|line| !line.starts_with("1 ") && !line.starts_with("layer 1"));
    let untold: Vec<&str> = lines.collect();
    let recording = Recording::parse(&untold.join("\n"), &model()).unwrap();
    assert!(recording.tells(Layer(0)) && !recording.tells(Layer(1)));
    assert_eq!(recording.picks(Cycle(0), Layer(1)), []);
}

/// Making fewer drafts takes the runs of the drafter's layers for those alone.
#[test]
fn fewer_drafts_take_fewer_runs() {
    let run = |layer| Run {
        layer: Layer(layer),
        tokens: Tokens(1),
        picks: Vec::new(),
    };
    let step = Step {
        runs: [1, 2, 1, 2, 1, 2].map(run).to_vec(),
        ..Step::default()
    };
    let runs = |drafts| -> Vec<u32> { step.runs_for(drafts).map(|run| run.layer.0).collect() };
    assert_eq!([0, 1, 2].map(runs), [vec![], vec![1, 2], vec![1, 2, 1, 2]]);
}
