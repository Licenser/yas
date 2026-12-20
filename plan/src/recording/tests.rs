use super::{Recording, RecordingError};
use crate::model::Model;
use crate::units::{Bytes, Chance, Cycle, ExpertId, ExpertIndex, Experts, Layer, Layers, Picks};

/// A model of 2 layers of 4 experts, of which each token picks 2.
fn model() -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(4),
        expert_bytes: vec![Bytes::mib(1); 2],
        picks: Picks(2),
        chances: vec![Chance(1.0); 8],
        types: Vec::new(),
    }
}

/// An answer whose prompt of three tokens is read in one pass, and whose two tokens follow; the
/// tracer ends with an empty line.
const ANSWER: &str = "\
Attaching 4 probes...
answer 3
pass 3 0
0 1 3
1 2 3
pass 1 3
0 3 1
0 1 1
1 0 1
1 2 1
pass 1 4
1 1 1
1 3 1
0 0 1
0 2 1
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
    let lost = ANSWER.replace("1 0 1\n", "");
    let short = RecordingError::Picks {
        token: Cycle(0),
        layer: Layer(1),
        got: 1,
    };
    assert_eq!(Recording::parse(&lost, &model()), Err(short));
}

#[test]
fn a_recording_of_another_model_is_refused() {
    let other = ANSWER.replace("0 3 1", "0 4 1");
    let unknown = RecordingError::Unknown(ExpertId::new(0, 4));
    assert_eq!(Recording::parse(&other, &model()), Err(unknown));
}

#[test]
fn a_line_that_tells_nothing_is_refused_once_an_answer_began() {
    let broken = ANSWER.replace("1 2 1", "1 2");
    assert_eq!(
        Recording::parse(&broken, &model()),
        Err(RecordingError::Line(10))
    );
    assert_eq!(
        Recording::parse("nothing\n", &model()),
        Err(RecordingError::Empty)
    );
}
