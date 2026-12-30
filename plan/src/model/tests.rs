use super::{LayerType, Model, ModelError, Own};
use crate::example::repeating;
use crate::units::{Bytes, Chance, Experts, Layer, Layers, Picks};

/// A model of 2 layers of 2 experts with layers of `types`.
fn typed(types: Vec<LayerType>) -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(2),
        expert_bytes: vec![Bytes::mib(1); 2],
        own_bytes: Vec::new(),
        picks: Picks(1),
        chances: vec![Chance(1.0); 4],
        types,
        own: Vec::new(),
    }
}

/// A model lists a type for each layer, or none, and then each runs once a cycle.
#[test]
fn a_model_has_a_type_for_each_layer_or_for_none() {
    let none = typed(Vec::new());
    assert_eq!(none.check(), Ok(()));
    assert_eq!(none.layer_type(Layer(1)), LayerType::Once);
    let each = typed(vec![LayerType::Once, LayerType::Looped]);
    assert_eq!(each.check(), Ok(()));
    assert_eq!(each.layer_type(Layer(1)), LayerType::Looped);
    let short = typed(vec![LayerType::Looped]);
    assert_eq!(short.check(), Err(ModelError::Types { got: 1, want: 2 }));
}

/// An expert takes what is listed for it, else what its layer's largest does, and no more than that.
#[test]
fn an_expert_has_its_own_size_or_that_of_its_layer() {
    let mut model = typed(Vec::new());
    let each =
        |model: &Model| -> Vec<Bytes> { model.every().map(|one| model.bytes(one)).collect() };
    assert_eq!(each(&model), [Bytes::mib(1); 4]);
    let own = [3, 5, 7, 9].map(|kib| Bytes(kib << 10));
    model.own_bytes = own.to_vec();
    assert_eq!(model.check(), Ok(()));
    assert_eq!(each(&model), own);
    for wrong in [Bytes(0), Bytes::mib(2)] {
        model.own_bytes[2] = wrong;
        assert_eq!(model.check(), Err(ModelError::Bytes));
    }
    model.own_bytes.pop();
    let short = ModelError::OwnSizes { got: 3, want: 4 };
    assert_eq!(model.check(), Err(short));
}

/// A layer's own experts are at most as many as any may have, and only they have a chance.
#[test]
fn a_layer_has_chances_for_its_own_experts_alone() {
    let own = |experts, picks| Own {
        experts: Experts(experts),
        picks: Picks(picks),
    };
    let mut model = Model {
        own: vec![own(2, 1), own(1, 1)],
        ..typed(Vec::new())
    };
    assert_eq!(model.check(), Err(ModelError::Lacks(Layer(1))));
    model.chances[3] = Chance(0.0);
    assert_eq!(model.check(), Ok(()));
    assert_eq!(model.every().count(), 3);
    model.own[1] = own(3, 1);
    assert_eq!(model.check(), Err(ModelError::Lacks(Layer(1))));
    model.own.pop();
    assert_eq!(model.check(), Err(ModelError::Own { got: 1, want: 2 }));
}

/// A layer repeats one before it that runs once, and has no experts of its own.
#[test]
fn a_layer_repeats_one_before_it() {
    let three = || Model {
        layers: Layers(3),
        expert_bytes: vec![Bytes::mib(1); 3],
        chances: vec![Chance(1.0); 6],
        ..typed(Vec::new())
    };
    let model = repeating(three(), Layer(2), Layer(0));
    assert_eq!(model.check(), Ok(()));
    let owners = [0, 1, 2].map(|layer| model.owner(Layer(layer)).0);
    assert_eq!(owners, [0, 1, 0]);
    assert_eq!([0, 1, 2].map(|layer| model.runs(Layer(layer))), [2, 1, 0]);
    assert_eq!(model.every().count(), 4);
    let refused = Err(ModelError::Repeats(Layer(1)));
    for owner in [1, 2] {
        let model = repeating(three(), Layer(1), Layer(owner));
        assert_eq!(model.check(), refused, "{owner}");
    }
    let mut looped = repeating(three(), Layer(1), Layer(0));
    looped.types[0] = LayerType::Looped;
    assert_eq!(looped.check(), refused);
    let mut own = repeating(three(), Layer(1), Layer(0));
    own.own.clear();
    assert_eq!(own.check(), refused);
}
