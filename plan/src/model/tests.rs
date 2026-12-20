use super::{LayerType, Model, ModelError};
use crate::units::{Bytes, Chance, Experts, Layer, Layers, Picks};

/// A model of 2 layers of 2 experts with layers of `types`.
fn typed(types: Vec<LayerType>) -> Model {
    Model {
        name: "test".to_owned(),
        layers: Layers(2),
        experts: Experts(2),
        expert_bytes: vec![Bytes::mib(1); 2],
        picks: Picks(1),
        chances: vec![Chance(1.0); 4],
        types,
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
