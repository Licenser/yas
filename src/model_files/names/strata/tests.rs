use crate::model_files::fixture::{model, spec};
use crate::model_files::names::mistral::tests::parameters;
use crate::model_files::{NumberFormat, Value};

/// A matrix of `rows` rows of `cols` values, each its row's number.
fn numbered(name: &str, cols: usize, rows: usize) -> crate::model_files::fixture::Spec {
    let rows = u16::try_from(rows).unwrap();
    let values = (0..rows).flat_map(|row| vec![f32::from(row); cols]);
    let bytes = values.flat_map(f32::to_le_bytes).collect();
    spec(name, NumberFormat::F32, &[cols as u64, rows.into()], bytes)
}

/// The rows of the matrix of a delta net's inputs come to queries, keys, values, gate, decay and rates, those
/// of each head update by update; the experts' sum has a norm that leaves it as it is.
#[test]
fn a_delta_nets_inputs_come_apart() {
    // Four heads of keys of 128 and of values of 64, each updated three times.
    let (queries, keys, values) = (4 * 128, 4 * 3 * 128, 4 * 3 * 64);
    let (gate, heads) = (4 * 64, 4);
    let convolved = queries + keys + values;
    let all = convolved + gate + heads + 3 * heads;
    let settings = [(
        "nemochonk.params_json".to_owned(),
        Value::String(parameters()),
    )];
    let model = model(
        &settings,
        &[
            numbered("tok_embeddings.weight", 1, 1),
            numbered("layers.0.attention.w_gdp_in.weight", 2, all),
            numbered("layers.0.attention.w_conv1d.weight", 4, convolved),
            numbered("layers.2.routed_expert_up_proj.weight", 256, 512),
        ],
    );
    let rows = |name: &str, cols: usize| -> Vec<usize> {
        let bytes = model.tensor(name).unwrap().bytes();
        let values = bytes.as_chunks::<4>().0.iter().step_by(cols);
        let row = |value: &[u8; 4]| format!("{}", f32::from_le_bytes(*value)).parse().unwrap();
        values.map(row).collect()
    };
    // Row `at` of `width` rows a head and update, stored from `from` on head by head.
    let by_update = |from: usize, width: usize| -> Vec<usize> {
        let row = |at: usize| {
            let (run, within) = (at / width, at % width);
            from + (run % heads * 3 + run / heads) * width + within
        };
        (0..3 * heads * width).map(row).collect()
    };
    let (k, v) = (by_update(queries, 128), by_update(queries + keys, 64));
    assert_eq!(rows("blk.0.attn_q.weight", 2), Vec::from_iter(0..queries));
    assert_eq!(rows("blk.0.attn_k.weight", 2), k);
    assert_eq!(rows("blk.0.attn_v.weight", 2), v);
    let after = convolved + gate;
    assert_eq!(
        rows("blk.0.attn_gate.weight", 2),
        Vec::from_iter(convolved..after)
    );
    assert_eq!(
        rows("blk.0.ssm_alpha.weight", 2),
        Vec::from_iter(after..after + heads)
    );
    assert_eq!(
        rows("blk.0.ssm_beta.weight", 2),
        by_update(after + heads, 1)
    );
    let whole = [Vec::from_iter(0..queries), k, v].concat();
    assert_eq!(rows("blk.0.ssm_conv1d.weight", 4), whole);
    assert_eq!(rows("blk.1.ffn_routed_norm.weight", 1), [1; 256]);
}
