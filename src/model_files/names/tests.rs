use super::split;
use crate::model_files::fixture::{Spec, model, spec};
use crate::model_files::{Listing, MakeError, NumberFormat, Shape};
use proptest::prelude::*;

/// A matrix of `rows`, each two values that are its number.
fn numbered(name: &str, rows: std::ops::Range<u16>) -> Spec {
    let values = rows.clone().flat_map(|row| [f32::from(row); 2]);
    let bytes = values.flat_map(f32::to_le_bytes).collect();
    spec(name, NumberFormat::F32, &[2, rows.len() as u64], bytes)
}

proptest! {
    /// However a matrix is cut into parts, the matrices split from them follow one another in its rows; rows more than
    /// it has are refused.
    #[test]
    fn matrices_split_from_parts_follow_one_another(
        parts in prop::collection::vec(1_u16..9, 1..4),
        own in prop::collection::vec(1_usize..9, 1..6),
    ) {
        let mut end = 0;
        let specs: Vec<Spec> = (parts.iter().enumerate())
            .map(|(at, rows)| {
                end += rows;
                numbered(&format!("part.{at}"), end - rows..end)
            })
            .collect();
        let mut model = model(&[], &specs);
        let names: Vec<&str> = specs.iter().map(|part| &*part.name).collect();
        let named = own.iter().enumerate().map(|(at, rows)| (format!("own.{at}"), *rows));
        let mut listed = Listing::default();
        let made = split(&mut listed, &model.tensors, &names, named);
        if own.iter().sum::<usize>() > end.into() {
            prop_assert_eq!(made, Err(MakeError::Rows(names[names.len() - 1].to_owned())));
            return Ok(());
        }
        prop_assert_eq!(made, Ok(()));
        model.tensors = listed;
        let mut first = 0;
        for (at, rows) in own.iter().enumerate() {
            let got = model.tensor(&format!("own.{at}")).unwrap();
            let rows = u16::try_from(*rows).unwrap();
            prop_assert_eq!(got.shape, &Shape::from(vec![2, rows.into()]));
            prop_assert_eq!(&*got.bytes(), &*numbered("", first..first + rows).data);
            first += rows;
        }
    }
}
