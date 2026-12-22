//! What tests need of rows in 4 bits.

use super::{read, row_bytes, write};

/// `row` written in 4 bits and read back.
pub fn kept(row: &[f32]) -> Vec<f32> {
    let mut bytes = vec![0; row_bytes(row.len())];
    write(row, &mut bytes);
    let mut out = vec![0.0; row.len()];
    read(&bytes, &mut out);
    out
}
