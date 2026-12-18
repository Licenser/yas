//! The plain values a GPU's memory holds and its kernels take.

use half::f16;

/// A value that kernels take, and that copies to and from a GPU's memory, as its bytes.
///
/// # Safety
///
/// The type is laid out as the kernels declare it, and holds no references.
pub unsafe trait DeviceRepr {}

/// A value that zeroed memory holds.
///
/// # Safety
///
/// All its bytes zero are a value of the type.
pub unsafe trait ValidAsZeroBits {}

macro_rules! numbers {
    ($($number:ty),+) => {$(
        // SAFETY: a number, laid out alike on the host and the GPU.
        unsafe impl DeviceRepr for $number {}
        // SAFETY: zero.
        unsafe impl ValidAsZeroBits for $number {}
    )+};
}

numbers!(u8, u16, u32, u64, usize, i32, f16, f32);
