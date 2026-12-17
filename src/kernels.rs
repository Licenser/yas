//! The kernels in each architecture's compiled modules, as the build script finds them there.

use std::ffi::CStr;

/// A kernel of a compiled module, by its name there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry(pub &'static CStr);

include!(concat!(env!("OUT_DIR"), "/kernels.rs"));
