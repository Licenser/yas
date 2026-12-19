//! The next-token layer as what drafts for Qwen4.

use super::model::{Model, Remembered};

crate::drafting::next_token::next_token!(Model, Remembered);
