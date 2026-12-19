//! The next-token layer as what drafts for Mistral 5.

use super::model::{Model, Remembered};

crate::drafting::next_token::next_token!(Model, Remembered);
