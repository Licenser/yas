//! The next-token layer as what drafts for GLM-5.4.

use super::memory::Remembered;
use super::model::Model;

crate::drafting::next_token::next_token!(Model, Remembered);
