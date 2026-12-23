//! What the GLADOS page is told while it is open: GLADOS's scene several times a second, or how far the model's load
//! has come, and what the server has counted and measured. It goes on through loads and switches of the model, until
//! the server ends.

use super::ApiError;
use super::loading::Load;
use crate::progress::Past;
use crate::stats::Stats;
use axum::response::sse::Event;
use futures_util::{Stream, stream};
use serde::Serialize;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::Duration;
use tokio::time::{Instant, Interval, MissedTickBehavior, interval};
use yas_plan::scene::{Scene, loading};

/// The time between two scenes, over which the page has its drawing glide.
const PAUSE: Duration = Duration::from_millis(250);
/// How many scenes there are for each telling of the stats.
const SCENES: u32 = 8;

/// Something the page is told.
#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Told {
    /// GLADOS's work over the last while, once GLADOS has a machine.
    Scene(Option<Box<Scene>>),
    Stats(Box<Stats>),
    /// The load of the model that is to answer.
    Load(Box<Scene>),
    /// Why there is nothing of a model to tell.
    Away(String),
}

/// A page that is being told.
struct Page {
    load: Arc<Load>,
    pauses: Interval,
    /// How many scenes the model that answers was told by.
    scenes: u32,
    /// The load it was last told of, until it is told of the work of the model that came of it.
    past: Option<Past>,
    /// What it was told last, besides the stats.
    last: String,
    /// What is to be sent, the first first.
    due: VecDeque<String>,
}

impl Page {
    /// Has `told` sent, unless that is what the page shows already.
    fn tell(&mut self, told: &Told) -> Result<(), axum::Error> {
        let text = serde_json::to_string(told).map_err(axum::Error::new)?;
        if matches!(told, Told::Stats(_)) {
            self.due.push_back(text);
        } else if text != self.last {
            self.due.push_back(text.clone());
            self.last = text;
        }
        Ok(())
    }

    /// Has sent what there is to tell now.
    fn look(&mut self) -> Result<(), axum::Error> {
        match self.load.engine() {
            Ok(engine) => {
                let scene = engine.glados(PAUSE).scene.map(Box::new);
                // The load stays drawn for the moment that GLADOS takes to tell its machine.
                if scene.is_some() || self.past.is_none() || self.scenes >= SCENES {
                    self.past = None;
                    self.tell(&Told::Scene(scene))?;
                }
                if self.scenes.is_multiple_of(SCENES) {
                    self.tell(&Told::Stats(Box::new(engine.stats())))?;
                }
                self.scenes = self.scenes.wrapping_add(1);
                Ok(())
            }
            Err(away) => {
                self.scenes = 0;
                let load = matches!(away, ApiError::Loading).then(|| self.loading());
                self.tell(&match load.flatten() {
                    Some(scene) => Told::Load(Box::new(scene)),
                    None => Told::Away(away.to_string()),
                })
            }
        }
    }

    /// The load under way, once it is known which GPUs it goes to.
    fn loading(&mut self) -> Option<Scene> {
        let progress = self.load.progress()?;
        let same = self.past.take().filter(|past| past.is_of(&progress));
        let past = self.past.insert(same.unwrap_or_else(|| Past::of(progress)));
        Some(loading(&past.look(Instant::now().into_std())?))
    }
}

/// What a page is told of the models of `load`, from now until that ends.
pub(super) fn live(load: Arc<Load>) -> impl Stream<Item = Result<Event, axum::Error>> {
    let mut pauses = interval(PAUSE);
    pauses.set_missed_tick_behavior(MissedTickBehavior::Delay);
    let page = Page {
        load,
        pauses,
        scenes: 0,
        past: None,
        last: String::new(),
        due: VecDeque::new(),
    };
    stream::try_unfold(page, |mut page| async move {
        loop {
            if let Some(text) = page.due.pop_front() {
                return Ok(Some((Event::default().data(text), page)));
            }
            page.pauses.tick().await;
            if matches!(page.load.engine(), Err(ApiError::Ending)) {
                return Ok(None);
            }
            page.look()?;
        }
    })
}
