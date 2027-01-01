//! A model loaded and readied as the server does, for replays outside of one.

use crate::config::{Kept, TimedModel};
use crate::engine::choices::{Done, Passes};
use crate::engine::{self, Store, trial};
use crate::gpu::{Gpu, GpuError};
use crate::losses::TextError;
use crate::model::asked::{Asked, Drafts};
use crate::model::load::{Cards, LoadError, Loaded, Opened};
use crate::model::{Drafting, Model};
use crate::payoff::Chooser;
use crate::progress::LoadProgress;
use crate::prompt::{Prompter, PrompterError};
use crate::threads::{self, ThreadsError};
use crate::tokenizer::{Tokenizer, TokenizerError};
use crate::tokens::TokenId;
use std::cell::RefCell;
use std::path::Path;
use std::sync::Arc;

/// A model opened for replays, whose weights are yet to be read.
pub struct Opening {
    opened: Opened,
    tokenizer: Arc<Tokenizer>,
    prompter: Prompter,
    /// The token that the steps timed after the load go on from.
    first: TokenId,
    progress: Arc<LoadProgress>,
    /// What the GPUs know of their kernels from before, and where what they time goes.
    kept: Option<Kept>,
}

/// Why a model was not opened for replays.
#[derive(Debug, thiserror::Error)]
pub enum OpeningError {
    #[error("cannot start the engine's threads: {0}")]
    Threads(#[from] ThreadsError),
    #[error(transparent)]
    Model(#[from] LoadError),
    #[error("cannot read the model's tokenizer: {0}")]
    Tokenizer(#[from] TokenizerError),
    #[error("cannot read the model's chat template: {0}")]
    Prompter(#[from] PrompterError),
    #[error(transparent)]
    Text(#[from] TextError),
}

/// What replays share: the model, its GPUs, what writes its prompts, and how it drafts, if it does.
#[derive(Clone, Copy)]
pub struct Ready<'m, 'a> {
    pub model: &'m Model<'a>,
    pub gpus: &'m [Gpu],
    pub prompter: &'m Prompter,
    pub drafting: Option<&'m Drafting<'m, 'a>>,
    /// The passes that time the GPUs' launches, and where what they find goes.
    timing: &'m RefCell<(Passes<'m>, Option<Store>)>,
}

impl Ready<'_, '_> {
    /// Times all ways that passes had to choose from and that are yet to be timed, as a server does between answers.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn time_ways(&self) -> Result<(), GpuError> {
        for gpu in self.gpus {
            while gpu.time_tiles()? {}
        }
        let done = self.time_passes()?;
        let mut timing = self.timing.borrow_mut();
        if let Some(store) = timing.1.as_mut().filter(|_| done.passes > 0) {
            store.keep_all(self.gpus, &done);
        }
        Ok(())
    }

    /// Times all ways of the GPUs' launches that are yet to be timed in passes of the model, and gives what these came
    /// to.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when a GPU cannot do the work.
    pub fn time_passes(&self) -> Result<Done, GpuError> {
        let (passes, _) = &mut *self.timing.borrow_mut();
        while passes.step(self.model)? {}
        Ok(passes.take_done())
    }
}

impl Opening {
    /// Starts the engine's threads and opens the model at `path` with everything `asked` of it, whose prompts the
    /// chat template at `template` writes, or else its own.
    ///
    /// # Errors
    ///
    /// [`OpeningError`] when the threads have already started, or a file cannot be read or used.
    pub fn open(path: &Path, asked: Asked, template: Option<&Path>) -> Result<Self, OpeningError> {
        threads::start()?;
        Self::on_threads(path, asked, template)
    }

    /// As [`Opening::open`], where the engine's threads have started.
    ///
    /// # Errors
    ///
    /// [`OpeningError`] when a file cannot be read or used.
    pub fn on_threads(
        path: &Path,
        asked: Asked,
        template: Option<&Path>,
    ) -> Result<Self, OpeningError> {
        let progress = Arc::new(LoadProgress::default());
        let (opened, _) = Opened::open(path, asked, &progress)?;
        let metadata = opened.metadata();
        let tokenizer = Arc::new(Tokenizer::from_metadata(metadata)?);
        let first = tokenizer.bos().unwrap_or(tokenizer.eos());
        let prompter =
            Prompter::open(template, metadata, Arc::clone(&tokenizer), opened.context())?;
        Ok(Self {
            opened,
            tokenizer,
            prompter,
            first,
            progress,
            kept: None,
        })
    }

    /// Has the GPUs know what `kept` holds of their kernels, and it hold what they time.
    #[must_use]
    pub fn keeping(mut self, kept: Kept) -> Self {
        self.kept = Some(kept);
        self
    }

    /// What names the passes in which the model's kernels are timed.
    #[must_use]
    pub fn timed_model(&self) -> TimedModel {
        self.opened.timed_model()
    }

    /// What drafts for the model and how, if anything does.
    #[must_use]
    pub fn drafts(&self) -> Option<&Drafts> {
        self.opened.drafts()
    }

    /// The model's tokenizer.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// What writes the model's prompts.
    #[must_use]
    pub fn prompter(&self) -> &Prompter {
        &self.prompter
    }

    /// How far the load has come, and how fast it read the files.
    #[must_use]
    pub fn progress(&self) -> Arc<LoadProgress> {
        Arc::clone(&self.progress)
    }

    /// Loads the model, readies it for answers whose drafts `chooser` picks, and gives what `work` makes of it.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when a GPU cannot be opened, or the weights cannot be read or placed.
    pub fn with<R>(
        mut self,
        chooser: Chooser,
        work: impl FnOnce(Ready<'_, '_>) -> R,
    ) -> Result<R, LoadError> {
        let mut cards = self.opened.cards()?;
        if let Some(kept) = &self.kept {
            engine::know_kernels(&cards.gpus, kept);
        }
        self.opened.settle(&mut cards, self.kept.as_mut());
        self.on(&cards, chooser, work)
    }

    /// As [`Opening::with`], on `cards` that are open already, which keep to what they know of their kernels.
    ///
    /// # Errors
    ///
    /// [`LoadError`] when the weights cannot be read or placed.
    pub fn on<R>(
        mut self,
        cards: &Cards,
        chooser: Chooser,
        work: impl FnOnce(Ready<'_, '_>) -> R,
    ) -> Result<R, LoadError> {
        let store;
        let Loaded {
            model,
            drafter,
            holding,
            ..
        } = {
            let model = self.opened.timed_model();
            store = self.kept.take().map(|kept| Store { kept, model });
            self.opened.load(cards)?
        };
        threads::keep_engine_core();
        let drafting = Drafting::of(&model, drafter.as_ref(), chooser, holding.context);
        trial::after_load(&model, drafting.is_some(), self.first, &self.progress);
        let known = store
            .as_ref()
            .is_some_and(|store| store.has_timed(&cards.gpus));
        let passes = Passes::new(&cards.gpus, &self.tokenizer, model.context(), known);
        Ok(work(Ready {
            model: &model,
            gpus: &cards.gpus,
            prompter: &self.prompter,
            drafting: drafting.as_ref(),
            timing: &RefCell::new((passes, store)),
        }))
    }
}
