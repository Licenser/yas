//! The image encoder beside the model: it is loaded once a picture comes, and leaves some answers after the last one.

#[cfg(test)]
mod tests;

use crate::gpu::{Bytes, Gpu, GpuError};
use crate::model_files::ModelFiles;
use crate::prompt::pictures::Shown;
use crate::vision::config::Config;
use crate::vision::gpu::GpuEncoder;
use crate::vision::patches::Patches;
use crate::vision::{Encoder, LoadError};
use crate::weights::plan::ReadError;
use std::time::Instant;

/// How many answers in a row without a new picture the encoder stays loaded for.
const STAYS: u32 = 3;

/// Why a picture could not be encoded.
#[derive(Debug, thiserror::Error)]
pub enum EncodeError {
    #[error(transparent)]
    Load(#[from] LoadError),
    #[error(transparent)]
    Read(#[from] ReadError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
}

/// Encodes pictures for the model, by an encoder that takes memory only while pictures come.
pub struct Encoding<'a> {
    /// The encoder's file.
    files: &'a ModelFiles,
    config: &'a Config,
    /// The GPU that encodes; without one the CPU does.
    gpu: Option<&'a Gpu>,
    loaded: Option<Loaded<'a>>,
    /// The answers since the one before the last new picture.
    since: u32,
}

/// An encoder where it runs.
enum Loaded<'a> {
    Gpu(Box<GpuEncoder<'a>>),
    Cpu(Box<Encoder<'a>>),
}

impl<'a> Encoding<'a> {
    /// The encoder in `files`, with the settings `config`, on `gpu`, or else on the CPU; it is not loaded yet.
    #[must_use]
    pub fn new(files: &'a ModelFiles, config: &'a Config, gpu: Option<&'a Gpu>) -> Self {
        Self {
            files,
            config,
            gpu,
            loaded: None,
            since: 0,
        }
    }

    /// The rows that the tokens of `shown` enter the model as. The GPU makes them once `clear` has freed the memory
    /// that this takes there, and the CPU where the GPU cannot.
    ///
    /// # Errors
    ///
    /// [`EncodeError`] when the encoder cannot be read from its file.
    pub fn rows(
        &mut self,
        shown: &Shown,
        clear: impl FnOnce(&Gpu, Bytes),
    ) -> Result<Vec<f32>, EncodeError> {
        self.since = 0;
        let patches = shown.patches(self.config);
        if let Some(gpu) = self.gpu {
            clear(gpu, self.takes(&patches));
            match self.rows_on(gpu, &patches) {
                Ok(rows) => return Ok(rows),
                Err(err) => {
                    tracing::warn!("the CPU encodes a picture, as the GPU cannot: {err}");
                    self.leave();
                }
            }
            return Ok(self.read()?.rows(&patches));
        }
        let encoder = match self.loaded.take() {
            Some(Loaded::Cpu(encoder)) => encoder,
            _ => Box::new(self.read()?),
        };
        let rows = encoder.rows(&patches);
        self.loaded = Some(Loaded::Cpu(encoder));
        Ok(rows)
    }

    /// Counts an answer that has ended, and gives the encoder's memory back some after the last new picture.
    pub fn answered(&mut self) {
        self.since += 1;
        if self.since > STAYS && self.leave() {
            tracing::debug!("the image encoder left after {STAYS} answers without a new picture");
        }
    }

    /// Whether the encoder takes memory.
    #[must_use]
    pub const fn is_loaded(&self) -> bool {
        self.loaded.is_some()
    }

    /// Gives the encoder's memory back; gives whether it took any.
    pub fn leave(&mut self) -> bool {
        self.loaded.take().is_some()
    }

    /// The GPU memory that encoding `patches` takes beyond what the encoder holds.
    fn takes(&self, patches: &Patches) -> Bytes {
        let work = GpuEncoder::work(self.config, patches.rows * patches.columns);
        let weights = if self.is_loaded() {
            0
        } else {
            self.files.tensors().map(|(_, tensor)| tensor.size()).sum()
        };
        Bytes(work.0 + weights)
    }

    /// The rows of `patches`, by the encoder on `gpu`, which goes there first unless it is there.
    fn rows_on(&mut self, gpu: &'a Gpu, patches: &Patches) -> Result<Vec<f32>, EncodeError> {
        let encoder = if let Some(Loaded::Gpu(encoder)) = self.loaded.take() {
            encoder
        } else {
            let started = Instant::now();
            let encoder = Box::new(GpuEncoder::new(gpu, &Encoder::open(self.files)?)?);
            let (gpu, ms) = (gpu.ordinal(), started.elapsed().as_millis());
            tracing::info!("the image encoder is on GPU {gpu} after {ms} ms");
            encoder
        };
        let rows = encoder.rows(patches)?;
        self.loaded = Some(Loaded::Gpu(encoder));
        Ok(rows)
    }

    /// The encoder in host memory.
    fn read(&self) -> Result<Encoder<'a>, EncodeError> {
        let mut encoder = Encoder::open(self.files)?;
        encoder.read(self.files)?;
        Ok(encoder)
    }
}
