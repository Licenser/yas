//! Qwen4's routed experts and its shared expert: the shared one on the GPU, the routed ones there
//! too or, where it has no room for them all, some in memory, which the host runs.

use crate::experts::{self, Expert, Picking, Router};
use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, MatrixTable, int8_row_bytes};
use crate::matrix::Matrix;
use crate::qwen4::kernels::{Kernels, Route};
use crate::qwen4::model::with_rows;
use crate::rows::Score;
use crate::weights::Weights;
use cudarc::driver::CudaSlice;

/// The experts of one layer: routed experts, of which a router picks some for each token, and a
/// shared expert every token passes through, gated by its own product with the token.
pub struct Moe<'a> {
    pub(crate) routed: Routed<'a>,
    pub(crate) shared: [Weights<'a>; 3],
    pub(crate) shared_gate: Buffer<f32>,
}

/// A layer's routed experts and their router.
pub(crate) enum Routed<'a> {
    /// Every expert on the GPU.
    Held(Held<'a>),
    /// Some experts in memory.
    Parted(experts::Moe<'a>),
}

/// A layer's routed experts on the GPU, and the router, which picks `used` a token.
pub(crate) struct Held<'a> {
    pub(crate) router: Weights<'a>,
    /// Each expert's gate, up and down matrices.
    pub(crate) experts: Vec<[Weights<'a>; 3]>,
    pub(crate) used: usize,
    /// Zeros, the router's bias.
    pub(crate) bias: Buffer<f32>,
    /// The experts in tables on the GPU, where it multiplies a single token with them in int8.
    pub(crate) picked: Option<Picked>,
}

/// A layer's experts' gate, up and down matrices in tables on the GPU, for a single token's picks
/// to multiply without the host.
pub struct Picked {
    /// The gates, then the ups, for one launch to multiply a token's picks with both.
    gates_ups: MatrixTable,
    downs: MatrixTable,
    /// For each count of tokens up to [`FEW`], their picks in their order, for `add_picks`.
    orders: Vec<Buffer<u32>>,
    /// Ones, the weights of the shared expert of each of up to [`FEW`] tokens.
    ones: Buffer<f32>,
}

impl Picked {
    /// The tables of `held`'s experts, where the GPU multiplies a single token with them in int8
    /// and their gates and ups are of one type and shape.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot hold the tables.
    pub(crate) fn of(held: &Held, gpu: &Gpu) -> Result<Option<Self>, GpuError> {
        let steps = [0, 1, 2].map(|step| {
            (held.experts.iter())
                .map(|e| e[step].matrix_on(gpu).expect("experts on the GPU"))
                .collect::<Vec<&GpuMatrix>>()
        });
        let [gates, ups, downs] = &steps;
        let shape = |m: &GpuMatrix| (m.kind(), m.rows(), m.cols());
        if !steps.iter().all(|step| gpu.multiplies_singles(&step[..1]))
            || shape(gates[0]) != shape(ups[0])
        {
            return Ok(None);
        }
        let order = |tokens: usize| -> Vec<u32> {
            (0..u32::try_from(tokens * held.used).expect("picks fit in u32")).collect()
        };
        Ok(Some(Self {
            gates_ups: gpu.matrix_table(&[&gates[..], &ups[..]].concat())?,
            downs: gpu.matrix_table(downs)?,
            orders: (1..=FEW)
                .map(|tokens| gpu.upload(&order(tokens)))
                .collect::<Result<_, _>>()?,
            ones: gpu.upload(&[1.0_f32; FEW])?,
        }))
    }

    /// The outputs of the experts `ids` names; each `per_row` picks share a row of `rounded`.
    fn on_gpu(
        &self,
        kernels: &Kernels,
        (rounded, stride, per_row): (&CudaSlice<u8>, usize, usize),
        ids: &CudaSlice<u32>,
        weights: &CudaSlice<f32>,
        dim: usize,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let (count, hidden) = (ids.len(), self.gates_ups.rows());
        // SAFETY: the products write every float before the activation reads it.
        let mut both = unsafe { gpu.unwritten::<f32>(2 * count * hidden) }?;
        let x = (stride, per_row);
        gpu.picked_int8_products(&self.gates_ups, ids, rounded, x, 2, &mut both)?;
        let (mut gate, up) = both.split_at_mut(count * hidden);
        let stride = int8_row_bytes(hidden);
        // SAFETY: the activation writes every group of every row.
        let mut activated = unsafe { gpu.unwritten::<u8>(count * stride) }?;
        let rows = &kernels.rows;
        rows.activate(
            &mut gate,
            &up.as_view(),
            &weights.slice(..),
            0.0,
            Some(&mut activated.slice_mut(..)),
        )?;
        // SAFETY: the products write every float before the sum reads it.
        let mut products = unsafe { gpu.unwritten::<f32>(count * dim) }?;
        let downs = &self.downs;
        gpu.picked_int8_products(downs, ids, &activated, (stride, 1), 1, &mut products)?;
        Ok(products)
    }
}

/// Most tokens of a pass whose experts the GPU picks and multiplies without the host.
pub const FEW: usize = 8;

/// A token's pick: the expert, the token's place in the pass and the weight of its output.
type Pick = (usize, usize, f32);

/// The output of a mixture of experts: summed, or a single token's in parts, which the write into
/// the streams sums.
pub enum Output {
    Summed(Buffer<f32>),
    /// The shared expert's output, ungated, and the picked experts' outputs, weighted, a row each.
    Parts {
        shared: Buffer<f32>,
        picked: Buffer<f32>,
    },
}

impl<'a> Moe<'a> {
    /// The layer with its routed experts' matrices, `experts`, to go some to the GPU and some to
    /// memory.
    pub(crate) fn parted(self, experts: &[[Matrix<'a>; 3]]) -> Self {
        let routed = match self.routed {
            Routed::Held(held) => {
                let picking = Picking {
                    score: Score::Softmax,
                    used: held.used,
                    scale: 1.0,
                    normalize: true,
                };
                let router = Router::new(held.router, vec![0.0; experts.len()], picking);
                let experts = experts.iter().map(|matrices| {
                    let [gate, up, down] = matrices.map(Weights::Mapped);
                    Expert::new(gate, up, down, 0.0)
                });
                Routed::Parted(experts::Moe::new(router, experts.collect(), None))
            }
            parted @ Routed::Parted(_) => parted,
        };
        Self { routed, ..self }
    }

    /// The matrices every token is multiplied with: the router's and the shared expert's.
    pub(crate) fn weights_mut(&mut self) -> impl Iterator<Item = &mut Weights<'a>> {
        let router: Vec<&mut Weights<'a>> = match &mut self.routed {
            Routed::Held(held) => vec![&mut held.router],
            Routed::Parted(parted) => parted.weights_mut().0.collect(),
        };
        router.into_iter().chain(&mut self.shared)
    }

    /// Whether a pass of `tokens` tokens multiplies them on `gpu` from their int8 rows, which
    /// [`Moe::apply`] then takes.
    #[must_use]
    pub fn takes_rows(&self, gpu: &Gpu, tokens: usize) -> bool {
        match &self.routed {
            Routed::Held(held) => tokens <= FEW && held.picked.is_some(),
            Routed::Parted(parted) => parted.reads_int8(gpu, tokens),
        }
    }

    /// The sum of each token's experts' outputs, weighed as the router says, and of its shared
    /// expert's output, gated by `shared_gate`; a single token's experts read its int8 row
    /// `x_rows` where given, its picks are `route` where its read routed it, and its output comes
    /// in parts where its shared expert multiplies it in int8 beside experts all on the GPU.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn apply(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
        route: Option<Route>,
    ) -> Result<Output, GpuError> {
        match &self.routed {
            Routed::Held(held) => self.apply_held(held, kernels, x, x_rows, route),
            Routed::Parted(parted) => {
                let (rows, tokens) = (&kernels.rows, with_rows(x, x_rows));
                let mut early = parted.start_on_gpu(rows, tokens)?;
                // The shared expert runs while the host waits for the routes.
                let ones = rows.ones(tokens.len() / self.shared[0].cols())?;
                early.add_to(self.shared(kernels, x, x_rows, &ones)?);
                let (out, _) = parted.finish_on_gpu(rows, tokens, early, None)?;
                Ok(Output::Summed(out))
            }
        }
    }

    /// [`Moe::apply`] with every routed expert on the GPU, `held`.
    fn apply_held(
        &self,
        held: &Held,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
        route: Option<Route>,
    ) -> Result<Output, GpuError> {
        let gpu = kernels.gpu;
        let dim = held.router.cols();
        let tokens = x.len() / dim;
        let rows = &kernels.rows;
        let route = move || {
            if let Some(Route { ids, weights }) = route {
                return Ok((ids, weights));
            }
            let logits = held.router.apply_on_gpu(gpu, x)?;
            rows.route(&logits, &held.bias, held.used, true, 1.0, Score::Softmax)
        };
        if let Some(picked) = held.picked.as_ref().filter(|_| tokens <= FEW) {
            let ours;
            let rounded = if let Some(rows) = x_rows {
                rows
            } else {
                ours = gpu.rounded_to_int8(x, dim)?;
                &ours
            };
            // A single token's picks all read its row; a few tokens' picks read their token's.
            let each = if tokens == 1 {
                (rounded, 0, 1)
            } else {
                (rounded, int8_row_bytes(dim), held.used)
            };
            // The shared expert reads the tokens alone, so it runs beside the routing and the picks.
            let (shared, products) = gpu.beside(
                || self.shared_int8(kernels, x, rounded, &picked.ones),
                || {
                    let (ids, weights) = route()?;
                    picked.on_gpu(kernels, each, &ids, &weights, dim)
                },
            )?;
            if let Some(shared) = shared {
                return Ok(Output::Parts {
                    shared,
                    picked: products,
                });
            }
            let mut out = self.shared(kernels, x, None, &picked.ones)?;
            rows.add_picks(
                &products,
                &picked.orders[tokens - 1].slice(..),
                &mut out,
                held.used,
            )?;
            return Ok(Output::Summed(out));
        }
        let (ids, weights) = route()?;
        let mut out = self.shared(kernels, x, None, &*rows.ones(tokens)?)?;
        let (ids, weights) = (gpu.download(&ids)?, gpu.download(&weights)?);
        let mut picks: Vec<Pick> = (ids.iter().zip(&weights).enumerate())
            .map(|(i, (&id, &w))| (id as usize, i / held.used, w))
            .collect();
        picks.sort_by_key(|&(expert, token, _)| (expert, token));
        held.grouped_on_gpu(kernels, x, &picks, &mut out)?;
        Ok(Output::Summed(out))
    }

    /// The shared expert's output for the tokens of `x`, gated, from their int8 rows `x_rows`
    /// where given and the GPU multiplies them so. `ones` holds a one for each token.
    fn shared(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        x_rows: Option<&CudaSlice<u8>>,
        ones: &CudaSlice<f32>,
    ) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let [gate, up, down] = &self.shared;
        let tokens = x.len() / gate.cols();
        let gated = |shared: &CudaSlice<f32>| {
            let mut out = gpu.zeros(shared.len())?;
            kernels.add_gated(&mut out, shared, x, &self.shared_gate)?;
            Ok(out)
        };
        if let Some(rounded) = x_rows
            && let Some(shared) = self.shared_int8(kernels, x, rounded, ones)?
        {
            return gated(&shared);
        }
        let mut hidden = gate.apply_on_gpu(gpu, x)?;
        let ups = up.apply_on_gpu(gpu, x)?;
        kernels.rows.activate(
            &mut hidden.slice_mut(..),
            &ups.slice(..),
            &ones.slice(..tokens),
            0.0,
            None,
        )?;
        gated(&*down.apply_on_gpu(gpu, &*hidden)?)
    }

    /// The shared expert's output for the tokens of `x`, ungated, from their int8 rows `rounded`,
    /// where the GPU multiplies them so: a single token's gate and up matrices in one launch.
    /// `ones` holds a one for each token.
    fn shared_int8(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        rounded: &CudaSlice<u8>,
        ones: &CudaSlice<f32>,
    ) -> Result<Option<Buffer<f32>>, GpuError> {
        let gpu = kernels.gpu;
        let [Some(gate), Some(up), Some(down)] = self.shared.each_ref().map(|w| w.matrix_on(gpu))
        else {
            return Ok(None);
        };
        let tokens = x.len() / gate.cols();
        if tokens > 1 {
            return Self::shared_few(kernels, [gate, up, down], x, rounded, ones);
        }
        if !(gpu.multiplies_singles(&[gate, up]) && gpu.multiplies_singles(&[down])) {
            return Ok(None);
        }
        let hidden = gate.rows();
        // SAFETY: each launch below writes every value of its output before the next reads it.
        let (mut both, mut hidden_rounded, mut shared) = unsafe {
            (
                gpu.unwritten::<f32>(2 * hidden)?,
                gpu.unwritten::<u8>(int8_row_bytes(hidden))?,
                gpu.unwritten::<f32>(down.rows())?,
            )
        };
        gpu.single_int8_products(&[gate, up], rounded, 0, &mut both.slice_mut(..))?;
        let (mut gates, ups) = both.split_at_mut(hidden);
        kernels.rows.activate(
            &mut gates,
            &ups.as_view(),
            &ones.slice(..1),
            0.0,
            Some(&mut hidden_rounded.slice_mut(..)),
        )?;
        gpu.single_int8_products(&[down], &hidden_rounded, 0, &mut shared.slice_mut(..))?;
        Ok(Some(shared))
    }

    /// A few tokens' shared expert's outputs, ungated, from their int8 rows `rounded`, where the
    /// GPU multiplies that many tokens with its matrices in one launch each step.
    fn shared_few(
        kernels: &Kernels,
        [gate, up, down]: [&GpuMatrix; 3],
        x: &CudaSlice<f32>,
        rounded: &CudaSlice<u8>,
        ones: &CudaSlice<f32>,
    ) -> Result<Option<Buffer<f32>>, GpuError> {
        let gpu = kernels.gpu;
        let tokens = x.len() / gate.cols();
        if !gpu.multiplies_one_row(&[gate, up], tokens) || !gpu.multiplies_one_row(&[down], tokens)
        {
            return Ok(None);
        }
        let hidden = gate.rows();
        // SAFETY: each product below writes every value of its output before the next reads it.
        let (mut gates, mut ups, mut hidden_rounded, mut shared) = unsafe {
            (
                gpu.unwritten::<f32>(tokens * hidden)?,
                gpu.unwritten::<f32>(tokens * hidden)?,
                gpu.unwritten::<u8>(tokens * int8_row_bytes(hidden))?,
                gpu.unwritten::<f32>(tokens * down.rows())?,
            )
        };
        gpu.one_row_int8_products(&[gate, up], rounded, tokens, &mut [&mut gates, &mut ups])?;
        kernels.rows.activate(
            &mut gates.slice_mut(..),
            &ups.slice(..),
            &ones.slice(..tokens),
            0.0,
            Some(&mut hidden_rounded.slice_mut(..)),
        )?;
        gpu.one_row_int8_products(&[down], &hidden_rounded, tokens, &mut [&mut shared])?;
        Ok(Some(shared))
    }
}

impl Held<'_> {
    fn matrices<'m>(&'m self, gpu: &Gpu, expert: usize) -> [&'m GpuMatrix; 3] {
        self.experts[expert]
            .each_ref()
            .map(|w| w.matrix_on(gpu).expect("experts on the GPU"))
    }

    fn grouped_on_gpu(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        picks: &[Pick],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.cols();
        let tokens = x.len() / dim;
        let (mut spans, mut experts) = (Vec::new(), Vec::new());
        let (mut rows, mut weights) = (Vec::new(), Vec::new());
        let mut per_token = vec![Vec::new(); tokens];
        for group in picks.chunk_by(|a, b| a.0 == b.0) {
            spans.push((rows.len(), group.len()));
            experts.push(self.matrices(gpu, group[0].0));
            for &(_, token, weight) in group {
                per_token[token].push(u32::try_from(rows.len()).expect("picks fit in u32"));
                rows.push(u32::try_from(token).expect("tokens fit in u32"));
                weights.push(weight);
            }
        }
        let most = per_token.iter().map(Vec::len).max().unwrap_or(0).max(1);
        let order: Vec<u32> = (per_token.iter())
            .flat_map(|p| {
                p.iter()
                    .copied()
                    .chain(std::iter::repeat(u32::MAX))
                    .take(most)
            })
            .collect();
        let count = rows.len();
        let weights = gpu.upload(&weights)?;
        let hidden = experts[0][0].rows();
        let steps = [0, 1, 2].map(|step| experts.iter().map(|m| m[step]).collect::<Vec<_>>());
        let forms = steps.each_ref().map(|matrices| gpu.form(matrices));
        let step = |which: usize, x: &crate::gpu::TokenRows, listed, width: usize| {
            // SAFETY: the products write every row of the picks.
            let mut products = unsafe { gpu.unwritten::<f32>(count * width) }?;
            gpu.grouped(&steps[which], &spans, x, listed, &mut products)?;
            Ok::<_, GpuError>(products)
        };
        let gate_rows = gpu.token_rows(&x.slice(..), dim, tokens, forms[0])?;
        let up_rows = (forms[1] != forms[0])
            .then(|| gpu.token_rows(&x.slice(..), dim, tokens, forms[1]))
            .transpose()?;
        let mut gate = step(0, &gate_rows, Some(&rows[..]), hidden)?;
        let up = step(
            1,
            up_rows.as_ref().unwrap_or(&gate_rows),
            Some(&rows[..]),
            hidden,
        )?;
        drop((gate_rows, up_rows));
        let row_kernels = &kernels.rows;
        row_kernels.activate(
            &mut gate.slice_mut(..),
            &up.slice(..),
            &weights.slice(..),
            0.0,
            None,
        )?;
        drop(up);
        let activated = gpu.token_rows(&gate.slice(..), hidden, count, forms[2])?;
        drop(gate);
        let products = step(2, &activated, None, dim)?;
        row_kernels.add_picks(&products, &gpu.upload(&order)?.slice(..), out, most)
    }
}
