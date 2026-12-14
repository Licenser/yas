//! Qwen4's routed experts and its shared expert, all on one GPU.

use crate::gpu::{Buffer, Gpu, GpuError, GpuMatrix, int8_row_bytes};
use crate::qwen4::kernels::Kernels;
use crate::rows::Score;
use crate::weights::Weights;
use cudarc::driver::CudaSlice;

/// The experts of one layer: a router over the routed experts, which picks `used` a token, and a
/// shared expert every token passes through, gated by its own product with the token.
pub struct Moe<'a> {
    pub(crate) router: Weights<'a>,
    /// Each expert's gate, up and down matrices, on the GPU.
    pub(crate) experts: Vec<[Weights<'a>; 3]>,
    pub(crate) shared: [Weights<'a>; 3],
    pub(crate) shared_gate: Buffer<f32>,
    pub(crate) used: usize,
}

/// A token's pick: the expert, the token's place in the pass and the weight of its output.
type Pick = (usize, usize, f32);

impl Moe<'_> {
    /// The sum of each token's experts' outputs, weighed as the router says, and of its shared
    /// expert's output.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot do the work.
    pub fn apply(&self, kernels: &Kernels, x: &CudaSlice<f32>) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let dim = self.router.cols();
        let tokens = x.len() / dim;
        let logits = self.router.apply_on_gpu(gpu, x)?;
        let bias = gpu.zeros(self.router.rows())?;
        let rows = &kernels.rows;
        let (ids, weights) = rows.route(&logits, &bias, self.used, true, 1.0, Score::Softmax)?;
        let (ids, weights) = (gpu.download(&ids)?, gpu.download(&weights)?);
        let mut out = self.shared(kernels, x)?;
        let mut picks: Vec<Pick> = (ids.iter().zip(&weights).enumerate())
            .map(|(i, (&id, &w))| (id as usize, i / self.used, w))
            .collect();
        if tokens == 1 && self.single(gpu, &picks) {
            self.single_on_gpu(kernels, x, &picks, &mut out)?;
        } else {
            picks.sort_by_key(|&(expert, token, _)| (expert, token));
            self.grouped_on_gpu(kernels, x, &picks, &mut out)?;
        }
        Ok(out)
    }

    /// The shared expert's output, gated.
    fn shared(&self, kernels: &Kernels, x: &CudaSlice<f32>) -> Result<Buffer<f32>, GpuError> {
        let gpu = kernels.gpu;
        let [gate, up, down] = &self.shared;
        let tokens = x.len() / gate.cols();
        let mut hidden = gate.apply_on_gpu(gpu, x)?;
        let ups = up.apply_on_gpu(gpu, x)?;
        let ones = gpu.upload(&vec![1.0_f32; tokens])?;
        let rows = &kernels.rows;
        rows.activate(
            &mut hidden.slice_mut(..),
            &ups.slice(..),
            &ones.slice(..),
            0.0,
        )?;
        let shared = down.apply_on_gpu(gpu, &*hidden)?;
        let mut out = gpu.zeros(shared.len())?;
        kernels.add_gated(&mut out, &shared, x, &self.shared_gate)?;
        Ok(out)
    }

    fn matrices<'m>(&'m self, gpu: &Gpu, expert: usize) -> [&'m GpuMatrix; 3] {
        self.experts[expert]
            .each_ref()
            .map(|w| w.matrix_on(gpu).expect("experts on the GPU"))
    }

    /// Whether a single token's picks run in one launch a step.
    fn single(&self, gpu: &Gpu, picks: &[Pick]) -> bool {
        (0..3).all(|step| {
            let each: Vec<&GpuMatrix> = (picks.iter())
                .map(|&(e, _, _)| self.matrices(gpu, e)[step])
                .collect();
            gpu.multiplies_singles(&each)
        })
    }

    /// Adds a single token's experts' weighted outputs into `out`: a launch for each step.
    fn single_on_gpu(
        &self,
        kernels: &Kernels,
        x: &CudaSlice<f32>,
        picks: &[Pick],
        out: &mut CudaSlice<f32>,
    ) -> Result<(), GpuError> {
        let gpu = kernels.gpu;
        let dim = x.len();
        let [gates, ups, downs] = [0, 1, 2].map(|step| {
            (picks.iter())
                .map(|&(e, _, _)| self.matrices(gpu, e)[step])
                .collect::<Vec<&GpuMatrix>>()
        });
        let (count, hidden) = (picks.len(), gates[0].rows());
        let weights: Vec<f32> = picks.iter().map(|p| p.2).collect();
        let weights = gpu.upload(&weights)?;
        let rounded = gpu.rounded_to_int8(x, dim)?;
        // SAFETY: the products write every float before the activation reads it.
        let (mut gate, mut up) = unsafe {
            (
                gpu.unwritten::<f32>(count * hidden)?,
                gpu.unwritten::<f32>(count * hidden)?,
            )
        };
        gpu.single_int8_products(&gates, &rounded, 0, &mut gate)?;
        gpu.single_int8_products(&ups, &rounded, 0, &mut up)?;
        let rows = &kernels.rows;
        rows.activate(
            &mut gate.slice_mut(..),
            &up.slice(..),
            &weights.slice(..),
            0.0,
        )?;
        let activated = gpu.rounded_to_int8(&gate, hidden)?;
        // SAFETY: the products write every float before the sum reads it.
        let mut products = unsafe { gpu.unwritten::<f32>(count * dim) }?;
        gpu.single_int8_products(&downs, &activated, int8_row_bytes(hidden), &mut products)?;
        let order: Vec<u32> = (0..count)
            .map(|i| u32::try_from(i).expect("picks fit in u32"))
            .collect();
        rows.add_picks(&products, &*gpu.upload(&order)?, out, count)
    }

    /// Adds the experts' weighted outputs of each token into its row of `out`: `picks` sorted by
    /// expert, a launch for each step.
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
        let (rows, weights) = (gpu.upload(&rows)?, gpu.upload(&weights)?);
        let hidden = experts[0][0].rows();
        let halves = |step: usize| experts.iter().all(|m| gpu.halves(m[step].kind()));
        let step = |which: usize, x: &crate::gpu::TokenRows, listed, width: usize| {
            // SAFETY: the products write every row of the picks.
            let mut products = unsafe { gpu.unwritten::<f32>(count * width) }?;
            let each: Vec<&GpuMatrix> = experts.iter().map(|m| m[which]).collect();
            gpu.grouped(&each, &spans, x, listed, &mut products)?;
            Ok::<_, GpuError>(products)
        };
        let gate_rows = gpu.token_rows(&x.slice(..), dim, tokens, halves(0))?;
        let up_rows = (halves(1) != halves(0))
            .then(|| gpu.token_rows(&x.slice(..), dim, tokens, halves(1)))
            .transpose()?;
        let mut gate = step(0, &gate_rows, Some(&rows), hidden)?;
        let up = step(
            1,
            up_rows.as_ref().unwrap_or(&gate_rows),
            Some(&rows),
            hidden,
        )?;
        drop((gate_rows, up_rows));
        let row_kernels = &kernels.rows;
        row_kernels.activate(
            &mut gate.slice_mut(..),
            &up.slice(..),
            &weights.slice(..),
            0.0,
        )?;
        drop(up);
        let activated = gpu.token_rows(&gate.slice(..), hidden, count, halves(2))?;
        drop(gate);
        let products = step(2, &activated, None, dim)?;
        row_kernels.add_picks(&products, &*gpu.upload(&order)?, out, most)
    }
}
