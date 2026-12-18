//! What the general code holds of a GPU's memory, queues and kernels: the same handles whatever API
//! runs the GPU, each a variant for that API.

use super::GpuError;
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, CudaView, CudaViewMut, DevicePtr, DevicePtrMut,
    DeviceRepr, LaunchArgs, LaunchConfig, PushKernelArg, SyncOnDrop,
};
use std::ops::RangeBounds;
use std::sync::Arc;

/// Values in a GPU's memory, freed when dropped.
#[derive(Debug)]
pub struct Slice<T>(SliceOf<T>);

#[derive(Debug)]
enum SliceOf<T> {
    Cuda(CudaSlice<T>),
}

/// A part of a [`Slice`], to read.
#[derive(Debug)]
pub struct View<'a, T>(ViewOf<'a, T>);

#[derive(Debug)]
enum ViewOf<'a, T> {
    Cuda(CudaView<'a, T>),
}

/// A part of a [`Slice`], to write.
#[derive(Debug)]
pub struct ViewMut<'a, T>(ViewMutOf<'a, T>);

#[derive(Debug)]
enum ViewMutOf<'a, T> {
    Cuda(CudaViewMut<'a, T>),
}

/// A queue of a GPU, which runs its work in order.
#[derive(Clone, Debug)]
pub struct Queue(QueueOf);

#[derive(Clone, Debug)]
enum QueueOf {
    Cuda(Arc<CudaStream>),
}

/// Orders a queue's later work after a use of memory by its address, once dropped.
#[derive(Debug)]
#[must_use]
pub struct Access<'a> {
    _held: AccessOf<'a>,
}

#[derive(Debug)]
enum AccessOf<'a> {
    Cuda { _sync: SyncOnDrop<'a> },
}

impl<T> Slice<T> {
    pub(crate) fn of_cuda(slice: CudaSlice<T>) -> Self {
        Self(SliceOf::Cuda(slice))
    }

    /// How many values it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            SliceOf::Cuda(slice) => slice.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range`, to read.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        match &self.0 {
            SliceOf::Cuda(slice) => View(ViewOf::Cuda(slice.slice(range))),
        }
    }

    /// The values in `range`, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => ViewMut(ViewMutOf::Cuda(slice.slice_mut(range))),
        }
    }

    /// The values before `mid` and those from it on, to write.
    pub fn split_at_mut(&mut self, mid: usize) -> (ViewMut<'_, T>, ViewMut<'_, T>) {
        match &mut self.0 {
            SliceOf::Cuda(slice) => {
                let (low, high) = slice.split_at_mut(mid);
                (
                    ViewMut(ViewMutOf::Cuda(low)),
                    ViewMut(ViewMutOf::Cuda(high)),
                )
            }
        }
    }

    /// The queue the memory belongs to.
    #[must_use]
    pub fn queue(&self) -> Queue {
        match &self.0 {
            SliceOf::Cuda(slice) => Queue(QueueOf::Cuda(Arc::clone(slice.stream()))),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'a>(&'a self, queue: &'a Queue) -> (u64, Access<'a>) {
        match (&self.0, &queue.0) {
            (SliceOf::Cuda(slice), QueueOf::Cuda(stream)) => {
                let (at, sync) = slice.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'a>(&'a mut self, queue: &'a Queue) -> (u64, Access<'a>) {
        match (&mut self.0, &queue.0) {
            (SliceOf::Cuda(slice), QueueOf::Cuda(stream)) => {
                let (at, sync) = slice.device_ptr_mut(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values, copied to the host once the work queued on them is done.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the copy or the work before it fails.
    pub fn to_vec(&self) -> Result<Vec<T>, GpuError>
    where
        T: DeviceRepr,
    {
        match &self.0 {
            SliceOf::Cuda(slice) => Ok(slice.stream().clone_dtoh(slice)?),
        }
    }

    /// The CUDA memory, of a slice of a CUDA GPU.
    pub(super) fn cuda(&self) -> &CudaSlice<T> {
        match &self.0 {
            SliceOf::Cuda(slice) => slice,
        }
    }

    pub(super) fn cuda_mut(&mut self) -> &mut CudaSlice<T> {
        match &mut self.0 {
            SliceOf::Cuda(slice) => slice,
        }
    }

    pub(super) fn into_cuda(self) -> CudaSlice<T> {
        match self.0 {
            SliceOf::Cuda(slice) => slice,
        }
    }
}

impl<T: DeviceRepr> Clone for Slice<T> {
    /// A copy in memory of its own, queued behind the work on the slice.
    fn clone(&self) -> Self {
        match &self.0 {
            SliceOf::Cuda(slice) => Self(SliceOf::Cuda(slice.clone())),
        }
    }
}

impl<'a, T> View<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewOf::Cuda(view) => view.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range` of the view.
    #[must_use]
    pub fn slice(&self, range: impl RangeBounds<usize>) -> Self {
        match &self.0 {
            ViewOf::Cuda(view) => Self(ViewOf::Cuda(view.slice(range))),
        }
    }

    /// The first `len` values of type `S` its bytes hold, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// The bytes are valid values of `S`.
    #[must_use]
    pub unsafe fn transmute<S>(&self, len: usize) -> Option<View<'a, S>> {
        match &self.0 {
            // SAFETY: as the caller ensures.
            ViewOf::Cuda(view) => unsafe { view.transmute(len) }.map(|v| View(ViewOf::Cuda(v))),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&self.0, &queue.0) {
            (ViewOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    pub(super) fn cuda(&self) -> &CudaView<'a, T> {
        match &self.0 {
            ViewOf::Cuda(view) => view,
        }
    }
}

impl<'a, T> ViewMut<'a, T> {
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.0 {
            ViewMutOf::Cuda(view) => view.len(),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[must_use]
    pub fn num_bytes(&self) -> usize {
        self.len() * size_of::<T>()
    }

    /// The values in `range` of the view, to read.
    pub fn slice(&self, range: impl RangeBounds<usize>) -> View<'_, T> {
        match &self.0 {
            ViewMutOf::Cuda(view) => View(ViewOf::Cuda(view.slice(range))),
        }
    }

    /// The first `len` values of type `S` its bytes hold, to write, if it holds as many bytes.
    ///
    /// # Safety
    ///
    /// Any bytes written are valid values of `T`.
    pub unsafe fn transmute_mut<S>(&mut self, len: usize) -> Option<ViewMut<'_, S>> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            ViewMutOf::Cuda(view) => {
                unsafe { view.transmute_mut(len) }.map(|v| ViewMut(ViewMutOf::Cuda(v)))
            }
        }
    }

    /// All its values, to read.
    #[must_use]
    pub fn as_view(&self) -> View<'_, T> {
        match &self.0 {
            ViewMutOf::Cuda(view) => View(ViewOf::Cuda(view.as_view())),
        }
    }

    /// The values' address, read by the work `queue` runs before the access drops.
    pub fn device_ptr<'b>(&'b self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&self.0, &queue.0) {
            (ViewMutOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    /// The values in `range` of the view, to write.
    pub fn slice_mut(&mut self, range: impl RangeBounds<usize>) -> ViewMut<'_, T> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => ViewMut(ViewMutOf::Cuda(view.slice_mut(range))),
        }
    }

    /// The values' address, written by the work `queue` runs before the access drops.
    pub fn device_ptr_mut<'b>(&'b mut self, queue: &'b Queue) -> (u64, Access<'b>) {
        match (&mut self.0, &queue.0) {
            (ViewMutOf::Cuda(view), QueueOf::Cuda(stream)) => {
                let (at, sync) = view.device_ptr_mut(stream);
                (
                    at,
                    Access {
                        _held: AccessOf::Cuda { _sync: sync },
                    },
                )
            }
        }
    }

    pub(super) fn cuda_mut(&mut self) -> &mut CudaViewMut<'a, T> {
        match &mut self.0 {
            ViewMutOf::Cuda(view) => view,
        }
    }
}

/// A kernel loaded onto a GPU.
#[derive(Clone, Debug)]
pub(crate) struct Function(FunctionOf);

#[derive(Clone, Debug)]
enum FunctionOf {
    Cuda(CudaFunction),
}

impl Function {
    pub(crate) fn of_cuda(function: CudaFunction) -> Self {
        Self(FunctionOf::Cuda(function))
    }

    pub(super) fn cuda(&self) -> &CudaFunction {
        match &self.0 {
            FunctionOf::Cuda(function) => function,
        }
    }
}

/// A launch of a kernel on a queue, its arguments added in the order the kernel takes them.
pub(crate) struct Launch<'a>(LaunchOf<'a>);

enum LaunchOf<'a> {
    Cuda(LaunchArgs<'a>),
}

impl<'a> Launch<'a> {
    pub(super) fn of_cuda(stream: &'a CudaStream, function: &'a Function) -> Self {
        Self(LaunchOf::Cuda(stream.launch_builder(function.cuda())))
    }

    /// Adds `arg` as the kernel's next argument.
    pub(crate) fn arg(&mut self, arg: impl Arg<'a>) -> &mut Self {
        arg.push(self);
        self
    }

    /// Queues the kernel on `config`'s grid, all its blocks running at once, as grid-wide barriers
    /// need.
    ///
    /// # Safety
    ///
    /// As [`Launch::launch`].
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch or run all blocks at once.
    pub(crate) unsafe fn launch_cooperative(
        &mut self,
        config: LaunchConfig,
    ) -> Result<(), GpuError> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            LaunchOf::Cuda(args) => unsafe { args.launch_cooperative(config) }?,
        };
        Ok(())
    }

    /// Queues the kernel on `config`'s grid.
    ///
    /// # Safety
    ///
    /// The arguments are those the kernel takes, and it stays within the memory they give it.
    ///
    /// # Errors
    ///
    /// [`GpuError::Driver`] when the GPU cannot queue the launch.
    pub(crate) unsafe fn launch(&mut self, config: LaunchConfig) -> Result<(), GpuError> {
        match &mut self.0 {
            // SAFETY: as the caller ensures.
            LaunchOf::Cuda(args) => unsafe { args.launch(config) }?,
        };
        Ok(())
    }
}

/// What a [`Launch`] takes as an argument: memory or a plain value.
pub(crate) trait Arg<'a> {
    fn push(self, launch: &mut Launch<'a>);
}

impl<'a, 'b: 'a, T: DeviceRepr> Arg<'a> for &'b T {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self),
        };
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda()),
        };
    }
}

impl<'a, 'b: 'a, T> Arg<'a> for &'b mut Slice<T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda_mut()),
        };
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b View<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda()),
        };
    }
}

impl<'a, 'b: 'a, 'c: 'b, T> Arg<'a> for &'b mut ViewMut<'c, T> {
    fn push(self, launch: &mut Launch<'a>) {
        match &mut launch.0 {
            LaunchOf::Cuda(args) => args.arg(self.cuda_mut()),
        };
    }
}
