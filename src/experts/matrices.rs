//! An expert's matrices by what each does, for whatever is held of each: its weights, their bytes or
//! a copy on a GPU.

/// Something for each matrix of an expert: the inner ones, which take its input to the hidden width,
/// and the down one, which takes the activations back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrices<M> {
    /// The gate, then the up.
    inner: [M; 2],
    pub down: M,
}

impl<M> Matrices<M> {
    /// Those of an expert whose `gate` weighs its `up`.
    pub const fn gated(gate: M, up: M, down: M) -> Self {
        Self {
            inner: [gate, up],
            down,
        }
    }

    /// The inner ones, the gate first.
    pub const fn inner(&self) -> &[M; 2] {
        &self.inner
    }

    /// The inner ones, then the down one.
    pub fn iter(&self) -> impl Iterator<Item = &M> + Clone {
        self.inner.iter().chain([&self.down])
    }

    /// Each of them, the inner ones first.
    pub fn each(self) -> impl Iterator<Item = M> {
        self.inner.into_iter().chain([self.down])
    }

    /// The inner ones, then the down one, to change.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut M> {
        self.inner.iter_mut().chain([&mut self.down])
    }

    /// A reference to each.
    pub fn each_ref(&self) -> Matrices<&M> {
        Matrices {
            inner: self.inner.each_ref(),
            down: &self.down,
        }
    }

    /// What `f` makes of each, in order.
    pub fn map<N>(self, mut f: impl FnMut(M) -> N) -> Matrices<N> {
        Matrices {
            inner: self.inner.map(&mut f),
            down: f(self.down),
        }
    }

    /// The next of `others` for each, in order.
    ///
    /// # Panics
    ///
    /// When there are fewer.
    pub fn with<N>(&self, others: impl IntoIterator<Item = N>) -> Matrices<N> {
        let mut others = others.into_iter();
        self.each_ref()
            .map(|_| others.next().expect("one for each matrix"))
    }
}

impl<M> Matrices<Option<M>> {
    /// Each of them, when none is missing.
    pub fn all(self) -> Option<Matrices<M>> {
        let [gate, up] = self.inner;
        Some(Matrices::gated(gate?, up?, self.down?))
    }
}

impl<M, E> Matrices<Result<M, E>> {
    /// Each of them, or the first error.
    ///
    /// # Errors
    ///
    /// The first of theirs.
    pub fn all(self) -> Result<Matrices<M>, E> {
        let [gate, up] = self.inner;
        Ok(Matrices::gated(gate?, up?, self.down?))
    }
}
