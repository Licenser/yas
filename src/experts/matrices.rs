//! An expert's matrices by what each does, for whatever is held of each: its weights, their bytes or
//! a copy on a GPU.

use std::iter;

/// Something for each matrix of an expert: the inner ones, which take its input to the hidden width,
/// and the down one, which takes the activations back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Matrices<M> {
    inner: Inner<M>,
    pub down: M,
}

/// The inner matrices: an up alone, or a gate and the up it weighs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Inner<M> {
    Up([M; 1]),
    Gated([M; 2]),
}

impl<M> Matrices<M> {
    /// Those of an expert whose `gate` weighs its `up`.
    pub const fn gated(gate: M, up: M, down: M) -> Self {
        Self {
            inner: Inner::Gated([gate, up]),
            down,
        }
    }

    /// Those of an expert without a gate.
    pub const fn plain(up: M, down: M) -> Self {
        Self {
            inner: Inner::Up([up]),
            down,
        }
    }

    /// The inner ones, the gate first.
    pub const fn inner(&self) -> &[M] {
        match &self.inner {
            Inner::Up(up) => up,
            Inner::Gated(both) => both,
        }
    }

    /// The inner ones, then the down one.
    pub fn iter(&self) -> impl Iterator<Item = &M> + Clone {
        self.inner().iter().chain([&self.down])
    }

    /// Each of them, the inner ones first.
    pub fn each(self) -> impl Iterator<Item = M> {
        let (first, second) = match self.inner {
            Inner::Up([up]) => (up, None),
            Inner::Gated([gate, up]) => (gate, Some(up)),
        };
        iter::once(first).chain(second).chain([self.down])
    }

    /// The inner ones, then the down one, to change.
    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut M> {
        let inner: &mut [M] = match &mut self.inner {
            Inner::Up(up) => up,
            Inner::Gated(both) => both,
        };
        inner.iter_mut().chain([&mut self.down])
    }

    /// A reference to each.
    pub const fn each_ref(&self) -> Matrices<&M> {
        Matrices {
            inner: match &self.inner {
                Inner::Up(up) => Inner::Up(up.each_ref()),
                Inner::Gated(both) => Inner::Gated(both.each_ref()),
            },
            down: &self.down,
        }
    }

    /// What `f` makes of each, in order.
    pub fn map<N>(self, mut f: impl FnMut(M) -> N) -> Matrices<N> {
        Matrices {
            inner: match self.inner {
                Inner::Up(up) => Inner::Up(up.map(&mut f)),
                Inner::Gated(both) => Inner::Gated(both.map(&mut f)),
            },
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
        Some(match self.inner {
            Inner::Up([up]) => Matrices::plain(up?, self.down?),
            Inner::Gated([gate, up]) => Matrices::gated(gate?, up?, self.down?),
        })
    }
}

impl<M, E> Matrices<Result<M, E>> {
    /// Each of them, or the first error.
    ///
    /// # Errors
    ///
    /// The first of theirs.
    pub fn all(self) -> Result<Matrices<M>, E> {
        Ok(match self.inner {
            Inner::Up([up]) => Matrices::plain(up?, self.down?),
            Inner::Gated([gate, up]) => Matrices::gated(gate?, up?, self.down?),
        })
    }
}
