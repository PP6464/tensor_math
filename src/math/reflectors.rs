//! [`HouseholderReflectors`], a product of Householder reflections stored compactly.
//!
//! Decompositions that only need some of their unitary factor, such as
//! [`Matrix::householder_r`](crate::definitions::matrix::Matrix::householder_r), return one of
//! these. Form the factor with [`HouseholderReflectors::accumulate`], or only its first `k` columns
//! with [`HouseholderReflectors::accumulate_thin`].

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::definitions::traits::{real, Scalar};
use crate::utilities::internal_functions::norm2;
use num::{Float, Zero};

/*
--------------------------------------------
* Householder reflector helpers
--------------------------------------------
*/

/// Turns `x` (which must not be empty) into the unit vector `u` of the reflector
/// `P = I - 2uu*` that maps `x` to `alpha·e1`, in place, and returns `alpha`.
///
/// `|alpha| == ‖x‖`, and alpha takes the opposite phase to `x[0]` (the opposite sign, for real
/// values), so that forming `x - alpha·e1` adds magnitudes instead of cancelling them.
///
/// Returns `None`, leaving `x` unchanged, when `x` is exactly 0 and so needs no reflection. As in
/// LAPACK's `larfg`, any other vector, however small, gives a unit vector `u` and a stable
/// reflection.
pub(crate) fn householder_vector<T: Scalar>(x: &mut [T]) -> Option<T> {
    let norm = norm2(x.iter().copied());
    let x0 = x[0];
    let phase = if x0 == T::zero() {
        T::one()
    } else if T::IS_REAL {
        T::from_real(x0.re().signum())
    } else {
        x0 / x0.abs()
    };
    let alpha = -phase * norm;
    x[0] -= alpha;
    let vnorm = norm2(x.iter().copied());
    if vnorm == T::Real::zero() {
        x[0] = x0;
        return None;
    }
    x.iter_mut().for_each(|v| *v /= vnorm);
    Some(alpha)
}

/// The number of entries of a block below which [`reflect_left`] and [`reflect_right`] use the
/// single-threaded kernels.
pub(crate) const REFLECT_PARALLEL_THRESHOLD: usize = 1 << 16;

/// Whether a reflection of a block with this many entries should run on multiple threads.
fn reflect_in_parallel(rows: usize, cols: usize) -> bool {
    // A reflection does about 4 operations per entry, so a small block finishes faster than the
    // thread pool can hand its rows out: below the threshold, dispatching to other threads
    // costs more than it saves. The threshold (65536 entries, a 256 x 256 block) was chosen on
    // the bidiagonal benchmarks: smaller ones were slower up to 256 x 256, and larger ones were
    // slower for complex 512 x 512, whose entries cost about 4 times as much.
    rows * cols >= REFLECT_PARALLEL_THRESHOLD
}

/// B ← (I − 2uu*) B, in place. `w` is scratch with len >= B.cols(), and `uc` is reusable
/// scratch for conj(u) (only used for complex values, as conj(u) = u for real values).
///
/// # Safety
/// `u` must have length `b.rows()`, and `w` at least `b.cols()`.
pub(crate) unsafe fn reflect_left<T: Scalar>(
    b: &mut MatrixSliceMut<'_, T>,
    u: &[T],
    uc: &mut Vec<T>,
    w: &mut [T],
) {
    debug_assert!(
        u.len() == b.rows() && w.len() >= b.cols(),
        "reflect_left: u has length {} and w {}, but B has shape {:?}",
        u.len(),
        w.len(),
        b.shape()
    );
    let w = w.get_unchecked_mut(..b.cols());
    let parallel = reflect_in_parallel(b.rows(), b.cols());
    let uh: &[T] = if T::IS_REAL {
        u
    } else {
        uc.clear();
        uc.extend(u.iter().map(|x| x.conj()));
        uc
    };
    // w = u*B (uᵀB for real values)
    if parallel {
        b.as_immut().vec_mat_mul_unchecked_mt_into_slice(uh, w);
    } else {
        b.as_immut().vec_mat_mul_unchecked_into_slice(uh, w);
    }
    // B −= 2u·w  (no conj)
    let minus_two = T::from_real(-real::<T::Real>(2.0));
    if parallel {
        b.rank1_update_unchecked_mt(minus_two, u, w, T::one());
    } else {
        b.rank1_update_unchecked(minus_two, u, w, T::one());
    }
}

/// B ← B (I − 2uu*), in place. `y` is scratch with len >= B.rows(), and `uc` is reusable
/// scratch for conj(u) (only used for complex values, as conj(u) = u for real values).
///
/// # Safety
/// `u` must have length `b.cols()`, and `y` at least `b.rows()`.
pub(crate) unsafe fn reflect_right<T: Scalar>(
    b: &mut MatrixSliceMut<'_, T>,
    u: &[T],
    uc: &mut Vec<T>,
    y: &mut [T],
) {
    debug_assert!(
        u.len() == b.cols() && y.len() >= b.rows(),
        "reflect_right: u has length {} and y {}, but B has shape {:?}",
        u.len(),
        y.len(),
        b.shape()
    );
    let y = &mut y[..b.rows()];
    let parallel = reflect_in_parallel(b.rows(), b.cols());
    // y = Bu
    if parallel {
        b.as_immut().mat_vec_mul_unchecked_mt_into_slice(u, y);
    } else {
        b.as_immut().mat_vec_mul_unchecked_into_slice(u, y);
    }
    let uh: &[T] = if T::IS_REAL {
        u
    } else {
        uc.clear();
        uc.extend(u.iter().map(|x| x.conj()));
        uc
    };
    // B −= 2y·u* (2y·uᵀ for real values)
    let minus_two = T::from_real(-real::<T::Real>(2.0));
    if parallel {
        b.rank1_update_unchecked_mt(minus_two, y, uh, T::one());
    } else {
        b.rank1_update_unchecked(minus_two, y, uh, T::one());
    }
}

/// The capacity of the scratch buffer for conj(u): it is never used for real values.
pub(crate) fn conj_scratch_capacity<T: Scalar>(len: usize) -> usize {
    if T::IS_REAL {
        0
    } else {
        len
    }
}

/*
--------------------------------------------
* Householder reflectors
--------------------------------------------
*/

/// A unitary matrix `Q = P_0 P_1 ... P_(r-1)` of order `rows`, kept as the Householder reflectors
/// that it is the product of.
///
/// Reflector `k` is `P_k = I - 2u_k u_k*`, with `u_k` a unit vector, or empty for a step that
/// needed no reflection. It acts on indices `k + offset..rows` and leaves the rest alone.
///
/// The offset is 0 for the reflectors of a QR decomposition, and for the factor of a bidiagonal
/// decomposition that the diagonal is reduced from. It is 1 for the reflectors of a Hessenberg
/// reduction, and for the other factor of a bidiagonal decomposition, whose reflectors must leave
/// alone the row or column that was just reduced.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::householder::QrRaw;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let QrRaw { reflectors, .. } = matrix.householder_r();
/// let q = reflectors.accumulate();
/// assert_eq!((q.rows(), q.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct HouseholderReflectors<T> {
    /// One reflector vector per step. vectors\[k\] has length (rows - k - offset), or is empty
    /// when the step is a no-op.
    vectors: Vec<Vec<T>>,
    /// The order of `Q`.
    rows: usize,
    /// The index that reflector 0 starts acting from.
    offset: usize,
}

/// Forming the unitary factor from the reflectors.
impl<T: Scalar> HouseholderReflectors<T> {
    /// An empty product (so `Q = I`) of order `rows`, with room for `capacity` reflectors, whose
    /// first reflector will act from index `offset`.
    pub(crate) fn new(rows: usize, offset: usize, capacity: usize) -> Self {
        HouseholderReflectors {
            vectors: Vec::with_capacity(capacity),
            rows,
            offset,
        }
    }

    /// Appends the next reflector, as its unit vector `u`, of length (rows - k - offset) for
    /// step `k`.
    pub(crate) fn push(&mut self, u: Vec<T>) {
        debug_assert_eq!(u.len(), self.rows - self.vectors.len() - self.offset);
        self.vectors.push(u);
    }

    /// Appends a step that needed no reflection.
    pub(crate) fn push_noop(&mut self) {
        // Every step acts on at least one index, which `apply_left_unchecked` relies on.
        debug_assert!(self.vectors.len() + self.offset < self.rows);
        self.vectors.push(Vec::new());
    }

    /// The order of `Q`: the number of rows (and columns) of the matrix that
    /// [`accumulate`](Self::accumulate) forms.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The reflector vectors, one per step, with an empty vector for each no-op step.
    #[cfg(test)]
    pub(crate) fn vectors(&self) -> &[Vec<T>] {
        &self.vectors
    }

    /// Accumulates the reflectors into the unitary matrix `Q = P_0 P_1 ... P_(r-1)`, of shape
    /// (rows, rows).
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::QrRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let QrRaw { reflectors, .. } = matrix.householder_r();
    /// let q = reflectors.accumulate();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(3, 3, vec![Complex64::ONE, Complex64::ZERO, Complex64::ONE,
    ///     Complex64::ZERO, Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ONE, Complex64::ONE, Complex64::ONE]).unwrap();
    /// let HessenbergRaw { reflectors, .. } = matrix.upper_hessenberg_h().unwrap();
    /// let q = reflectors.accumulate();
    /// assert_eq!((q.rows(), q.cols()), (3, 3));
    /// ```
    pub fn accumulate(&self) -> Matrix<T> {
        self.accumulate_thin(self.rows)
            .expect("all `rows` columns of Q are always in bounds")
    }

    /// Accumulates the first `k` columns of `Q = P_0 P_1 ... P_(r-1)`, a matrix of shape
    /// (rows, k), without forming the rest of `Q`.
    ///
    /// This is the factor of a thin decomposition: for a tall matrix, the columns of `Q` past the
    /// number of columns of the matrix are not needed, and forming them costs most of the work.
    ///
    /// # Errors
    /// [`TensorErrors::SliceIndicesOutOfBounds`] if `k` is greater than [`rows`](Self::rows), the
    /// number of columns of `Q`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::QrRaw;
    ///
    /// let matrix = Matrix::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let QrRaw { reflectors, .. } = matrix.householder_r();
    /// let q1 = reflectors.accumulate_thin(2).unwrap();
    /// assert_eq!((q1.rows(), q1.cols()), (3, 2));
    /// assert!(reflectors.accumulate_thin(4).is_err());
    /// ```
    pub fn accumulate_thin(&self, k: usize) -> Result<Matrix<T>, TensorErrors> {
        let n = self.rows;
        if k > n {
            return Err(TensorErrors::SliceIndicesOutOfBounds {
                axis: 1,
                length: n,
                start: 0,
                end: k,
            });
        }
        let mut q = Matrix::zeros(n, k);
        for i in 0..k {
            q[&[i, i]] = T::one();
        }
        let mut w = vec![T::zero(); k];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(n));

        // Backward accumulation: Q = P_0 (P_1 (... (P_(r-1) I[:, ..k]))). When P_k is applied, the
        // product so far only differs from I[:, ..k] in rows and columns k + 1 + offset.., and P_k
        // only touches rows k + offset.., where the columns before k + offset are still 0. So the
        // block from (k + offset, k + offset) is the only part of Q that changes, and a reflector
        // that starts at or past column k changes nothing.
        // SAFETY: vectors[k] is either empty (skipped) or has length n - s, so s < n, the block
        // s..n x s..k is within Q (as s < k), and it has as many rows as the reflector has entries.
        unsafe {
            for (step, u) in self.vectors.iter().enumerate().rev() {
                let s = step + self.offset;
                if u.is_empty() || s >= k {
                    continue; // a no-op step, or one that only touches columns past k
                }
                let mut blk = q.slice_unchecked_mut(s..n, s..k);
                reflect_left(&mut blk, u, &mut uc, &mut w);
            }
        }
        Ok(q)
    }

    /// Applies `Q` to the left of a matrix B in place: B ← Q B, using the first `self.rows` rows
    /// of `b`.
    ///
    /// # Safety
    /// `b` must have at least `self.rows` rows.
    pub(crate) unsafe fn apply_left_unchecked<'a>(&self, b: MatrixSliceMut<'a, T>) {
        debug_assert!(
            b.rows() >= self.rows,
            "apply_left_unchecked: B has {} rows, fewer than {}",
            b.rows(),
            self.rows
        );
        let Some(last) = self.vectors.len().checked_sub(1) else {
            return;
        };
        let rows = b.rows();
        let cols = b.cols();
        let mut w = vec![T::zero(); cols];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(self.rows));

        // Q B = P_0 (P_1 (... (P_(r-1) B))), so the reflectors are applied last to first, each to
        // rows k + offset..self.rows. The block starts at the last reflector's rows and grows by
        // one row upwards per step.
        let mut block = b
            .reslice_mut(
                ((last + self.offset) as isize, 0),
                (self.rows as isize - rows as isize, 0),
            )
            .unwrap_unchecked();

        for (k, u) in self.vectors.iter().enumerate().rev() {
            if !u.is_empty() {
                reflect_left(&mut block, u, &mut uc, &mut w);
            }

            if k > 0 {
                block = block.reslice_mut((-1, 0), (0, 0)).unwrap_unchecked();
            }
        }
    }

    /// Applies `Q*` to the left of a matrix B in place: B ← Q* B, using the first `self.rows`
    /// rows of `b`.
    ///
    /// # Safety
    /// `b` must have at least `self.rows` rows.
    pub(crate) unsafe fn apply_conj_transpose_left_unchecked<'a>(&self, b: MatrixSliceMut<'a, T>) {
        debug_assert!(
            b.rows() >= self.rows,
            "apply_conj_transpose_left_unchecked: B has {} rows, fewer than {}",
            b.rows(),
            self.rows
        );
        if self.vectors.is_empty() {
            return;
        }
        let rows = b.rows();
        let cols = b.cols();
        let mut w = vec![T::zero(); cols];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(self.rows));
        let mut block = b
            .reslice_mut(
                (self.offset as isize, 0),
                (self.rows as isize - rows as isize, 0),
            )
            .unwrap_unchecked();

        for (k, u) in self.vectors.iter().enumerate() {
            if !u.is_empty() {
                reflect_left(&mut block, u, &mut uc, &mut w);
            }

            if k + 1 < self.vectors.len() {
                block = block.reslice_mut((1, 0), (0, 0)).unwrap_unchecked();
            }
        }
    }

    /// Applies `Q` to the right of a matrix B in place: B ← B Q, using the first `self.rows`
    /// columns of `b`.
    ///
    /// # Safety
    /// `b` must have at least `self.rows` columns.
    pub(crate) unsafe fn apply_right_unchecked<'a>(&self, b: MatrixSliceMut<'a, T>) {
        debug_assert!(
            b.cols() >= self.rows,
            "apply_right_unchecked: B has {} columns, fewer than {}",
            b.cols(),
            self.rows
        );
        if self.vectors.is_empty() {
            return;
        }
        let rows = b.rows();
        let cols = b.cols();
        let mut y = vec![T::zero(); rows];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(self.rows));
        let mut block = b
            .reslice_mut(
                (0, self.offset as isize),
                (0, self.rows as isize - cols as isize),
            )
            .unwrap_unchecked();

        for (k, u) in self.vectors.iter().enumerate() {
            if !u.is_empty() {
                reflect_right(&mut block, u, &mut uc, &mut y);
            }

            if k + 1 < self.vectors.len() {
                block = block.reslice_mut((0, 1), (0, 0)).unwrap_unchecked();
            }
        }
    }
}

#[cfg(test)]
mod reflectors_tests {
    use super::{householder_vector, HouseholderReflectors};
    use crate::definitions::approx_eq::{ApproxEq, Tol};
    use crate::definitions::errors::TensorErrors;
    use crate::definitions::matrix::Matrix;
    use crate::definitions::traits::Scalar;
    use num::complex::Complex64;

    /// (rows, cols) of the matrices whose reflectors the tests accumulate and apply: tall, wide,
    /// square, single rows and columns, and empty.
    const SHAPES: [(usize, usize); 10] = [
        (5, 3),
        (7, 2),
        (3, 5),
        (4, 4),
        (1, 4),
        (4, 1),
        (1, 1),
        (0, 3),
        (3, 0),
        (0, 0),
    ];

    fn random_complex(rows: usize, cols: usize) -> Matrix<Complex64> {
        let (re, im) = (
            Matrix::<f64>::rand(rows, cols),
            Matrix::<f64>::rand(rows, cols),
        );
        let elements = re
            .elements()
            .iter()
            .zip(im.elements())
            .map(|(&re, &im)| Complex64::new(re, im))
            .collect();
        Matrix::new(rows, cols, elements).unwrap()
    }

    /// The reflectors of a QR decomposition (offset 0) and of both factors of an upper and a
    /// lower bidiagonal decomposition (offsets 0 and 1) of `a`.
    fn reflector_sets<T: Scalar>(a: &Matrix<T>) -> Vec<HouseholderReflectors<T>> {
        let qr = a.clone().householder_r().reflectors;
        let upper = a.clone().upper_bidiagonal_raw();
        let lower = a.clone().lower_bidiagonal_raw();
        vec![
            qr,
            upper.u_reflectors,
            upper.v_reflectors,
            lower.u_reflectors,
            lower.v_reflectors,
        ]
    }

    fn check_thin_and_apply_left<T: Scalar>(
        a: Matrix<T>,
        random: impl Fn(usize, usize) -> Matrix<T>,
    ) where
        Matrix<T>: ApproxEq<Matrix<T>, Real = T::Real>,
        T::Real: From<f64>,
    {
        let tol = Tol::absolute(1e-12.into());
        for reflectors in reflector_sets(&a) {
            let n = reflectors.rows();
            let q = reflectors.accumulate();
            assert_eq!((q.rows(), q.cols()), (n, n));

            for k in 0..=n {
                let thin = reflectors.accumulate_thin(k).unwrap();
                let expected = q.slice(0..n, 0..k).unwrap().clone_into_matrix();
                assert_eq!((thin.rows(), thin.cols()), (n, k));
                assert!(
                    thin.approx_eq(&expected, tol),
                    "accumulate_thin({k}) for order {n}"
                );
            }

            // B has 2 more rows than Q, which apply_left_unchecked must leave alone.
            for cols in [0, 1, 3] {
                let b = random(n + 2, cols);
                let mut applied = b.clone();
                unsafe {
                    reflectors.apply_left_unchecked(applied.slice_mut(0..n + 2, 0..cols).unwrap())
                };

                let head = b.slice(0..n, 0..cols).unwrap().clone_into_matrix();
                let expected = q.mat_mul(&head).unwrap();
                let got = applied.slice(0..n, 0..cols).unwrap().clone_into_matrix();
                assert!(
                    got.approx_eq(&expected, tol),
                    "apply_left for order {n}, {cols} columns"
                );
                for i in n..n + 2 {
                    for j in 0..cols {
                        assert!(applied[&[i, j]] == b[&[i, j]], "row {i} was changed");
                    }
                }
            }
        }
    }

    #[test]
    fn accumulate_thin_and_apply_left_match_the_full_q() {
        for (rows, cols) in SHAPES {
            check_thin_and_apply_left(Matrix::<f64>::rand(rows, cols), Matrix::<f64>::rand);
            check_thin_and_apply_left(random_complex(rows, cols), random_complex);
        }
    }

    #[test]
    fn accumulate_thin_skips_reflectors_past_the_kept_columns() {
        // One reflector that acts on indices 2..: the first 2 columns of Q are those of I.
        let mut x: Vec<f64> = vec![3.0, 4.0];
        householder_vector(&mut x).unwrap();
        let mut reflectors = HouseholderReflectors::<f64>::new(4, 2, 1);
        reflectors.push(x);
        let thin = reflectors.accumulate_thin(2).unwrap();
        assert_eq!(
            thin,
            Matrix::new(4, 2, vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap()
        );
    }

    #[test]
    fn accumulate_thin_rejects_more_columns_than_rows() {
        let reflectors = HouseholderReflectors::<f64>::new(2, 0, 0);
        assert!(matches!(
            reflectors.accumulate_thin(3),
            Err(TensorErrors::SliceIndicesOutOfBounds {
                axis: 1,
                length: 2,
                start: 0,
                end: 3
            })
        ));
        assert_eq!(reflectors.accumulate_thin(2).unwrap(), Matrix::eye(2));
    }

    #[test]
    fn noop_reflectors_accumulate_to_identity() {
        for offset in [0, 1] {
            let mut real = HouseholderReflectors::<f64>::new(3, offset, 2);
            real.push_noop();
            real.push_noop();
            assert_eq!(real.accumulate(), Matrix::eye(3));

            let mut complex = HouseholderReflectors::<Complex64>::new(3, offset, 2);
            complex.push_noop();
            complex.push_noop();
            assert_eq!(complex.accumulate(), Matrix::eye(3));
        }
    }

    #[test]
    fn offset_reflectors_leave_leading_indices_alone() {
        let mut x: Vec<f64> = vec![3.0, 4.0];
        let alpha = householder_vector(&mut x).unwrap();
        assert!((alpha.abs() - 5.0).abs() < 1e-12);

        let mut reflectors = HouseholderReflectors::<f64>::new(3, 1, 1);
        reflectors.push(x);
        let q = reflectors.accumulate();
        assert_eq!(q[(0, 0)], 1.0);
        for i in 1..3 {
            assert_eq!(q[(0, i)], 0.0);
            assert_eq!(q[(i, 0)], 0.0);
        }
        // Q maps [3, 4] (embedded at indices 1..) to alpha e1.
        let mapped = (
            q[(1, 1)] * 3.0 + q[(1, 2)] * 4.0,
            q[(2, 1)] * 3.0 + q[(2, 2)] * 4.0,
        );
        assert!((mapped.0 - alpha).abs() < 1e-12 && mapped.1.abs() < 1e-12);
    }

    #[test]
    fn zero_vector_needs_no_reflection() {
        let mut x: Vec<f64> = vec![0.0, 0.0, 0.0];
        assert_eq!(householder_vector(&mut x), None);
        assert_eq!(x, vec![0.0, 0.0, 0.0]);
    }
}
