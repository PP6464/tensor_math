//! Bidiagonal decomposition `A = U B Vᴴ`, with `U` and `V` unitary and `B` real and bidiagonal.
//! This is the first step of the SVD.
//!
//! - [`Matrix::upper_bidiagonal`] and [`Matrix::lower_bidiagonal`] return a [`BiDiagonal`] with
//!   `u`, `b` and `v` formed.
//! - [`Matrix::upper_bidiagonal_raw`] and [`Matrix::lower_bidiagonal_raw`] return a
//!   [`BiDiagonalRaw`], which keeps `B`'s two bands and the reflectors, and forms the factors
//!   only when asked ([`BiDiagonalRaw::form_u`], [`BiDiagonalRaw::form_b`],
//!   [`BiDiagonalRaw::form_v`]).

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;
use crate::math::reflectors::{
    conj_scratch_capacity, householder_vector, reflect_left, reflect_right, HouseholderReflectors,
};
use std::cmp::{max, min};

// These are `bool`s rather than `BidiagonalForm` because stable Rust
// only allows integers, `bool` and `char` as const generic parameters.
/// `LOWER` value for `Matrix::bidiagonal_reduce`: reduce to upper bidiagonal form.
const BIDIAGONAL_UPPER: bool = false;
/// `LOWER` value for `Matrix::bidiagonal_reduce`: reduce to lower bidiagonal form.
const BIDIAGONAL_LOWER: bool = true;

/*
--------------------------------------------
* Bidiagonal form
--------------------------------------------
*/

/// Which off-diagonal of a bidiagonal matrix `B` holds its nonzero entries, besides the diagonal.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BidiagonalForm {
    /// The superdiagonal: `B[(i, j)]` is zero unless `j == i` or `j == i + 1`.
    Upper,
    /// The subdiagonal: `B[(i, j)]` is zero unless `j == i` or `j + 1 == i`.
    Lower,
}

/*
--------------------------------------------
* Bidiagonal results
--------------------------------------------
*/

/// The bidiagonal decomposition `A = UBVᴴ` given by [`Matrix::upper_bidiagonal`] and
/// [`Matrix::lower_bidiagonal`], where `A` has shape (m, n).
///
/// `U` (m x m) and `V` (n x n) are unitary, and `B` (m x n) is upper or lower bidiagonal, as
/// requested, with real, non-negative entries. `B` is stored as `T` (with zero imaginary parts
/// for complex `T`) so that it multiplies directly with `U` and `V`.
///
/// Note that `v` is `V` itself, not its conjugate transpose `Vᴴ`, as in [`Svd`](crate::math::svd::Svd).
#[derive(Debug, Clone, PartialEq)]
pub struct BiDiagonal<T: Scalar> {
    /// The unitary left factor, of shape (m, m).
    pub u: Matrix<T>,
    /// The real bidiagonal factor, of shape (m, n).
    pub b: Matrix<T>,
    /// The unitary right factor, of shape (n, n).
    pub v: Matrix<T>,
}

/// The bidiagonal decomposition `A = UBVᴴ` given by [`Matrix::upper_bidiagonal_raw`] and
/// [`Matrix::lower_bidiagonal_raw`], with `B` kept as its two bands and `U` and `V` kept in
/// factored form. Each can be formed with [`form_u`](Self::form_u), [`form_b`](Self::form_b) and
/// [`form_v`](Self::form_v) when it is needed.
///
/// `U = Q_U · diag(u_phases)` and `V = Q_V · diag(v_phases)`, where `Q_U` and `Q_V` are the
/// products of `u_reflectors` and `v_reflectors` (formed with
/// [`HouseholderReflectors::accumulate`]), and each list of phases scales the leading columns of
/// its factor. The reflectors of the factor that the diagonal is reduced from (`U` in the upper
/// form, `V` in the lower form) act from index 0, like those of a QR decomposition, and the
/// others act from index 1, like those of a Hessenberg reduction.
///
/// The phases are the unit-modulus scalars that make `B` real and non-negative: reducing a
/// complex matrix with Householder reflections leaves complex entries on the bands, which are
/// rotated onto the real axis by moving their phases into the columns of `U` and `V`. For real
/// `T`, every phase is 1 or -1.
///
/// # Band lengths
///
/// For `A` of shape (m, n), `d` always has length `min(m, n)`. `e` usually has one entry fewer,
/// but `B` keeps the shape of `A`, so its off-diagonal can run one entry past the square block on
/// the diagonal:
///
/// - Upper form: `e` has length `min(m, n - 1)`. When `m < n` this is `m`, and the last entry
///   is `B[(m - 1, m)]`.
/// - Lower form: `e` has length `min(m - 1, n)`. When `m > n` this is `n`, and the last entry is
///   `B[(n, n - 1)]`.
///
/// The factor on the side of that extra entry has one more phase to make it real: `v_phases` has
/// length `min(m + 1, n)` in the upper form, and `u_phases` has length `min(m, n + 1)` in the
/// lower form. The other list of phases has length `min(m, n)`.
#[derive(Debug, Clone, PartialEq)]
pub struct BiDiagonalRaw<T: Scalar> {
    /// Whether `e` lies on the superdiagonal or the subdiagonal of `B`.
    pub form: BidiagonalForm,
    /// The diagonal of `B`: `d[i] == B[(i, i)]`.
    pub d: Vec<T::Real>,
    /// The off-diagonal of `B`: `e[i] == B[(i, i + 1)]` in the upper form, and
    /// `e[i] == B[(i + 1, i)]` in the lower form.
    pub e: Vec<T::Real>,
    /// The reflectors that `Q_U` is the product of, of order m.
    pub u_reflectors: HouseholderReflectors<T>,
    /// The reflectors that `Q_V` is the product of, of order n.
    pub v_reflectors: HouseholderReflectors<T>,
    /// The phases that scale the leading columns of `Q_U` to give `U`.
    pub u_phases: Vec<T>,
    /// The phases that scale the leading columns of `Q_V` to give `V`.
    pub v_phases: Vec<T>,
}

/// Forming the factors `U`, `B` and `V`.
impl<T: Scalar> BiDiagonalRaw<T> {
    /// Forms the unitary left factor `U = Q_U · diag(u_phases)`, of shape (m, m).
    pub fn form_u(&self) -> Matrix<T> {
        scale_leading_columns(self.u_reflectors.accumulate(), &self.u_phases)
    }

    /// Forms the first `k` columns of the left factor `U = Q_U · diag(u_phases)`, of shape
    /// (m, k), without forming the rest of `U`. These are the columns of `U` that a thin
    /// decomposition of a tall matrix needs.
    ///
    /// # Errors
    /// [`TensorErrors::SliceIndicesOutOfBounds`] if `k` is greater than m, the number of columns
    /// of `U`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::<f64>::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let bidiagonal = matrix.upper_bidiagonal_raw();
    /// let u1 = bidiagonal.form_u_thin(2).unwrap();
    /// assert_eq!((u1.rows(), u1.cols()), (3, 2));
    /// assert!(bidiagonal.form_u_thin(4).is_err());
    /// ```
    pub fn form_u_thin(&self, k: usize) -> Result<Matrix<T>, TensorErrors> {
        let q = self.u_reflectors.accumulate_thin(k)?;
        // Only the phases of the columns that were kept apply.
        let phases = &self.u_phases[..self.u_phases.len().min(k)];
        Ok(scale_leading_columns(q, phases))
    }

    /// Forms the real bidiagonal factor `B`, of shape (m, n), from its bands, with `e` on the
    /// superdiagonal or the subdiagonal according to `form`.
    pub fn form_b(&self) -> Matrix<T> {
        let (m, n) = (self.u_reflectors.rows(), self.v_reflectors.rows());
        let mut b = Matrix::zeros(m, n);
        for (i, &d) in self.d.iter().enumerate() {
            b[(i, i)] = T::from_real(d);
        }
        for (i, &e) in self.e.iter().enumerate() {
            let at = match self.form {
                BidiagonalForm::Upper => (i, i + 1),
                BidiagonalForm::Lower => (i + 1, i),
            };
            b[at] = T::from_real(e);
        }
        b
    }

    /// Forms the unitary right factor `V = Q_V · diag(v_phases)`, of shape (n, n).
    pub fn form_v(&self) -> Matrix<T> {
        scale_leading_columns(self.v_reflectors.accumulate(), &self.v_phases)
    }
}

/// Scales column `j` of `q` by `phases[j]`, for each of the `phases.len()` leading columns:
/// `q · diag(phases, 1, ..., 1)`.
fn scale_leading_columns<T: Scalar>(mut q: Matrix<T>, phases: &[T]) -> Matrix<T> {
    debug_assert!(phases.len() <= q.cols());
    for row in q.iter_rows_mut() {
        row.iter_mut().zip(phases).for_each(|(x, &p)| *x *= p);
    }
    q
}

/*
--------------------------------------------
* Bidiagonal methods
--------------------------------------------
*/

/// Bidiagonal decomposition.
impl<T: Scalar> Matrix<T> {
    /// Computes the upper bidiagonal decomposition of this matrix `A` (of shape (m, n)) with
    /// Householder reflections. Returns a [`BiDiagonal`] with unitary matrices `u` (m x m) and
    /// `v` (n x n) and a real upper bidiagonal matrix `b` (m x n) such that
    /// `u.mat_mul(&b).mat_mul(&v.conj_transpose()) == A`.
    pub fn upper_bidiagonal(self) -> BiDiagonal<T> {
        self.upper_bidiagonal_raw().into()
    }

    /// Computes the upper bidiagonal decomposition of this matrix `A` (of shape (m, n)) with
    /// Householder reflections, without forming `U`, `B` or `V`. Returns a [`BiDiagonalRaw`] with
    /// the two bands of `B`, the off-diagonal on the superdiagonal, and the reflectors and phases
    /// that `U` and `V` are formed from.
    pub fn upper_bidiagonal_raw(self) -> BiDiagonalRaw<T> {
        self.bidiagonal_reduce::<BIDIAGONAL_UPPER>()
    }

    /// Computes the lower bidiagonal decomposition of this matrix `A` (of shape (m, n)) with
    /// Householder reflections. Returns a [`BiDiagonal`] with unitary matrices `u` (m x m) and
    /// `v` (n x n) and a real lower bidiagonal matrix `b` (m x n) such that
    /// `u.mat_mul(&b).mat_mul(&v.conj_transpose()) == A`.
    pub fn lower_bidiagonal(self) -> BiDiagonal<T> {
        self.lower_bidiagonal_raw().into()
    }

    /// Computes the lower bidiagonal decomposition of this matrix `A` (of shape (m, n)) with
    /// Householder reflections, without forming `U`, `B` or `V`. Returns a [`BiDiagonalRaw`] with
    /// the two bands of `B`, the off-diagonal on the subdiagonal, and the reflectors and phases
    /// that `U` and `V` are formed from.
    pub fn lower_bidiagonal_raw(self) -> BiDiagonalRaw<T> {
        self.bidiagonal_reduce::<BIDIAGONAL_LOWER>()
    }

    /// Reduces this matrix to upper bidiagonal form, or to lower bidiagonal form with `LOWER`, by
    /// Householder reflections from both sides, `B = U* A V`, then moves the phases of the bands
    /// into `U` and `V` so that `B` is real and non-negative.
    ///
    /// Step `k` of the upper reduction reflects from the left to zero column `k` below the
    /// diagonal, then from the right to zero row `k` right of the superdiagonal. The lower
    /// reduction is its mirror image: it reflects from the right to zero row `k` right of the
    /// diagonal, then from the left to zero column `k` below the subdiagonal. It gives the same
    /// bands as the upper reduction of `Aᴴ`, with the roles of `U` and `V` swapped, but works on
    /// `A` directly instead of conjugate-transposing it.
    pub(crate) fn bidiagonal_reduce<const LOWER: bool>(self) -> BiDiagonalRaw<T> {
        let (m, n) = (self.rows, self.cols);
        let p = min(m, n);
        let mut a = self;

        // The bands as the reflections leave them, which are complex for complex `T`.
        let mut d = Vec::with_capacity(p);
        let mut e = Vec::with_capacity(p);
        let (mut u_reflectors, mut v_reflectors) = if LOWER {
            (
                HouseholderReflectors::new(m, 1, min(m.saturating_sub(1), n)),
                HouseholderReflectors::new(n, 0, p),
            )
        } else {
            (
                HouseholderReflectors::new(m, 0, p),
                HouseholderReflectors::new(n, 1, min(m, n.saturating_sub(1))),
            )
        };
        let mut w = vec![T::zero(); n]; // scratch for reflect_left, which needs >= cols
        let mut y = vec![T::zero(); m]; // scratch for reflect_right, which needs >= rows
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(max(m, n)));

        // Neither reflection of step k touches the row or column it has just reduced, and no later
        // step reads them, so their known values (the band entry, then zeros) are taken from the
        // reflection instead of being written back into `a`.
        for k in 0..p {
            if LOWER {
                // Right: reduce row k right of the diagonal, from conj(A[k, k..]).
                let mut v: Vec<T> = (k..n).map(|c| a[(k, c)].conj()).collect();
                match reflector(&mut v) {
                    Some(alpha) => {
                        if k + 1 < m {
                            // SAFETY: rows k + 1..m and columns k..n are within A, and v has
                            // n - k entries, one per column of the block.
                            unsafe {
                                let mut blk = a.slice_unchecked_mut(k + 1..m, k..n);
                                reflect_right(&mut blk, &v, &mut uc, &mut y);
                            }
                        }
                        // Row k of A P is (P conj(row))* = (alpha e1)*.
                        d.push(alpha.conj());
                        v_reflectors.push(v);
                    }
                    None => {
                        d.push(a[(k, k)]);
                        v_reflectors.push_noop();
                    }
                }

                // Left: reduce column k below the subdiagonal, from A[k + 1.., k].
                if k + 1 < m {
                    let mut u: Vec<T> = (k + 1..m).map(|r| a[(r, k)]).collect();
                    match reflector(&mut u) {
                        Some(beta) => {
                            if k + 1 < n {
                                // SAFETY: rows k + 1..m and columns k + 1..n are within A, and u
                                // has m - k - 1 entries, one per row of the block.
                                unsafe {
                                    let mut blk = a.slice_unchecked_mut(k + 1..m, k + 1..n);
                                    reflect_left(&mut blk, &u, &mut uc, &mut w);
                                }
                            }
                            e.push(beta);
                            u_reflectors.push(u);
                        }
                        None => {
                            e.push(a[(k + 1, k)]);
                            u_reflectors.push_noop();
                        }
                    }
                }
            } else {
                // Left: reduce column k below the diagonal, from A[k.., k].
                let mut u: Vec<T> = (k..m).map(|r| a[(r, k)]).collect();
                match reflector(&mut u) {
                    Some(alpha) => {
                        if k + 1 < n {
                            // SAFETY: rows k..m and columns k + 1..n are within A, and u has
                            // m - k entries, one per row of the block.
                            unsafe {
                                let mut blk = a.slice_unchecked_mut(k..m, k + 1..n);
                                reflect_left(&mut blk, &u, &mut uc, &mut w);
                            }
                        }
                        d.push(alpha);
                        u_reflectors.push(u);
                    }
                    None => {
                        d.push(a[(k, k)]);
                        u_reflectors.push_noop();
                    }
                }

                // Right: reduce row k right of the superdiagonal, from conj(A[k, k + 1..]).
                if k + 1 < n {
                    let mut v: Vec<T> = (k + 1..n).map(|c| a[(k, c)].conj()).collect();
                    match reflector(&mut v) {
                        Some(beta) => {
                            if k + 1 < m {
                                // SAFETY: rows k + 1..m and columns k + 1..n are within A, and v
                                // has n - k - 1 entries, one per column of the block.
                                unsafe {
                                    let mut blk = a.slice_unchecked_mut(k + 1..m, k + 1..n);
                                    reflect_right(&mut blk, &v, &mut uc, &mut y);
                                }
                            }
                            // Row k of A P is (P conj(row))* = (beta e1)*.
                            e.push(beta.conj());
                            v_reflectors.push(v);
                        }
                        None => {
                            e.push(a[(k, k + 1)]);
                            v_reflectors.push_noop();
                        }
                    }
                }
            }
        }

        // Make the bands real and non-negative. The lower form B is the conjugate transpose of
        // the upper form Bᴴ (with bands conj(d) and conj(e)), so its phases are those of Bᴴ with
        // the sides swapped: if P*BᴴQ is real, so is its conjugate transpose Q*BP.
        let (d, e, u_phases, v_phases) = if LOWER {
            let d: Vec<T> = d.iter().map(|x| x.conj()).collect();
            let e: Vec<T> = e.iter().map(|x| x.conj()).collect();
            let (d, e, left, right) = real_upper_bands(&d, &e, m);
            (d, e, right, left)
        } else {
            real_upper_bands(&d, &e, n)
        };

        BiDiagonalRaw {
            form: if LOWER {
                BidiagonalForm::Lower
            } else {
                BidiagonalForm::Upper
            },
            d,
            e,
            u_reflectors,
            v_reflectors,
            u_phases,
            v_phases,
        }
    }
}

/// Builds the reflector for `x` with [`householder_vector`], returning `None` when no reflection
/// is needed: when `x` is 0, and when `x` has a single entry, as the reflector would only change
/// its sign (or phase), which the phase pass does anyway. In both cases `x` is left unchanged.
fn reflector<T: Scalar>(x: &mut [T]) -> Option<T> {
    if x.len() < 2 {
        return None;
    }
    householder_vector(x)
}

/// The unit-modulus phase of `z`, `z / |z|`, or 1 when `z` is 0.
fn phase<T: Scalar>(z: T) -> T {
    if z == T::zero() {
        T::one()
    } else {
        z / T::from_real(z.abs())
    }
}

/// Makes the bands `d` and `e` of an upper bidiagonal matrix `B` with `cols` columns real and
/// non-negative, as `B' = P* B Q` for diagonal unitary `P` and `Q`. Returns the bands of `B'`,
/// then the phases of `P` (one per entry of `d`), then those of `Q` (one more than `e`, but at
/// most `cols`).
///
/// `B'[(i, i)] = conj(p_i) d_i q_i` and `B'[(i, i + 1)] = conj(p_i) e_i q_(i + 1)`, so taking
/// `q_0 = 1`, each `p_i` is chosen to cancel the phase of `d_i q_i`, and then `q_(i + 1)` to cancel
/// that of `conj(p_i) e_i`, in one pass down the bands.
#[allow(clippy::type_complexity)]
fn real_upper_bands<T: Scalar>(
    d: &[T],
    e: &[T],
    cols: usize,
) -> (Vec<T::Real>, Vec<T::Real>, Vec<T>, Vec<T>) {
    let mut d_real = Vec::with_capacity(d.len());
    let mut e_real = Vec::with_capacity(e.len());
    let mut left = Vec::with_capacity(d.len());
    let mut right = Vec::with_capacity(min(e.len() + 1, cols));
    if cols > 0 {
        right.push(T::one());
    }
    for (i, &di) in d.iter().enumerate() {
        let dq = di * right[i];
        let p = phase(dq);
        d_real.push(dq.abs());
        left.push(p);
        if let Some(&ei) = e.get(i) {
            let pe = p.conj() * ei;
            right.push(phase(pe).conj());
            e_real.push(pe.abs());
        }
    }
    (d_real, e_real, left, right)
}

impl<T: Scalar> From<BiDiagonalRaw<T>> for BiDiagonal<T> {
    /// Forms `U`, `B` and `V` from a [`BiDiagonalRaw`].
    fn from(raw: BiDiagonalRaw<T>) -> Self {
        BiDiagonal {
            u: raw.form_u(),
            b: raw.form_b(),
            v: raw.form_v(),
        }
    }
}

#[cfg(test)]
mod bidiagonal_tests {
    use super::{BiDiagonalRaw, BidiagonalForm};
    use crate::definitions::matrix::Matrix;
    use crate::math::reflectors::{householder_vector, HouseholderReflectors};
    use num::complex::Complex64;

    #[test]
    fn form_u_thin_is_the_leading_columns_of_form_u() {
        use crate::definitions::approx_eq::{ApproxEq, Tol};
        use crate::definitions::errors::TensorErrors;

        for (m, n) in [(6, 3), (5, 5), (3, 6), (4, 1), (1, 4), (3, 0), (0, 3)] {
            let re = Matrix::<f64>::rand(m, n);
            let z = Matrix::new(
                m,
                n,
                re.elements()
                    .iter()
                    .zip(Matrix::<f64>::rand(m, n).elements())
                    .map(|(&a, &b)| Complex64::new(a, b))
                    .collect(),
            )
            .unwrap();
            for raw in [re.clone().upper_bidiagonal_raw(), re.lower_bidiagonal_raw()] {
                let u = raw.form_u();
                for k in 0..=m {
                    let expected = u.slice(0..m, 0..k).unwrap().clone_into_matrix();
                    let thin = raw.form_u_thin(k).unwrap();
                    assert!(
                        thin.approx_eq(&expected, Tol::absolute(1e-12)),
                        "{m} x {n}, k = {k}"
                    );
                }
                assert!(matches!(
                    raw.form_u_thin(m + 1),
                    Err(TensorErrors::SliceIndicesOutOfBounds { .. })
                ));
            }
            for raw in [z.clone().upper_bidiagonal_raw(), z.lower_bidiagonal_raw()] {
                let u = raw.form_u();
                for k in 0..=m {
                    let expected = u.slice(0..m, 0..k).unwrap().clone_into_matrix();
                    let thin = raw.form_u_thin(k).unwrap();
                    assert!(
                        thin.approx_eq(&expected, Tol::absolute(1e-12)),
                        "complex {m} x {n}, k = {k}"
                    );
                }
            }
        }
    }

    /// A raw decomposition with no reflections, so that `Q_U` and `Q_V` are identities.
    fn raw_without_reflections<T: crate::definitions::traits::Scalar>(
        form: BidiagonalForm,
        (m, n): (usize, usize),
        d: Vec<T::Real>,
        e: Vec<T::Real>,
        u_phases: Vec<T>,
        v_phases: Vec<T>,
    ) -> BiDiagonalRaw<T> {
        let (u_offset, v_offset) = match form {
            BidiagonalForm::Upper => (0, 1),
            BidiagonalForm::Lower => (1, 0),
        };
        BiDiagonalRaw {
            form,
            d,
            e,
            u_reflectors: HouseholderReflectors::new(m, u_offset, 0),
            v_reflectors: HouseholderReflectors::new(n, v_offset, 0),
            u_phases,
            v_phases,
        }
    }

    #[test]
    fn form_b_places_the_bands_for_each_form_and_shape() {
        // Upper, wide (2 x 4): e runs one past the square block, to B[(1, 2)].
        let upper_wide = raw_without_reflections::<f64>(
            BidiagonalForm::Upper,
            (2, 4),
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![1.0; 2],
            vec![1.0; 3],
        );
        let expected = Matrix::new(2, 4, vec![1.0, 3.0, 0.0, 0.0, 0.0, 2.0, 4.0, 0.0]).unwrap();
        assert_eq!(upper_wide.form_b(), expected);

        // Upper, tall (3 x 2): e stays inside the square block.
        let upper_tall = raw_without_reflections::<f64>(
            BidiagonalForm::Upper,
            (3, 2),
            vec![1.0, 2.0],
            vec![3.0],
            vec![1.0; 2],
            vec![1.0; 2],
        );
        let expected = Matrix::new(3, 2, vec![1.0, 3.0, 0.0, 2.0, 0.0, 0.0]).unwrap();
        assert_eq!(upper_tall.form_b(), expected);

        // Lower, tall (4 x 2): e runs one past the square block, to B[(2, 1)].
        let lower_tall = raw_without_reflections::<f64>(
            BidiagonalForm::Lower,
            (4, 2),
            vec![1.0, 2.0],
            vec![3.0, 4.0],
            vec![1.0; 3],
            vec![1.0; 2],
        );
        let expected = Matrix::new(4, 2, vec![1.0, 0.0, 3.0, 2.0, 0.0, 4.0, 0.0, 0.0]).unwrap();
        assert_eq!(lower_tall.form_b(), expected);

        // Empty.
        let empty = raw_without_reflections::<f64>(
            BidiagonalForm::Upper,
            (0, 3),
            vec![],
            vec![],
            vec![],
            vec![],
        );
        assert_eq!((empty.form_b().rows(), empty.form_b().cols()), (0, 3));
    }

    #[test]
    fn form_b_is_real_for_complex_values() {
        let raw = raw_without_reflections::<Complex64>(
            BidiagonalForm::Upper,
            (2, 2),
            vec![1.0, 2.0],
            vec![3.0],
            vec![Complex64::ONE; 2],
            vec![Complex64::ONE; 2],
        );
        let b = raw.form_b();
        assert_eq!(b[(0, 1)], Complex64::new(3.0, 0.0));
        assert!(b.elements().iter().all(|x| x.im == 0.0));
    }

    #[test]
    fn phases_scale_only_the_leading_columns() {
        let (i, minus_one) = (Complex64::I, Complex64::new(-1.0, 0.0));
        // Upper, wide (2 x 4): V has min(m + 1, n) = 3 phases, so its last column is untouched.
        let raw = raw_without_reflections::<Complex64>(
            BidiagonalForm::Upper,
            (2, 4),
            vec![1.0, 1.0],
            vec![1.0, 1.0],
            vec![i, minus_one],
            vec![minus_one, i, -i],
        );
        let u = raw.form_u();
        let v = raw.form_v();
        for k in 0..2 {
            assert_eq!(u[(k, k)], raw.u_phases[k]);
        }
        for k in 0..3 {
            assert_eq!(v[(k, k)], raw.v_phases[k]);
        }
        assert_eq!(v[(3, 3)], Complex64::ONE);
        let off_diagonal_zero = |q: &Matrix<Complex64>| {
            (0..q.rows())
                .flat_map(|r| (0..q.cols()).map(move |c| (r, c)))
                .filter(|(r, c)| r != c)
                .all(|at| q[at] == Complex64::ZERO)
        };
        assert!(off_diagonal_zero(&u) && off_diagonal_zero(&v));
    }

    #[test]
    fn form_v_applies_phases_after_the_reflectors() {
        // One reflector at offset 1 in a 3 x 3 V, then a phase of -1 on column 1.
        let mut x: Vec<f64> = vec![3.0, 4.0];
        householder_vector(&mut x).unwrap();
        let mut v_reflectors = HouseholderReflectors::new(3, 1, 1);
        v_reflectors.push(x);
        let q_v = v_reflectors.accumulate();

        let raw = BiDiagonalRaw::<f64> {
            form: BidiagonalForm::Upper,
            d: vec![1.0; 3],
            e: vec![1.0; 2],
            u_reflectors: HouseholderReflectors::new(3, 0, 0),
            v_reflectors,
            u_phases: vec![1.0; 3],
            v_phases: vec![1.0, -1.0, 1.0],
        };
        let v = raw.form_v();
        for r in 0..3 {
            assert_eq!(v[(r, 0)], q_v[(r, 0)]);
            assert_eq!(v[(r, 1)], -q_v[(r, 1)]);
            assert_eq!(v[(r, 2)], q_v[(r, 2)]);
        }
    }

    use super::BiDiagonal;
    use crate::definitions::approx_eq::{ApproxEq, Tol};
    use crate::definitions::traits::Scalar;
    use num::Zero;

    /// Checks that the decomposition of `a` in `form` reconstructs it, that `U` and `V` are
    /// unitary, that the bands are real, non-negative and of the documented lengths, and that
    /// the formed `B` is bidiagonal of the right form.
    fn check<T: Scalar + std::fmt::Debug>(a: Matrix<T>, form: BidiagonalForm, tol: T::Real) {
        let (m, n) = (a.rows(), a.cols());
        let raw = match form {
            BidiagonalForm::Upper => a.clone().upper_bidiagonal_raw(),
            BidiagonalForm::Lower => a.clone().lower_bidiagonal_raw(),
        };
        assert_eq!(raw.form, form);

        let p = m.min(n);
        let (e_len, u_len, v_len) = match form {
            BidiagonalForm::Upper => (m.min(n.saturating_sub(1)), p, (m + 1).min(n)),
            BidiagonalForm::Lower => (m.saturating_sub(1).min(n), (n + 1).min(m), p),
        };
        assert_eq!(raw.d.len(), p, "d for {m} x {n} {form:?}");
        assert_eq!(raw.e.len(), e_len, "e for {m} x {n} {form:?}");
        assert_eq!(raw.u_phases.len(), u_len, "u_phases for {m} x {n} {form:?}");
        assert_eq!(raw.v_phases.len(), v_len, "v_phases for {m} x {n} {form:?}");
        assert!(raw.d.iter().chain(&raw.e).all(|x| *x >= T::Real::zero()));

        let BiDiagonal { u, b, v } = raw.into();
        let formed = match form {
            BidiagonalForm::Upper => a.clone().upper_bidiagonal(),
            BidiagonalForm::Lower => a.clone().lower_bidiagonal(),
        };
        assert_eq!(
            formed,
            BiDiagonal {
                u: u.clone(),
                b: b.clone(),
                v: v.clone()
            }
        );

        assert_eq!(
            (u.rows(), u.cols(), b.rows(), b.cols(), v.rows(), v.cols()),
            (m, m, m, n, n, n)
        );
        let margin = Tol::absolute(tol);
        if m > 0 && n > 0 {
            let reconstructed = u
                .mat_mul(&b)
                .unwrap()
                .mat_mul(&v.clone().conj_transpose())
                .unwrap();
            assert!(
                reconstructed.approx_eq(&a, margin),
                "U B Vᴴ != A for {m} x {n} {form:?}"
            );
        }
        if m > 0 {
            let uhu = u.clone().conj_transpose().mat_mul(&u).unwrap();
            assert!(uhu.approx_eq(&Matrix::identity(m), margin));
        }
        if n > 0 {
            let vhv = v.clone().conj_transpose().mat_mul(&v).unwrap();
            assert!(vhv.approx_eq(&Matrix::identity(n), margin));
        }
        for r in 0..m {
            for c in 0..n {
                let on_band = c == r
                    || match form {
                        BidiagonalForm::Upper => c == r + 1,
                        BidiagonalForm::Lower => r == c + 1,
                    };
                if !on_band {
                    assert!(b[(r, c)] == T::zero());
                }
                assert!(b[(r, c)].im() == T::Real::zero());
            }
        }
    }

    const SHAPES: [(usize, usize); 16] = [
        (0, 0),
        (0, 3),
        (3, 0),
        (1, 1),
        (1, 2),
        (2, 1),
        (1, 5),
        (5, 1),
        (2, 2),
        (3, 3),
        (5, 3),
        (3, 5),
        (4, 5),
        (5, 4),
        (8, 8),
        (20, 13),
    ];

    #[test]
    fn real_bidiagonal_reconstructs_every_shape() {
        for (m, n) in SHAPES {
            let a =
                Matrix::<f64>::rand(m, n) * 2.0 - Matrix::<f64>::from_shape(m, n).map(|_: f64| 1.0);
            check(a.clone(), BidiagonalForm::Upper, 1e-10);
            check(a, BidiagonalForm::Lower, 1e-10);
        }
    }

    #[test]
    fn complex_bidiagonal_reconstructs_every_shape() {
        for (m, n) in SHAPES {
            let a = Matrix::<f64>::rand(m, n).into_complex()
                + Matrix::<f64>::rand(m, n).into_complex() * Complex64::I;
            check(a.clone(), BidiagonalForm::Upper, 1e-10);
            check(a, BidiagonalForm::Lower, 1e-10);
        }
    }

    #[test]
    fn bidiagonal_handles_zero_columns_and_rows() {
        // Column 0 is zero (a skipped left step) and row 1 is zero right of the diagonal.
        let a = Matrix::<f64>::new(
            4,
            4,
            vec![
                0.0, 1.0, 2.0, 3.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0, -1.0, 2.0, 0.0, 2.0, 1.0, 1.0,
            ],
        )
        .unwrap();
        for form in [BidiagonalForm::Upper, BidiagonalForm::Lower] {
            check(a.clone(), form, 1e-12);
            check(a.clone().into_complex(), form, 1e-12);
            check(Matrix::<f64>::zeros(3, 4), form, 0.0);
        }
    }

    #[test]
    fn lower_bands_match_the_upper_bands_of_the_conjugate_transpose() {
        let a = Matrix::<f64>::rand(4, 6).into_complex()
            + Matrix::<f64>::rand(4, 6).into_complex() * Complex64::I;
        let lower = a.clone().lower_bidiagonal_raw();
        let upper = a.conj_transpose().upper_bidiagonal_raw();
        for (x, y) in lower
            .d
            .iter()
            .zip(&upper.d)
            .chain(lower.e.iter().zip(&upper.e))
        {
            assert!((x - y).abs() < 1e-12);
        }
    }
}
