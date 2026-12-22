//! Singular value decomposition `A = U Σ Vᴴ`.
//!
//! - [`Matrix::svd_full`] returns an [`Svd`] with square `u` and `v`.
//! - [`Matrix::svd_thin`] returns an [`Svd`] with only the columns of `u` and `v` that the
//!   singular values multiply, which is much cheaper for tall or wide matrices.
//! - [`Matrix::singular_values`] returns only the singular values, in descending order.
//!
//! [`svd_form_s`] builds the diagonal matrix `Σ` from the singular values.

use crate::definitions::approx_eq::Tol;
use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::{real, RealField, Scalar};
use crate::math::bidiagonal::BiDiagonalRaw;
use crate::math::householder::{Qr, QrRaw};
use num::{Float, Zero};

/// The most implicit QR sweeps [`implicit_shifted_qr`] makes per singular value before giving up.
/// Each sweep usually deflates within two or three, so this only stops iteration that is not
/// converging.
pub(crate) const SVD_MAX_SWEEPS: usize = 30;

/// A tall m x n matrix is first reduced to its n x n triangular factor by a QR decomposition
/// when m > QR_CROSSOVER · n, as the bidiagonalization of the triangular factor is then cheaper
/// than that of the whole matrix by more than the QR decomposition costs.
const QR_CROSSOVER: f64 = 1.6;

/*
--------------------------------------------
* SVD
--------------------------------------------
*/

/// The singular value decomposition `A = USVᴴ` given by [`Matrix::svd_full`] or
/// [`Matrix::svd_thin`], where `S` is the diagonal matrix formed from the singular values by
/// [`svd_form_s`].
///
/// For an m x n matrix with `k = min(m, n)`, the shapes depend on which one returned it:
///
/// | | `u` | `S` | `v` |
/// |---|---|---|---|
/// | [`svd_full`](Matrix::svd_full) | m x m | m x n | n x n |
/// | [`svd_thin`](Matrix::svd_thin) | m x k | k x k | n x k |
///
/// Note that `v` is `V` itself, not its conjugate transpose `Vᴴ` (which, for example, NumPy's
/// `svd` returns instead).
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::svd::Svd;
///
/// let input = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
/// let Svd { u, singular_values, v } = input.svd_full().unwrap();
/// assert_eq!((u.rows(), singular_values.len(), v.rows()), (2, 2, 3));
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Svd<T: Scalar> {
    /// The left singular vectors, as orthonormal columns: unitary, of shape m x m, from
    /// [`svd_full`](Matrix::svd_full), and of shape m x min(m, n) from
    /// [`svd_thin`](Matrix::svd_thin).
    pub u: Matrix<T>,
    /// The `min(m, n)` singular values, in descending order.
    pub singular_values: Vec<T::Real>,
    /// The right singular vectors, as orthonormal columns: unitary, of shape n x n, from
    /// [`svd_full`](Matrix::svd_full), and of shape n x min(m, n) from
    /// [`svd_thin`](Matrix::svd_thin).
    pub v: Matrix<T>,
}

/// Singular value decomposition.
impl<T: Scalar> Matrix<T> {
    /// Returns the [`Svd`] of this matrix, with `u`, `singular_values` and `v` such that
    /// `self = U * S * Vᴴ`, where `S` is formed by [`svd_form_s`] using the returned singular
    /// values and `Vᴴ` is the conjugate transpose of `v` (just the transpose for real values).
    ///
    /// If `self` is m x n, then `U` is m x m, `S` is m x n, and `V` is n x n.
    /// Singular values are returned in descending order.
    ///
    /// This only fails if the iteration does not converge, in which
    /// case [`TensorErrors::SVDDidNotConverge`] is returned.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::svd::{svd_form_s, Svd};
    ///
    /// let input = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let Svd { u, singular_values, v } = input.clone().svd_full().unwrap();
    /// let s = svd_form_s(&singular_values, 2, 2);
    /// let reconstructed = u
    ///     .mat_mul_mt(&s)
    ///     .unwrap()
    ///     .mat_mul_mt(&v.transpose_mt())
    ///     .unwrap();
    ///
    /// assert!(reconstructed.elements().iter().zip(input.elements()).all(|(actual, expected)|
    ///     (actual - expected).abs() < 1e-10
    /// ));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::svd::Svd;
    ///
    /// let c = |re, im| Complex64::new(re, im);
    /// let input = Matrix::new(2, 2, vec![c(1.0, 1.0), c(2.0, 0.0), c(3.0, 0.0), c(0.0, -1.0)]).unwrap();
    /// let Svd { u, singular_values, v } = input.clone().svd_full().unwrap();
    /// let s = Matrix::new(
    ///     2,
    ///     2,
    ///     vec![c(singular_values[0], 0.0), c(0.0, 0.0), c(0.0, 0.0), c(singular_values[1], 0.0)],
    /// ).unwrap();
    /// let reconstructed = u.mat_mul_mt(&s).unwrap().mat_mul_mt(&v.conj_transpose_mt()).unwrap();
    ///
    /// assert!(reconstructed.elements().iter().zip(input.elements()).all(|(actual, expected)|
    ///     (actual - expected).norm() < 1e-10
    /// ));
    /// ```
    pub fn svd_full(self) -> Result<Svd<T>, TensorErrors<T::Real>> {
        let (m, n) = (self.rows, self.cols);

        if m < n {
            // If Aᴴ = USVᴴ then A = VSUᴴ, so the roles of U and V swap.
            let transposed = self.conj_transpose_mt().svd_full()?;
            return Ok(Svd {
                u: transposed.v,
                singular_values: transposed.singular_values,
                v: transposed.u,
            });
        }

        // With no columns there are no singular values, and any unitary U will do. This is
        // handled up front as the QR path would otherwise multiply by an empty matrix.
        if n == 0 {
            return Ok(Svd {
                u: Matrix::identity(m),
                singular_values: Vec::new(),
                v: Matrix::identity(0),
            });
        }

        let mut qr_q = None;

        // Only do QR reduction if m > 1.6 * n, otherwise the bidiagonalization is more efficient.
        let to_reduce = if m as f64 > n as f64 * QR_CROSSOVER {
            let Qr { q, mut r } = self.householder();
            r.elements.truncate(n * n);
            r.rows = n;
            qr_q = Some(q);
            r
        } else {
            self
        };

        // All the columns of `ub`: `svd_full` keeps the whole of U.
        let ub_cols = to_reduce.rows;
        let (ub, d, vb) = bidiagonal_svd(to_reduce, ub_cols)?;

        let u = if let Some(q) = qr_q {
            // SAFETY: `ub` is nxn, `q` is mxm, and n < m.
            unsafe {
                let q1 = q
                    .slice_unchecked(0..m, 0..n)
                    .clone_into_matrix()
                    .mat_mul_unchecked_mt(&ub);
                let q2 = q.slice_unchecked(0..m, n..m).clone_into_matrix();
                q1.concat_along_rows_unchecked(q2)
            }
        } else {
            ub
        };

        Ok(Svd {
            u,
            singular_values: d,
            v: vb,
        })
    }

    /// Returns the thin (or economy) [`Svd`] of this matrix: with `k = min(m, n)`, only the first
    /// `k` left and right singular vectors, such that `self = U * S * Vᴴ` where `S` is the k x k
    /// diagonal matrix of the singular values (formed by `svd_form_s(&singular_values, k, k)`)
    /// and `Vᴴ` is the conjugate transpose of `v` (just the transpose for real values).
    ///
    /// If `self` is m x n, then `U` is m x k, `S` is k x k, and `V` is n x k. So for a tall
    /// matrix (m > n) `U` is trimmed and `V` is square, for a wide one (m < n) `V` is trimmed and
    /// `U` is square, and for a square one this is the full SVD.
    ///
    /// # Contract
    /// For an m x n matrix with `k = min(m, n)`, the result satisfies:
    /// - `singular_values` has length `k`, holds non-negative values, and is in descending order.
    ///   These are the same values as [`singular_values`](Self::singular_values) returns.
    /// - `u` (m x k) and `v` (n x k) have orthonormal columns: `UᴴU = VᴴV = I_k`. Only the
    ///   square factor is unitary: for a tall matrix, `UUᴴ` is the projection onto the column
    ///   space of `U`, not `I_m` (and likewise `VVᴴ` for a wide one).
    /// - `self = U * S * Vᴴ`, up to rounding error.
    /// - Column `i` of `u` and of `v` is a pair of left and right singular vectors for
    ///   `singular_values[i]`, so `A vᵢ = σᵢ uᵢ` and `Aᴴ uᵢ = σᵢ vᵢ`. This holds for the zero
    ///   singular values too: their columns are still orthonormal, and are not zero.
    /// - The columns that are dropped, compared to [`svd_full`](Self::svd_full), are exactly the
    ///   ones that multiply the zero rows or columns of the full `S`: the last `m - k` columns of
    ///   the full `U`, which span the orthogonal complement of the column space (the null space
    ///   of `Aᴴ`), or the last `n - k` columns of the full `V`, which span part of the null
    ///   space of `A`. Use [`svd_full`](Self::svd_full) when those are needed.
    /// - As for any SVD, the singular vectors are not unique: each pair `(uᵢ, vᵢ)` can be scaled
    ///   by the same unit-modulus factor (a sign, for real values), and the vectors of a repeated
    ///   singular value can be any orthonormal basis of their subspace. So `u` and `v` need not
    ///   be equal to the leading columns of the factors from [`svd_full`](Self::svd_full), but
    ///   they are equally valid.
    /// - If m or n is 0 then `k` is 0: there are no singular values, and `u` and `v` have shapes
    ///   m x 0 and n x 0.
    ///
    /// The thin factors are cheaper to compute than the full ones, by most of the work of forming
    /// `U` (or `V`) when m is much larger than n (or n than m).
    ///
    /// This only fails if the iteration does not converge, in which case
    /// [`TensorErrors::SVDDidNotConverge`] is returned.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::svd::{svd_form_s, Svd};
    ///
    /// let input = Matrix::<f64>::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    /// let Svd { u, singular_values, v } = input.clone().svd_thin().unwrap();
    /// assert_eq!((u.rows(), u.cols()), (3, 2));
    /// assert_eq!(singular_values.len(), 2);
    /// assert_eq!((v.rows(), v.cols()), (2, 2));
    ///
    /// let s = svd_form_s(&singular_values, 2, 2);
    /// let reconstructed = u
    ///     .mat_mul_mt(&s)
    ///     .unwrap()
    ///     .mat_mul_mt(&v.transpose_mt())
    ///     .unwrap();
    /// assert!(reconstructed.elements().iter().zip(input.elements()).all(|(actual, expected)|
    ///     (actual - expected).abs() < 1e-10
    /// ));
    /// ```
    ///
    /// For a wide matrix, `V` is the trimmed factor:
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::svd::Svd;
    ///
    /// let input = Matrix::<f64>::new(2, 3, vec![3.0, 2.0, 2.0, 2.0, 3.0, -2.0]).unwrap();
    /// let Svd { u, singular_values, v } = input.svd_thin().unwrap();
    /// assert_eq!((u.rows(), u.cols()), (2, 2));
    /// assert!((singular_values[0] - 5.0).abs() < 1e-12 && (singular_values[1] - 3.0).abs() < 1e-12);
    /// assert_eq!((v.rows(), v.cols()), (3, 2));
    /// ```
    pub fn svd_thin(self) -> Result<Svd<T>, TensorErrors<T::Real>> {
        let (m, n) = (self.rows, self.cols);

        if m < n {
            // If Aᴴ = USVᴴ then A = VSUᴴ, so the roles of U and V swap. Aᴴ is tall, so its thin
            // SVD trims its U, which is the V of A: only the tall case trims anything.
            let transposed = self.conj_transpose_mt().svd_thin()?;
            return Ok(Svd {
                u: transposed.v,
                singular_values: transposed.singular_values,
                v: transposed.u,
            });
        }

        // From here m >= n, so k = n: U is m x n and V is n x n.
        if n == 0 {
            return Ok(Svd {
                u: Matrix::zeros(m, 0),
                singular_values: Vec::new(),
                v: Matrix::zeros(0, 0),
            });
        }

        if m as f64 > n as f64 * QR_CROSSOVER {
            // A = Q [R₁; 0] and R₁ = ub · S · vbᴴ, so A = (Q [ub; 0]) · S · vbᴴ, and the thin U is
            // Q [ub; 0]. Applying the reflectors of Q to [ub; 0] gives it directly, without
            // forming Q (or even its first n columns) and then multiplying by `ub`.
            let QrRaw { mut r, reflectors } = self.householder_r();
            r.elements.truncate(n * n);
            r.rows = n;

            let (mut u, d, v) = bidiagonal_svd(r, n)?;
            u.elements.resize(m * n, T::zero());
            u.rows = m;
            // SAFETY: `u` has m rows, the order of the reflectors of an m x n QR decomposition.
            unsafe { reflectors.apply_left_unchecked(u.slice_unchecked_mut(0..m, 0..n)) };

            Ok(Svd {
                u,
                singular_values: d,
                v,
            })
        } else {
            let (u, d, v) = bidiagonal_svd(self, n)?;
            Ok(Svd {
                u,
                singular_values: d,
                v,
            })
        }
    }

    /// Returns the `min(m, n)` singular values of this matrix (of shape (m, n)), in descending
    /// order, without computing the singular vectors.
    ///
    /// These are the same values as the `singular_values` of [`svd_full`](Self::svd_full), but
    /// much cheaper to compute: the unitary factors are never formed, and the iteration only
    /// updates the two bands of a bidiagonal matrix, which costs O(n²) in all instead of the
    /// O(n³) of applying its rotations to `U` and `V`.
    ///
    /// Returns [`TensorErrors::SVDDidNotConverge`] if the iteration does not converge.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::<f64>::new(2, 3, vec![3.0, 2.0, 2.0, 2.0, 3.0, -2.0]).unwrap();
    /// let sigma = matrix.singular_values().unwrap();
    /// assert!((sigma[0] - 5.0).abs() < 1e-12 && (sigma[1] - 3.0).abs() < 1e-12);
    /// ```
    pub fn singular_values(self) -> Result<Vec<T::Real>, TensorErrors<T::Real>> {
        let (m, n) = (self.rows, self.cols);

        if m < n {
            // Aᴴ has the same singular values as A.
            return self.conj_transpose_mt().singular_values();
        }

        // As in `svd_full`, a tall matrix is reduced to R₁ (the top n x n block of R in A = QR)
        // first, which has the same singular values. Q is never needed here, so only the
        // reflectors are computed, and they are dropped.
        let to_reduce = if m as f64 > n as f64 * QR_CROSSOVER {
            let QrRaw { mut r, .. } = self.householder_r();
            r.elements.truncate(n * n);
            r.rows = n;
            r
        } else {
            self
        };

        // The reflectors of the bidiagonalization are dropped too: only the bands are needed.
        let BiDiagonalRaw { mut d, mut e, .. } = to_reduce.upper_bidiagonal_raw();
        implicit_shifted_qr::<T>(&mut d, &mut e, None, None)?;

        // Without U and V there is no column to negate or swap, so this is just the absolute
        // values in descending order (as in `fix_signs_and_sort`).
        d.iter_mut().for_each(|x| *x = x.abs());
        d.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        Ok(d)
    }
}

/*
--------------------------------------------
* Bidiagonal SVD
--------------------------------------------
*/

/// `(U, singular values, V)`, as [`bidiagonal_svd`] returns them.
type SvdParts<T> = (
    Matrix<T>,
    Vec<<T as num::complex::ComplexFloat>::Real>,
    Matrix<T>,
);

/// The SVD of an m x n matrix `a` with m >= n >= 1, by bidiagonalization and implicit shifted QR
/// iteration: returns `(U, singular values, V)` with `a = U · S · Vᴴ`, the singular values
/// non-negative and in descending order, `V` n x n, and `U` m x `u_cols` (the first `u_cols`
/// columns of the full U, for `n <= u_cols <= m`).
///
/// `u_cols` is m for a full SVD and n for a thin one: the iteration only ever rotates the first
/// n columns of U, so the rest are the same as after the bidiagonalization, and only needed for
/// a full SVD.
fn bidiagonal_svd<T: Scalar>(
    a: Matrix<T>,
    u_cols: usize,
) -> Result<SvdParts<T>, TensorErrors<T::Real>> {
    debug_assert!(a.cols >= 1 && a.cols <= u_cols && u_cols <= a.rows);
    let bidiagonal = a.upper_bidiagonal_raw();
    let mut ub = bidiagonal
        .form_u_thin(u_cols)
        .expect("u_cols is at most m, the number of columns of U");
    let mut vb = bidiagonal.form_v();
    let BiDiagonalRaw { mut d, mut e, .. } = bidiagonal;

    implicit_shifted_qr(&mut d, &mut e, Some(&mut ub), Some(&mut vb))?;

    // After the iteration, `e` is exactly zero: each entry was set to zero once it was negligible
    // next to its neighbouring diagonal entries, which changes B by no more than rounding already
    // had. So `d` holds the singular values of `a` (unsorted, possibly negative), with
    // `a = ub · diag(d) · vbᴴ`.

    // Now we sort the singular values into descending order, making them non-negative and
    // swapping the matching columns of `ub` and `vb` so that `ub · diag(d) · vbᴴ` is unchanged.
    fix_signs_and_sort(&mut d, &mut ub, &mut vb);
    Ok((ub, d, vb))
}

/// Diagonalises the real upper bidiagonal matrix `B` with diagonal `d` and superdiagonal `e`
/// (`e.len() == d.len() - 1`, or both empty) by implicit shifted QR iteration, the core of the
/// Golub-Kahan SVD.
///
/// Repeats until every entry of `e` is zero:
/// 1. Deflation: each `e[i]` that is negligible next to `d[i]` and `d[i + 1]` is set to zero,
///    splitting `B` into independent blocks, and the bottom-most block `lo..=hi` that still has
///    a nonzero off-diagonal is chosen.
/// 2. If the block has a zero on its diagonal, it is split there with
///    [`chase_out_zero_diagonal`] instead of being swept.
/// 3. Otherwise a shift is chosen (the Wilkinson shift from the trailing 2 x 2 of `BᵀB`, or
///    zero when that shift would cost relative accuracy in the smallest singular values) and
///    the block is swept once with [`bulge_chase`].
///
/// On return `d` holds the singular values, unsorted and possibly negative (see
/// [`fix_signs_and_sort`]), and `e` is all zero.
///
/// Every rotation is also applied to the columns of `u` and `v` when they are given, so that
/// `U B Vᴴ` is unchanged: left rotations to `u` and right rotations to `v`. Both are expected to
/// already hold the factors of the bidiagonalization, and only their first `d.len()` columns are
/// touched. Pass `None` for both to compute the singular values alone.
///
/// Returns [`TensorErrors::SVDDidNotConverge`] if `e` is not all zero after the iteration limit.
fn implicit_shifted_qr<T: Scalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    mut u: Option<&mut Matrix<T>>,
    mut v: Option<&mut Matrix<T>>,
) -> Result<(), TensorErrors<T::Real>> {
    // The iteration rotates pairs of columns of U and V, about 2n² rotations in all, each of which
    // reads and writes two entries of every row. Matrices are stored row by row, so those two
    // entries are a whole row apart, and once U and V no longer fit in cache every rotation
    // pulls every row in from memory to use only a few bytes of it. Rotating columns p and q of
    // U is the same as rotating rows p and q of Uᵀ (with the same (c, s), as the rotations are
    // real), and those rows are contiguous: so the iteration works on Uᵀ and Vᵀ, where each
    // rotation runs along two contiguous rows with independent updates, and the two transposes
    // cost O(n²), next to the O(n³) of the rotations.
    if let Some(u) = u.as_deref_mut() {
        transpose_in_place(u);
    }
    if let Some(v) = v.as_deref_mut() {
        transpose_in_place(v);
    }
    let result = qr_iteration_transposed(d, e, u.as_deref_mut(), v.as_deref_mut());
    // Transpose back even when the iteration failed, so `u` and `v` are never left transposed.
    if let Some(u) = u {
        transpose_in_place(u);
    }
    if let Some(v) = v {
        transpose_in_place(v);
    }
    result
}

/// Replaces `m` with its transpose (not its conjugate transpose).
fn transpose_in_place<T: Scalar>(m: &mut Matrix<T>) {
    let transposed = std::mem::replace(m, Matrix::zeros(0, 0)).into_transpose();
    *m = transposed;
}

/// The iteration of [`implicit_shifted_qr`], on the transposes of its factors: `ut` and `vt` hold
/// `Uᵀ` and `Vᵀ`, and each rotation is applied to their rows instead of to the columns of `U`
/// and `V`.
fn qr_iteration_transposed<T: Scalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    mut ut: Option<&mut Matrix<T>>,
    mut vt: Option<&mut Matrix<T>>,
) -> Result<(), TensorErrors<T::Real>> {
    let n = d.len();
    debug_assert_eq!(e.len(), n.saturating_sub(1));
    if n <= 1 {
        return Ok(());
    }

    // As in `negligible_subdiagonal` in the Schur decomposition: an entry is negligible next to
    // `scale` if it is at most eps * scale, and entries below n * min_positive / eps always are,
    // so that underflow cannot stall the iteration.
    let tol = Tol {
        rel: T::Real::epsilon(),
        abs: T::Real::min_positive_value() * (real::<T::Real>(n as f64) / T::Real::epsilon()),
        equal_nan: false,
    };

    // Scratch for each sweep's rotations, reused so that sweeps do not allocate.
    let mut left = Vec::with_capacity(n - 1);
    let mut right = Vec::with_capacity(n - 1);
    let max_sweeps = SVD_MAX_SWEEPS * n;
    let mut sweeps = 0;

    // Rows and columns hi + 1.. have converged: their off-diagonal entries are zero, so their
    // diagonal entries are singular values and are never changed again.
    let mut hi = n - 1;
    while hi > 0 {
        // Deflate: an off-diagonal entry that is negligible next to its neighbouring diagonal
        // entries is set to zero, which perturbs B by no more than rounding already has.
        for i in 0..hi {
            if e[i] != T::Real::zero() && tol.negligible(e[i], d[i].abs() + d[i + 1].abs()) {
                e[i] = T::Real::zero();
            }
        }
        if e[hi - 1] == T::Real::zero() {
            hi -= 1;
            continue;
        }

        // The active block lo..=hi is the bottom-most one whose off-diagonal entries are all
        // nonzero: it ends at hi, and starts after the last zero off-diagonal above it.
        let mut lo = hi - 1;
        while lo > 0 && e[lo - 1] != T::Real::zero() {
            lo -= 1;
        }

        // A zero on the diagonal is used to split the block, as a shifted sweep cannot make
        // progress past it. Only exact zeros are: a tiny diagonal entry next to large
        // off-diagonal ones is still a (tiny) singular value's worth of information, and setting
        // it to zero would make that singular value exactly 0, losing all of its relative
        // accuracy. The shifted sweeps converge on such entries without help.
        let zero_at = (lo..=hi).find(|&i| d[i] == T::Real::zero());
        if let Some(i) = zero_at {
            chase_out_zero_diagonal(d, e, i, lo, hi, ut.as_deref_mut(), vt.as_deref_mut());
            continue;
        }

        if sweeps >= max_sweeps {
            return Err(TensorErrors::SVDDidNotConverge);
        }
        sweeps += 1;

        let shift = sweep_shift(d, e, lo, hi);
        bulge_chase(d, e, lo, hi, shift, &mut left, &mut right);
        if let Some(ut) = ut.as_deref_mut() {
            apply_sweep(ut, lo, &left);
        }
        if let Some(vt) = vt.as_deref_mut() {
            apply_sweep(vt, lo, &right);
        }
    }

    Ok(())
}

/// The shift for a sweep of the block `lo..=hi` (with `hi > lo`) of the upper bidiagonal matrix
/// with diagonal `d` and superdiagonal `e`: the Wilkinson shift, or zero when that is too small
/// to matter.
///
/// The Wilkinson shift is the eigenvalue of the trailing 2 x 2 of `BᵀB` (for the block) that is
/// closer to its bottom-right entry. With `δ = (a - c) / 2`, for the 2 x 2 `[a b; b c]`, it is
/// `c - b² / (δ + sign(δ)·sqrt(δ² + b²))`, which never subtracts nearly equal values.
///
/// Returns `(shift, scale)`, where `scale` is the largest magnitude in the block and `shift` is
/// relative to `scale²`: the shift for the block itself is `shift · scale²`. Everything is
/// computed on the entries divided by `scale`, and the shift is never scaled back, because
/// `scale²` overflows or underflows long before `scale` does (above about 1e19 or below about
/// 1e-19 for `f32`). [`bulge_chase`] works with the same scaled entries.
///
/// As in LAPACK's `dbdsqr`, the shift is replaced by zero when it is negligible next to
/// `d[lo]²`. Shifting by it would then change nothing that rounding does not, while a zero shift
/// computes the small singular values more accurately.
fn sweep_shift<R: RealField>(d: &[R], e: &[R], lo: usize, hi: usize) -> (R, R) {
    let scale = d[lo..=hi]
        .iter()
        .chain(&e[lo..hi])
        .fold(R::zero(), |acc, x| acc.max(x.abs()));
    if scale == R::zero() {
        // An all-zero block: any scale will do, and 1 avoids dividing by zero.
        return (R::zero(), R::one());
    }
    let (d1, d2, e1) = (d[hi - 1] / scale, d[hi] / scale, e[hi - 1] / scale);
    let e0 = if hi - 1 > lo {
        e[hi - 2] / scale
    } else {
        R::zero()
    };

    // The trailing 2 x 2 of BᵀB: (BᵀB)[j][j] = d_j² + e_(j-1)², (BᵀB)[j][j+1] = d_j·e_j.
    let a = d1 * d1 + e0 * e0;
    let b = d1 * e1;
    let c = d2 * d2 + e1 * e1;

    let delta = (a - c) / real::<R>(2.0);
    let sign = if delta >= R::zero() {
        R::one()
    } else {
        -R::one()
    };
    let denominator = delta + sign * delta.hypot(b);
    let mu = if denominator == R::zero() {
        c
    } else {
        c - b * (b / denominator)
    };

    let d_lo = d[lo] / scale;
    if mu <= R::epsilon() * d_lo * d_lo {
        (R::zero(), scale)
    } else {
        (mu, scale)
    }
}

/// Performs one implicit QR sweep with shift `shift` on the block `lo..=hi` of the upper
/// bidiagonal matrix with diagonal `d` and superdiagonal `e`, in place.
///
/// The shift is `shift · scale²`, from the pair `(shift, scale)` that [`sweep_shift`] returns,
/// with `scale > 0`. The first
/// rotation acts on columns `lo` and `lo + 1`, chosen from the direction of
/// `(d[lo]² - shift · scale², d[lo]·e[lo])` (the first column of `BᵀB - shift · scale² · I`),
/// which it computes with `d[lo]` and `e[lo]` divided by `scale` so that nothing is squared at
/// full size. It puts a nonzero
/// "bulge" below the diagonal at `(lo + 1, lo)`. Rotations then alternate between the left (to
/// remove the bulge below the diagonal, which moves it right of the superdiagonal) and the right
/// (to remove it there, which moves it below the diagonal again), chasing it down until it falls
/// off the bottom of the block at `hi`.
///
/// Rotations follow the convention of [`apply_sweep`]: `(c, s)` is chosen as in LAPACK's
/// `dlartg`, so that `[c s; -s c]` maps a pair `(f, g)` to `(r, 0)`. A left rotation on rows
/// `p, q` updates `B ← Gᵀ B` and a right rotation on columns `p, q` updates `B ← B G`, with
/// `G = [c -s; s c]` in rows and columns `p, q`, and both are accumulated as `U ← U G` and
/// `V ← V G` so that `U B Vᴴ` is unchanged.
///
/// `left` and `right` are cleared, then filled with the `(c, s)` of each left and right rotation
/// in the order they are applied: `left[k]` acts on rows `lo + k` and `lo + k + 1`, and
/// `right[k]` on columns `lo + k` and `lo + k + 1`. Each ends up with `hi - lo` rotations, ready
/// for [`apply_sweep`].
fn bulge_chase<R: RealField>(
    d: &mut [R],
    e: &mut [R],
    lo: usize,
    hi: usize,
    (shift, scale): (R, R),
    left: &mut Vec<(R, R)>,
    right: &mut Vec<(R, R)>,
) {
    debug_assert!(scale > R::zero());
    left.clear();
    right.clear();

    let mut bulge = R::zero();
    for k in lo..hi {
        // Right rotation, columns k and k+1.
        let (c, s) = if k == lo {
            // A rotation depends only on the direction of (f, g), so dividing both by scale²
            // gives the same one, without forming d[lo]², which could overflow or underflow.
            let (d_lo, e_lo) = (d[lo] / scale, e[lo] / scale);
            let (c, s, _) = givens(d_lo * d_lo - shift, d_lo * e_lo);
            (c, s)
        } else {
            let (c, s, r) = givens(e[k - 1], bulge);
            e[k - 1] = r;
            (c, s)
        };

        // Row k is (d[k], e[k]) in columns k, k+1, and row k+1 is (0, d[k+1]): rotating the
        // latter puts the new bulge below the diagonal at (k+1, k).
        let (x, y) = (d[k], e[k]);
        d[k] = c * x + s * y;
        e[k] = c * y - s * x;
        bulge = s * d[k + 1];
        d[k + 1] = c * d[k + 1];
        right.push((c, s));

        // Left rotation, rows k and k+1: zero the bulge at (k+1, k) against d[k].
        let (c, s, r) = givens(d[k], bulge);
        d[k] = r;

        // Column k+1 is (e[k], d[k+1]) in rows k, k+1, and column k+2 is (0, e[k+1]): rotating
        // the latter puts the new bulge right of the superdiagonal at (k, k+2).
        let (x, y) = (e[k], d[k + 1]);
        e[k] = c * x + s * y;
        d[k + 1] = c * y - s * x;
        if k + 1 < hi {
            bulge = s * e[k + 1];
            e[k + 1] = c * e[k + 1];
        }
        left.push((c, s));
    }
}

/// Applies a sweep of Givens rotations to the transpose `qt = Qᵀ` of a factor in place, as
/// `Q ← Q · G_0 · G_1 · ...`, that is `qt ← ... · G_1ᵀ · G_0ᵀ · qt`, where `G_k` is the identity
/// except for `[c -s; s c]` in rows and columns `lo + k` and `lo + k + 1`, with
/// `(c, s) = rotations[k]`. Each rotation updates rows `lo + k` and `lo + k + 1` of `qt` with
/// [`rotate_rows`].
///
/// The rotations are real, so this works for complex `qt` as well.
fn apply_sweep<T: Scalar>(qt: &mut Matrix<T>, lo: usize, rotations: &[(T::Real, T::Real)]) {
    // The rotations are applied in order, as each acts on the result of the one before. Each runs
    // along two whole contiguous rows of `qt` (see `implicit_shifted_qr` for why `qt` is the
    // transpose).
    for (i, &(c, s)) in rotations.iter().enumerate() {
        rotate_rows(qt, lo + i, lo + i + 1, c, s);
    }
}

/// Splits the block `lo..=hi` of the upper bidiagonal matrix with diagonal `d` and superdiagonal
/// `e` at `i`, where `d[i] == 0`, in place, so that the off-diagonal next to that zero becomes
/// zero.
///
/// A zero on the diagonal stops a shifted sweep from making progress, but it can be removed
/// directly:
/// - If `i < hi`, row `i` is zeroed with rotations from the left: rotating rows `i` and `i + 1`
///   (against `d[i + 1]`) zeroes `e[i]` but puts a nonzero at `(i, i + 2)`, which rotating rows
///   `i` and `i + 2` zeroes, and so on until it passes `hi`. These rotations pair row `i` with
///   rows that are not next to it, so they are applied to `ut` directly with [`rotate_rows`]
///   rather than through [`apply_sweep`].
/// - If `i == hi`, column `hi` is zeroed in the same way with rotations from the right, moving
///   up the block, which are applied to `vt`.
///
/// As in [`qr_iteration_transposed`], `ut` and `vt` hold the transposes `Uᵀ` and `Vᵀ` of the
/// factors, and are only updated when given.
fn chase_out_zero_diagonal<T: Scalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    i: usize,
    lo: usize,
    hi: usize,
    mut ut: Option<&mut Matrix<T>>,
    mut vt: Option<&mut Matrix<T>>,
) {
    debug_assert!(lo <= i && i <= hi && lo < hi && d[i] == T::Real::zero());

    if i < hi {
        // Row i is (0, e[i], 0, ...) from column i. Take e[i] out as the "bulge" b at (i, i + 1),
        // and for each j = i + 1..=hi, rotate rows j and i against d[j] to zero the bulge at
        // (i, j). That spreads row j's off-diagonal entry into row i, which moves the bulge to
        // (i, j + 1), until it passes the end of the block.
        let mut bulge = e[i];
        e[i] = T::Real::zero();
        for j in i + 1..=hi {
            let (c, s, r) = givens(d[j], bulge);
            d[j] = r;
            if let Some(ut) = ut.as_deref_mut() {
                rotate_rows(ut, j, i, c, s);
            }
            if j < hi {
                // Row j is (r, e[j]) in columns j, j + 1, and row i is (0, 0) there after the
                // rotation except for what it takes of e[j].
                bulge = -s * e[j];
                e[j] = c * e[j];
            }
        }
    } else {
        // Column hi is (..., 0, e[hi - 1], 0)ᵀ ending at row hi. Take e[hi - 1] out as the bulge b
        // at (hi - 1, hi), and for each j = hi - 1 down to lo, rotate columns j and hi against
        // d[j] to zero the bulge at (j, hi). That spreads column j's off-diagonal entry into
        // column hi, which moves the bulge to (j - 1, hi), until it passes the top of the block.
        let mut bulge = e[hi - 1];
        e[hi - 1] = T::Real::zero();
        for j in (lo..hi).rev() {
            let (c, s, r) = givens(d[j], bulge);
            d[j] = r;
            if let Some(vt) = vt.as_deref_mut() {
                rotate_rows(vt, j, hi, c, s);
            }
            if j > lo {
                bulge = -s * e[j - 1];
                e[j - 1] = c * e[j - 1];
            }
        }
    }
}

/// Computes the Givens rotation `(c, s, r)` that maps `(f, g)` to `(r, 0)`, as in LAPACK's
/// `dlartg`: `[c s; -s c] · [f; g] = [r; 0]`, with `c = f / r`, `s = g / r` and
/// `r = hypot(f, g)`. When `f` and `g` are both 0, this is the identity, `(1, 0, 0)`.
fn givens<R: RealField>(f: R, g: R) -> (R, R, R) {
    let r = f.hypot(g);
    if r == R::zero() {
        (R::one(), R::zero(), R::zero())
    } else {
        (f / r, g / r, r)
    }
}

/// Rotates rows `p` and `q` (with `p != q`) of `mt` in place, `mt ← Gᵀ mt`, where `G` is the
/// identity except for `[c -s; s c]` in rows and columns `p, q`: in each column,
/// `(x, y) ← (c·x + s·y, c·y - s·x)`, with `x` from row `p` and `y` from row `q`.
///
/// For `mt = Mᵀ`, this is `M ← M G`, the rotation of columns `p` and `q` of `M`. It is the update
/// that [`apply_sweep`] makes for each rotation of a sweep, for rows that need not be next to
/// each other.
fn rotate_rows<T: Scalar>(mt: &mut Matrix<T>, p: usize, q: usize, c: T::Real, s: T::Real) {
    debug_assert!(p != q && p < mt.rows() && q < mt.rows());
    let cols = mt.cols();
    // Split the storage between the two rows to borrow both mutably at once.
    let (low, high) = (p.min(q), p.max(q));
    let (head, tail) = mt.elements_mut().split_at_mut(high * cols);
    let (row_low, row_high) = (&mut head[low * cols..(low + 1) * cols], &mut tail[..cols]);
    let (row_p, row_q) = if p < q {
        (row_low, row_high)
    } else {
        (row_high, row_low)
    };
    for (x, y) in row_p.iter_mut().zip(row_q.iter_mut()) {
        let (a, b) = (*x, *y);
        *x = a * c + b * s;
        *y = b * c - a * s;
    }
}

/// Puts the singular values `d` from [`implicit_shifted_qr`] into their final form, in place:
/// makes each one non-negative, negating the matching column of `v` so that `U Σ Vᴴ` is
/// unchanged, then sorts them in descending order, swapping the matching columns of `u` and `v`.
///
/// As in LAPACK's `dbdsqr`, the sort is a selection sort, so it makes at most `d.len() - 1`
/// swaps of columns.
fn fix_signs_and_sort<T: Scalar>(d: &mut [T::Real], u: &mut Matrix<T>, v: &mut Matrix<T>) {
    let n = d.len();

    // A negative singular value is made positive by negating the matching column of v, which
    // leaves U Σ Vᴴ unchanged: d[i]·(-v_i)ᴴ = (-d[i])·v_iᴴ.
    for i in 0..n {
        if d[i] < T::Real::zero() {
            d[i] = -d[i];
            for row in v.iter_rows_mut() {
                row[i] = -row[i];
            }
        }
    }

    // Selection sort into descending order. Each singular value stays paired with its columns
    // of u and v, so every swap of two values swaps the same two columns of both.
    for i in 0..n {
        let k = (i..n).fold(i, |best, j| if d[j] > d[best] { j } else { best });
        if k != i {
            d.swap(i, k);
            for row in u.iter_rows_mut() {
                row.swap(i, k);
            }
            for row in v.iter_rows_mut() {
                row.swap(i, k);
            }
        }
    }
}

/*
--------------------------------------------
* Form the S matrix from singular values
--------------------------------------------
*/

/// Forms the `S` matrix from the singular values vector.
pub fn svd_form_s<R: RealField>(singular_values: &[R], rows: usize, cols: usize) -> Matrix<R> {
    let mut s = Matrix::zeros(rows, cols);
    for (i, &value) in singular_values.iter().enumerate() {
        s[(i, i)] = value;
    }

    s
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod svd_tests {
    use super::*;
    use num::complex::Complex64;
    use std::fmt::Debug;
    use std::ops::{Add, Mul, Sub};

    // ------------------------------------------------------------------------------
    // How these tests are built
    //
    // Everything is checked on raw row-major slices with naive triple-loop helpers, NOT
    // with `Matrix::mat_mul_mt` & co. An SVD test should not depend on the (separately
    // optimised) matmul it is supposed to help validate.
    //
    // Every case goes through `assert_valid_svd`, which checks:
    //  * shapes, non-negative finite sigma, descending order
    //  * U^H U = I and V^H V = I
    //  * A = U S V^H
    //  * sum(sigma^2) = ||A||_F^2 (independent of U and V)
    // and, where possible, sigma is compared to an independently known value.
    //
    // Reconstruction alone is a weak check: it holds for any unitary V as long as
    // sigma_i = ||w_i|| and U = W / sigma, even if the iteration never converged.
    // ------------------------------------------------------------------------------

    /// Residual tolerance (scaled by ||A||_F where relevant). Rounding gives errors of
    /// ~1e-15 for these sizes, while a real bug gives errors of order 1.
    const TOL: f64 = 1e-12;

    /// Minimal scalar abstraction so the helpers below work for both `f64` and `Complex64`.
    trait Scalar:
        Copy
        + Debug
        + Add<Output = Self>
        + Sub<Output = Self>
        + Mul<Output = Self>
        + Mul<f64, Output = Self>
    {
        const ZERO: Self;
        const ONE: Self;
        fn conj(self) -> Self;
        fn norm_sqr(self) -> f64;
        fn norm(self) -> f64;
    }

    impl Scalar for f64 {
        const ZERO: f64 = 0.0;
        const ONE: f64 = 1.0;
        fn conj(self) -> f64 {
            self
        }
        fn norm_sqr(self) -> f64 {
            self * self
        }
        fn norm(self) -> f64 {
            self.abs()
        }
    }

    impl Scalar for Complex64 {
        const ZERO: Complex64 = Complex64::new(0.0, 0.0);
        const ONE: Complex64 = Complex64::new(1.0, 0.0);
        // Fully-qualified calls to the inherent methods: `self.conj()` would resolve to
        // this trait method again and recurse forever.
        fn conj(self) -> Complex64 {
            Complex64::conj(&self)
        }
        fn norm_sqr(self) -> f64 {
            Complex64::norm_sqr(&self)
        }
        fn norm(self) -> f64 {
            Complex64::norm(self)
        }
    }

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    // ---- naive dense helpers (row-major) -----------------------------------------

    fn identity<T: Scalar>(n: usize) -> Vec<T> {
        let mut out = vec![T::ZERO; n * n];
        for i in 0..n {
            out[i * n + i] = T::ONE;
        }
        out
    }

    fn matmul<T: Scalar>(a: &[T], m: usize, k: usize, b: &[T], n: usize) -> Vec<T> {
        let mut out = vec![T::ZERO; m * n];
        for i in 0..m {
            for l in 0..k {
                let x = a[i * k + l];
                for j in 0..n {
                    out[i * n + j] = out[i * n + j] + x * b[l * n + j];
                }
            }
        }
        out
    }

    fn conj_transpose<T: Scalar>(a: &[T], rows: usize, cols: usize) -> Vec<T> {
        let mut out = vec![T::ZERO; rows * cols];
        for i in 0..rows {
            for j in 0..cols {
                out[j * rows + i] = a[i * cols + j].conj();
            }
        }
        out
    }

    /// Largest entrywise |a - b|. Fails on NaN/Inf instead of hiding it (`f64::max`
    /// silently drops NaN, which would let a NaN residual pass).
    fn max_abs_diff<T: Scalar>(a: &[T], b: &[T]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mut worst = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y).norm();
            assert!(d.is_finite(), "non-finite entry: {x:?} vs {y:?}");
            worst = worst.max(d);
        }
        worst
    }

    fn frobenius<T: Scalar>(a: &[T]) -> f64 {
        a.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt()
    }

    /// The one check every SVD must pass. `a` is m x n; `u` m x m; `v` n x n (all row-major).
    fn assert_valid_svd<T: Scalar>(a: &[T], m: usize, n: usize, u: &[T], sigma: &[f64], v: &[T]) {
        let p = m.min(n);
        assert_eq!(u.len(), m * m, "U must be m x m");
        assert_eq!(v.len(), n * n, "V must be n x n");
        assert_eq!(sigma.len(), p, "one singular value per min(m, n)");
        assert!(
            sigma.iter().all(|s| s.is_finite() && *s >= 0.0),
            "{sigma:?}"
        );
        assert!(
            sigma.windows(2).all(|w| w[0] >= w[1]),
            "not descending: {sigma:?}"
        );

        let a_norm = frobenius(a);
        let scale = a_norm.max(1.0);

        // U^H U = I and V^H V = I. (Square, so this also gives U U^H = I.)
        let uhu = matmul(&conj_transpose(u, m, m), m, m, u, m);
        let d = max_abs_diff(&uhu, &identity(m));
        assert!(d < TOL, "||U^H U - I||_max = {d:e}");
        let vhv = matmul(&conj_transpose(v, n, n), n, n, v, n);
        let d = max_abs_diff(&vhv, &identity(n));
        assert!(d < TOL, "||V^H V - I||_max = {d:e}");

        // A = sum_{k < p} sigma_k u_k v_k^H   (S is m x n with sigma on the diagonal).
        let mut recon = vec![T::ZERO; m * n];
        for k in 0..p {
            for i in 0..m {
                let uik = u[i * m + k] * sigma[k];
                for j in 0..n {
                    recon[i * n + j] = recon[i * n + j] + uik * v[j * n + k].conj();
                }
            }
        }
        let d = max_abs_diff(&recon, a);
        assert!(d < TOL * scale, "max |A - U S V^H| = {d:e}");

        // Frobenius invariance: ||A||_F^2 = sum sigma_i^2.
        let s2: f64 = sigma.iter().map(|s| s * s).sum();
        assert!(
            (s2 - a_norm * a_norm).abs() < TOL * scale * scale,
            "{s2} vs {}",
            a_norm * a_norm
        );
    }

    // ---- thin wrappers: Matrix in, raw vectors out ---------------------------------

    fn svd_real(m: usize, n: usize, data: &[f64]) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
        let Svd {
            u,
            singular_values: s,
            v,
        } = Matrix::new(m, n, data.to_vec())
            .unwrap()
            .svd_full()
            .unwrap();
        assert_eq!((u.rows(), u.cols()), (m, m));
        assert_eq!((v.rows(), v.cols()), (n, n));
        (u.elements().to_vec(), s, v.elements().to_vec())
    }

    fn svd_complex(
        m: usize,
        n: usize,
        data: &[Complex64],
    ) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>) {
        let Svd {
            u,
            singular_values: s,
            v,
        } = Matrix::new(m, n, data.to_vec())
            .unwrap()
            .svd_full()
            .unwrap();
        assert_eq!((u.rows(), u.cols()), (m, m));
        assert_eq!((v.rows(), v.cols()), (n, n));
        (u.elements().to_vec(), s, v.elements().to_vec())
    }

    fn check_real(m: usize, n: usize, data: &[f64]) -> Vec<f64> {
        let (u, s, v) = svd_real(m, n, data);
        assert_valid_svd(data, m, n, &u, &s, &v);
        s
    }

    fn check_complex(m: usize, n: usize, data: &[Complex64]) -> Vec<f64> {
        let (u, s, v) = svd_complex(m, n, data);
        assert_valid_svd(data, m, n, &u, &s, &v);
        s
    }

    // ---- deterministic pseudo-random data (no external rand dependency) -------------

    struct Lcg(u64);
    impl Lcg {
        /// Uniform in [-1, 1).
        fn next(&mut self) -> f64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        }
        fn real(&mut self, len: usize) -> Vec<f64> {
            (0..len).map(|_| self.next()).collect()
        }
        fn complex(&mut self, len: usize) -> Vec<Complex64> {
            (0..len).map(|_| c(self.next(), self.next())).collect()
        }
    }

    /// Singular values of a 2-column real matrix via the closed form for the eigenvalues
    /// of the 2x2 Gram matrix. Independent of the code under test.
    fn gram_sigma_2col(cols: [&[f64]; 2]) -> [f64; 2] {
        let dot = |x: &[f64], y: &[f64]| x.iter().zip(y).map(|(a, b)| a * b).sum::<f64>();
        let (a, b, d) = (
            dot(cols[0], cols[0]),
            dot(cols[0], cols[1]),
            dot(cols[1], cols[1]),
        );
        let (tr, det) = (a + d, a * d - b * b);
        let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
        [
            ((tr + disc) / 2.0).sqrt(),
            ((tr - disc) / 2.0).max(0.0).sqrt(),
        ]
    }

    // =============================================================================
    // The original tests (same names), strengthened
    // =============================================================================

    #[test]
    fn f64_diagonal_matrix_has_known_singular_values() {
        let input = [3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0];
        let sigma = check_real(3, 3, &input);
        for (got, want) in sigma.iter().zip([3.0, 2.0, 1.0]) {
            assert!((got - want).abs() < TOL, "{sigma:?}");
        }
    }

    #[test]
    fn f64_tall_and_wide_matrices_reconstruct() {
        // A = [[1,2],[3,4],[5,6]]; sigma ~ [9.5255, 0.5143] from the 2x2 Gram matrix.
        let tall = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let expected = gram_sigma_2col([&[1.0, 3.0, 5.0], &[2.0, 4.0, 6.0]]);
        let sigma = check_real(3, 2, &tall);
        assert!((sigma[0] - expected[0]).abs() < TOL && (sigma[1] - expected[1]).abs() < TOL);

        // The transpose has the same singular values; this exercises the wide (m < n) path.
        let tall_transposed = conj_transpose(&tall, 3, 2); // 2 x 3 = [[1,3,5],[2,4,6]]
        let sigma_wide = check_real(2, 3, &tall_transposed);
        assert!((sigma_wide[0] - sigma[0]).abs() < TOL && (sigma_wide[1] - sigma[1]).abs() < TOL);

        // The original wide input [[1,2,3],[4,5,6]]; its sigma are those of its transpose,
        // whose columns are (1,2,3) and (4,5,6).
        let wide = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 x 3
        let expected = gram_sigma_2col([&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);
        let sigma_wide = check_real(2, 3, &wide);
        assert!((sigma_wide[0] - expected[0]).abs() < TOL);
        assert!((sigma_wide[1] - expected[1]).abs() < TOL);
    }

    #[test]
    fn f64_rank_deficient_matrix_has_unitary_factors_and_reconstructs() {
        // Column 2 = 2 * column 1, so rank 1 and sigma_0 = ||A||_F = sqrt(14 * 5) = sqrt(70).
        let input = [1.0, 2.0, 2.0, 4.0, 3.0, 6.0];
        let sigma = check_real(3, 2, &input);
        assert!((sigma[0] - 70f64.sqrt()).abs() < TOL, "{sigma:?}");
        assert!(sigma[1] < TOL, "{sigma:?}");
    }

    #[test]
    fn f64_zero_and_singleton_matrices_are_handled() {
        let sigma = check_real(3, 2, &[0.0; 6]);
        assert!(sigma.iter().all(|&s| s == 0.0));

        // Compared with a tolerance: exact float equality is not something an SVD promises.
        let sigma = check_real(1, 1, &[-7.25]);
        assert!((sigma[0] - 7.25).abs() < TOL);
    }

    #[test]
    fn f64_svd_form_s_has_full_rectangular_shape() {
        let s = svd_form_s(&[5.0, 3.0, 1.0], 4, 3);
        assert_eq!((s.rows(), s.cols()), (4, 3));
        assert_eq!(
            s.elements(),
            &[5.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    #[rustfmt::skip]
    fn complex_diagonal_matrix_has_known_singular_values() {
        let input = [
            c(3.0, 0.0), c(0.0, 0.0), c(0.0, 0.0),
            c(0.0, 0.0), c(1.0, 0.0), c(0.0, 0.0),
            c(0.0, 0.0), c(0.0, 0.0), c(2.0, 0.0),
        ];
        let sigma = check_complex(3, 3, &input);
        for (got, want) in sigma.iter().zip([3.0, 2.0, 1.0]) {
            assert!((got - want).abs() < TOL, "{sigma:?}");
        }
    }

    #[test]
    fn complex_tall_matrix_reconstructs_and_has_unitary_factors() {
        // The ORIGINAL matrix: complex type but zero imaginary parts, so it behaves like
        // the f64 case. Good as a consistency check, useless for conjugation bugs (see the
        // genuinely complex tests below).
        let input = [
            c(1.0, 0.0),
            c(2.0, 0.0),
            c(3.0, 0.0),
            c(4.0, 0.0),
            c(5.0, 0.0),
            c(6.0, 0.0),
        ];
        let sigma = check_complex(3, 2, &input);
        let expected = gram_sigma_2col([&[1.0, 3.0, 5.0], &[2.0, 4.0, 6.0]]);
        assert!((sigma[0] - expected[0]).abs() < TOL && (sigma[1] - expected[1]).abs() < TOL);
    }

    #[test]
    #[rustfmt::skip]
    fn complex_wide_matrix_reconstructs() {
        let input = [
            c(1.0, 1.0), c(2.0, -1.0), c(0.0, 2.0),
            c(3.0, 0.0), c(-1.0, 1.0), c(4.0, -2.0),
        ];
        check_complex(2, 3, &input);
    }

    #[test]
    fn complex_rank_deficient_matrix_has_unitary_factors() {
        // (1 + i) * [[1, 2], [2, 4]]: rank 1, sigma_0 = ||A||_F = |1 + i| * 5 = 5 sqrt(2).
        let input = [c(1.0, 1.0), c(2.0, 2.0), c(2.0, 2.0), c(4.0, 4.0)];
        let sigma = check_complex(2, 2, &input);
        assert!((sigma[0] - 5.0 * 2f64.sqrt()).abs() < TOL, "{sigma:?}");
        assert!(sigma[1] < TOL, "{sigma:?}");
    }

    #[test]
    fn complex_zero_matrix_is_handled() {
        let sigma = check_complex(3, 2, &[c(0.0, 0.0); 6]);
        assert!(sigma.iter().all(|&s| s == 0.0));
    }

    // =============================================================================
    // New tests
    // =============================================================================

    #[test]
    fn complex_matrices_with_genuinely_complex_entries() {
        let mut rng = Lcg(11);
        for &(m, n) in &[(3, 2), (2, 3), (4, 4), (6, 3), (3, 6)] {
            let a = rng.complex(m * n);
            check_complex(m, n, &a);
        }
    }

    /// A = i * B has the same singular values as B, but every entry is purely imaginary.
    #[test]
    fn purely_imaginary_matrix_has_same_singular_values_as_its_real_part() {
        let real = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let imag: Vec<Complex64> = real.iter().map(|&x| c(0.0, x)).collect();
        let want = gram_sigma_2col([&[1.0, 3.0, 5.0], &[2.0, 4.0, 6.0]]);
        let got = check_complex(3, 2, &imag);
        assert!((got[0] - want[0]).abs() < TOL && (got[1] - want[1]).abs() < TOL);
    }

    /// Independent oracle for the complex path: the real 2m x 2n embedding
    /// [[Re, -Im], [Im, Re]] has the singular values of A, each twice.
    #[test]
    fn complex_singular_values_match_the_real_embedding() {
        let mut rng = Lcg(23);
        for &(m, n) in &[(2, 2), (3, 2), (2, 3), (5, 4), (4, 7)] {
            let a = rng.complex(m * n);
            let mut embedded = vec![0.0; 4 * m * n];
            for i in 0..m {
                for j in 0..n {
                    let z = a[i * n + j];
                    embedded[i * 2 * n + j] = z.re;
                    embedded[i * 2 * n + n + j] = -z.im;
                    embedded[(m + i) * 2 * n + j] = z.im;
                    embedded[(m + i) * 2 * n + n + j] = z.re;
                }
            }
            let sigma_c = check_complex(m, n, &a);
            let sigma_r = check_real(2 * m, 2 * n, &embedded);
            for (k, s) in sigma_c.iter().enumerate() {
                assert!((s - sigma_r[2 * k]).abs() < 1e-11, "({m},{n}) k={k}");
                assert!((s - sigma_r[2 * k + 1]).abs() < 1e-11, "({m},{n}) k={k}");
            }
        }
    }

    #[test]
    #[rustfmt::skip]
    fn random_real_matrices_of_many_shapes() {
        let mut rng = Lcg(42);
        for &(m, n) in &[
            (1, 1), (1, 5), (5, 1), (2, 2), (3, 2), (2, 3), (5, 5), (8, 3), (3, 8), (10, 10), (16, 7), (7, 16),
        ] {
            let a = rng.real(m * n);
            check_real(m, n, &a);
        }
    }

    #[test]
    #[rustfmt::skip]
    fn random_complex_matrices_of_many_shapes() {
        let mut rng = Lcg(43);
        for &(m, n) in &[
            (1, 1), (1, 5), (5, 1), (2, 2), (3, 2), (2, 3), (5, 5), (8, 3), (3, 8), (10, 10), (16, 7), (7, 16),
        ] {
            let a = rng.complex(m * n);
            check_complex(m, n, &a);
        }
    }

    /// Build A = B * C with inner dimension r, so rank(A) <= r. Exercises the completion
    /// of the n - r columns of V that the iteration does not determine.
    #[test]
    fn rank_deficient_products_complete_the_null_space() {
        let mut rng = Lcg(5);
        for &(m, n, r) in &[
            (6, 4, 2),
            (4, 6, 2),
            (5, 5, 1),
            (7, 3, 1),
            (3, 7, 2),
            (4, 4, 3),
        ] {
            let (b, cc) = (rng.real(m * r), rng.real(r * n));
            let a = matmul(&b, m, r, &cc, n);
            let sigma = check_real(m, n, &a);
            assert!(
                sigma[r..].iter().all(|&s| s < 1e-12 * sigma[0]),
                "real ({m},{n},{r}): {sigma:?}"
            );

            let (b, cc) = (rng.complex(m * r), rng.complex(r * n));
            let a = matmul(&b, m, r, &cc, n);
            let sigma = check_complex(m, n, &a);
            assert!(
                sigma[r..].iter().all(|&s| s < 1e-12 * sigma[0]),
                "complex ({m},{n},{r}): {sigma:?}"
            );
        }
    }

    /// Repeated singular values: only the *subspace* is determined, so this checks the
    /// invariants rather than particular vectors.
    #[test]
    fn repeated_singular_values() {
        // 3 * I with extra zero rows (tall).
        let mut tall = vec![0.0; 5 * 3];
        for i in 0..3 {
            tall[i * 3 + i] = 3.0;
        }
        let sigma = check_real(5, 3, &tall);
        assert!(sigma.iter().all(|&s| (s - 3.0).abs() < TOL));

        // diag(e^{ia}, e^{ib}, e^{ic}) is unitary: all sigma = 1, with complex vectors.
        let mut phases = vec![c(0.0, 0.0); 9];
        for (i, &theta) in [0.3f64, 1.9, -2.4].iter().enumerate() {
            phases[i * 3 + i] = c(theta.cos(), theta.sin());
        }
        let sigma = check_complex(3, 3, &phases);
        assert!(sigma.iter().all(|&s| (s - 1.0).abs() < TOL));
    }

    /// Singular values known by construction: A = H1 * S * H2 with H_i Householder
    /// reflectors (unitary), so sigma(A) = diag(S), including a small one.
    #[test]
    fn singular_values_known_by_construction() {
        fn reflector<T: Scalar>(v: &[T]) -> Vec<T> {
            // H = I - 2 v v^H / (v^H v)
            let n = v.len();
            let vv = v.iter().map(|x| x.norm_sqr()).sum::<f64>();
            let mut h = identity::<T>(n);
            for i in 0..n {
                for j in 0..n {
                    h[i * n + j] = h[i * n + j] - v[i] * v[j].conj() * (2.0 / vv);
                }
            }
            h
        }
        fn build<T: Scalar>(m: usize, n: usize, sigma: &[f64], vm: &[T], vn: &[T]) -> Vec<T> {
            let mut s = vec![T::ZERO; m * n];
            for (i, &x) in sigma.iter().enumerate() {
                s[i * n + i] = T::ONE * x;
            }
            let hm = reflector(vm);
            let hn = reflector(vn);
            matmul(&matmul(&hm, m, m, &s, n), m, n, &hn, n)
        }

        let mut rng = Lcg(99);
        let sigma = [10.0, 1.0, 1e-3];
        for &(m, n) in &[(3, 3), (5, 3), (3, 5)] {
            let a = build(m, n, &sigma, &rng.real(m), &rng.real(n));
            let got = check_real(m, n, &a);
            for (g, w) in got.iter().zip(sigma) {
                assert!((g - w).abs() < 1e-13 * sigma[0], "real ({m},{n}): {got:?}");
            }

            let a = build(m, n, &sigma, &rng.complex(m), &rng.complex(n));
            let got = check_complex(m, n, &a);
            for (g, w) in got.iter().zip(sigma) {
                assert!(
                    (g - w).abs() < 1e-13 * sigma[0],
                    "complex ({m},{n}): {got:?}"
                );
            }
        }
    }

    /// Columns spanning many orders of magnitude (slow for Jacobi after an unpivoted QR).
    /// The output must still be a valid SVD.
    #[test]
    fn column_graded_matrices_stay_valid() {
        let mut rng = Lcg(31337);
        for &(n, decay) in &[(30usize, 0.5f64), (60, 0.5), (60, 0.1)] {
            let mut a = rng.real(n * n);
            for i in 0..n {
                for j in 0..n {
                    a[i * n + j] *= 10f64.powf(-(j as f64) * decay);
                }
            }
            check_real(n, n, &a);

            let z: Vec<Complex64> = a.iter().map(|&x| c(x, 0.5 * x)).collect();
            check_complex(n, n, &z);
        }
    }

    #[test]
    fn f32_and_complex32_svd_reconstructs() {
        use crate::definitions::approx_eq::{ApproxEq, Tol};
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let a = Matrix::<f32>::new(2, 3, vec![3.0, 2.0, 2.0, 2.0, 3.0, -2.0]).unwrap();
        let Svd {
            u,
            singular_values: s,
            v,
        } = a.clone().svd_full().unwrap();
        // The singular values of this matrix are 5 and 3.
        assert!(s[0].approx_eq(&5.0, tol) && s[1].approx_eq(&3.0, tol));
        assert!(u
            .mat_mul(&svd_form_s(&s, 2, 3))
            .unwrap()
            .mat_mul(&v.transpose())
            .unwrap()
            .approx_eq(&a, tol));

        let c = Complex32::new;
        let ac = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, 0.0), c(3.0, 0.0), c(0.0, -1.0)],
        )
        .unwrap();
        let Svd {
            u,
            singular_values: s,
            v,
        } = ac.clone().svd_full().unwrap();
        assert!(s[0] >= s[1] && s[1] >= 0.0);
        let s = svd_form_s(&s, 2, 2).map(|x| c(x, 0.0));
        assert!(u
            .mat_mul(&s)
            .unwrap()
            .mat_mul(&v.conj_transpose())
            .unwrap()
            .approx_eq(&ac, tol));
    }

    #[test]
    fn f32_rank_deficient_svd_has_orthonormal_factors() {
        use crate::definitions::approx_eq::{ApproxEq, Tol};

        let tol = Tol::absolute(1e-5);
        let a =
            Matrix::<f32>::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0]).unwrap();
        let Svd {
            u,
            singular_values: s,
            v,
        } = a.clone().svd_full().unwrap();
        assert!(s[2].approx_eq(&0.0, Tol::absolute(1e-5)));
        assert!(u
            .transpose()
            .mat_mul(&u)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));
        assert!(v
            .transpose()
            .mat_mul(&v)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));
        assert!(u
            .mat_mul(&svd_form_s(&s, 3, 3))
            .unwrap()
            .mat_mul(&v.transpose())
            .unwrap()
            .approx_eq(&a, tol));
    }

    // ------------------------------------------------------------------------------
    // Zero-diagonal chase
    // ------------------------------------------------------------------------------

    /// The dense upper bidiagonal matrix with diagonal `d` and superdiagonal `e`.
    fn dense_bidiagonal(d: &[f64], e: &[f64]) -> Matrix<f64> {
        let n = d.len();
        let mut b = Matrix::zeros(n, n);
        for i in 0..n {
            b[(i, i)] = d[i];
            if i + 1 < n {
                b[(i, i + 1)] = e[i];
            }
        }
        b
    }

    /// Runs `chase_out_zero_diagonal` and checks that `U B' Vᵀ` is still the original `B`, that
    /// `U` and `V` stay orthogonal, and that the off-diagonal entry next to the zero is gone.
    fn assert_zero_diagonal_chase(d: &[f64], e: &[f64], i: usize, lo: usize, hi: usize) {
        let n = d.len();
        let original = dense_bidiagonal(d, e);
        let (mut d, mut e) = (d.to_vec(), e.to_vec());
        let mut u = Matrix::<f64>::identity(n);
        let mut v = Matrix::<f64>::identity(n);
        chase_out_zero_diagonal(&mut d, &mut e, i, lo, hi, Some(&mut u), Some(&mut v));
        // The chase works on the transposes of the factors.
        let (u, v) = (u.transpose(), v.transpose());

        if i < hi {
            assert_eq!(e[i], 0.0);
        } else {
            assert_eq!(e[hi - 1], 0.0);
        }
        assert_eq!(d[i], 0.0);

        let b = dense_bidiagonal(&d, &e);
        let product = |a: &Matrix<f64>, b: &Matrix<f64>, transpose_b: bool| {
            let mut out = Matrix::<f64>::zeros(n, n);
            for r in 0..n {
                for c in 0..n {
                    out[(r, c)] = (0..n)
                        .map(|k| a[(r, k)] * if transpose_b { b[(c, k)] } else { b[(k, c)] })
                        .sum();
                }
            }
            out
        };
        let reconstructed = product(&product(&u, &b, false), &v, true);
        for r in 0..n {
            for c in 0..n {
                assert!((reconstructed[(r, c)] - original[(r, c)]).abs() < 1e-12);
            }
        }
        let identity = Matrix::<f64>::identity(n);
        for q in [&u, &v] {
            let qtq = product(q, q, true);
            for r in 0..n {
                for c in 0..n {
                    assert!((qtq[(r, c)] - identity[(r, c)]).abs() < 1e-12);
                }
            }
        }
    }

    #[test]
    fn zero_diagonal_is_chased_out_of_rows_and_columns() {
        let d = [2.0, 0.0, 3.0, -1.5, 4.0];
        let e = [1.0, 0.5, 2.0, -0.7];
        // A zero in the middle, at the top, and at the bottom of the whole matrix.
        assert_zero_diagonal_chase(&d, &e, 1, 0, 4);
        let top = [0.0, 1.0, 3.0, -1.5, 4.0];
        assert_zero_diagonal_chase(&top, &e, 0, 0, 4);
        let bottom = [2.0, 1.0, 3.0, -1.5, 0.0];
        assert_zero_diagonal_chase(&bottom, &e, 4, 0, 4);
        // Inside a block lo..=hi of a larger matrix, which leaves the rest alone.
        let inner = [5.0, 2.0, 0.0, 3.0, 7.0];
        let inner_e = [0.0, 1.0, 2.0, 0.0];
        assert_zero_diagonal_chase(&inner, &inner_e, 2, 1, 3);
        let inner_bottom = [5.0, 2.0, 1.0, 0.0, 7.0];
        assert_zero_diagonal_chase(&inner_bottom, &inner_e, 3, 1, 3);
    }

    // ------------------------------------------------------------------------------
    // Bulge chase
    // ------------------------------------------------------------------------------

    #[test]
    fn bulge_chase_preserves_the_matrix_and_converges() {
        let d0 = [4.0, 3.0, -2.0, 1.5, 1.0];
        let e0 = [1.0, 0.7, -0.4, 0.3];
        let n = d0.len();
        let original = dense_bidiagonal(&d0, &e0);
        let (mut d, mut e) = (d0.to_vec(), e0.to_vec());
        let (mut ut, mut vt) = (Matrix::<f64>::identity(n), Matrix::<f64>::identity(n));
        let (mut left, mut right) = (Vec::new(), Vec::new());

        let mut last = e[n - 2].abs();
        for sweep in 0..6 {
            let shift = sweep_shift(&d, &e, 0, n - 1);
            bulge_chase(&mut d, &mut e, 0, n - 1, shift, &mut left, &mut right);
            assert_eq!((left.len(), right.len()), (n - 1, n - 1));
            // `apply_sweep` works on the transposes of the factors.
            apply_sweep(&mut ut, 0, &left);
            apply_sweep(&mut vt, 0, &right);
            let (u, v) = (ut.transpose(), vt.transpose());

            // U B' Vᵀ is still the original B.
            let b = dense_bidiagonal(&d, &e);
            for r in 0..n {
                for c in 0..n {
                    let value: f64 = (0..n)
                        .flat_map(|i| (0..n).map(move |j| (i, j)))
                        .map(|(i, j)| u[(r, i)] * b[(i, j)] * v[(c, j)])
                        .sum();
                    assert!(
                        (value - original[(r, c)]).abs() < 1e-12,
                        "sweep {sweep}: entry ({r}, {c})"
                    );
                }
            }

            // The bottom off-diagonal entry shrinks (quickly, once it is small).
            let now = e[n - 2].abs();
            assert!(now < last || now < 1e-14, "sweep {sweep}: {now} >= {last}");
            last = now;
        }
        assert!(last < 1e-12);
    }

    // ------------------------------------------------------------------------------
    // Implicit shifted QR
    // ------------------------------------------------------------------------------

    /// Runs `implicit_shifted_qr` on the bidiagonal (d, e) and checks that `e` ends up zero, that
    /// `U diag(d') Vᵀ` is the original bidiagonal, and that the values-only run agrees.
    fn assert_bidiagonal_diagonalizes(d0: &[f64], e0: &[f64]) {
        let n = d0.len();
        let original = dense_bidiagonal(d0, e0);
        let (mut d, mut e) = (d0.to_vec(), e0.to_vec());
        let (mut u, mut v) = (Matrix::<f64>::identity(n), Matrix::<f64>::identity(n));
        implicit_shifted_qr(&mut d, &mut e, Some(&mut u), Some(&mut v)).unwrap();
        assert!(e.iter().all(|x| *x == 0.0), "e = {e:?}");

        let scale = d0
            .iter()
            .chain(e0)
            .fold(0.0f64, |acc, x| acc.max(x.abs()))
            .max(1.0);
        for r in 0..n {
            for c in 0..n {
                let value: f64 = (0..n).map(|i| u[(r, i)] * d[i] * v[(c, i)]).sum();
                assert!(
                    (value - original[(r, c)]).abs() < 1e-12 * scale,
                    "({r}, {c})"
                );
            }
        }

        let (mut values, mut e_values) = (d0.to_vec(), e0.to_vec());
        implicit_shifted_qr::<f64>(&mut values, &mut e_values, None, None).unwrap();
        let sorted = |x: &[f64]| {
            let mut x: Vec<f64> = x.iter().map(|v| v.abs()).collect();
            x.sort_by(f64::total_cmp);
            x
        };
        for (a, b) in sorted(&values).iter().zip(sorted(&d)) {
            assert!((a - b).abs() < 1e-12 * scale);
        }
    }

    #[test]
    fn implicit_shifted_qr_diagonalizes_bidiagonals() {
        assert_bidiagonal_diagonalizes(&[], &[]);
        assert_bidiagonal_diagonalizes(&[3.0], &[]);
        assert_bidiagonal_diagonalizes(&[1.0, 2.0], &[0.5]);
        assert_bidiagonal_diagonalizes(&[4.0, 3.0, -2.0, 1.5, 1.0], &[1.0, 0.7, -0.4, 0.3]);
        // Zeros on the diagonal (in the middle, at the top and at the bottom) and already-zero
        // off-diagonals, which split the matrix into blocks.
        assert_bidiagonal_diagonalizes(&[2.0, 0.0, 3.0, 1.0], &[1.0, 1.0, 1.0]);
        assert_bidiagonal_diagonalizes(&[0.0, 2.0, 3.0], &[1.0, 1.0]);
        assert_bidiagonal_diagonalizes(&[2.0, 3.0, 0.0], &[1.0, 1.0]);
        assert_bidiagonal_diagonalizes(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1.0, 0.0, 1.0, 0.0]);
        // Repeated and widely graded values.
        assert_bidiagonal_diagonalizes(&[1.0; 6], &[1.0; 5]);
        assert_bidiagonal_diagonalizes(&[1e6, 1e3, 1.0, 1e-3, 1e-6], &[1e5, 1e2, 1e-1, 1e-4]);
        // Larger pseudo-random bidiagonals.
        let mut seed = 12345u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
        };
        for n in [7, 20, 50] {
            let d: Vec<f64> = (0..n).map(|_| next()).collect();
            let e: Vec<f64> = (0..n - 1).map(|_| next()).collect();
            assert_bidiagonal_diagonalizes(&d, &e);
        }
    }

    // ------------------------------------------------------------------------------
    // Signs and sorting
    // ------------------------------------------------------------------------------

    #[test]
    fn fix_signs_and_sort_orders_values_and_keeps_the_product() {
        // A 4 x 3 case, so that u has a column (3) that no singular value pairs with.
        let d0 = [-1.0, 3.0, -2.0];
        let mut d = d0.to_vec();
        let u0 = Matrix::<f64>::new(4, 4, (0..16).map(|x| x as f64 * 0.5 - 3.0).collect()).unwrap();
        let v0 =
            Matrix::<f64>::new(3, 3, vec![1.0, 2.0, 0.5, -1.0, 4.0, 2.0, 3.0, -0.5, 1.0]).unwrap();
        let (mut u, mut v) = (u0.clone(), v0.clone());
        fix_signs_and_sort(&mut d, &mut u, &mut v);

        assert_eq!(d, vec![3.0, 2.0, 1.0]);
        // The unpaired column of u is left where it is.
        for r in 0..4 {
            assert_eq!(u[(r, 3)], u0[(r, 3)]);
        }
        // u diag(d) vᵀ is unchanged (on the first three columns of u, which d pairs with).
        for r in 0..4 {
            for c in 0..3 {
                let before: f64 = (0..3).map(|i| u0[(r, i)] * d0[i] * v0[(c, i)]).sum();
                let after: f64 = (0..3).map(|i| u[(r, i)] * d[i] * v[(c, i)]).sum();
                assert!((before - after).abs() < 1e-12, "({r}, {c})");
            }
        }

        // Already sorted and non-negative: nothing moves. Empty: nothing to do.
        let (mut d, mut u, mut v) = (vec![2.0, 1.0], Matrix::<f64>::eye(2), Matrix::<f64>::eye(2));
        fix_signs_and_sort(&mut d, &mut u, &mut v);
        assert_eq!((d, u, v), (vec![2.0, 1.0], Matrix::eye(2), Matrix::eye(2)));
        let mut empty: Vec<f64> = vec![];
        fix_signs_and_sort(
            &mut empty,
            &mut Matrix::<f64>::zeros(0, 0),
            &mut Matrix::zeros(0, 0),
        );
    }

    // ------------------------------------------------------------------------------
    // Relative accuracy and scaling
    // ------------------------------------------------------------------------------

    fn relative_error(actual: f64, expected: f64) -> f64 {
        ((actual - expected) / expected).abs()
    }

    /// The singular values (non-negative, descending) of the bidiagonal (d, e).
    fn bidiagonal_singular_values(d: &[f64], e: &[f64]) -> Vec<f64> {
        let (mut d, mut e) = (d.to_vec(), e.to_vec());
        implicit_shifted_qr::<f64>(&mut d, &mut e, None, None).unwrap();
        let mut sigma: Vec<f64> = d.iter().map(|x| x.abs()).collect();
        sigma.sort_by(|a, b| b.total_cmp(a));
        sigma
    }

    /// For `[f g; 0 h]`, σ_max σ_min = |f h| and σ_max² + σ_min² = f² + g² + h². When `h` is tiny,
    /// σ_max = hypot(f, g, h) to working precision, so σ_min = |f h| / σ_max is known to high
    /// relative accuracy, however small it is.
    #[test]
    fn tiny_singular_values_of_2x2_bidiagonals_are_relatively_accurate() {
        for (f, g, h) in [
            (1.0, 1.0, 1e-20),
            (1.0, 1.0, 1e-200),
            (2.0, -3.0, 1e-12),
            (1e-3, 1.0, 1e-15),
            (1.0, 1e10, 1e-10),
        ] {
            let sigma = bidiagonal_singular_values(&[f, h], &[g]);
            let max = f64::hypot(f64::hypot(f, g), h);
            let min = (f * h).abs() / max;
            assert!(
                relative_error(sigma[0], max) < 1e-14,
                "{f}, {g}, {h}: {sigma:?}"
            );
            assert!(
                relative_error(sigma[1], min) < 1e-13,
                "{f}, {g}, {h}: σ_min = {} vs {min} (relative error {:e})",
                sigma[1],
                relative_error(sigma[1], min)
            );
        }
    }

    /// For a graded bidiagonal, Π σ_i = |det B| = Π |d_i| exactly. Comparing the sums of their
    /// logarithms checks that no singular value, however small, has lost its relative accuracy:
    /// one that was only accurate relative to σ_max would throw the product off by orders of
    /// magnitude.
    #[test]
    fn singular_values_of_graded_bidiagonals_keep_their_product() {
        let cases: [(Vec<f64>, Vec<f64>); 3] = [
            // Decreasing down the diagonal.
            (
                (0..6).map(|i| 10f64.powi(-3 * i)).collect(),
                (0..5).map(|i| 10f64.powi(-3 * i - 1)).collect(),
            ),
            // Increasing down the diagonal.
            (
                (0..6).map(|i| 10f64.powi(3 * i - 15)).collect(),
                (0..5).map(|i| 10f64.powi(3 * i - 14)).collect(),
            ),
            // Large off-diagonals next to a tiny diagonal entry.
            (vec![1.0, 1e-18, 1.0, 1.0], vec![1.0, 1.0, 1.0]),
        ];
        for (d, e) in cases {
            let sigma = bidiagonal_singular_values(&d, &e);
            let log_product: f64 = sigma.iter().map(|x| x.ln()).sum();
            let log_det: f64 = d.iter().map(|x| x.abs().ln()).sum();
            assert!(
                (log_product - log_det).abs() < 1e-12 * d.len() as f64,
                "d = {d:?}: Σ ln σ = {log_product}, ln |det| = {log_det}, σ = {sigma:?}"
            );
        }
    }

    /// `[[1, 1], [0, h]]` has exact entries and σ_min = h / hypot(√2, h), through the whole of
    /// `svd_full`. The complex version scales rows and columns by phases, which do not change
    /// the singular values.
    #[test]
    fn svd_full_keeps_tiny_singular_values_relatively_accurate() {
        for h in [1e-20, 1e-150] {
            let max = f64::hypot(2f64.sqrt(), h);
            let min = h / max;

            let (u, s, v) = svd_real(2, 2, &[1.0, 1.0, 0.0, h]);
            assert_valid_svd(&[1.0, 1.0, 0.0, h], 2, 2, &u, &s, &v);
            assert!(relative_error(s[1], min) < 1e-13, "real, h = {h}: {s:?}");

            let (p, q) = (c(0.6, 0.8), c(0.0, 1.0));
            let a = [p, p * q, c(0.0, 0.0), c(h, 0.0) * q];
            let (u, s, v) = svd_complex(2, 2, &a);
            assert_valid_svd(&a, 2, 2, &u, &s, &v);
            assert!(relative_error(s[1], min) < 1e-13, "complex, h = {h}: {s:?}");
        }
    }

    /// Scaling A by s scales its singular values by s. Entries around 1e±150 square to near the
    /// limits of f64, so this checks that no step overflows or underflows through squaring.
    #[test]
    fn svd_full_does_not_depend_on_scale() {
        let mut rng = Lcg(2718);
        for (m, n) in [(4, 4), (6, 4), (4, 6), (9, 3)] {
            let a = rng.real(m * n);
            let (_, base, _) = svd_real(m, n, &a);
            for scale in [1e-150, 1e150] {
                let scaled: Vec<f64> = a.iter().map(|x| x * scale).collect();
                let (u, s, v) = svd_real(m, n, &scaled);
                assert!(
                    s.iter().all(|x| x.is_finite()),
                    "{m} x {n} at {scale:e}: {s:?}"
                );
                for (x, y) in s.iter().zip(&base) {
                    assert!(
                        relative_error(*x / scale, *y) < 1e-12,
                        "{m} x {n} at {scale:e}: {s:?} vs {base:?}"
                    );
                }
                // The factors do not depend on the scale either, so they stay orthonormal.
                assert!(
                    max_abs_diff(
                        &matmul(&conj_transpose(&u, m, m), m, m, &u, m),
                        &identity(m)
                    ) < TOL
                );
                assert!(
                    max_abs_diff(
                        &matmul(&conj_transpose(&v, n, n), n, n, &v, n),
                        &identity(n)
                    ) < TOL
                );
            }
        }
    }

    #[test]
    fn extreme_scales_do_not_overflow_or_underflow_the_iteration() {
        // The squares of these entries overflow (above about 1e19 for f32, 1e154 for f64) or
        // underflow (below about 1e-19 and 1e-154) even though the entries themselves do not.
        // The iteration must still converge, to the singular values at scale 1 times the scale.
        let entries = [1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0, 4.0, 1.0, 2.0];
        let base = Matrix::<f64>::new(4, 3, entries.to_vec())
            .unwrap()
            .singular_values()
            .unwrap();

        for scale in [1e-150, 1e-100, 1e100, 1e150] {
            let a = Matrix::<f64>::new(4, 3, entries.iter().map(|x| x * scale).collect()).unwrap();
            let sigma = a.clone().singular_values().unwrap();
            let thin = a.clone().svd_thin().unwrap().singular_values;
            let full = a.svd_full().unwrap().singular_values;
            for i in 0..2 {
                assert!(
                    relative_error(thin[i], base[i] * scale) < 1e-13,
                    "{scale:e}: {thin:?}"
                );
                assert!(
                    relative_error(sigma[i], base[i] * scale) < 1e-13,
                    "{scale:e}: {sigma:?}"
                );
                assert!(
                    relative_error(full[i], base[i] * scale) < 1e-13,
                    "{scale:e}: {full:?}"
                );
            }
        }

        let base_f32: Vec<f32> = base.iter().map(|&x| x as f32).collect();
        for scale in [1e-25f32, 1e-20, 1e20, 1e25] {
            let a = Matrix::<f32>::new(4, 3, entries.iter().map(|&x| x as f32 * scale).collect())
                .unwrap();
            let sigma = a.clone().singular_values().unwrap();
            let thin = a.clone().svd_thin().unwrap().singular_values;
            let full = a.svd_full().unwrap().singular_values;
            for i in 0..2 {
                let expected = base_f32[i] * scale;
                assert!(
                    ((thin[i] - expected) / expected).abs() < 1e-5,
                    "{scale:e}: {thin:?}"
                );
                assert!(
                    ((sigma[i] - expected) / expected).abs() < 1e-5,
                    "{scale:e}: {sigma:?}"
                );
                assert!(
                    ((full[i] - expected) / expected).abs() < 1e-5,
                    "{scale:e}: {full:?}"
                );
            }
        }
    }

    // ------------------------------------------------------------------------------
    // Singular values only
    // ------------------------------------------------------------------------------

    #[test]
    fn singular_values_match_svd_full() {
        let mut rng = Lcg(4242);
        let shapes = [
            (0, 0),
            (0, 3),
            (3, 0),
            (1, 1),
            (1, 4),
            (4, 1),
            (3, 3),
            (5, 3),
            (3, 5),
            (8, 3),
            (3, 8),
            (20, 13),
            (40, 10),
        ];
        for (m, n) in shapes {
            let a = Matrix::new(m, n, rng.real(m * n)).unwrap();
            let expected = a.clone().svd_full().unwrap().singular_values;
            let sigma = a.singular_values().unwrap();
            assert_eq!(sigma.len(), m.min(n));
            assert!(sigma.windows(2).all(|w| w[0] >= w[1]), "{sigma:?}");
            for (x, y) in sigma.iter().zip(&expected) {
                assert!(
                    (x - y).abs() < TOL * expected[0].max(1.0),
                    "{m} x {n}: {sigma:?} vs {expected:?}"
                );
            }

            let z = Matrix::new(m, n, rng.complex(m * n)).unwrap();
            let expected = z.clone().svd_full().unwrap().singular_values;
            let sigma = z.singular_values().unwrap();
            assert!(sigma.windows(2).all(|w| w[0] >= w[1]), "{sigma:?}");
            for (x, y) in sigma.iter().zip(&expected) {
                assert!(
                    (x - y).abs() < TOL * expected[0].max(1.0),
                    "complex {m} x {n}"
                );
            }
        }
    }

    #[test]
    fn singular_values_of_special_matrices() {
        // Zero matrix: all zero. Rank deficient: trailing zeros.
        assert_eq!(
            Matrix::<f64>::zeros(3, 2).singular_values().unwrap(),
            vec![0.0, 0.0]
        );
        let rank_one =
            Matrix::<f64>::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 3.0, 6.0, 9.0]).unwrap();
        let sigma = rank_one.singular_values().unwrap();
        assert!(
            (sigma[0] - 14.0).abs() < 1e-12 && sigma[1] < 1e-14 && sigma[2] < 1e-14,
            "{sigma:?}"
        );
        // Tiny singular values keep their relative accuracy, as with `svd_full`.
        let h = 1e-150;
        let sigma = Matrix::<f64>::new(2, 2, vec![1.0, 1.0, 0.0, h])
            .unwrap()
            .singular_values()
            .unwrap();
        let min = h / f64::hypot(2f64.sqrt(), h);
        assert!(((sigma[1] - min) / min).abs() < 1e-13, "{sigma:?}");
    }

    // ------------------------------------------------------------------------------
    // Empty and degenerate shapes
    // ------------------------------------------------------------------------------

    /// Shapes with a zero dimension or a single row or column, on both sides of the QR
    /// crossover and through the transpose for wide matrices.
    const DEGENERATE_SHAPES: [(usize, usize); 13] = [
        (0, 0),
        (0, 1),
        (1, 0),
        (0, 5),
        (5, 0),
        (1, 1),
        (1, 2),
        (2, 1),
        (1, 7),
        (7, 1),
        (2, 2),
        (2, 3),
        (3, 2),
    ];

    #[test]
    fn svd_full_handles_empty_and_degenerate_shapes() {
        let mut rng = Lcg(9001);
        for (m, n) in DEGENERATE_SHAPES {
            // `svd_real` and `svd_complex` check that U is m x m and V is n x n, and
            // `assert_valid_svd` that there are min(m, n) descending, non-negative singular
            // values, that U and V are unitary, and that U S Vᴴ is A.
            let a = rng.real(m * n);
            let (u, s, v) = svd_real(m, n, &a);
            assert_valid_svd(&a, m, n, &u, &s, &v);

            let z = rng.complex(m * n);
            let (u, s, v) = svd_complex(m, n, &z);
            assert_valid_svd(&z, m, n, &u, &s, &v);

            // An all-zero matrix of the same shape: all singular values are exactly 0.
            let zeros = vec![0.0; m * n];
            let (u, s, v) = svd_real(m, n, &zeros);
            assert_valid_svd(&zeros, m, n, &u, &s, &v);
            assert!(s.iter().all(|x| *x == 0.0), "{m} x {n}: {s:?}");
        }
    }

    #[test]
    fn empty_matrices_have_no_singular_values() {
        for (m, n) in [(0, 0), (0, 4), (4, 0)] {
            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::<f64>::zeros(m, n).svd_full().unwrap();
            assert!(singular_values.is_empty());
            // With nothing to decompose, the factors are identities of the right orders.
            assert_eq!(u, Matrix::identity(m));
            assert_eq!(v, Matrix::identity(n));
            assert!(Matrix::<f64>::zeros(m, n)
                .singular_values()
                .unwrap()
                .is_empty());

            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::<Complex64>::zeros(m, n).svd_full().unwrap();
            assert!(singular_values.is_empty());
            assert_eq!(u, Matrix::identity(m));
            assert_eq!(v, Matrix::identity(n));
            assert!(Matrix::<Complex64>::zeros(m, n)
                .singular_values()
                .unwrap()
                .is_empty());
            // `svd_form_s` builds the matching empty-diagonal m x n S.
            assert_eq!(svd_form_s::<f64>(&[], m, n), Matrix::zeros(m, n));
        }
    }

    #[test]
    fn singular_values_handle_degenerate_shapes() {
        let mut rng = Lcg(77);
        for (m, n) in DEGENERATE_SHAPES {
            let a = Matrix::new(m, n, rng.real(m * n)).unwrap();
            let expected = a.clone().svd_full().unwrap().singular_values;
            assert_eq!(a.singular_values().unwrap(), expected, "{m} x {n}");
        }
        // A single row or column has one singular value, its norm.
        let row = Matrix::<f64>::new(1, 3, vec![3.0, 0.0, -4.0]).unwrap();
        assert_eq!(row.clone().singular_values().unwrap(), vec![5.0]);
        assert_eq!(row.transpose().singular_values().unwrap(), vec![5.0]);
    }

    // ------------------------------------------------------------------------------
    // Thin SVD
    // ------------------------------------------------------------------------------

    /// Checks the contract of `svd_thin` for the m x n matrix `a` (row-major), and returns the
    /// singular values: with k = min(m, n), `u` is m x k and `v` is n x k with orthonormal
    /// columns, the k singular values are non-negative and descending, `A = U S Vᴴ`, and each
    /// pair of columns satisfies A vᵢ = σᵢ uᵢ and Aᴴ uᵢ = σᵢ vᵢ.
    fn assert_valid_thin_svd<T>(a: &[T], m: usize, n: usize) -> Vec<f64>
    where
        T: Scalar + crate::definitions::traits::Scalar<Real = f64>,
    {
        let Svd {
            u,
            singular_values: sigma,
            v,
        } = Matrix::new(m, n, a.to_vec()).unwrap().svd_thin().unwrap();
        let k = m.min(n);
        assert_eq!((u.rows(), u.cols()), (m, k), "U must be m x k");
        assert_eq!((v.rows(), v.cols()), (n, k), "V must be n x k");
        assert_eq!(sigma.len(), k, "one singular value per min(m, n)");
        assert!(
            sigma.iter().all(|s| s.is_finite() && *s >= 0.0),
            "{sigma:?}"
        );
        assert!(
            sigma.windows(2).all(|w| w[0] >= w[1]),
            "not descending: {sigma:?}"
        );
        let (u, v) = (u.elements(), v.elements());

        let a_norm = frobenius(a);
        let scale = a_norm.max(1.0);

        // UᴴU = VᴴV = I_k, even for the columns of zero singular values.
        let uhu = matmul(&conj_transpose(u, m, k), k, m, u, k);
        let d = max_abs_diff(&uhu, &identity(k));
        assert!(d < TOL, "{m} x {n}: ||U^H U - I||_max = {d:e}");
        let vhv = matmul(&conj_transpose(v, n, k), k, n, v, k);
        let d = max_abs_diff(&vhv, &identity(k));
        assert!(d < TOL, "{m} x {n}: ||V^H V - I||_max = {d:e}");

        // A = U S Vᴴ, with S k x k.
        // Column j of U S and of V S is column j of U and of V times σⱼ.
        let scale_columns = |f: &[T]| -> Vec<T> {
            f.iter()
                .enumerate()
                .map(|(i, &x)| x * sigma[i % k])
                .collect()
        };
        let us = scale_columns(u);
        let recon = matmul(&us, m, k, &conj_transpose(v, n, k), n);
        let d = max_abs_diff(&recon, a);
        assert!(d < TOL * scale, "{m} x {n}: max |A - U S V^H| = {d:e}");

        // A V = U S and Aᴴ U = V S: each column pair belongs to its singular value.
        let av = matmul(a, m, n, v, k);
        let d = max_abs_diff(&av, &us);
        assert!(d < TOL * scale, "{m} x {n}: max |A V - U S| = {d:e}");
        let vs = scale_columns(v);
        let ahu = matmul(&conj_transpose(a, m, n), n, m, u, k);
        let d = max_abs_diff(&ahu, &vs);
        assert!(d < TOL * scale, "{m} x {n}: max |A^H U - V S| = {d:e}");

        sigma
    }

    /// Shapes on both sides of the QR crossover (m > 1.6 n), at it, and wide ones through the
    /// transpose.
    const THIN_SHAPES: [(usize, usize); 16] = [
        (1, 1),
        (3, 3),
        (5, 3),
        (8, 3),
        (3, 5),
        (3, 8),
        (16, 10),
        (17, 10),
        (10, 16),
        (10, 17),
        (20, 13),
        (40, 10),
        (10, 40),
        (64, 4),
        (4, 64),
        (24, 24),
    ];

    #[test]
    fn svd_thin_satisfies_the_contract_for_many_shapes() {
        let mut rng = Lcg(31337);
        for (m, n) in THIN_SHAPES {
            let a = rng.real(m * n);
            let sigma = assert_valid_thin_svd(&a, m, n);
            let expected = Matrix::new(m, n, a).unwrap().singular_values().unwrap();
            for (x, y) in sigma.iter().zip(&expected) {
                assert!((x - y).abs() < TOL * expected[0].max(1.0), "{m} x {n}");
            }

            let z = rng.complex(m * n);
            let sigma = assert_valid_thin_svd(&z, m, n);
            let expected = Matrix::new(m, n, z).unwrap().singular_values().unwrap();
            for (x, y) in sigma.iter().zip(&expected) {
                assert!(
                    (x - y).abs() < TOL * expected[0].max(1.0),
                    "complex {m} x {n}"
                );
            }
        }
    }

    #[test]
    fn svd_thin_spans_the_same_singular_subspaces_as_svd_full() {
        // With distinct singular values, each singular vector is unique up to a unit factor, so
        // column i of the thin factors is column i of the full ones times some |c| = 1, and
        // |⟨thin_i, full_i⟩| = 1.
        let mut rng = Lcg(2718);
        for (m, n) in [(9, 4), (5, 4), (4, 9), (4, 5), (30, 6)] {
            let z = Matrix::new(m, n, rng.complex(m * n)).unwrap();
            let thin = z.clone().svd_thin().unwrap();
            let full = z.svd_full().unwrap();
            let k = m.min(n);
            assert!(thin
                .singular_values
                .windows(2)
                .all(|w| w[0] - w[1] > 1e-6 * w[0]));
            for (thin_f, full_f, rows) in [(&thin.u, &full.u, m), (&thin.v, &full.v, n)] {
                for j in 0..k {
                    let dot: Complex64 = (0..rows)
                        .map(|i| thin_f[(i, j)].conj() * full_f[(i, j)])
                        .sum();
                    assert!(
                        (dot.norm() - 1.0).abs() < 1e-10,
                        "{m} x {n}, column {j}: {dot}"
                    );
                }
            }
        }
    }

    #[test]
    fn svd_thin_of_rank_deficient_matrices_keeps_orthonormal_columns() {
        // Rank 1, of both orientations, on both sides of the QR crossover, and all zeros: the
        // columns for the zero singular values must still be orthonormal (checked by
        // `assert_valid_thin_svd`), not zero.
        let x = [1.0, -2.0, 0.5, 3.0, 1.0, -1.0, 2.0];
        let y = [2.0, 1.0, -1.0];
        for m in [4, 7] {
            let a: Vec<f64> = (0..m * 3).map(|i| x[i / 3] * y[i % 3]).collect();
            let sigma = assert_valid_thin_svd(&a, m, 3);
            assert!(sigma[1] < 1e-14 && sigma[2] < 1e-14, "{sigma:?}");
            let at = conj_transpose(&a, m, 3);
            assert_valid_thin_svd(&at, 3, m);
        }
        for (m, n) in [(7, 3), (3, 7), (4, 4)] {
            let sigma = assert_valid_thin_svd(&vec![0.0; m * n], m, n);
            assert!(sigma.iter().all(|s| *s == 0.0));
            assert_valid_thin_svd(&vec![c(0.0, 0.0); m * n], m, n);
        }
    }

    #[test]
    fn svd_thin_handles_empty_and_degenerate_shapes() {
        let mut rng = Lcg(4321);
        for (m, n) in DEGENERATE_SHAPES {
            assert_valid_thin_svd(&rng.real(m * n), m, n);
            assert_valid_thin_svd(&rng.complex(m * n), m, n);
            assert_valid_thin_svd(&vec![0.0; m * n], m, n);
        }
        // With a zero dimension, both factors have no columns.
        for (m, n) in [(0, 0), (0, 4), (4, 0)] {
            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::<f64>::zeros(m, n).svd_thin().unwrap();
            assert!(singular_values.is_empty());
            assert_eq!((u.rows(), u.cols(), v.rows(), v.cols()), (m, 0, n, 0));
        }
    }

    #[test]
    fn svd_thin_square_matrices_have_unitary_factors() {
        // For a square matrix k = m = n, so the thin SVD is a full SVD.
        let mut rng = Lcg(55);
        for n in [1, 2, 6, 15] {
            let a = rng.real(n * n);
            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::new(n, n, a.clone()).unwrap().svd_thin().unwrap();
            assert_valid_svd(&a, n, n, u.elements(), &singular_values, v.elements());
        }
    }

    #[test]
    fn f32_and_complex32_svd_thin_reconstructs() {
        use num::complex::Complex32;
        let mut rng = Lcg(808);
        for (m, n) in [(12, 4), (6, 4), (4, 12)] {
            let a: Vec<f32> = rng.real(m * n).iter().map(|&x| x as f32).collect();
            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::new(m, n, a.clone()).unwrap().svd_thin().unwrap();
            let k = m.min(n);
            let s = svd_form_s(&singular_values, k, k);
            let recon = u.mat_mul(&s).unwrap().mat_mul(&v.transpose()).unwrap();
            let err = recon
                .elements()
                .iter()
                .zip(&a)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-5, "f32 {m} x {n}: {err:e}");

            let z: Vec<Complex32> = rng
                .complex(m * n)
                .iter()
                .map(|w| Complex32::new(w.re as f32, w.im as f32))
                .collect();
            let Svd {
                u,
                singular_values,
                v,
            } = Matrix::new(m, n, z.clone()).unwrap().svd_thin().unwrap();
            let s = Matrix::new(
                k,
                k,
                svd_form_s(&singular_values, k, k)
                    .elements()
                    .iter()
                    .map(|&x| Complex32::new(x, 0.0))
                    .collect(),
            )
            .unwrap();
            let recon = u.mat_mul(&s).unwrap().mat_mul(&v.conj_transpose()).unwrap();
            let err = recon
                .elements()
                .iter()
                .zip(&z)
                .map(|(x, y)| (x - y).norm())
                .fold(0.0f32, f32::max);
            assert!(err < 1e-5, "complex32 {m} x {n}: {err:e}");
        }
    }
}
