//! Schur decomposition `A = Z T Zᴴ` of square matrices, with [`Matrix::schur_decompose`]. It
//! returns a [`Schur`] with the unitary `z` and the upper triangular `t`, whose diagonal holds the
//! eigenvalues.
//!
//! This is only defined for complex matrices. Convert a real matrix with `into_complex()` first.

use crate::definitions::approx_eq::Tol;
use crate::definitions::traits::{real, RealField};
use crate::math::hessenberg::Hessenberg;
use crate::math::householder::QrRaw;
use num::complex::ComplexFloat;
use num::{Complex, One, Zero};

use crate::{
    definitions::{errors::TensorErrors, matrix::Matrix},
    math::polynomials::solve_quadratic,
};

const MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION: usize = 30;

/// `FULL_SCHUR` value for `Matrix::schur_iteration`: compute the whole Schur decomposition,
/// with `Z` and a finished upper triangular `T`.
pub(crate) const SCHUR_FULL: bool = true;
/// `FULL_SCHUR` value for `Matrix::schur_iteration`: compute only what the eigenvalues need,
/// leaving `Z` out and `T` unfinished above the diagonal outside the active block.
pub(crate) const SCHUR_EIGENVALUES_ONLY: bool = false;

/// Whether the subdiagonal entry `h[(k, k - 1)]` of the upper Hessenberg matrix `h` is small
/// enough to be set to zero, splitting the active block `h[0..end, 0..end]` in two.
///
/// This is the standard criterion (Golub & Van Loan, Algorithm 7.5.1, and LAPACK's `lahqr`):
/// the entry must be negligible next to its neighbouring diagonal entries,
/// `|h[k][k-1]| <= eps * (|h[k-1][k-1]| + |h[k][k]|)`, so that setting it to zero perturbs the
/// matrix by no more than rounding already has. If both diagonal entries are zero, the
/// neighbouring subdiagonal entries are used as the scale instead. Entries below
/// `n * min_positive / eps` always count as negligible, so that underflow cannot stall the
/// iteration.
fn negligible_subdiagonal<R: RealField>(h: &Matrix<Complex<R>>, k: usize, end: usize) -> bool {
    let tol = Tol {
        rel: R::epsilon(),
        abs: R::min_positive_value() * (real::<R>(h.rows) / R::epsilon()),
        equal_nan: false,
    };

    let mut scale = h[(k - 1, k - 1)].abs() + h[(k, k)].abs();
    if scale == R::zero() {
        if k >= 2 {
            scale += h[(k - 1, k - 2)].abs();
        }
        if k + 1 < end {
            scale += h[(k + 1, k)].abs();
        }
    }

    tol.negligible(h[(k, k - 1)].abs(), scale)
}

/// The Schur decomposition `A = ZTZ*` given by [`Matrix::schur_decompose`], where `*` denotes
/// the conjugate transpose.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::schur::Schur;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 0.0, 3.0]).unwrap().into_complex();
/// let Schur { z, t } = matrix.schur_decompose().unwrap();
/// assert_eq!((z.rows(), t.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Schur<T> {
    /// The unitary factor.
    pub z: Matrix<T>,
    /// The upper triangular factor, whose diagonal holds the eigenvalues of `A`.
    pub t: Matrix<T>,
}

/// The result of [`Matrix::schur_iteration`]: the diagonal of `t` holds the eigenvalues, and with
/// `FULL_SCHUR` the whole of `t` and `z` form the Schur decomposition `A = ZTZ*`.
pub(crate) struct SchurIteration<T> {
    /// Upper triangular with `FULL_SCHUR`; otherwise only its diagonal is meaningful.
    pub(crate) t: Matrix<T>,
    /// `Some(Z)` exactly when `FULL_SCHUR`.
    pub(crate) z: Option<Matrix<T>>,
}

/// Schur decomposition (complex matrices only).
impl<R: RealField> Matrix<Complex<R>> {
    /// Returns the [`Schur`] decomposition for a given matrix A,
    /// i.e. `z` and `t` where A = ZTZ*, with Z unitary and T upper triangular.
    /// This fails if the input matrix is not square.
    ///
    /// This is only defined for complex matrices: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0),
    ///     Complex64::ZERO, Complex64::new(3.0, 0.0),
    /// ]).unwrap();
    /// let triangular = matrix.schur_decompose().unwrap().t;
    /// assert_eq!((triangular.rows(), triangular.cols()), (2, 2));
    /// let rectangular = Matrix::new(1, 2, vec![Complex64::ZERO; 2]).unwrap();
    /// assert!(matches!(rectangular.schur_decompose(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 0.0, 3.0]).unwrap();
    /// let triangular = matrix.into_complex().schur_decompose().unwrap().t;
    /// assert_eq!((triangular.rows(), triangular.cols()), (2, 2));
    /// ```
    pub fn schur_decompose(self) -> Result<Schur<Complex<R>>, TensorErrors> {
        let SchurIteration { t, z } = self.schur_iteration::<SCHUR_FULL>()?;
        Ok(Schur {
            z: z.expect("the full Schur iteration always computes Z"),
            t,
        })
    }

    /// Runs the shifted QR iteration that reduces this matrix to triangular form, as used by
    /// [`Matrix::schur_decompose`] and [`Matrix::eigenvalues`]. Either way the diagonal of the
    /// returned `t` holds the eigenvalues.
    ///
    /// With `FULL_SCHUR`, this computes the whole Schur decomposition `A = ZTZ*`: `t` is upper
    /// triangular and `z` is `Some(Z)`. Without it, only what the eigenvalues need is computed:
    /// `Q` is never formed from the Hessenberg reduction, `Z` is not accumulated (so `z` is
    /// `None`), and each QR step only updates the active block of `T`, so the entries of `t` above
    /// the diagonal outside that block are left unfinished.
    ///
    /// This fails if the matrix is not square, or if the iteration does not converge, with
    /// [`TensorErrors::SchurDecompositionDidNotConverge`] or
    /// [`TensorErrors::EigenDecompositionDidNotConverge`] respectively.
    pub(crate) fn schur_iteration<const FULL_SCHUR: bool>(
        self,
    ) -> Result<SchurIteration<Complex<R>>, TensorErrors> {
        let ord = self.square_order()?;
        if ord <= 1 {
            return Ok(SchurIteration {
                t: self,
                z: FULL_SCHUR.then(|| Matrix::identity(ord)),
            });
        }

        let (mut t, mut z) = if FULL_SCHUR {
            let Hessenberg { h, q } = self.upper_hessenberg()?;
            (h, Some(q))
        } else {
            (self.upper_hessenberg_h()?.h, None)
        };
        let mut m = ord;
        let mut iters_since_deflation = 0;

        // The leading m-by-m Hessenberg block is active; trailing eigenvalues are converged.
        while m > 1 {
            // A negligible subdiagonal isolates the final eigenvalue of the active block. Once
            // deflated, that eigenvalue's diagonal entry is never changed again.
            if negligible_subdiagonal(&t, m - 1, m) {
                t[(m - 1, m - 2)] = Complex::zero();
                m -= 1;
                iters_since_deflation = 0;
                continue;
            }

            // Fail if we have not converged
            if iters_since_deflation >= MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION {
                return Err(if FULL_SCHUR {
                    TensorErrors::SchurDecompositionDidNotConverge
                } else {
                    TensorErrors::EigenDecompositionDidNotConverge
                });
            }

            iters_since_deflation += 1;

            // Calculate the Wilkinson shift
            // SAFETY: `m > 1` and `m` never exceeds the square matrix order.
            let bottom_right_mat =
                unsafe { t.slice_unchecked(m - 2..m, m - 2..m) }.clone_into_matrix();
            let bottom_right = t[(m - 1, m - 1)];

            let trace = bottom_right_mat.trace()?;

            let roots = solve_quadratic(&[bottom_right_mat.det()?, -trace, Complex::one()])?;

            let dist0 = (roots[0] - bottom_right).abs();
            let dist1 = (roots[1] - bottom_right).abs();

            let mut ws = roots[0];

            if dist1 < dist0 {
                ws = roots[1];
            }

            // Shift the matrix and perform a QR decomposition
            // SAFETY: `m` is bounded by the square matrix order.
            let mut shifted = unsafe { t.slice_unchecked(0..m, 0..m) }.clone_into_matrix();
            for i in 0..m {
                shifted[(i, i)] -= ws;
            }
            let QrRaw {
                r: mut rs,
                reflectors,
            } = shifted.householder_r();

            // Right apply the reflector to R to get rs=RQ
            // SAFETY: The reflectors were built from this `m × m` matrix.
            unsafe { reflectors.apply_right_unchecked(rs.as_matrix_slice_mut()) };

            // Apply the embedded QR similarity Q* T Q, so that T[0:m, 0:m] = RQ + ws * I.
            for i in 0..m {
                rs[(i, i)] += ws;
            }
            // SAFETY: `m` is bounded by the square matrix order.
            unsafe { t.slice_unchecked_mut(0..m, 0..m) }.set_all(&rs)?;

            if FULL_SCHUR {
                // Keep the rest of T consistent, i.e. T[0:m, m:ord] = Q* (T[0:m, m:ord]). The
                // eigenvalues only depend on the active block, so this is skipped otherwise.
                // SAFETY: Both slices have `m` rows and the same column extent.
                let remaining_columns = unsafe { t.slice_unchecked_mut(0..m, m..ord) };
                // SAFETY: Reflectors operate on the matching `m`-row slice.
                unsafe { reflectors.apply_conj_transpose_left_unchecked(remaining_columns) };
            }

            // Update Z <- ZQ, preserving A = Z T Z*.
            if let Some(z) = &mut z {
                // SAFETY: The `ord × m` slice matches the reflector order.
                let z_slice = unsafe { z.slice_unchecked_mut(0..ord, 0..m) };
                // SAFETY: The slice has `ord` rows and the reflector order is `m`.
                unsafe { reflectors.apply_right_unchecked(z_slice) };
            }
        }

        Ok(SchurIteration { t, z })
    }
}

#[cfg(test)]
mod schur_decompose_tests {
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};

    use crate::definitions::{errors::TensorErrors, matrix::Matrix};
    use crate::math::schur::Schur;

    fn assert_schur_decomposition(input: Matrix<Complex64>) {
        let Schur { z, t } = input.clone().schur_decompose().unwrap();
        let margin = Tol::absolute(1e-9);

        assert_eq!(z.shape(), input.shape());
        assert_eq!(t.shape(), input.shape());
        assert!(z
            .clone()
            .conj_transpose()
            .mat_mul(&z)
            .unwrap()
            .approx_eq(&Matrix::eye(input.rows()), margin));
        assert!(z
            .mat_mul(&t)
            .unwrap()
            .mat_mul(&z.conj_transpose())
            .unwrap()
            .approx_eq(&input, margin));

        for row in 0..t.rows() {
            for col in 0..row {
                assert!(
                    t[(row, col)].abs() <= 1e-9,
                    "expected upper-triangular T, found T[{row}, {col}] = {:?}",
                    t[(row, col)]
                );
            }
        }
    }

    fn complex_matrix(rows: usize, cols: usize, elements: &[(f64, f64)]) -> Matrix<Complex64> {
        Matrix::new(
            rows,
            cols,
            elements
                .iter()
                .map(|&(re, im)| Complex64::new(re, im))
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn invalid_schur_decomp_non_square() {
        let m1 = Matrix::new(2, 1, vec![Complex64::ONE, Complex64::ONE]).unwrap();
        assert!(matches!(
            m1.schur_decompose().unwrap_err(),
            TensorErrors::NonSquareMatrix,
        ));

        let m2 = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
        assert!(matches!(
            m2.into_complex().schur_decompose().unwrap_err(),
            TensorErrors::NonSquareMatrix,
        ));
    }

    #[test]
    fn schur_decomposition_handles_empty_and_singleton_matrices() {
        assert_schur_decomposition(Matrix::<Complex64>::new(0, 0, vec![]).unwrap());
        assert_schur_decomposition(complex_matrix(1, 1, &[(2.5, -1.25)]));

        let real_empty = Matrix::<f64>::new(0, 0, vec![])
            .unwrap()
            .into_complex()
            .schur_decompose()
            .unwrap();
        assert_eq!(real_empty.z, Matrix::eye(0));
        assert_eq!(
            real_empty.t,
            Matrix::<Complex64>::new(0, 0, vec![]).unwrap()
        );

        let real_singleton = Matrix::new(1, 1, vec![-3.0])
            .unwrap()
            .into_complex()
            .schur_decompose()
            .unwrap();
        assert_eq!(real_singleton.z, Matrix::eye(1));
        assert_eq!(real_singleton.t, complex_matrix(1, 1, &[(-3.0, 0.0)]));
    }

    #[test]
    fn schur_decomposition_handles_normal_matrices() {
        let diagonal = complex_matrix(
            3,
            3,
            &[
                (2.0, 1.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (-1.0, 3.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (4.0, -2.0),
            ],
        );
        assert_schur_decomposition(diagonal);

        let hermitian = complex_matrix(
            3,
            3,
            &[
                (2.0, 0.0),
                (1.0, -2.0),
                (0.5, 1.0),
                (1.0, 2.0),
                (-1.0, 0.0),
                (3.0, -0.5),
                (0.5, -1.0),
                (3.0, 0.5),
                (4.0, 0.0),
            ],
        );
        assert_schur_decomposition(hermitian);

        let rotation = Matrix::new(2, 2, vec![0.0, -1.0, 1.0, 0.0])
            .unwrap()
            .into_complex();
        assert_schur_decomposition(rotation);
    }

    #[test]
    fn schur_decomposition_handles_nonsymmetric_non_normal_matrices() {
        let upper_triangular = complex_matrix(
            3,
            3,
            &[
                (1.0, 2.0),
                (4.0, -1.0),
                (-2.0, 3.0),
                (0.0, 0.0),
                (-3.0, 0.5),
                (5.0, 2.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (2.0, -4.0),
            ],
        );
        assert_schur_decomposition(upper_triangular);

        let companion = Matrix::new(3, 3, vec![0.0, 0.0, 6.0, 1.0, 0.0, -11.0, 0.0, 1.0, 6.0])
            .unwrap()
            .into_complex();
        assert_schur_decomposition(companion);

        let companion = Matrix::new(
            4,
            4,
            vec![
                0.0, 0.0, 0.0, -24.0, 1.0, 0.0, 0.0, 50.0, 0.0, 1.0, 0.0, -35.0, 0.0, 0.0, 1.0,
                10.0,
            ],
        )
        .unwrap()
        .into_complex();
        assert_schur_decomposition(companion);

        let dense_complex = complex_matrix(
            3,
            3,
            &[
                (1.0, 1.0),
                (2.0, -1.0),
                (0.0, 2.0),
                (-3.0, 0.5),
                (4.0, 0.0),
                (1.0, -2.0),
                (2.0, 1.0),
                (-1.0, 3.0),
                (-2.0, -1.0),
            ],
        );
        assert_schur_decomposition(dense_complex);
    }

    #[test]
    fn complex32_schur_decomposition_reconstructs() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let c = Complex32::new;
        let a = Matrix::new(
            3,
            3,
            vec![
                c(1.0, 1.0),
                c(2.0, 0.0),
                c(0.0, -1.0),
                c(3.0, 2.0),
                c(-1.0, 0.0),
                c(1.0, 1.0),
                c(0.5, -2.0),
                c(2.0, 2.0),
                c(1.0, 0.0),
            ],
        )
        .unwrap();
        let Schur { z, t } = a.clone().schur_decompose().unwrap();
        assert!(z
            .mat_mul(&t)
            .unwrap()
            .mat_mul(&z.clone().conj_transpose())
            .unwrap()
            .approx_eq(&a, tol));
        assert!(z
            .clone()
            .conj_transpose()
            .mat_mul(&z)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));
        for r in 1..3 {
            for col in 0..r {
                assert!(t[(r, col)].approx_eq(&Complex32::ZERO, tol));
            }
        }

        // Real matrices go through `into_complex`.
        let real = Matrix::<f32>::new(2, 2, vec![0.0, -1.0, 1.0, 0.0]).unwrap();
        let Schur { z, t } = real.clone().into_complex().schur_decompose().unwrap();
        assert!(z
            .mat_mul(&t)
            .unwrap()
            .mat_mul(&z.conj_transpose())
            .unwrap()
            .approx_eq(&real.into_complex(), tol));
    }

    #[test]
    fn schur_decomposition_does_not_depend_on_scale() {
        let a = Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0])
            .unwrap()
            .into_complex();
        for scale in [1e-30, 1e-12, 1e12, 1e30] {
            let scaled = a.clone() * Complex64::new(scale, 0.0);
            let Schur { z, t } = scaled.clone().schur_decompose().unwrap();
            assert!(z
                .mat_mul(&t)
                .unwrap()
                .mat_mul(&z.conj_transpose())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-12 * scale)));
            for r in 1..3 {
                for c in 0..r {
                    assert_eq!(t[(r, c)], Complex64::ZERO);
                }
            }
        }
    }
}
