//! Moore–Penrose pseudoinverse `A⁺`, computed through the SVD, with [`Matrix::pinv`] and
//! [`Matrix::pinv_with_tolerance`]. It exists for every matrix, including non-square and
//! singular ones.

use crate::definitions::approx_eq::Tol;
use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::{RealField, Scalar};
use crate::math::svd::Svd;
use num::Float;

/// The number of singular values in `sigma` (in descending order) that are not negligible
/// next to the largest one under `tol`: the numerical rank.
pub(crate) fn numerical_rank<R: RealField>(sigma: &[R], tol: Tol<R>) -> usize {
    let Some(&largest) = sigma.first() else {
        return 0;
    };
    sigma
        .iter()
        .take_while(|&&x| !tol.negligible(x, largest))
        .count()
}

/// Moore–Penrose pseudoinverse.
impl<T: Scalar> Matrix<T> {
    /// Computes the Moore-Penrose pseudoinverse `A⁺` of this matrix `A` (of shape (m, n)), the
    /// (n, m) matrix that inverts `A` on its range and is zero on the rest. When `A` is square and
    /// invertible, `A⁺` is its inverse, and when `A` has full column rank, `A⁺ b` is the least
    /// squares solution of `A x = b`.
    ///
    /// From the SVD `A = U Σ Vᴴ`, `A⁺ = V Σ⁺ Uᴴ`, where `Σ⁺` inverts the singular values that are
    /// not negligible and sets the rest to zero. Negligible ones are at most
    /// `max(m, n) · eps · σ_0`, the same cutoff as [`transformation_rank`](Self::transformation_rank):
    /// they cannot be told apart from zero after rounding, and inverting them would fill `A⁺` with
    /// amplified rounding noise. To set the cutoff, use
    /// [`pinv_with_tolerance`](Self::pinv_with_tolerance).
    ///
    /// Returns [`TensorErrors::SVDDidNotConverge`] if computing the SVD fails.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // Rank 1: A = x yᵀ with x = (1, 2) and y = (1, 1, 1), so A⁺ = y xᵀ / (|x|² |y|²).
    /// let a = Matrix::<f64>::new(2, 3, vec![1.0, 1.0, 1.0, 2.0, 2.0, 2.0]).unwrap();
    /// let pinv = a.pinv().unwrap();
    /// assert_eq!((pinv.rows(), pinv.cols()), (3, 2));
    /// for i in 0..3 {
    ///     assert!((pinv[(i, 0)] - 1.0 / 15.0).abs() < 1e-15);
    ///     assert!((pinv[(i, 1)] - 2.0 / 15.0).abs() < 1e-15);
    /// }
    /// ```
    pub fn pinv(self) -> Result<Matrix<T>, TensorErrors<T::Real>> {
        let tol = Tol::eps(self.rows.max(self.cols) as f64);
        self.pinv_with_tolerance(tol)
    }

    /// Computes the Moore-Penrose pseudoinverse of this matrix as [`pinv`](Self::pinv) does,
    /// but treating a singular value `σ_i` as zero when `tol.negligible(σ_i, σ_0)`, i.e. when it
    /// is at most `max(tol.abs, tol.rel · σ_0)`.
    ///
    /// A larger cutoff than the default is useful when the entries of the matrix are only known
    /// to some accuracy: with a relative error of about `δ`, singular values below about
    /// `δ · σ_0` are noise in the data, and should not be inverted.
    ///
    /// Returns [`TensorErrors::SVDDidNotConverge`] if computing the SVD fails.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::approx_eq::Tol;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // diag(1, 1e-8): inverted in full by default, but 1e-8 is dropped with a cutoff of 1e-6.
    /// let a = Matrix::<f64>::new(2, 2, vec![1.0, 0.0, 0.0, 1e-8]).unwrap();
    /// assert!((a.clone().pinv().unwrap()[(1, 1)] - 1e8).abs() < 1e-6);
    /// let tol = Tol { rel: 1e-6, abs: 0.0, equal_nan: false };
    /// assert_eq!(a.pinv_with_tolerance(tol).unwrap()[(1, 1)], 0.0);
    /// ```
    pub fn pinv_with_tolerance(
        self,
        tol: Tol<T::Real>,
    ) -> Result<Matrix<T>, TensorErrors<T::Real>> {
        let (m, n) = (self.rows, self.cols);
        let Svd {
            u,
            singular_values,
            v,
        } = self.svd_thin()?;
        let r = numerical_rank(&singular_values, tol);
        if r == 0 {
            // A zero (or empty) matrix, or one whose singular values are all negligible.
            return Ok(Matrix::zeros(n, m));
        }

        // A⁺ = V[:, ..r] · diag(1/σ₀, …, 1/σ_{r-1}) · U[:, ..r]ᴴ. Only the first r columns of U and
        // V are used: the others would only be multiplied by the zeros of Σ⁺.
        // SAFETY: r ≤ min(m, n), U is m x min(m, n) and V is n x min(m, n) (the thin SVD), so both
        // slices are in bounds, and the product of an (n, r) and an (r, m) matrix is well defined.
        let pinv = unsafe {
            let mut v_r = v.slice_unchecked(0..n, 0..r).clone_into_matrix();
            // σ₀..σ_{r-1} are all above the cutoff, which is positive, so the reciprocals are
            // finite: the truncated σs, which may be zero, are never divided by.
            let inverses: Vec<T> = singular_values[..r]
                .iter()
                .map(|sigma| T::from_real(sigma.recip()))
                .collect();
            for row in v_r.iter_rows_mut() {
                for (x, inverse) in row.iter_mut().zip(&inverses) {
                    *x *= *inverse;
                }
            }
            let u_r_h = u
                .slice_unchecked(0..m, 0..r)
                .clone_into_matrix()
                .conj_transpose();
            v_r.mat_mul_unchecked_mt(&u_r_h)
        };
        Ok(pinv)
    }
}

#[cfg(test)]
mod pseudoinv_tests {
    use super::*;
    use num::complex::Complex64;

    /// The conjugate transpose of a test matrix, built entry by entry.
    fn adjoint<T: Scalar>(a: &Matrix<T>) -> Matrix<T> {
        let (m, n) = (a.rows, a.cols);
        let elements = (0..n)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .map(|(i, j)| a[(j, i)].conj())
            .collect();
        Matrix::new(n, m, elements).unwrap()
    }

    fn product<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> Matrix<T> {
        a.mat_mul(b).unwrap()
    }

    /// The largest entry of `a - b` in magnitude.
    fn max_diff<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>) -> f64
    where
        T::Real: Into<f64>,
    {
        assert_eq!(a.shape(), b.shape());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (*x - *y).abs().into())
            .fold(0.0, f64::max)
    }

    /// Checks the four Moore-Penrose conditions, which define `A⁺` uniquely: `A A⁺ A = A`,
    /// `A⁺ A A⁺ = A⁺`, and `A A⁺` and `A⁺ A` are Hermitian. `scale` is the size of the entries of
    /// `A` and `inverse_scale` of `A⁺`, which set the size of the rounding errors.
    fn assert_moore_penrose<T: Scalar>(
        a: &Matrix<T>,
        pinv: &Matrix<T>,
        scale: f64,
        inverse_scale: f64,
    ) where
        T::Real: Into<f64>,
    {
        assert_eq!((pinv.rows(), pinv.cols()), (a.cols, a.rows));
        let tol = 1e-12;
        let a_p = product(a, pinv);
        let p_a = product(pinv, a);
        assert!(max_diff(&product(&a_p, a), a) < tol * scale, "A A⁺ A != A");
        assert!(
            max_diff(&product(&p_a, pinv), pinv) < tol * inverse_scale,
            "A⁺ A A⁺ != A⁺"
        );
        assert!(
            max_diff(&a_p, &adjoint(&a_p)) < tol,
            "A A⁺ is not Hermitian"
        );
        assert!(
            max_diff(&p_a, &adjoint(&p_a)) < tol,
            "A⁺ A is not Hermitian"
        );
    }

    /// Deterministic pseudo-random entries in [-1, 1).
    fn entries(seed: u64, len: usize) -> Vec<f64> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect()
    }

    #[test]
    fn pinv_of_an_invertible_matrix_is_its_inverse() {
        let a = Matrix::<f64>::new(2, 2, vec![4.0, 7.0, 2.0, 6.0]).unwrap();
        let expected = Matrix::new(2, 2, vec![0.6, -0.7, -0.2, 0.4]).unwrap();
        assert!(max_diff(&a.pinv().unwrap(), &expected) < 1e-14);
    }

    #[test]
    fn pinv_satisfies_the_moore_penrose_conditions() {
        let shapes = [
            (1, 1),
            (3, 3),
            (5, 3),
            (3, 5),
            (8, 3),
            (3, 8),
            (12, 7),
            (7, 12),
        ];
        for (seed, (m, n)) in shapes.into_iter().enumerate() {
            let a = Matrix::new(m, n, entries(seed as u64, m * n)).unwrap();
            let pinv = a.clone().pinv().unwrap();
            let sigma = a.clone().singular_values().unwrap();
            assert_moore_penrose(&a, &pinv, sigma[0], 1.0 / sigma[sigma.len() - 1]);

            let z: Vec<Complex64> = entries(100 + seed as u64, m * n)
                .into_iter()
                .zip(entries(200 + seed as u64, m * n))
                .map(|(re, im)| Complex64::new(re, im))
                .collect();
            let z = Matrix::new(m, n, z).unwrap();
            let pinv = z.clone().pinv().unwrap();
            let sigma = z.clone().singular_values().unwrap();
            assert_moore_penrose(&z, &pinv, sigma[0], 1.0 / sigma[sigma.len() - 1]);
        }
    }

    #[test]
    fn pinv_of_rank_deficient_matrices() {
        // A 6 x 4 matrix of rank 2: the product of a 6 x 2 and a 2 x 4 one. Its two other
        // singular values are rounding noise, which must not be inverted.
        let left = Matrix::<f64>::new(6, 2, entries(7, 12)).unwrap();
        let right = Matrix::<f64>::new(2, 4, entries(8, 8)).unwrap();
        let a = product(&left, &right);
        let sigma = a.clone().singular_values().unwrap();
        let pinv = a.clone().pinv().unwrap();
        assert_moore_penrose(&a, &pinv, sigma[0], 1.0 / sigma[1]);
        assert_eq!(pinv.clone().transformation_rank().unwrap(), 2);
        // The pseudoinverse of the transpose is the transpose of the pseudoinverse.
        let pinv_t = adjoint(&a).pinv().unwrap();
        assert!(max_diff(&pinv_t, &adjoint(&pinv)) < 1e-12 / sigma[1]);
    }

    #[test]
    fn pinv_of_zero_and_empty_matrices_is_zero() {
        for (m, n) in [(0, 0), (0, 3), (3, 0), (1, 1), (2, 3), (3, 2)] {
            assert_eq!(
                Matrix::<f64>::zeros(m, n).pinv().unwrap(),
                Matrix::zeros(n, m)
            );
            assert_eq!(
                Matrix::<Complex64>::zeros(m, n).pinv().unwrap(),
                Matrix::zeros(n, m)
            );
        }
    }

    #[test]
    fn pinv_with_tolerance_drops_small_singular_values() {
        // diag(3, 1e-4, 0): the default keeps 1e-4, a relative cutoff of 1e-3 drops it.
        let a =
            Matrix::<f64>::new(3, 3, vec![3.0, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let full = a.clone().pinv().unwrap();
        let expected = Matrix::new(
            3,
            3,
            vec![1.0 / 3.0, 0.0, 0.0, 0.0, 1e4, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(max_diff(&full, &expected) < 1e-10);

        let tol = Tol {
            rel: 1e-3,
            abs: 0.0,
            equal_nan: false,
        };
        let truncated = a.pinv_with_tolerance(tol).unwrap();
        let expected = Matrix::new(
            3,
            3,
            vec![1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        assert!(max_diff(&truncated, &expected) < 1e-15);
    }

    #[test]
    fn numerical_rank_counts_values_above_the_cutoff() {
        let tol = Tol::<f64>::eps(4.0);
        assert_eq!(numerical_rank::<f64>(&[], tol), 0);
        assert_eq!(numerical_rank(&[0.0, 0.0], tol), 0);
        assert_eq!(numerical_rank(&[2.0, 1.0, 1e-10, 1e-16], tol), 3);
    }
}
