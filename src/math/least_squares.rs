//! Least-squares solutions of `A X ≈ B`, computed through the SVD.
//!
//! [`Matrix::least_square_solution`] returns the minimiser of `‖A X − B‖` with the smallest norm,
//! so it handles tall, wide and rank-deficient matrices.
//! [`Matrix::least_square_solution_with_tolerance`] lets you choose which singular values count as
//! zero.

use crate::definitions::approx_eq::Tol;
use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;
use crate::math::pinv::numerical_rank;
use crate::math::svd::Svd;

/// Least-squares solutions.
impl<T: Scalar> Matrix<T> {
    /// Solves the linear least squares problem `min ‖A X − B‖` for this matrix `A` (of shape
    /// (m, n)) and the right-hand sides `B` (of shape (m, k), one problem per column), returning
    /// the (n, k) matrix `X`. Of all the minimizers, this returns the one of least norm, so it
    /// is unique for every shape and rank: `X = A⁺ B`, where `A⁺` is the
    /// [pseudoinverse](Self::pinv).
    ///
    /// - With full column rank (usually m ≥ n), the minimizer is unique, and if `B` is in the
    ///   range of `A` it solves `A X = B` exactly.
    /// - With full row rank (usually m ≤ n), `A X = B` is solved exactly, and `X` is the solution
    ///   of least norm.
    /// - Otherwise the residual is the part of `B` outside the range of `A`, and the minimizers
    ///   differ by vectors in the null space of `A`, which `X` has no component in.
    ///
    /// From the SVD `A = U Σ Vᴴ`, the norm is unchanged by the unitary `Uᴴ`, and in the coordinates
    /// `Y = Vᴴ X` the problem becomes diagonal: `X = Σ_i v_i (u_iᴴ B) / σ_i` over the singular
    /// values that are not negligible. `A⁺` is never formed: `Uᴴ B` is scaled and mapped back by
    /// `V`, which uses only the first `r` columns of `U` and `V`, where `r` is the numerical rank.
    /// Unlike the normal equations `Aᴴ A X = Aᴴ B`, this does not square the condition number
    /// of `A`.
    ///
    /// Singular values of at most `max(m, n) · eps · σ_0` are treated as zero, the same cutoff as
    /// [`pinv`](Self::pinv) and [`transformation_rank`](Self::transformation_rank): dividing by
    /// them would amplify rounding errors in `B` without bound. To set the cutoff, use
    /// [`least_square_solution_with_tolerance`](Self::least_square_solution_with_tolerance).
    ///
    /// Returns [`TensorErrors::IncompatibleShapes`] if `B` does not have m rows, and
    /// [`TensorErrors::SVDDidNotConverge`] if computing the SVD fails.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // Fit the line y = c + d t to the points (0, 6), (1, 0) and (2, 0): y = 5 − 3t.
    /// let a = Matrix::<f64>::new(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).unwrap();
    /// let b = Matrix::new(3, 1, vec![6.0, 0.0, 0.0]).unwrap();
    /// let x = a.least_square_solution(b).unwrap();
    /// assert_eq!((x.rows(), x.cols()), (2, 1));
    /// assert!((x[(0, 0)] - 5.0).abs() < 1e-14);
    /// assert!((x[(1, 0)] + 3.0).abs() < 1e-14);
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // x + y = 2 has infinitely many solutions: the one of least norm is x = y = 1.
    /// let a = Matrix::<f64>::new(1, 2, vec![1.0, 1.0]).unwrap();
    /// let b = Matrix::new(1, 1, vec![2.0]).unwrap();
    /// let x = a.least_square_solution(b).unwrap();
    /// assert!((x[(0, 0)] - 1.0).abs() < 1e-15 && (x[(1, 0)] - 1.0).abs() < 1e-15);
    /// ```
    pub fn least_square_solution(self, b: Matrix<T>) -> Result<Matrix<T>, TensorErrors<T::Real>> {
        let tol = Tol::eps(self.rows.max(self.cols) as f64);
        self.least_square_solution_with_tolerance(b, tol)
    }

    /// Solves the least squares problem `min ‖A X − B‖` as
    /// [`least_square_solution`](Self::least_square_solution) does, but treating a singular value
    /// `σ_i` as zero when `tol.negligible(σ_i, σ_0)`, i.e. when it is at most
    /// `max(tol.abs, tol.rel · σ_0)`.
    ///
    /// This is the truncated SVD solution. A larger cutoff than the default regularizes the
    /// problem when `A` or `B` are only known to some accuracy: with a relative error of about
    /// `δ`, the components of the solution along singular values below about `δ · σ_0` are mostly
    /// noise, amplified by `1 / σ_i`.
    ///
    /// Returns [`TensorErrors::IncompatibleShapes`] if `B` does not have as many rows as `A`, and
    /// [`TensorErrors::SVDDidNotConverge`] if computing the SVD fails.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::approx_eq::Tol;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // diag(1, 1e-8): the second component is 1e8 by default, but dropped with a cutoff of 1e-6.
    /// let a = Matrix::<f64>::new(2, 2, vec![1.0, 0.0, 0.0, 1e-8]).unwrap();
    /// let b = Matrix::new(2, 1, vec![1.0, 1.0]).unwrap();
    /// let x = a.clone().least_square_solution(b.clone()).unwrap();
    /// assert!((x[(1, 0)] - 1e8).abs() < 1e-6);
    /// let tol = Tol { rel: 1e-6, abs: 0.0, equal_nan: false };
    /// let x = a.least_square_solution_with_tolerance(b, tol).unwrap();
    /// assert_eq!(x.elements(), &[1.0, 0.0]);
    /// ```
    pub fn least_square_solution_with_tolerance(
        self,
        b: Matrix<T>,
        tol: Tol<T::Real>,
    ) -> Result<Matrix<T>, TensorErrors<T::Real>> {
        let (m, n, k) = (self.rows, self.cols, b.cols);
        if b.rows != m {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: b.shape(),
                op: "least_square_solution",
            });
        }
        let Svd {
            u,
            singular_values,
            v,
        } = self.svd_thin()?;
        let r = numerical_rank(&singular_values, tol);
        if r == 0 {
            // A zero (or empty) matrix, or one whose singular values are all negligible: every X
            // gives the residual B, and the one of least norm is zero.
            return Ok(Matrix::zeros(n, k));
        }

        // X = V[:, ..r] · diag(1/σ₀, …, 1/σ_{r-1}) · U[:, ..r]ᴴ · B, evaluated right to left so
        // that only (r, k) and (n, k) matrices are formed, and never the (n, m) matrix A⁺.
        // SAFETY: r ≤ min(m, n), U is m x min(m, n) and V is n x min(m, n) (the thin SVD), so both
        // slices are in bounds. U_rᴴ is (r, m) and B is (m, k), checked above; V_r is (n, r) and C
        // is (r, k).
        let x = unsafe {
            let u_r_h = u
                .slice_unchecked(0..m, 0..r)
                .clone_into_matrix()
                .conj_transpose();
            // C = U_rᴴ B: the coordinates of the projection of B onto the range of A.
            let mut c = u_r_h.mat_mul_unchecked_mt(&b);
            // σ₀..σ_{r-1} are all above the cutoff, which is positive, so these divisions are
            // finite: the truncated σs, which may be zero, are never divided by. Dividing rather
            // than multiplying by a reciprocal saves a rounding.
            for (row, &sigma) in c.iter_rows_mut().zip(&singular_values[..r]) {
                for x in row {
                    *x /= sigma;
                }
            }
            let v_r = v.slice_unchecked(0..n, 0..r).clone_into_matrix();
            v_r.mat_mul_unchecked_mt(&c)
        };
        Ok(x)
    }
}

#[cfg(test)]
mod least_squares_tests {
    use super::*;
    use num::complex::Complex64;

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

    /// The largest entry in magnitude.
    fn max_abs<T: Scalar>(a: &Matrix<T>) -> f64
    where
        T::Real: Into<f64>,
    {
        a.iter().map(|x| x.abs().into()).fold(0.0, f64::max)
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

    fn real_matrix(seed: u64, m: usize, n: usize) -> Matrix<f64> {
        Matrix::new(m, n, entries(seed, m * n)).unwrap()
    }

    fn complex_matrix(seed: u64, m: usize, n: usize) -> Matrix<Complex64> {
        let z = entries(seed, m * n)
            .into_iter()
            .zip(entries(seed + 1000, m * n))
            .map(|(re, im)| Complex64::new(re, im))
            .collect();
        Matrix::new(m, n, z).unwrap()
    }

    const SHAPES: [(usize, usize); 8] = [
        (1, 1),
        (3, 3),
        (5, 3),
        (3, 5),
        (8, 3),
        (3, 8),
        (20, 7),
        (7, 20),
    ];

    /// Checks that `x` is the minimum norm least squares solution of `A X = B`:
    /// - the residual `B − A X` is orthogonal to the range of `A`, i.e. `Aᴴ (B − A X) = 0`, which
    ///   characterizes the minimizers, and
    /// - `X` agrees with `A⁺ B`, which picks out the one of least norm.
    fn assert_least_squares<T: Scalar>(a: &Matrix<T>, b: &Matrix<T>, x: &Matrix<T>)
    where
        T::Real: Into<f64> + std::fmt::Debug,
    {
        assert_eq!((x.rows(), x.cols()), (a.cols(), b.cols()));
        let sigma = a.clone().singular_values().unwrap();
        let (largest, smallest) = (sigma[0].into(), sigma[sigma.len() - 1].into());
        let scale = largest * largest * max_abs(x) + largest * max_abs(b);
        let residual = b.clone() - product(a, x);
        let normal = product(&a.clone().conj_transpose(), &residual);
        assert!(
            max_abs(&normal) < 1e-12 * scale,
            "Aᴴ (B − A X) is not zero: {}",
            max_abs(&normal)
        );
        let expected = product(&a.clone().pinv().unwrap(), b);
        assert!(
            max_diff(x, &expected) < 1e-11 * max_abs(b) / smallest,
            "X differs from A⁺ B by {}",
            max_diff(x, &expected)
        );
    }

    #[test]
    fn square_invertible_systems_are_solved_exactly() {
        let a = Matrix::<f64>::new(2, 2, vec![4.0, 7.0, 2.0, 6.0]).unwrap();
        let b = Matrix::new(2, 1, vec![1.0, 2.0]).unwrap();
        // A⁻¹ = [[0.6, −0.7], [−0.2, 0.4]].
        let expected = Matrix::new(2, 1, vec![0.6 - 1.4, -0.2 + 0.8]).unwrap();
        let x = a.least_square_solution(b).unwrap();
        assert!(max_diff(&x, &expected) < 1e-14);
    }

    #[test]
    fn fits_a_line_to_points() {
        // y = c + d t through (0, 6), (1, 0), (2, 0): the best fit is y = 5 − 3t, with residual
        // (1, −2, 1).
        let a = Matrix::<f64>::new(3, 2, vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0]).unwrap();
        let b = Matrix::new(3, 1, vec![6.0, 0.0, 0.0]).unwrap();
        let x = a.clone().least_square_solution(b.clone()).unwrap();
        assert!(max_diff(&x, &Matrix::new(2, 1, vec![5.0, -3.0]).unwrap()) < 1e-14);
        let residual = b - product(&a, &x);
        assert!(max_diff(&residual, &Matrix::new(3, 1, vec![1.0, -2.0, 1.0]).unwrap()) < 1e-14);
    }

    #[test]
    fn consistent_overdetermined_systems_recover_the_solution() {
        for (seed, (m, n)) in [(6, 3), (10, 10), (30, 4)].into_iter().enumerate() {
            let a = real_matrix(seed as u64, m, n);
            let x_true = real_matrix(50 + seed as u64, n, 2);
            let x = a
                .clone()
                .least_square_solution(product(&a, &x_true))
                .unwrap();
            assert!(max_diff(&x, &x_true) < 1e-11, "{m}x{n}");

            let a = complex_matrix(100 + seed as u64, m, n);
            let x_true = complex_matrix(150 + seed as u64, n, 2);
            let x = a
                .clone()
                .least_square_solution(product(&a, &x_true))
                .unwrap();
            assert!(max_diff(&x, &x_true) < 1e-11, "complex {m}x{n}");
        }
    }

    #[test]
    fn solutions_satisfy_the_normal_equations_and_match_the_pseudoinverse() {
        for (seed, (m, n)) in SHAPES.into_iter().enumerate() {
            for k in [1, 3] {
                let seed = 10 * seed as u64 + k as u64;
                let a = real_matrix(seed, m, n);
                let b = real_matrix(seed + 500, m, k);
                let x = a.clone().least_square_solution(b.clone()).unwrap();
                assert_least_squares(&a, &b, &x);

                let a = complex_matrix(seed + 2000, m, n);
                let b = complex_matrix(seed + 3000, m, k);
                let x = a.clone().least_square_solution(b.clone()).unwrap();
                assert_least_squares(&a, &b, &x);
            }
        }
    }

    #[test]
    fn underdetermined_systems_get_the_solution_of_least_norm() {
        // x + y = 2: the least norm solution is (1, 1).
        let a = Matrix::<f64>::new(1, 2, vec![1.0, 1.0]).unwrap();
        let b = Matrix::new(1, 1, vec![2.0]).unwrap();
        let x = a.least_square_solution(b).unwrap();
        assert!(max_diff(&x, &Matrix::new(2, 1, vec![1.0, 1.0]).unwrap()) < 1e-15);

        // For a wide matrix of full row rank, A X = B exactly, and X is in the row space of A,
        // so adding any null space vector to it only increases its norm.
        let a = real_matrix(7, 3, 6);
        let b = real_matrix(8, 3, 1);
        let x = a.clone().least_square_solution(b.clone()).unwrap();
        assert!(max_diff(&product(&a, &x), &b) < 1e-13);
        let Svd { v, .. } = a.clone().svd_full().unwrap();
        for j in 3..6 {
            let null_vector = v.slice(0..6, j..j + 1).unwrap().clone_into_matrix();
            assert!(max_abs(&product(&a, &null_vector)) < 1e-14);
            let overlap = product(&null_vector.conj_transpose(), &x);
            assert!(max_abs(&overlap) < 1e-14, "X has a null space component");
        }
    }

    #[test]
    fn rank_deficient_systems_split_the_weight_between_equal_columns() {
        // A = [a a]: every (s − t, t) is a minimizer, where s = aᵀb / aᵀa is the best multiple of a,
        // and the one of least norm is (s/2, s/2).
        let a = Matrix::<f64>::new(3, 2, vec![1.0, 1.0, 2.0, 2.0, 2.0, 2.0]).unwrap();
        let b = Matrix::new(3, 1, vec![1.0, 0.0, 4.0]).unwrap();
        let s = (1.0 + 8.0) / 9.0;
        let x = a.least_square_solution(b).unwrap();
        assert!(max_diff(&x, &Matrix::new(2, 1, vec![s / 2.0, s / 2.0]).unwrap()) < 1e-15);

        // A 7 x 5 matrix of rank 2, whose three other singular values are rounding noise.
        let a = product(&real_matrix(20, 7, 2), &real_matrix(21, 2, 5));
        let b = real_matrix(22, 7, 2);
        let x = a.clone().least_square_solution(b.clone()).unwrap();
        // The truncated σs are not divided by, so X stays the size of A⁺ B instead of blowing up.
        assert!(max_abs(&x) < 1e3);
        let sigma = a.clone().singular_values().unwrap();
        let expected = product(&a.clone().pinv().unwrap(), &b);
        assert!(max_diff(&x, &expected) < 1e-11 / sigma[1]);
        let residual = b - product(&a, &x);
        let normal = product(&a.conj_transpose(), &residual);
        assert!(max_abs(&normal) < 1e-12);
    }

    #[test]
    fn complex_solutions_use_the_conjugate_transpose() {
        // A = (i, 1)ᵀ and b = (1, 0)ᵀ: x = Aᴴ b / (Aᴴ A) = −i / 2. With the SVD u = e^{iφ} A / √2,
        // σ = √2 and v = e^{iφ} for some phase φ, so x = v (uᴴ b) / σ = −i / 2 whatever φ is, but
        // using uᵀ b instead gives e^{2iφ} i / 2: this fails if the conjugate is missing.
        let i = Complex64::I;
        let a = Matrix::new(2, 1, vec![i, Complex64::ONE]).unwrap();
        let b = Matrix::new(2, 1, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
        let x = a.least_square_solution(b).unwrap();
        assert!((x[(0, 0)] - Complex64::new(0.0, -0.5)).norm() < 1e-15);
    }

    #[test]
    fn multiple_right_hand_sides_are_solved_column_by_column() {
        let a = complex_matrix(30, 9, 4);
        let b = complex_matrix(31, 9, 5);
        let x = a.clone().least_square_solution(b.clone()).unwrap();
        for j in 0..5 {
            let column = b.slice(0..9, j..j + 1).unwrap().clone_into_matrix();
            let x_j = a.clone().least_square_solution(column).unwrap();
            let expected = x.slice(0..4, j..j + 1).unwrap().clone_into_matrix();
            assert!(max_diff(&x_j, &expected) < 1e-13);
        }
    }

    #[test]
    fn zero_and_empty_systems_have_zero_solutions() {
        for (m, n) in [(0, 0), (0, 3), (3, 0), (1, 1), (2, 3), (3, 2)] {
            for k in [0, 1, 2] {
                let b = Matrix::<f64>::from_value(m, k, 1.0);
                assert_eq!(
                    Matrix::<f64>::zeros(m, n).least_square_solution(b).unwrap(),
                    Matrix::zeros(n, k)
                );
                let b = Matrix::<Complex64>::from_value(m, k, Complex64::I);
                assert_eq!(
                    Matrix::<Complex64>::zeros(m, n)
                        .least_square_solution(b)
                        .unwrap(),
                    Matrix::zeros(n, k)
                );
            }
        }
        // A nonzero A with no right-hand sides.
        let x = real_matrix(40, 4, 3)
            .least_square_solution(Matrix::zeros(4, 0))
            .unwrap();
        assert_eq!((x.rows(), x.cols()), (3, 0));
    }

    #[test]
    fn mismatched_rows_are_an_error() {
        let a = Matrix::<f64>::zeros(3, 2);
        let b = Matrix::<f64>::zeros(2, 1);
        assert!(matches!(
            a.least_square_solution(b),
            Err(TensorErrors::IncompatibleShapes {
                op: "least_square_solution",
                ..
            })
        ));
    }

    #[test]
    fn tolerance_truncates_small_singular_values() {
        // diag(3, 1e-4, 0) with b = (3, 1, 1): the default keeps 1e-4, so x = (1, 1e4, 0), and the
        // third equation cannot be met by any x. A relative cutoff of 1e-3 also drops 1e-4.
        let a =
            Matrix::<f64>::new(3, 3, vec![3.0, 0.0, 0.0, 0.0, 1e-4, 0.0, 0.0, 0.0, 0.0]).unwrap();
        let b = Matrix::new(3, 1, vec![3.0, 1.0, 1.0]).unwrap();
        let x = a.clone().least_square_solution(b.clone()).unwrap();
        assert!(max_diff(&x, &Matrix::new(3, 1, vec![1.0, 1e4, 0.0]).unwrap()) < 1e-10);

        let tol = Tol {
            rel: 1e-3,
            abs: 0.0,
            equal_nan: false,
        };
        let x = a.least_square_solution_with_tolerance(b, tol).unwrap();
        assert!(max_diff(&x, &Matrix::new(3, 1, vec![1.0, 0.0, 0.0]).unwrap()) < 1e-15);
    }
}
