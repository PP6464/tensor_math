use crate::definitions::matrix::Matrix;
use num::complex::{Complex64, ComplexFloat};
use std::cmp::Ordering;

pub(crate) const SVD_MAX_SWEEPS: usize = 30;
pub(crate) const SVD_TOLERANCE: f64 = 1e-15;

/*
--------------------------------------------
* Matrix<f64> SVD
--------------------------------------------
*/

impl Matrix<f64> {
    /// Returns `(U, singular_values, V)` such that `self = U * S * V^T`,
    /// where `S` is formed by [`svd_form_s`] using the returned singular values.
    ///
    /// If `self` is m x n, then `U` is m x m, `S` is m x n, and `V` is n x n.
    /// Singular values are returned in descending order.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::svd::svd_form_s;
    ///
    /// let input = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let (u, singular_values, v) = input.clone().svd_full();
    /// let s = svd_form_s(&singular_values, 2, 2);
    /// let reconstructed = u
    ///     .clone()
    ///     .mat_mul_mt(s)
    ///     .unwrap()
    ///     .mat_mul_mt(v.clone().transpose_mt())
    ///     .unwrap();
    ///
    /// assert!(reconstructed.elements().iter().zip(input.elements()).all(|(actual, expected)|
    ///     (actual - expected).abs() < 1e-10
    /// ));
    /// ```
    pub fn svd_full(self) -> (Matrix<f64>, Vec<f64>, Matrix<f64>) {
        let (m, n) = (self.rows, self.cols);

        if m < n {
            let (v, s, u) = self.transpose_mt().svd_full();
            return (u, s, v);
        }

        let (reflectors, r) = self.householder();

        // SAFETY: The slices are within bounds of the reflectors matrix as it is m x m.
        let q1 = unsafe { reflectors.slice_unchecked(0..m, 0..n) };
        let q2 = unsafe { reflectors.slice_unchecked(0..m, n..m) };

        // This just takes r[0..n, 0..n] and conjugate transposes it to form V.
        // It is done this way to avoid allocating a new matrix and copying data.
        // SAFETY: The slice will have n * n elements so can be reshaped to (n, n).
        let mut w = unsafe {
            r.into_iter()
                .take(n * n)
                .collect::<Matrix<_>>()
                .reshape_unchecked(n, n)
                .transpose_mt()
        };
        let mut vw = Matrix::identity(n);

        for _ in 0..SVD_MAX_SWEEPS {
            let mut rotated = false;

            for p in 0..n {
                for q in (p + 1)..n {
                    let alpha = (0..n).map(|x| w[(x, p)] * w[(x, p)]).sum::<f64>().abs();
                    let beta = (0..n).map(|x| w[(x, q)] * w[(x, q)]).sum::<f64>().abs();
                    let gamma = (0..n).map(|x| w[(x, q)] * w[(x, p)]).sum::<f64>();

                    if gamma == 0.0 || gamma.abs() < SVD_TOLERANCE * (alpha * beta).sqrt() {
                        continue;
                    }

                    let phase = gamma / gamma.abs();

                    (0..n).for_each(|x| w[(x, q)] *= phase.conj());
                    (0..n).for_each(|x| vw[(x, q)] *= phase.conj());

                    let (c, s) = {
                        let tau = (beta - alpha) / (2.0 * gamma.abs());
                        let t = if tau.is_nan() {
                            0.0
                        } else if tau.is_infinite() {
                            tau.signum() * 0.0
                        } else {
                            let denominator = tau.abs() + tau.hypot(1.0);
                            tau.signum() / denominator
                        };
                        let c = 1.0 / (1.0 + t * t).sqrt();
                        let s = -t * c;
                        (c, s)
                    };

                    for x in 0..n {
                        let temp = c * w[(x, p)] + s * w[(x, q)];
                        w[(x, q)] = -s * w[(x, p)] + c * w[(x, q)];
                        w[(x, p)] = temp;

                        let temp_vw = c * vw[(x, p)] + s * vw[(x, q)];
                        vw[(x, q)] = -s * vw[(x, p)] + c * vw[(x, q)];
                        vw[(x, p)] = temp_vw;
                    }

                    rotated = true;
                }
            }

            if !rotated {
                break;
            }
        }

        let mut sigma = (0..n)
            .map(|i| (0..n).map(|j| w[(j, i)] * w[(j, i)]).sum::<f64>().sqrt())
            .enumerate()
            .collect::<Vec<_>>();
        sigma.sort_by(|(_, v), (_, u)| u.partial_cmp(v).unwrap_or(Ordering::Equal));

        // Permute the columns of `w` and `vw` according to the sorted singular values.
        let mut w_sorted_elems = Vec::with_capacity(n * n);
        let w_sorted_buf = w_sorted_elems.spare_capacity_mut();

        let mut vw_sorted_elems = Vec::with_capacity(n * n);
        let vw_sorted_buf = vw_sorted_elems.spare_capacity_mut();

        for i in 0..n {
            let (idx, _) = sigma[i];
            for j in 0..n {
                w_sorted_buf[j * n + i].write(w[(j, idx)]);
                vw_sorted_buf[j * n + i].write(vw[(j, idx)]);
            }
        }

        // SAFETY: Both vectors' buffers have been filled with n * n elements, so they can be safely set to length n * n.
        unsafe {
            w_sorted_elems.set_len(n * n);
            vw_sorted_elems.set_len(n * n);
        }

        w.elements = w_sorted_elems;
        vw.elements = vw_sorted_elems;

        let sigma_values = sigma.iter().map(|(_, value)| *value).collect::<Vec<_>>();
        let zero_tol =
            sigma_values.first().copied().unwrap_or(0.0) * (m.max(n) as f64) * SVD_TOLERANCE;

        let mut uw = Matrix::zeros(n, n);

        // Normalize the Jacobi columns for nonzero singular values.
        for i in 0..n {
            if sigma_values[i] > zero_tol {
                for j in 0..n {
                    uw[(j, i)] = w[(j, i)] / sigma_values[i];
                }
            }
        }

        for i in 0..n {
            if sigma_values[i] <= zero_tol {
                for basis in 0..n {
                    let mut vector = vec![0.0; n];
                    vector[basis] = 1.0;

                    // Reorthogonalized modified Gram-Schmidt: first against every
                    // normalized nonzero Jacobi column, then against columns that
                    // have already been completed for the null space.
                    for _ in 0..2 {
                        for j in 0..n {
                            if sigma_values[j] > zero_tol || j < i {
                                let projection =
                                    (0..n).map(|row| uw[(row, j)] * vector[row]).sum::<f64>();
                                for row in 0..n {
                                    vector[row] -= uw[(row, j)] * projection;
                                }
                            }
                        }
                    }

                    let norm = (0..n)
                        .map(|row| vector[row] * vector[row])
                        .sum::<f64>()
                        .sqrt();
                    if norm > SVD_TOLERANCE {
                        for row in 0..n {
                            uw[(row, i)] = vector[row] / norm;
                        }
                        break;
                    }
                }
            }
        }

        // SAFETY: `q1` is m x n, and `vw` is n x n, so their product is m x n.
        // Concatenating `q2` (m x (m - n)) gives the full m x m unitary U.
        let u = unsafe {
            q1.clone_into_matrix()
                .mat_mul_unchecked_mt(vw)
                .concat_along_rows_unchecked(q2.clone_into_matrix())
        };

        (u, sigma_values, uw)
    }
}

/*
--------------------------------------------
* Matrix<Complex64> SVD
--------------------------------------------
*/

impl Matrix<Complex64> {
    /// Returns `(U, singular_values, V)` such that `self = U * S * V^H`,
    /// where `S` is a rectangular diagonal matrix with the returned values,
    /// formed by calling [`svd_form_s`] on the returned `singular_values`.
    ///
    /// If `self` is m x n, then `U` is m x m, `S` is m x n, and `V` is n x n.
    /// Singular values are returned in descending order.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let c = |re, im| Complex64::new(re, im);
    /// let input = Matrix::new(2, 2, vec![c(1.0, 1.0), c(2.0, 0.0), c(3.0, 0.0), c(0.0, -1.0)]).unwrap();
    /// let (u, singular_values, v) = input.clone().svd_full();
    /// let s = Matrix::new(
    ///     2,
    ///     2,
    ///     vec![c(singular_values[0], 0.0), c(0.0, 0.0), c(0.0, 0.0), c(singular_values[1], 0.0)],
    /// ).unwrap();
    /// let reconstructed = u.mat_mul_mt(s).unwrap().mat_mul_mt(v.conj_transpose_mt()).unwrap();
    ///
    /// assert!(reconstructed.elements().iter().zip(input.elements()).all(|(actual, expected)|
    ///     (actual - expected).norm() < 1e-10
    /// ));
    /// ```
    pub fn svd_full(self) -> (Matrix<Complex64>, Vec<f64>, Matrix<Complex64>) {
        let (m, n) = (self.rows, self.cols);

        if m < n {
            let (v, s, u) = self.conj_transpose_mt().svd_full();
            return (u, s, v);
        }

        let (reflectors, r) = self.householder();

        // SAFETY: The slices are within bounds of the reflectors matrix as it is m x m.
        let q1 = unsafe { reflectors.slice_unchecked(0..m, 0..n) };
        let q2 = unsafe { reflectors.slice_unchecked(0..m, n..m) };

        // This just takes r[0..n, 0..n] and conjugate transposes it to form V.
        // It is done this way to avoid allocating a new matrix and copying data.
        // SAFETY: The slice will have n * n elements so can be reshaped to (n, n).
        let mut w = unsafe {
            r.into_iter()
                .take(n * n)
                .map(|x| x.conj())
                .collect::<Matrix<_>>()
                .reshape_unchecked(n, n)
                .transpose_mt()
        };
        let mut vw = Matrix::identity(n);

        for _ in 0..SVD_MAX_SWEEPS {
            let mut rotated = false;

            for p in 0..n {
                for q in (p + 1)..n {
                    let alpha = (0..n)
                        .map(|x| w[(x, p)] * w[(x, p)].conj())
                        .sum::<Complex64>()
                        .abs();
                    let beta = (0..n)
                        .map(|x| w[(x, q)] * w[(x, q)].conj())
                        .sum::<Complex64>()
                        .abs();
                    let gamma = (0..n)
                        .map(|x| w[(x, p)].conj() * w[(x, q)])
                        .sum::<Complex64>();

                    if gamma == Complex64::ZERO
                        || gamma.abs() < SVD_TOLERANCE * (alpha * beta).sqrt()
                    {
                        continue;
                    }

                    let phase = gamma / gamma.abs();

                    (0..n).for_each(|x| w[(x, q)] *= phase.conj());
                    (0..n).for_each(|x| vw[(x, q)] *= phase.conj());

                    let (c, s) = {
                        let tau = (beta - alpha) / (2.0 * gamma.abs());
                        let t = if tau.is_nan() {
                            0.0
                        } else if tau.is_infinite() {
                            tau.signum() * 0.0
                        } else {
                            let denominator = tau.abs() + tau.hypot(1.0);
                            tau.signum() / denominator
                        };
                        let c = 1.0 / (1.0 + t * t).sqrt();
                        let s = -t * c;
                        (c, s)
                    };

                    for x in 0..n {
                        let temp = c * w[(x, p)] + s * w[(x, q)];
                        w[(x, q)] = -s * w[(x, p)] + c * w[(x, q)];
                        w[(x, p)] = temp;

                        let temp_vw = c * vw[(x, p)] + s * vw[(x, q)];
                        vw[(x, q)] = -s * vw[(x, p)] + c * vw[(x, q)];
                        vw[(x, p)] = temp_vw;
                    }

                    rotated = true;
                }
            }

            if !rotated {
                break;
            }
        }

        let mut sigma = (0..n)
            .map(|i| (0..n).map(|j| w[(j, i)].norm_sqr()).sum::<f64>().sqrt())
            .enumerate()
            .collect::<Vec<_>>();
        sigma.sort_by(|(_, v), (_, u)| u.partial_cmp(v).unwrap_or(Ordering::Equal));

        // Permute the columns of `w` and `vw` according to the sorted singular values.
        let mut w_sorted_elems = Vec::with_capacity(n * n);
        let w_sorted_buf = w_sorted_elems.spare_capacity_mut();

        let mut vw_sorted_elems = Vec::with_capacity(n * n);
        let vw_sorted_buf = vw_sorted_elems.spare_capacity_mut();

        for i in 0..n {
            let (idx, _) = sigma[i];
            for j in 0..n {
                w_sorted_buf[j * n + i].write(w[(j, idx)]);
                vw_sorted_buf[j * n + i].write(vw[(j, idx)]);
            }
        }

        // SAFETY: Both vectors' buffers have been filled with n * n elements, so they can be safely set to length n * n.
        unsafe {
            w_sorted_elems.set_len(n * n);
            vw_sorted_elems.set_len(n * n);
        }

        w.elements = w_sorted_elems;
        vw.elements = vw_sorted_elems;

        let sigma_values = sigma.iter().map(|(_, value)| *value).collect::<Vec<_>>();
        let zero_tol =
            sigma_values.first().copied().unwrap_or(0.0) * (m.max(n) as f64) * SVD_TOLERANCE;

        let mut uw: Matrix<Complex64> = Matrix::zeros(n, n);

        // Normalize the Jacobi columns for nonzero singular values.
        for i in 0..n {
            if sigma_values[i] > zero_tol {
                for j in 0..n {
                    uw[(j, i)] = w[(j, i)] / sigma_values[i];
                }
            }
        }

        for i in 0..n {
            if sigma_values[i] <= zero_tol {
                for basis in 0..n {
                    let mut vector = vec![Complex64::ZERO; n];
                    vector[basis] = Complex64::ONE;

                    // Reorthogonalized modified Gram-Schmidt.  In the complex case,
                    // the projection coefficient is <q, v>; subtract q * coefficient.
                    for _ in 0..2 {
                        for j in 0..n {
                            if sigma_values[j] > zero_tol || j < i {
                                let projection = (0..n)
                                    .map(|row| uw[(row, j)].conj() * vector[row])
                                    .sum::<Complex64>();
                                for row in 0..n {
                                    vector[row] -= uw[(row, j)] * projection;
                                }
                            }
                        }
                    }

                    let norm = (0..n).map(|row| vector[row].norm_sqr()).sum::<f64>().sqrt();
                    if norm > SVD_TOLERANCE {
                        for row in 0..n {
                            uw[(row, i)] = vector[row] / norm;
                        }
                        break;
                    }
                }
            }
        }

        // SAFETY: `q1` is m x n, and `vw` is n x n, so their product is m x n.
        // Concatenating `q2` (m x (m - n)) gives the full m x m unitary U.
        let u = unsafe {
            q1.clone_into_matrix()
                .mat_mul_unchecked_mt(vw)
                .concat_along_rows_unchecked(q2.clone_into_matrix())
        };

        (u, sigma_values, uw)
    }
}

/*
--------------------------------------------
* Form the S matrix from singular values
--------------------------------------------
*/

/// Forms the `S` matrix from the singular values vector.
pub fn svd_form_s(singular_values: &[f64], rows: usize, cols: usize) -> Matrix<f64> {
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
        Copy + Debug + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Mul<f64, Output = Self>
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
    fn assert_valid_svd<T: Scalar>(
        a: &[T],
        m: usize,
        n: usize,
        u: &[T],
        sigma: &[f64],
        v: &[T],
    ) {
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
        let (u, s, v) = Matrix::new(m, n, data.to_vec()).unwrap().svd_full();
        assert_eq!((u.rows(), u.cols()), (m, m));
        assert_eq!((v.rows(), v.cols()), (n, n));
        (u.elements().to_vec(), s, v.elements().to_vec())
    }

    fn svd_complex(
        m: usize,
        n: usize,
        data: &[Complex64],
    ) -> (Vec<Complex64>, Vec<f64>, Vec<Complex64>) {
        let (u, s, v) = Matrix::new(m, n, data.to_vec()).unwrap().svd_full();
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
}
