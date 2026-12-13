use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::utilities::matrix::identity;
use float_cmp::approx_eq;
use num::complex::Complex64;
use std::cmp::min;

/*
--------------------------------------------
* Helpers
--------------------------------------------
*/

/// B ← (I − 2uuᵀ) B, in place. `w` is scratch with len >= B.cols().
unsafe fn reflect_left_f64(b: &mut MatrixSliceMut<'_, f64>, u: &[f64], w: &mut [f64]) {
    let w = w.get_unchecked_mut(..b.cols());
    b.as_immut().vec_mat_mul_unchecked_mt_into_slice(u, w); // w = uᵀB
    w.iter_mut().for_each(|x| *x *= 2.0);
    b.rank1_update_sub_unchecked_mt(u, w); // B −= u·w
}

/// B ← (I − 2uu*) B, in place. `uc` (with len >= B.rows()) and `w` (with len >= B.cols()) are reusable scratch.
unsafe fn reflect_left_c64(
    b: &mut MatrixSliceMut<'_, Complex64>,
    u: &[Complex64],
    uc: &mut Vec<Complex64>,
    w: &mut [Complex64],
) {
    uc.clear();
    uc.extend(u.iter().map(|x| x.conj()));
    let w = w.get_unchecked_mut(..b.cols());
    b.as_immut().vec_mat_mul_unchecked_mt_into_slice(uc, w); // w = u*B
    w.iter_mut().for_each(|x| *x *= 2.0);
    b.rank1_update_sub_unchecked_mt(u, w); // B −= u·w  (no conj)
}

/// B ← B (I − 2uu*), in place. `u` has len B.cols(); `y` is scratch with len >= B.rows(); `uc` is reusable scratch for conj(u).
unsafe fn reflect_right_c64(
    b: &mut MatrixSliceMut<'_, Complex64>,
    u: &[Complex64],
    uc: &mut Vec<Complex64>,
    y: &mut [Complex64],
) {
    let y = &mut y[..b.rows()];
    b.as_immut().mat_vec_mul_unchecked_mt_into_slice(u, y); // y = Bu
    y.iter_mut().for_each(|x| *x *= 2.0);
    uc.clear();
    uc.extend(u.iter().map(|x| x.conj()));
    b.rank1_update_sub_unchecked_mt(y, uc);
}

/*
--------------------------------------------
* Householder reflectors
--------------------------------------------
*/

/// # Examples
///
/// ```
/// use tensor_math::definitions::matrix::Matrix;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let (_, reflectors) = matrix.householder_r();
/// let q = reflectors.accumulate_q();
/// assert_eq!((q.rows(), q.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct HouseholderReflectors<T> {
    /// One reflector vector per step, stored at the row offset it applies from.
    /// vectors\[k\] has length (rows - k).
    vectors: Vec<Matrix<T>>,
    rows: usize,
}

impl HouseholderReflectors<f64> {
    /// Accumulate the reflectors into a matrix Q
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let (_, reflectors) = matrix.householder_r();
    /// let q = reflectors.accumulate_q();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// ```
    pub fn accumulate_q(&self) -> Matrix<f64> {
        let n = self.rows;
        let mut w = vec![0.0; n];
        let mut q = identity::<f64>(self.rows);

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            for (k, u) in self.vectors.iter().enumerate().rev() {
                if u.rows == 0 {
                    continue;
                } // skip no-op steps
                let mut blk = q.slice_unchecked_mut(k..n, k..n);
                reflect_left_f64(&mut blk, &u.elements, &mut w);
            }
        }
        q
    }
}

impl HouseholderReflectors<Complex64> {
    /// Accumulate the reflectors into a matrix Q
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::ONE]).unwrap();
    /// let (_, reflectors) = matrix.householder_r();
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    pub fn accumulate_q(&self) -> Matrix<Complex64> {
        let n = self.rows;
        let mut q = identity::<Complex64>(n);
        let mut w = vec![Complex64::ZERO; n];
        let mut uc = Vec::with_capacity(n);

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            for (k, u) in self.vectors.iter().enumerate().rev() {
                if u.rows == 0 {
                    continue;
                } // skip no-op steps
                let mut blk = q.slice_unchecked_mut(k..n, k..n);
                reflect_left_c64(&mut blk, &u.elements, &mut uc, &mut w);
            }
        }
        q
    }

    /// Applies the conjugate transpose to the left of a matrix B in place
    ///
    /// # Safety
    /// `b` must have at least `self.rows` rows.
    pub(crate) unsafe fn apply_conj_transpose_left_unchecked<'a>(
        &self,
        b: MatrixSliceMut<'a, Complex64>,
    ) {
        let rows = b.rows();
        let cols = b.cols();
        let mut w = vec![Complex64::ZERO; cols];
        let mut uc = Vec::with_capacity(self.rows);
        let mut block = b
            .reslice_mut((0, 0), (self.rows as isize - rows as isize, 0))
            .unwrap_unchecked();

        for (k, u) in self.vectors.iter().enumerate() {
            if u.rows != 0 {
                reflect_left_c64(&mut block, &u.elements, &mut uc, &mut w);
            }

            if k + 1 < self.vectors.len() {
                block = block.reslice_mut((1, 0), (0, 0)).unwrap_unchecked();
            }
        }
    }

    /// Applies the reflectors to the right of a matrix B, in place.
    ///
    /// # Safety
    /// `b` must have at least `self.rows` columns.
    pub(crate) unsafe fn apply_right_unchecked<'a>(&self, b: MatrixSliceMut<'a, Complex64>) {
        let rows = b.rows();
        let cols = b.cols();
        let mut y = vec![Complex64::ZERO; rows];
        let mut uc = Vec::with_capacity(self.rows);
        let mut block = b
            .reslice_mut((0, 0), (0, self.rows as isize - cols as isize))
            .unwrap_unchecked();

        for (k, u) in self.vectors.iter().enumerate() {
            if u.rows != 0 {
                reflect_right_c64(&mut block, &u.elements, &mut uc, &mut y);
            }

            if k + 1 < self.vectors.len() {
                block = block.reslice_mut((0, 1), (0, 0)).unwrap_unchecked();
            }
        }
    }
}

/*
--------------------------------------------
* Householder methods
--------------------------------------------
*/

impl Matrix<f64> {
    /// Computes the Householder transformation for the given matrix `t` (of shape (rows, cols)).
    /// Returns (Q, R), where Q is a unitary matrix of shape (rows, rows)
    /// and R is an upper triangle matrix of shape (rows, cols) such that `Q.mat_mul(R) == t`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let (q, r) = matrix.householder();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    pub fn householder(self) -> (Matrix<f64>, Matrix<f64>) {
        let (r, reflectors) = self.householder_r();
        (reflectors.accumulate_q(), r)
    }

    /// Computes the Householder transformation for the given matrix `t` (of shape (rows, cols)).
    /// Returns (R, reflectors) where R is an upper triangle matrix of shape (rows, cols) and
    /// reflectors is something that can be accumulated to construct Q (with the provided method),
    /// where Q is a unitary matrix of shape (rows, rows) such that `Q.mat_mul(R) == t`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let (r, reflectors) = matrix.householder_r();
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    pub fn householder_r(mut self) -> (Matrix<f64>, HouseholderReflectors<f64>) {
        let (rows, cols) = (self.rows, self.cols);
        let mut vectors = Vec::with_capacity(min(rows, cols));
        let mut w = vec![0.0; cols];

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            for k in 0..min(cols, rows) {
                let mut u = (k..rows)
                    .map(|x| self.get_unchecked((x, k)))
                    .copied()
                    .collect::<Vec<_>>();
                let norm = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
                let alpha = -(if u[0] == 0.0 { 1.0 } else { u[0].signum() }) * norm;
                u[0] -= alpha;
                let vnorm = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
                if approx_eq!(f64, vnorm, 0.0) {
                    vectors.push(Matrix::from_shape(0, 1));
                    continue;
                }
                u.iter_mut().for_each(|x| *x /= vnorm);

                if k + 1 < cols {
                    let mut trail = self.slice_unchecked_mut(k..rows, k + 1..cols);
                    reflect_left_f64(&mut trail, &u, &mut w);
                }

                // Directly set column k to the Householder vector, with alpha at the top and zeros below
                *self.get_unchecked_mut((k, k)) = alpha;
                for i in k + 1..rows {
                    *self.get_unchecked_mut((i, k)) = 0.0;
                }

                vectors.push(Matrix {
                    rows: rows - k,
                    cols: 1,
                    elements: u,
                });
            }
        }

        (self, HouseholderReflectors { vectors, rows })
    }
}

impl Matrix<Complex64> {
    /// Computes the Householder transformation for the given matrix `t` (of shape (rows, cols)).
    /// Returns (Q, R), where Q is a unitary matrix of shape (rows, rows)
    /// and R is an upper triangle matrix of shape (rows, cols) such that `Q.mat_mul(R) == t`.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(1.0, 1.0), Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, -1.0),
    /// ]).unwrap();
    /// let (q, r) = matrix.householder();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    pub fn householder(self) -> (Matrix<Complex64>, Matrix<Complex64>) {
        let (r, reflectors) = self.householder_r();
        (reflectors.accumulate_q(), r)
    }

    /// Computes the Householder transformation for the given matrix `t` (of shape (rows, cols)).
    /// Returns (R, reflectors) where R is an upper triangle matrix of shape (rows, cols) and
    /// reflectors is something that can be accumulated to construct Q (with the provided method),
    /// where Q is a unitary matrix of shape (rows, rows) such that `Q.mat_mul(R) == t`.
    ///
    /// # Examples
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, 0.0)]).unwrap();
    /// let (r, reflectors) = matrix.householder_r();
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    pub fn householder_r(mut self) -> (Matrix<Complex64>, HouseholderReflectors<Complex64>) {
        let (rows, cols) = (self.rows, self.cols);
        let mut vectors = Vec::with_capacity(min(rows, cols));
        let mut w = vec![Complex64::ZERO; cols];
        let mut uc = Vec::with_capacity(rows);

        // SAFETY: The index is valid by the surrounding bounds checks or bounded iteration.
        unsafe {
            for k in 0..min(rows, cols) {
                let mut u: Vec<Complex64> = (k..rows)
                    .map(|i| self.get_unchecked((i, k)))
                    .copied()
                    .collect();
                let norm = u.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
                let x0 = u[0];
                let phase = if x0 == Complex64::ZERO {
                    Complex64::ONE
                } else {
                    x0 / x0.norm()
                };
                // Choosing alpha opposite x0's phase makes x0 - alpha add magnitudes,
                // avoiding cancellation when forming the reflector vector.
                let alpha = -phase * norm;
                u[0] -= alpha;
                let vnorm = u.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
                if approx_eq!(f64, vnorm, 0.0) {
                    vectors.push(Matrix::from_shape(0, 1));
                    continue;
                }
                u.iter_mut().for_each(|x| *x /= vnorm);

                if k + 1 < cols {
                    let mut trail = self.slice_mut(k..rows, (k + 1)..cols).unwrap();
                    reflect_left_c64(&mut trail, &u, &mut uc, &mut w);
                }
                self[(k, k)] = alpha;
                for i in k + 1..rows {
                    self[(i, k)] = Complex64::ZERO;
                }

                vectors.push(Matrix {
                    rows: rows - k,
                    cols: 1,
                    elements: u,
                });
            }
        }
        (self, HouseholderReflectors { vectors, rows })
    }
}

#[cfg(test)]
mod householder_tests {
    use float_cmp::approx_eq;
    use float_cmp::{ApproxEq, F64Margin, FloatMargin};
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::definitions::traits::TryIntoMatrix;
    use tensor_math::shape;
    use tensor_math::utilities::matrix::eye;

    fn assert_f64_qr(input: Matrix<f64>) {
        let (r, reflectors) = input.clone().householder_r();
        let q = reflectors.accumulate_q();
        let margin = F64Margin::default().epsilon(1e-10);
        let (q_from_householder, r_from_householder) = input.clone().householder();

        assert_eq!(q.shape(), shape![input.rows(), input.rows()]);
        assert_eq!(r.shape(), input.shape());
        assert_eq!(r, r_from_householder);
        assert!(q_from_householder.approx_eq(q.clone(), margin));
        assert!(
            q.clone()
                .mat_mul(r.clone())
                .unwrap()
                .approx_eq(input, margin)
        );
        assert!(
            q.clone()
                .transpose()
                .mat_mul(q.clone())
                .unwrap()
                .approx_eq(eye(q.rows()), margin)
        );
        for row in 0..r.rows() {
            for col in 0..row.min(r.cols()) {
                assert!(approx_eq!(f64, r[(row, col)], 0.0, epsilon = 1e-10));
            }
        }
    }

    fn assert_complex_qr(input: Matrix<Complex64>) {
        let (r, reflectors) = input.clone().householder_r();
        let q = reflectors.accumulate_q();
        let margin = F64Margin::default().epsilon(1e-10);
        let (q_from_householder, r_from_householder) = input.clone().householder();

        assert_eq!(q.shape(), shape![input.rows(), input.rows()]);
        assert_eq!(r.shape(), input.shape());
        assert_eq!(r, r_from_householder);
        assert!(q_from_householder.approx_eq(q.clone(), margin));
        assert!(
            q.clone()
                .mat_mul(r.clone())
                .unwrap()
                .approx_eq(input, margin)
        );
        assert!(
            q.clone()
                .conj_transpose()
                .mat_mul(q.clone())
                .unwrap()
                .approx_eq(eye(q.rows()), margin)
        );
        for row in 0..r.rows() {
            for col in 0..row.min(r.cols()) {
                assert!(r[(row, col)].abs() <= 1e-10);
            }
        }
    }

    #[test]
    fn test_householder() {
        let m1 = Matrix::new(3, 3, vec![4.0, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0, 0.0, 2.0]).unwrap();

        let (q1, r1) = m1.clone().householder();

        for i in 0..r1.shape()[0] {
            if i >= r1.shape()[1] - 1 {
                continue;
            }

            assert!(
                r1.slice(i + 1..r1.shape()[0], i..i + 1)
                    .unwrap()
                    .iter()
                    .all(|x| { x.abs() <= 1e-10 })
            );
        }
        assert!(
            q1.mat_mul(r1.clone())
                .unwrap()
                .approx_eq(m1.clone(), F64Margin::default().epsilon(1e-10))
        );

        let m2: Matrix<Complex64> = Tensor::<Complex64>::new(
            shape![3, 2],
            vec![
                Complex64 { re: 4.0, im: 1.0 },
                Complex64 { re: -5.0, im: -2.0 },
                Complex64 { re: 5.0, im: -4.0 },
                Complex64 { re: 5.0, im: 3.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 1.0, im: -1.0 },
            ],
        )
        .unwrap()
        .try_into_matrix()
        .unwrap();
        let (q2, r2) = m2.clone().householder();

        for i in 0..r2.shape()[0] {
            if i >= r2.shape()[1] - 1 {
                continue;
            }

            assert!(
                r2.slice(i + 1..r2.shape()[0], i..i + 1)
                    .unwrap()
                    .iter()
                    .all(|x| x.abs() <= 1e-10)
            );
        }
        assert!(
            q2.mat_mul(r2.clone())
                .unwrap()
                .approx_eq(m2, F64Margin::default().epsilon(1e-10))
        );

        let m3: Matrix<Complex64> = Tensor::<Complex64>::new(
            shape![2, 3],
            vec![
                Complex64 { re: -4.0, im: -1.0 },
                Complex64 { re: 5.0, im: -3.0 },
                Complex64 { re: 2.0, im: -4.0 },
                Complex64 { re: -5.0, im: 2.0 },
                Complex64 { re: 2.0, im: -1.0 },
                Complex64 { re: 4.0, im: -1.0 },
            ],
        )
        .unwrap()
        .try_into_matrix()
        .unwrap();
        let (q3, r3) = m3.clone().householder();

        for i in 0..(r3.shape()[0] - 1) {
            if i >= r3.shape()[1] - 1 {
                continue;
            }
            assert!(
                r3.slice(i + 1..r3.shape()[0], i..i + 1)
                    .unwrap()
                    .iter()
                    .all(|x| x.abs() <= 1e-10)
            );
        }
        assert!(
            q3.mat_mul(r3.clone())
                .unwrap()
                .approx_eq(m3, F64Margin::default().epsilon(1e-10))
        );
    }

    #[test]
    fn householder_of_zeros() {
        let m1 = Matrix::<f64>::zeros(3, 3);
        let m2 = Matrix::<Complex64>::zeros(3, 3);

        assert_eq!(m1.clone().householder(), (eye(3), m1));
        assert_eq!(m2.clone().householder(), (eye(3), m2));
    }

    #[test]
    fn householder_intermediate_zero_reflector() {
        let m1 = Matrix::new(
            4,
            3,
            vec![1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        let (q1, r1) = m1.clone().householder();

        for i in 0..r1.rows() {
            if i >= r1.cols() - 1 {
                continue;
            }
            assert!(
                r1.slice(i + 1..r1.rows(), i..i + 1)
                    .unwrap()
                    .iter()
                    .all(|x| { x.abs() <= 1e-10 })
            );
        }
        assert!(
            q1.mat_mul(r1.clone())
                .unwrap()
                .approx_eq(m1, F64Margin::default().epsilon(1e-10))
        );

        let m2 = Matrix::<Complex64>::new(
            4,
            3,
            vec![
                Complex64 { re: 1.0, im: 0.0 },
                Complex64 { re: 0.5, im: 1.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 2.0, im: 1.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 3.0, im: -2.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 3.0, im: -2.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 2.0, im: -10.0 },
            ],
        )
        .unwrap();
        let (q2, r2) = m2.clone().householder();

        for i in 0..r2.shape()[0] {
            if i >= r2.shape()[1] - 1 {
                continue;
            }
            assert!(
                r2.slice(i + 1..r2.shape()[0], i..i + 1)
                    .unwrap()
                    .iter()
                    .all(|x| x.abs() <= 1e-10)
            );
        }
        assert!(
            q2.mat_mul(r2.clone())
                .unwrap()
                .approx_eq(m2, F64Margin::default().epsilon(1e-10))
        );
    }

    #[test]
    fn householder_empty_matrices() {
        let m1 = Matrix::<f64>::zeros(0, 0);
        let (q1, r1) = m1.clone().householder();
        assert_eq!(q1, eye(0));
        assert_eq!(r1, m1);

        let m2 = Matrix::<f64>::zeros(3, 0);
        let (q2, r2) = m2.clone().householder();
        assert_eq!(q2, eye(3));
        assert_eq!(r2, m2);

        let m3 = Matrix::<f64>::zeros(0, 3);
        let (q3, r3) = m3.clone().householder();
        assert_eq!(q3, eye(0));
        assert_eq!(r3, m3);
    }

    #[test]
    fn householder_r_and_accumulated_q_cover_shapes_and_leading_zero_pivots() {
        assert_f64_qr(Matrix::new(1, 1, vec![-3.0]).unwrap());
        assert_f64_qr(Matrix::new(4, 1, vec![0.0, 2.0, -3.0, 4.0]).unwrap());
        assert_f64_qr(Matrix::new(2, 4, vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).unwrap());
        assert_f64_qr(Matrix::new(0, 4, vec![]).unwrap());
        assert_f64_qr(Matrix::new(4, 0, vec![]).unwrap());
        assert_f64_qr(Matrix::new(0, 0, vec![]).unwrap());
        assert_f64_qr(Matrix::new(0, 1, vec![]).unwrap());
        assert_f64_qr(Matrix::new(1, 0, vec![]).unwrap());

        let complex = |re, im| Complex64::new(re, im);
        assert_complex_qr(Matrix::new(1, 1, vec![complex(0.0, -3.0)]).unwrap());
        assert_complex_qr(
            Matrix::new(
                4,
                1,
                vec![
                    complex(0.0, 0.0),
                    complex(2.0, -1.0),
                    complex(-3.0, 2.0),
                    complex(4.0, 1.0),
                ],
            )
            .unwrap(),
        );
        assert_complex_qr(
            Matrix::new(
                2,
                4,
                vec![
                    complex(0.0, 0.0),
                    complex(1.0, 1.0),
                    complex(2.0, -1.0),
                    complex(3.0, 2.0),
                    complex(4.0, -2.0),
                    complex(5.0, 1.0),
                    complex(6.0, 3.0),
                    complex(7.0, -1.0),
                ],
            )
            .unwrap(),
        );
        assert_complex_qr(Matrix::new(0, 4, vec![]).unwrap());
        assert_complex_qr(Matrix::new(4, 0, vec![]).unwrap());
        assert_complex_qr(Matrix::new(0, 0, vec![]).unwrap());
        assert_complex_qr(Matrix::new(0, 1, vec![]).unwrap());
        assert_complex_qr(Matrix::new(1, 0, vec![]).unwrap());
    }

    #[test]
    fn householder_matches_householder_r_and_accumulates_noop_reflectors() {
        let real = Matrix::new(3, 2, vec![0.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let (q, r) = real.clone().householder();
        let (r_from_r, reflectors) = real.householder_r();
        assert_eq!(r, r_from_r);
        assert!(q.approx_eq(
            reflectors.accumulate_q(),
            F64Margin::default().epsilon(1e-10)
        ));

        let complex = Matrix::new(
            3,
            2,
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(2.0, -1.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(4.0, 2.0),
                Complex64::new(5.0, -3.0),
                Complex64::new(6.0, 1.0),
            ],
        )
        .unwrap();
        let (q, r) = complex.clone().householder();
        let (r_from_r, reflectors) = complex.householder_r();
        assert_eq!(r, r_from_r);
        assert!(q.approx_eq(
            reflectors.accumulate_q(),
            F64Margin::default().epsilon(1e-10)
        ));

        let noop_real = super::HouseholderReflectors::<f64> {
            vectors: vec![Matrix::from_shape(0, 1), Matrix::from_shape(0, 1)],
            rows: 2,
        };
        assert_eq!(noop_real.accumulate_q(), eye(2));
        let noop_complex = super::HouseholderReflectors::<Complex64> {
            vectors: vec![Matrix::from_shape(0, 1), Matrix::from_shape(0, 1)],
            rows: 2,
        };
        assert_eq!(noop_complex.accumulate_q(), eye(2));
    }

    #[test]
    fn complex_reflectors_apply_to_mutable_matrix_slices() {
        let complex = |re, im| Complex64::new(re, im);
        let (_, reflectors) = Matrix::new(
            3,
            3,
            vec![
                complex(1.0, 2.0),
                complex(-2.0, 1.0),
                complex(0.5, -1.0),
                complex(3.0, -1.0),
                complex(2.0, 2.0),
                complex(-1.0, 0.5),
                complex(0.0, 1.0),
                complex(4.0, -2.0),
                complex(1.0, 1.0),
            ],
        )
        .unwrap()
        .householder_r();
        let q = reflectors.accumulate_q();
        let b = Matrix::new(
            3,
            3,
            vec![
                complex(1.0, 0.0),
                complex(2.0, -1.0),
                complex(3.0, 2.0),
                complex(-1.0, 3.0),
                complex(0.5, 1.0),
                complex(4.0, -2.0),
                complex(2.0, 2.0),
                complex(-3.0, 1.0),
                complex(0.0, -1.0),
            ],
        )
        .unwrap();
        let margin = F64Margin::default().epsilon(1e-10);

        let mut right_parent = Matrix::new(5, 5, vec![complex(9.0, -2.0); 25]).unwrap();
        for ((row, col), value) in b.enumerated_iter() {
            right_parent[(row + 1, col + 1)] = *value;
        }
        let right_before = right_parent.clone();

        let right_target = right_parent.slice_mut(1..4, 1..4).unwrap();
        // SAFETY: The target is 3×3, matching the matrix used to construct these reflectors.
        unsafe { reflectors.apply_right_unchecked(right_target) };
        let expected_right = b.clone().mat_mul(q.clone()).unwrap();
        let actual_right = right_parent
            .slice(1..4, 1..4)
            .unwrap()
            .map_refs(|value| *value);
        assert!(actual_right.approx_eq(expected_right, margin));
        for ((row, col), value) in right_parent.enumerated_iter() {
            if !(1..4).contains(&row) || !(1..4).contains(&col) {
                assert_eq!(*value, right_before[(row, col)]);
            }
        }

        let mut left_parent = Matrix::new(5, 5, vec![complex(9.0, -2.0); 25]).unwrap();
        for ((row, col), value) in b.enumerated_iter() {
            left_parent[(row + 1, col + 1)] = *value;
        }
        let left_before = left_parent.clone();

        let left_target = left_parent.slice_mut(1..4, 1..4).unwrap();
        // SAFETY: The target is 3×3, matching the matrix used to construct these reflectors.
        unsafe { reflectors.apply_conj_transpose_left_unchecked(left_target) };
        let expected_left = q.conj_transpose().mat_mul(b).unwrap();
        let actual_left = left_parent
            .slice(1..4, 1..4)
            .unwrap()
            .map_refs(|value| *value);
        assert!(actual_left.approx_eq(expected_left, margin));
        for ((row, col), value) in left_parent.enumerated_iter() {
            if !(1..4).contains(&row) || !(1..4).contains(&col) {
                assert_eq!(*value, left_before[(row, col)]);
            }
        }
    }
}
