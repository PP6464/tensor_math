use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;
use crate::math::reflectors::{
    conj_scratch_capacity, householder_vector, reflect_left, HouseholderReflectors,
};
use std::cmp::min;

/*
--------------------------------------------
* Householder results
--------------------------------------------
*/

/// The QR decomposition `A = QR` given by [`Matrix::householder`].
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::householder::Qr;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let Qr { q, r } = matrix.householder();
/// assert_eq!((q.rows(), r.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Qr<T> {
    /// The unitary factor, of shape (rows, rows).
    pub q: Matrix<T>,
    /// The upper triangular factor, of the same shape as `A`.
    pub r: Matrix<T>,
}

/// The QR decomposition `A = QR` given by [`Matrix::householder_r`], with `Q` kept as the
/// Householder reflectors that it is the product of. `Q` can be formed with
/// [`HouseholderReflectors::accumulate`] when it is needed.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::householder::QrRaw;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let QrRaw { r, reflectors } = matrix.householder_r();
/// assert_eq!((r.rows(), reflectors.accumulate().cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct QrRaw<T> {
    /// The upper triangular factor, of the same shape as `A`.
    pub r: Matrix<T>,
    /// The reflectors that `Q` is the product of.
    pub reflectors: HouseholderReflectors<T>,
}

/*
--------------------------------------------
* Householder methods
--------------------------------------------
*/

impl<T: Scalar> Matrix<T> {
    /// Computes the QR decomposition of this matrix `A` (of shape (rows, cols)) with Householder
    /// reflections. Returns a [`Qr`] with a unitary matrix `q` of shape (rows, rows) and an upper
    /// triangular matrix `r` of shape (rows, cols) such that `q.mat_mul(r) == A`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::Qr;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let Qr { q, r } = matrix.householder();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::Qr;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(1.0, 1.0), Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, -1.0),
    /// ]).unwrap();
    /// let Qr { q, r } = matrix.householder();
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    pub fn householder(self) -> Qr<T> {
        let QrRaw { r, reflectors } = self.householder_r();
        Qr {
            q: reflectors.accumulate(),
            r,
        }
    }

    /// Computes the QR decomposition of this matrix `A` (of shape (rows, cols)) with Householder
    /// reflections, without forming `Q`. Returns a [`QrRaw`] with an upper triangular matrix `r`
    /// of shape (rows, cols) and the `reflectors` that `Q` is the product of. `Q` is a unitary
    /// matrix of shape (rows, rows), formed with [`HouseholderReflectors::accumulate`], such that
    /// `Q.mat_mul(r) == A`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::QrRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let QrRaw { r, reflectors } = matrix.householder_r();
    /// assert_eq!((reflectors.accumulate().rows(), reflectors.accumulate().cols()), (2, 2));
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::householder::QrRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, 0.0)]).unwrap();
    /// let QrRaw { r, reflectors } = matrix.householder_r();
    /// assert_eq!((r.rows(), r.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate().rows(), reflectors.accumulate().cols()), (2, 2));
    /// ```
    pub fn householder_r(mut self) -> QrRaw<T> {
        let (rows, cols) = (self.rows, self.cols);
        let mut reflectors = HouseholderReflectors::new(rows, 0, min(rows, cols));
        let mut w = vec![T::zero(); cols];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(rows));

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            for k in 0..min(cols, rows) {
                let mut u = (k..rows)
                    .map(|x| self.get_unchecked((x, k)))
                    .copied()
                    .collect::<Vec<_>>();
                let Some(alpha) = householder_vector(&mut u) else {
                    reflectors.push_noop(); // the column is already 0
                    continue;
                };

                if k + 1 < cols {
                    let mut trail = self.slice_unchecked_mut(k..rows, k + 1..cols);
                    reflect_left(&mut trail, &u, &mut uc, &mut w);
                }

                // Directly set column k to the Householder vector, with alpha at the top and zeros below
                *self.get_unchecked_mut((k, k)) = alpha;
                for i in k + 1..rows {
                    *self.get_unchecked_mut((i, k)) = T::zero();
                }

                reflectors.push(u);
            }
        }

        QrRaw {
            r: self,
            reflectors,
        }
    }
}

#[cfg(test)]
mod householder_tests {
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::definitions::traits::TryIntoMatrix;
    use tensor_math::math::householder::{Qr, QrRaw};
    use tensor_math::shape;

    fn assert_f64_qr(input: Matrix<f64>) {
        let QrRaw { r, reflectors } = input.clone().householder_r();
        let q = reflectors.accumulate();
        let margin = Tol::absolute(1e-10);
        let Qr {
            q: q_from_householder,
            r: r_from_householder,
        } = input.clone().householder();

        assert_eq!(q.shape(), shape![input.rows(), input.rows()]);
        assert_eq!(r.shape(), input.shape());
        assert_eq!(r, r_from_householder);
        assert!(q_from_householder.approx_eq(&q.clone(), margin));
        assert!(q
            .clone()
            .mat_mul(r.clone())
            .unwrap()
            .approx_eq(&input, margin));
        assert!(q
            .clone()
            .transpose()
            .mat_mul(q.clone())
            .unwrap()
            .approx_eq(&Matrix::eye(q.rows()), margin));
        for row in 0..r.rows() {
            for col in 0..row.min(r.cols()) {
                assert!((r[(row, col)]).approx_eq(&0.0, Tol::absolute(1e-10)));
            }
        }
    }

    fn assert_complex_qr(input: Matrix<Complex64>) {
        let QrRaw { r, reflectors } = input.clone().householder_r();
        let q = reflectors.accumulate();
        let margin = Tol::absolute(1e-10);
        let Qr {
            q: q_from_householder,
            r: r_from_householder,
        } = input.clone().householder();

        assert_eq!(q.shape(), shape![input.rows(), input.rows()]);
        assert_eq!(r.shape(), input.shape());
        assert_eq!(r, r_from_householder);
        assert!(q_from_householder.approx_eq(&q.clone(), margin));
        assert!(q
            .clone()
            .mat_mul(r.clone())
            .unwrap()
            .approx_eq(&input, margin));
        assert!(q
            .clone()
            .conj_transpose()
            .mat_mul(q.clone())
            .unwrap()
            .approx_eq(&Matrix::eye(q.rows()), margin));
        for row in 0..r.rows() {
            for col in 0..row.min(r.cols()) {
                assert!(r[(row, col)].abs() <= 1e-10);
            }
        }
    }

    #[test]
    fn test_householder() {
        let m1 = Matrix::new(3, 3, vec![4.0, 1.0, 1.0, 1.0, 3.0, 0.0, 1.0, 0.0, 2.0]).unwrap();

        let Qr { q: q1, r: r1 } = m1.clone().householder();

        for i in 0..r1.shape()[0] {
            if i >= r1.shape()[1] - 1 {
                continue;
            }

            assert!(r1
                .slice(i + 1..r1.shape()[0], i..i + 1)
                .unwrap()
                .iter()
                .all(|x| { x.abs() <= 1e-10 }));
        }
        assert!(q1
            .mat_mul(r1.clone())
            .unwrap()
            .approx_eq(&m1.clone(), Tol::absolute(1e-10)));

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
        let Qr { q: q2, r: r2 } = m2.clone().householder();

        for i in 0..r2.shape()[0] {
            if i >= r2.shape()[1] - 1 {
                continue;
            }

            assert!(r2
                .slice(i + 1..r2.shape()[0], i..i + 1)
                .unwrap()
                .iter()
                .all(|x| x.abs() <= 1e-10));
        }
        assert!(q2
            .mat_mul(r2.clone())
            .unwrap()
            .approx_eq(&m2, Tol::absolute(1e-10)));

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
        let Qr { q: q3, r: r3 } = m3.clone().householder();

        for i in 0..(r3.shape()[0] - 1) {
            if i >= r3.shape()[1] - 1 {
                continue;
            }
            assert!(r3
                .slice(i + 1..r3.shape()[0], i..i + 1)
                .unwrap()
                .iter()
                .all(|x| x.abs() <= 1e-10));
        }
        assert!(q3
            .mat_mul(r3.clone())
            .unwrap()
            .approx_eq(&m3, Tol::absolute(1e-10)));
    }

    #[test]
    fn householder_of_zeros() {
        let m1 = Matrix::<f64>::zeros(3, 3);
        let m2 = Matrix::<Complex64>::zeros(3, 3);

        assert_eq!(
            m1.clone().householder(),
            Qr {
                q: Matrix::eye(3),
                r: m1
            }
        );
        assert_eq!(
            m2.clone().householder(),
            Qr {
                q: Matrix::eye(3),
                r: m2
            }
        );
    }

    #[test]
    fn householder_intermediate_zero_reflector() {
        let m1 = Matrix::new(
            4,
            3,
            vec![1.0, 2.0, 3.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        )
        .unwrap();
        let Qr { q: q1, r: r1 } = m1.clone().householder();

        for i in 0..r1.rows() {
            if i >= r1.cols() - 1 {
                continue;
            }
            assert!(r1
                .slice(i + 1..r1.rows(), i..i + 1)
                .unwrap()
                .iter()
                .all(|x| { x.abs() <= 1e-10 }));
        }
        assert!(q1
            .mat_mul(r1.clone())
            .unwrap()
            .approx_eq(&m1, Tol::absolute(1e-10)));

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
        let Qr { q: q2, r: r2 } = m2.clone().householder();

        for i in 0..r2.shape()[0] {
            if i >= r2.shape()[1] - 1 {
                continue;
            }
            assert!(r2
                .slice(i + 1..r2.shape()[0], i..i + 1)
                .unwrap()
                .iter()
                .all(|x| x.abs() <= 1e-10));
        }
        assert!(q2
            .mat_mul(r2.clone())
            .unwrap()
            .approx_eq(&m2, Tol::absolute(1e-10)));
    }

    #[test]
    fn householder_empty_matrices() {
        let m1 = Matrix::<f64>::zeros(0, 0);
        let Qr { q: q1, r: r1 } = m1.clone().householder();
        assert_eq!(q1, Matrix::eye(0));
        assert_eq!(r1, m1);

        let m2 = Matrix::<f64>::zeros(3, 0);
        let Qr { q: q2, r: r2 } = m2.clone().householder();
        assert_eq!(q2, Matrix::eye(3));
        assert_eq!(r2, m2);

        let m3 = Matrix::<f64>::zeros(0, 3);
        let Qr { q: q3, r: r3 } = m3.clone().householder();
        assert_eq!(q3, Matrix::eye(0));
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
        let Qr { q, r } = real.clone().householder();
        let QrRaw {
            r: r_from_r,
            reflectors,
        } = real.householder_r();
        assert_eq!(r, r_from_r);
        assert!(q.approx_eq(&reflectors.accumulate(), Tol::absolute(1e-10)));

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
        let Qr { q, r } = complex.clone().householder();
        let QrRaw {
            r: r_from_r,
            reflectors,
        } = complex.householder_r();
        assert_eq!(r, r_from_r);
        assert!(q.approx_eq(&reflectors.accumulate(), Tol::absolute(1e-10)));
    }

    #[test]
    fn complex_reflectors_apply_to_mutable_matrix_slices() {
        let complex = |re, im| Complex64::new(re, im);
        let QrRaw { reflectors, .. } = Matrix::new(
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
        let q = reflectors.accumulate();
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
        let margin = Tol::absolute(1e-10);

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
        assert!(actual_right.approx_eq(&expected_right, margin));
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
        assert!(actual_left.approx_eq(&expected_left, margin));
        for ((row, col), value) in left_parent.enumerated_iter() {
            if !(1..4).contains(&row) || !(1..4).contains(&col) {
                assert_eq!(*value, left_before[(row, col)]);
            }
        }
    }

    #[test]
    fn f32_and_complex32_householder_reconstructs() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let a = Matrix::<f32>::new(3, 2, vec![1.0, 2.0, -3.0, 4.0, 5.0, -6.0]).unwrap();
        let Qr { q, r } = a.clone().householder();
        assert!(q.clone().mat_mul(r.clone()).unwrap().approx_eq(&a, tol));
        assert!(q
            .clone()
            .transpose()
            .mat_mul(q)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));
        assert!(r[(1, 0)].approx_eq(&0.0, tol) && r[(2, 0)].approx_eq(&0.0, tol));
        assert!(r[(2, 1)].approx_eq(&0.0, tol));

        let c = Complex32::new;
        let ac = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, -1.0), c(0.0, 3.0), c(-1.0, 0.5)],
        )
        .unwrap();
        let Qr { q, r } = ac.clone().householder();
        assert!(q.clone().mat_mul(r.clone()).unwrap().approx_eq(&ac, tol));
        assert!(q
            .clone()
            .conj_transpose()
            .mat_mul(q)
            .unwrap()
            .approx_eq(&Matrix::identity(2), tol));
        assert!(r[(1, 0)].approx_eq(&Complex32::ZERO, tol));
    }

    #[test]
    fn householder_does_not_depend_on_scale() {
        let a = Matrix::<f64>::new(3, 2, vec![1.0, 2.0, -3.0, 4.0, 5.0, -6.0]).unwrap();
        for scale in [1e-30, 1e30] {
            let scaled = a.clone() * scale;
            let Qr { q, r } = scaled.clone().householder();
            assert!(q
                .clone()
                .mat_mul(r.clone())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-12 * scale)));
            assert!(q
                .clone()
                .transpose()
                .mat_mul(q)
                .unwrap()
                .approx_eq(&Matrix::identity(3), Tol::absolute(1e-12)));
            assert_eq!((r[(1, 0)], r[(2, 0)], r[(2, 1)]), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn householder_handles_values_whose_squares_overflow_or_underflow() {
        let a = Matrix::<f64>::new(3, 2, vec![1.0, 2.0, -3.0, 4.0, 5.0, -6.0]).unwrap();
        for scale in [1e-200, 1e200] {
            let scaled = a.clone() * scale;
            let Qr { q, r } = scaled.clone().householder();
            assert!(q
                .clone()
                .mat_mul(r.clone())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-12 * scale)));
            assert_eq!((r[(1, 0)], r[(2, 0)], r[(2, 1)]), (0.0, 0.0, 0.0));
        }

        let a = Matrix::<f32>::new(3, 2, vec![1.0, 2.0, -3.0, 4.0, 5.0, -6.0]).unwrap();
        for scale in [1e-25, 1e25] {
            let scaled = a.clone() * scale;
            let Qr { q, r } = scaled.clone().householder();
            assert!(q
                .clone()
                .mat_mul(r.clone())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-5 * scale)));
            assert!(q
                .clone()
                .transpose()
                .mat_mul(q)
                .unwrap()
                .approx_eq(&Matrix::identity(3), Tol::absolute(1e-5)));
            assert_eq!((r[(1, 0)], r[(2, 0)], r[(2, 1)]), (0.0, 0.0, 0.0));
        }
    }
}
