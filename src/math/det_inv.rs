//! Determinant and inverse of square matrices.
//!
//! - [`Matrix::det`] and [`Matrix::inv`] work for real and complex matrices.
//! - [`det_slow`] and [`inv_slow`] use cofactor expansion, which is much slower but works for any
//!   element type with the basic arithmetic operations, such as integers.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::{real, Scalar};
use crate::math::row_echelon::{ReducedRowEchelon, RowEchelon};
use num::{One, Zero};
use std::ops::{Add, Div, Mul, Neg, Sub};

/*
--------------------------------------------
* Determinant and inverse
--------------------------------------------
*/

/// Determinant and inverse.
impl<T: Scalar> Matrix<T> {
    /// Computes the determinant of the matrix.
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(matrix.det().unwrap(), -2.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(1, 1, vec![Complex64::new(2.0, 1.0)]).unwrap();
    /// assert_eq!(matrix.det().unwrap(), Complex64::new(2.0, 1.0));
    /// ```
    pub fn det(self) -> Result<T, TensorErrors> {
        let ord = self.square_order()?;
        if ord == 0 {
            return Ok(T::one());
        }
        let RowEchelon { form, sign, .. } = self.tracked_row_echelon();
        let mut res = T::one();

        for i in 0..ord {
            res *= form[(i, i)];
        }

        Ok(res * T::from_real(real::<T::Real>(sign)))
    }

    /// Computes the inverse of a matrix.
    /// This fails if the matrix is not square or if the determinant is 0.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let inverse = matrix.inv().unwrap();
    /// assert!((inverse[(0, 0)] + 2.0).abs() < 1e-12);
    /// assert!((inverse[(1, 0)] - 1.5).abs() < 1e-12);
    /// let singular = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    /// assert!(matches!(singular.inv(), Err(TensorErrors::DeterminantZero)));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(1, 1, vec![Complex64::new(2.0, 0.0)]).unwrap();
    /// assert_eq!(matrix.inv().unwrap()[(0, 0)], Complex64::new(0.5, 0.0));
    /// ```
    pub fn inv(self) -> Result<Matrix<T>, TensorErrors> {
        let ord = self.square_order()?;
        if ord == 0 {
            return Ok(self.clone());
        }

        // Pivots are judged against the size of `A` alone, not of `[A | I]`.
        let tolerance = self.rank_tolerance();
        let ReducedRowEchelon {
            form: a_i_rref,
            pivots,
        } =
            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe { self.concat_along_rows_unchecked(Matrix::identity(ord)) }
                .tracked_reduced_row_echelon_with_tolerance(tolerance);

        // A is invertible exactly when every column of A has a pivot, in which case the left half
        // has been reduced to I.
        if pivots.len() < ord || pivots.iter().any(|&(_, col)| col >= ord) {
            return Err(TensorErrors::DeterminantZero);
        }

        let right =
            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe { a_i_rref.slice_unchecked(0..ord, ord..2 * ord) };

        Ok(right.clone_into_matrix())
    }
}

/*
--------------------------------------------
* Generic determinant and inverse
--------------------------------------------
*/

/// Calculates the determinant for a matrix of values of type `T`.
/// This uses a slower method which is O(n!) for an n x n matrix but may be
/// useful for matrices of types that aren't [`Scalar`]s (e.g. integers).
/// This fails if the matrix is not square.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::det_inv::det_slow;
///
/// let matrix = Matrix::new(2, 2, vec![1_i32, 2, 3, 4]).unwrap();
/// assert_eq!(det_slow(&matrix).unwrap(), -2);
/// ```
pub fn det_slow<T: Add<Output = T> + Mul<Output = T> + Sub<Output = T> + Clone + Zero + One>(
    m: &Matrix<T>,
) -> Result<T, TensorErrors> {
    let ord = m.square_order()?;

    if ord == 0 {
        return Ok(T::one());
    }

    if ord == 2 {
        return Ok(
            m[&[0, 0]].clone() * m[&[1, 1]].clone() - m[&[0, 1]].clone() * m[&[1, 0]].clone()
        );
    }

    if ord == 1 {
        return Ok(m[&[0, 0]].clone());
    }

    let mut determinant = T::zero();

    for i in 0..ord {
        let is_minus = i % 2 != 0;

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            if i == 0 {
                let slice = m.slice_unchecked(1..ord, 1..ord).clone_into_matrix();
                determinant = determinant + m[&[0, i]].clone() * det_slow(&slice)?;

                continue;
            }
        }

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            if i == ord - 1 {
                let slice = m.slice_unchecked(1..ord, 0..(ord - 1)).clone_into_matrix();

                if is_minus {
                    determinant = determinant - m[&[0, i]].clone() * det_slow(&slice)?;
                } else {
                    determinant = determinant + m[&[0, i]].clone() * det_slow(&slice)?;
                }

                continue;
            }
        }

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            let slice = m
                .slice_unchecked(1..ord, 0..i)
                .clone_into_matrix()
                .concat_along_rows_unchecked(
                    m.slice_unchecked(1..ord, i + 1..ord).clone_into_matrix(),
                );

            if is_minus {
                determinant = determinant - m[&[0, i]].clone() * det_slow(&slice)?
            } else {
                determinant = determinant + m[&[0, i]].clone() * det_slow(&slice)?
            }
        }
    }

    Ok(determinant)
}

/// Calculates the inverse for a matrix of values of type `T`.
/// This uses a slower implementation for det and is slower itself than using
/// REF/RREF, but note that this can be used on matrices that don't have REF/RREF
/// implemented for them.
/// This fails if the matrix is not square or has determinant 0.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::det_inv::inv_slow;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let inverse = inv_slow(&matrix).unwrap();
/// assert_eq!(inverse[(0, 0)], -2.0);
/// ```
pub fn inv_slow<T>(m: &Matrix<T>) -> Result<Matrix<T>, TensorErrors>
where
    T: Add<Output = T>
        + Mul<Output = T>
        + Sub<Output = T>
        + Div<Output = T>
        + Neg<Output = T>
        + Clone
        + Zero
        + One
        + PartialEq,
{
    let ord = m.square_order()?;

    if ord == 0 {
        return Ok(m.clone());
    }

    let mut res = Matrix::<T>::zeros(m.rows, m.cols);
    let d = det_slow(m)?;

    if d == T::zero() {
        return Err(TensorErrors::DeterminantZero);
    }

    // Construct adjoint matrix

    // i is for which row we are on
    for i in 0..ord {
        // j is for which column we are on
        for j in 0..ord {
            let is_minus = (i + j) % 2 != 0;

            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe {
                let slice = match (i, j) {
                    (0, 0) => m.slice_unchecked(1..ord, 1..ord).clone_into_matrix(),
                    _ if (i, j) == (ord - 1, ord - 1) => {
                        m.slice_unchecked(0..i, 0..j).clone_into_matrix()
                    }
                    _ if (i, j) == (0, ord - 1) => {
                        m.slice_unchecked(1..ord, 0..j).clone_into_matrix()
                    }
                    _ if (i, j) == (ord - 1, 0) => {
                        m.slice_unchecked(0..i, 1..ord).clone_into_matrix()
                    }
                    _ if i == 0 => m
                        .slice_unchecked(1..ord, 0..j)
                        .clone_into_matrix()
                        .concat_along_rows_unchecked(
                            m.slice_unchecked(1..ord, j + 1..ord).clone_into_matrix(),
                        ),
                    _ if i == ord - 1 => m
                        .slice_unchecked(0..i, 0..j)
                        .clone_into_matrix()
                        .concat_along_rows_unchecked(
                            m.slice_unchecked(0..i, j + 1..ord).clone_into_matrix(),
                        ),
                    _ if j == 0 => m
                        .slice_unchecked(0..i, 1..ord)
                        .clone_into_matrix()
                        .concat_along_cols_unchecked(
                            m.slice_unchecked((i + 1)..ord, 1..ord).clone_into_matrix(),
                        ),
                    _ if j == ord - 1 => m
                        .slice_unchecked(0..i, 0..j)
                        .clone_into_matrix()
                        .concat_along_cols_unchecked(
                            m.slice_unchecked((i + 1)..ord, 0..j).clone_into_matrix(),
                        ),
                    _ => {
                        let slice_top = m
                            .slice_unchecked(0..i, 0..j)
                            .clone_into_matrix()
                            .concat_along_rows_unchecked(
                                m.slice_unchecked(0..i, (j + 1)..ord).clone_into_matrix(),
                            );
                        let slice_bottom = m
                            .slice_unchecked((i + 1)..ord, 0..j)
                            .clone_into_matrix()
                            .concat_along_rows_unchecked(
                                m.slice_unchecked((i + 1)..ord, (j + 1)..ord)
                                    .clone_into_matrix(),
                            );

                        slice_top.concat_along_cols_unchecked(slice_bottom)
                    }
                };

                res[&[j, i]] = if is_minus {
                    -det_slow(&slice)?
                } else {
                    det_slow(&slice)?
                };
            }
        }
    }

    Ok(res / d)
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod det_inv_tests {
    use num::complex::Complex64;
    use num::FromPrimitive;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::traits::IntoMatrix;
    use tensor_math::math::det_inv::{det_slow, inv_slow};

    #[test]
    fn invalid_inversion_square_matrix_only() {
        let m1 = Matrix::<f64>::new(3, 2, (0..6).map(f64::from).collect()).unwrap();

        let err = inv_slow(&m1).unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));

        let err = m1.clone().inv().unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));

        let m2 = Matrix::new(
            3,
            2,
            (0..6)
                .map(Complex64::from_i32)
                .map(|x| x.unwrap())
                .collect(),
        )
        .unwrap();
        let err = m2.clone().inv().unwrap_err();

        assert!(matches!(err, TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn determinant() {
        let m1 = Matrix::<i32>::new(3, 3, vec![5, -2, 1, 8, 9, -5, 1, 0, 2]).unwrap();
        let m2 = vec![1].into_matrix();
        let m3 = Matrix::<f64>::zeros(10, 10);

        assert_eq!(det_slow(&m2).unwrap(), 1);
        assert_eq!(det_slow(&m1).unwrap(), 123);
        assert_eq!(det_slow(&m3).unwrap(), 0.0);
        assert!((m1.clone().map(|x| x as f64).det().unwrap()).approx_eq(&123.0, Tol::default()));
        assert_eq!(m3.clone().det().unwrap(), 0.0);
        assert_eq!(m3.into_complex().det().unwrap(), 0.0.into());
    }

    #[test]
    fn invalid_det_square_matrix_only() {
        let m1 = Matrix::<f64>::new(3, 2, (0..6).map(f64::from).collect()).unwrap();

        let err = det_slow(&m1).unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));

        let err = m1.clone().det().unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));

        let m2 = Matrix::new(
            3,
            2,
            (0..6)
                .map(Complex64::from_i32)
                .map(|x| x.unwrap())
                .collect(),
        )
        .unwrap();

        let err = m2.clone().det().unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn inverse() {
        let m1 = Matrix::<f64>::new(3, 3, vec![3.0, 4.0, 5.0, 2.0, -1.0, 4.0, 3.0, -5.0, -10.0])
            .unwrap();
        let inverse = inv_slow(&m1).unwrap();
        let fast_inverse = m1.clone().inv().unwrap();
        let ans = Matrix::<f64>::new(
            3,
            3,
            vec![
                10.0 / 61.0,
                5.0 / 61.0,
                7.0 / 61.0,
                32.0 / 183.0,
                -15.0 / 61.0,
                -2.0 / 183.0,
                -7.0 / 183.0,
                9.0 / 61.0,
                -11.0 / 183.0,
            ],
        )
        .unwrap();

        assert!(inverse
            .clone()
            .approx_eq(&ans.clone(), Tol::absolute(1e-15)));
        assert!(fast_inverse.approx_eq(&ans, Tol::absolute(1e-15)));
        assert!(m1
            .mat_mul(&inverse)
            .unwrap()
            .enumerated_iter()
            .all(|(i, x)| { (*x).approx_eq(&Matrix::eye(3)[i], Tol::absolute(1e-15)) }));

        let m2 = Matrix::new(
            2,
            2,
            vec![
                Complex64 { re: 1.0, im: 1.0 },
                Complex64 { re: 1.0, im: 0.0 },
                Complex64 { re: -1.0, im: 1.0 },
                Complex64 { re: 0.0, im: -1.0 },
            ],
        )
        .unwrap();

        let slow_res = inv_slow(&m2).unwrap();
        let fast_res = m2.clone().inv().unwrap();
        let ans = Matrix::new(
            2,
            2,
            vec![
                Complex64 {
                    re: 0.25,
                    im: -0.25,
                },
                Complex64 {
                    re: -0.25,
                    im: -0.25,
                },
                Complex64 { re: 0.5, im: 0.0 },
                Complex64 { re: 0.0, im: 0.5 },
            ],
        )
        .unwrap();

        assert!(slow_res
            .clone()
            .approx_eq(&ans.clone(), Tol::absolute(1e-15)));
        assert!(fast_res.approx_eq(&ans, Tol::absolute(1e-15)));
        assert!(m2
            .mat_mul(&slow_res)
            .unwrap()
            .enumerated_iter()
            .all(|(i, x)| {
                x.re.approx_eq(&Matrix::eye(3)[i], Tol::absolute(1e-15));
                x.im.approx_eq(&0.0, Tol::absolute(1e-15))
            }));
    }

    #[test]
    fn inverse_det_0() {
        let m1 = Matrix::<f64>::new(3, 3, vec![0.0; 9]).unwrap();
        let m2 = Matrix::new(
            2,
            2,
            vec![
                Complex64 { re: 1.0, im: 1.0 },
                Complex64 { re: 1.0, im: 0.0 },
                Complex64 { re: 1.0, im: 1.0 },
                Complex64 { re: 1.0, im: 0.0 },
            ],
        )
        .unwrap();

        let err = inv_slow(&m1).unwrap_err();
        assert!(matches!(err, TensorErrors::DeterminantZero));

        let err = m1.clone().inv().unwrap_err();
        assert!(matches!(err, TensorErrors::DeterminantZero));

        let err = m2.clone().inv().unwrap_err();
        assert!(matches!(err, TensorErrors::DeterminantZero));
    }

    #[test]
    fn empty_matrix_det_inv() {
        let m_f64 = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        let m_complex = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();

        // f64 tests
        assert_eq!(m_f64.clone().det().unwrap(), 1.0);
        assert_eq!(det_slow(&m_f64).unwrap(), 1.0);
        assert_eq!(m_f64.clone().inv().unwrap().rows(), 0);
        assert_eq!(inv_slow(&m_f64).unwrap().rows(), 0);

        // Complex64 tests
        assert_eq!(m_complex.clone().det().unwrap(), Complex64::new(1.0, 0.0));
        assert_eq!(m_complex.clone().inv().unwrap().rows(), 0);
        assert_eq!(inv_slow(&m_complex).unwrap().rows(), 0);
    }

    #[test]
    fn det_and_inv_f32_and_complex32() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let m =
            Matrix::<f32>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        assert!(m
            .clone()
            .det()
            .unwrap()
            .approx_eq(&det_slow(&m).unwrap(), tol));
        assert!(m
            .clone()
            .inv()
            .unwrap()
            .mat_mul(&m)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));

        let c = Complex32::new;
        let mc = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, 0.0), c(0.0, -1.0), c(3.0, 2.0)],
        )
        .unwrap();
        // det = (1 + i)(3 + 2i) - 2(-i) = 1 + 7i
        assert!(mc.clone().det().unwrap().approx_eq(&c(1.0, 7.0), tol));
        assert!(mc
            .clone()
            .inv()
            .unwrap()
            .mat_mul(&mc)
            .unwrap()
            .approx_eq(&Matrix::identity(2), tol));
    }

    #[test]
    fn inv_and_det_do_not_depend_on_scale() {
        let m =
            Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        for scale in [1e-30, 1e-12, 1e12, 1e30] {
            let scaled = m.clone() * scale;
            assert!(scaled
                .clone()
                .inv()
                .unwrap()
                .mat_mul(&scaled)
                .unwrap()
                .approx_eq(&Matrix::identity(3), Tol::absolute(1e-12)));
            assert!(scaled
                .det()
                .unwrap()
                .approx_eq(&(70.0 * scale.powi(3)), Tol::eps(64.0)));
        }

        let singular = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        for scale in [1e-30, 1e30] {
            assert_eq!(
                (singular.clone() * scale).inv(),
                Err(TensorErrors::DeterminantZero)
            );
        }
    }
}
