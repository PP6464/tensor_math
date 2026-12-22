//! LU decomposition with partial pivoting, `P A = L U`, with [`Matrix::lu_decomp`]. It returns an
//! [`Lu`] with the permutation matrix `p`, the unit lower triangular `l` and the upper triangular
//! `u`.

use crate::definitions::traits::Scalar;
use num::traits::float::TotalOrder;

use crate::definitions::{errors::TensorErrors, matrix::Matrix};

/*
--------------------------------------------
* LU decomposition
--------------------------------------------
*/

/// The LU decomposition `PA = LU` with partial pivoting given by [`Matrix::lu_decomp`].
///
/// Note the convention: `P` is applied to `A`, so `A = PᵀLU` (whereas, for example, SciPy's `lu`
/// returns the transposed permutation, with `A = PLU`).
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::lu_decomp::Lu;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let Lu { p, l, u } = matrix.clone().lu_decomp().unwrap();
/// assert_eq!(p.mat_mul(&matrix).unwrap(), l.mat_mul(&u).unwrap());
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Lu<T> {
    /// The permutation matrix recording the row swaps, such that `PA = LU`.
    pub p: Matrix<T>,
    /// The unit lower triangular factor.
    pub l: Matrix<T>,
    /// The upper triangular factor.
    pub u: Matrix<T>,
}

/// LU decomposition with partial pivoting.
impl<T: Scalar> Matrix<T> {
    /// Returns the [`Lu`] decomposition of a matrix `A`, where `l` is a unit lower
    /// triangular matrix and `u` is an upper triangular matrix
    /// such that `LU = PA`. Note that `p` is a permutation matrix used
    /// to keep track of row swaps during the decomposition. In fact,
    /// we also have `A = P^T LU`, where `P^T` is the transpose of `P`.
    ///
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::errors::TensorErrors;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::lu_decomp::Lu;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let Lu { p, l, u } = matrix.lu_decomp().unwrap();
    /// assert_eq!((p.rows(), l.rows(), u.rows()), (2, 2, 2));
    /// assert_eq!((p.cols(), l.cols(), u.cols()), (2, 2, 2));
    ///
    /// let rectangular = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
    /// assert!(matches!(
    ///     rectangular.lu_decomp(),
    ///     Err(TensorErrors::NonSquareMatrix)
    /// ));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::errors::TensorErrors;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::lu_decomp::Lu;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)]).unwrap();
    /// let Lu { p, l, u } = matrix.lu_decomp().unwrap();
    /// assert_eq!((p.rows(), l.rows(), u.rows()), (2, 2, 2));
    /// assert_eq!((p.cols(), l.cols(), u.cols()), (2, 2, 2));
    ///
    /// let rectangular = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
    /// assert!(matches!(
    ///     rectangular.lu_decomp(),
    ///     Err(TensorErrors::NonSquareMatrix)
    /// ));
    /// ```
    pub fn lu_decomp(mut self) -> Result<Lu<T>, TensorErrors> {
        let ord = self.square_order()?;

        let mut k = 0;
        let mut p = Self::identity(ord);
        let mut l = Self::identity(ord);

        while k < ord {
            // Search for the best pivot

            // SAFETY: We are slicing within the bounds of the matrix, as `k` < ord.
            let (off, value) = unsafe { self.slice_unchecked(k..ord, k..k + 1) }
                .iter()
                .copied()
                .enumerate()
                .max_by(|(_, x), (_, y)| x.abs().total_cmp(&y.abs()))
                .unwrap();

            let pivot = k + off;

            // Skip the column if it is already eliminated, i.e. its largest entry is exactly 0.
            // As in LAPACK's `getrf`, a small but nonzero pivot is used: since it is the largest
            // entry in its column, every multiplier still has magnitude at most 1, so the
            // elimination remains stable.
            if value == T::zero() {
                k += 1;
                continue;
            }

            // Swap rows in the matrix and the permutation matrix
            if pivot != k {
                // SAFETY: We have already checked that `pivot` and `k` are distinct valid row indices.
                unsafe {
                    self.swap_rows_unchecked(k, pivot);
                    p.swap_rows_unchecked(k, pivot);
                }

                // Update only the finished part of L
                for j in 0..k {
                    let temp = l[(k, j)];
                    l[(k, j)] = l[(pivot, j)];
                    l[(pivot, j)] = temp;
                }
            }

            // Eliminate entries below the pivot
            // SAFETY: We are slicing within the bounds of the matrix, as `k` < ord.
            let vec1: Vec<T> = unsafe { self.slice_unchecked(k + 1..ord, k..k + 1) }
                .iter()
                .map(|&x| x / value)
                .collect();
            // SAFETY: We are slicing within the bounds of the matrix, as `k` < ord.
            let vec2: Vec<T> = unsafe { self.slice_unchecked(k..k + 1, k + 1..ord) }
                .iter()
                .copied()
                .collect();

            // SAFETY: `vec1` and `vec2` are multiplicatively compatible and (k+1..ord) within bounds for rows and cols.
            unsafe {
                self.slice_unchecked_mut(k + 1..ord, k + 1..ord)
                    .rank1_update_unchecked_mt(-T::one(), &vec1, &vec2, T::one());
            }

            // Update L with the multipliers
            for (i, &val) in vec1.iter().enumerate() {
                l[(k + 1 + i, k)] = val;
                self[(k + 1 + i, k)] = T::zero();
            }

            k += 1;
        }

        Ok(Lu { p, l, u: self })
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod lu_decomp_tests {
    use num::complex::Complex64;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};

    use crate::definitions::{errors::TensorErrors, matrix::Matrix};
    use crate::math::lu_decomp::Lu;

    fn assert_f64_decomposition(matrix: Matrix<f64>) {
        let Lu { p, l, u } = matrix.clone().lu_decomp().unwrap();
        let pa = p.mat_mul(&matrix).unwrap();
        let lu = l.mat_mul(&u).unwrap();
        assert!(
            pa.clone().approx_eq(&lu.clone(), Tol::absolute(1e-10)),
            "A = {matrix:?}; P*A = {pa:?}, L*U = {lu:?}"
        );
        for row in 0..l.rows() {
            for col in 0..l.cols() {
                if col > row {
                    assert!((l[(row, col)]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
                if row > col {
                    assert!((u[(row, col)]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
    }

    fn assert_complex_decomposition(matrix: Matrix<Complex64>) {
        let Lu { p, l, u } = matrix.clone().lu_decomp().unwrap();
        let pa = p.mat_mul(&matrix).unwrap();
        let lu = l.mat_mul(&u).unwrap();
        assert!(
            pa.clone().approx_eq(&lu.clone(), Tol::absolute(1e-10)),
            "A = {matrix:?}; P*A = {pa:?}, L*U = {lu:?}"
        );
        for row in 0..l.rows() {
            for col in 0..l.cols() {
                if col > row {
                    let value = l[(row, col)];
                    assert!(value.re.approx_eq(&0.0, Tol::absolute(1e-10)));
                    assert!(value.im.approx_eq(&0.0, Tol::absolute(1e-10)));
                }
                if row > col {
                    let value = u[(row, col)];
                    assert!(value.re.approx_eq(&0.0, Tol::absolute(1e-10)));
                    assert!(value.im.approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
    }

    #[test]
    fn f64_decomposition_handles_pivoting_singular_and_singleton_matrices() {
        assert_f64_decomposition(Matrix::new(2, 2, vec![4.0, 3.0, 6.0, 3.0]).unwrap());
        assert_f64_decomposition(
            Matrix::new(3, 3, vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0]).unwrap(),
        );
        assert_f64_decomposition(
            Matrix::new(3, 3, vec![0.0, 1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 5.0, 6.0]).unwrap(),
        );
        assert_f64_decomposition(Matrix::new(1, 1, vec![7.5]).unwrap());
        assert_f64_decomposition(Matrix::new(2, 2, vec![0.0; 4]).unwrap());
    }

    #[test]
    fn complex_decomposition_handles_pivoting_singular_and_singleton_matrices() {
        let z = Complex64::new;
        assert_complex_decomposition(
            Matrix::new(
                2,
                2,
                vec![z(1.0, 1.0), z(2.0, -1.0), z(3.0, 2.0), z(4.0, 1.0)],
            )
            .unwrap(),
        );
        assert_complex_decomposition(
            Matrix::new(
                3,
                3,
                vec![
                    z(0.0, 0.0),
                    z(2.0, 1.0),
                    z(1.0, -1.0),
                    z(1.0, -1.0),
                    z(1.0, 2.0),
                    z(0.0, 1.0),
                    z(2.0, 0.5),
                    z(0.0, 1.0),
                    z(1.0, 0.0),
                ],
            )
            .unwrap(),
        );
        assert_complex_decomposition(
            Matrix::new(
                3,
                3,
                vec![
                    z(0.0, 0.0),
                    z(1.0, 0.0),
                    z(2.0, 1.0),
                    z(0.0, 0.0),
                    z(3.0, -1.0),
                    z(4.0, 0.0),
                    z(0.0, 0.0),
                    z(5.0, 2.0),
                    z(6.0, -1.0),
                ],
            )
            .unwrap(),
        );
        assert_complex_decomposition(Matrix::new(1, 1, vec![z(2.5, -1.25)]).unwrap());
        assert_complex_decomposition(Matrix::new(2, 2, vec![Complex64::ZERO; 4]).unwrap());
    }

    #[test]
    fn f64_decomposition_rejects_non_square_and_empty_rectangular_matrices() {
        for (rows, cols) in [(2, 1), (1, 2), (0, 3), (3, 0)] {
            let matrix =
                Matrix::<f64>::new(rows, cols, (0..rows * cols).map(|x| x as f64).collect())
                    .unwrap();
            assert!(matches!(
                matrix.lu_decomp(),
                Err(TensorErrors::NonSquareMatrix)
            ));
        }
    }

    #[test]
    fn complex_decomposition_rejects_non_square_and_empty_rectangular_matrices() {
        for (rows, cols) in [(2, 1), (1, 2), (0, 3), (3, 0)] {
            let matrix = Matrix::<Complex64>::new(
                rows,
                cols,
                (0..rows * cols)
                    .map(|x| Complex64::new(x as f64, -(x as f64)))
                    .collect(),
            )
            .unwrap();
            assert!(matches!(
                matrix.lu_decomp(),
                Err(TensorErrors::NonSquareMatrix)
            ));
        }
    }

    #[test]
    fn decompositions_handle_empty_square_matrices() {
        let Lu { p, l, u } = Matrix::<f64>::new(0, 0, vec![])
            .unwrap()
            .lu_decomp()
            .unwrap();
        assert_eq!(p, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(l, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(u, Matrix::new(0, 0, vec![]).unwrap());

        let Lu { p, l, u } = Matrix::<Complex64>::new(0, 0, vec![])
            .unwrap()
            .lu_decomp()
            .unwrap();
        assert_eq!(p, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(l, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(u, Matrix::new(0, 0, vec![]).unwrap());
    }

    #[test]
    fn f32_and_complex32_decompositions_satisfy_pa_eq_lu() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-5);
        let m =
            Matrix::<f32>::new(3, 3, vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0]).unwrap();
        let Lu { p, l, u } = m.clone().lu_decomp().unwrap();
        assert!(p
            .mat_mul(&m)
            .unwrap()
            .approx_eq(&l.mat_mul(&u).unwrap(), tol));

        let c = Complex32::new;
        let mc = Matrix::new(
            2,
            2,
            vec![c(0.0, 1.0), c(2.0, 0.0), c(1.0, -1.0), c(3.0, 2.0)],
        )
        .unwrap();
        let Lu { p, l, u } = mc.clone().lu_decomp().unwrap();
        assert!(p
            .mat_mul(&mc)
            .unwrap()
            .approx_eq(&l.mat_mul(&u).unwrap(), tol));
    }

    #[test]
    fn decomposition_does_not_depend_on_scale() {
        let m =
            Matrix::<f64>::new(3, 3, vec![0.0, 2.0, 1.0, 1.0, 1.0, 0.0, 3.0, 0.0, 1.0]).unwrap();
        for scale in [1e-30, 1e30] {
            let scaled = m.clone() * scale;
            let Lu { p, l, u } = scaled.clone().lu_decomp().unwrap();
            assert!(p
                .mat_mul(&scaled)
                .unwrap()
                .approx_eq(&l.mat_mul(&u).unwrap(), Tol::absolute(1e-12 * scale)));
            for r in 1..3 {
                for c in 0..r {
                    assert_eq!(u[(r, c)], 0.0);
                }
            }
        }
    }
}
