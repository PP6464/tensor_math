use float_cmp::approx_eq;
use num::complex::{Complex64, ComplexFloat};

use crate::definitions::{errors::TensorErrors, matrix::Matrix};

/*
--------------------------------------------
* Matrix<f64> LU decomposition
--------------------------------------------
*/

impl Matrix<f64> {
    /// Returns `(P, L, U)` given a matrix `A`, where `L` is a lower
    /// triangular matrix and `U` is an upper triangular matrix
    /// such that `LU = PA`. Note that `P` is a permutation matrix used
    /// to keep track of row swaps during the decomposition. In fact,
    /// we also have `A = P^T LU`, where `P^T` is the transpose of `P`.
    ///
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::errors::TensorErrors;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let (p, l, u) = matrix.lu_decomp().unwrap();
    /// assert_eq!((p.rows(), l.rows(), u.rows()), (2, 2, 2));
    /// assert_eq!((p.cols(), l.cols(), u.cols()), (2, 2, 2));
    ///
    /// let rectangular = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
    /// assert!(matches!(
    ///     rectangular.lu_decomp(),
    ///     Err(TensorErrors::NonSquareMatrix)
    /// ));
    /// ```
    pub fn lu_decomp(mut self) -> Result<(Matrix<f64>, Matrix<f64>, Matrix<f64>), TensorErrors> {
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

            // Check for zero pivot
            if approx_eq!(f64, 0.0, value.abs()) {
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
            let vec1: Vec<f64> = unsafe { self.slice_unchecked(k + 1..ord, k..k + 1) }
                .iter()
                .map(|&x| x / value)
                .collect();
            // SAFETY: We are slicing within the bounds of the matrix, as `k` < ord.
            let vec2: Vec<f64> = unsafe { self.slice_unchecked(k..k + 1, k + 1..ord) }
                .iter()
                .copied()
                .collect();

            // SAFETY: `vec1` and `vec2` are multiplicatively compatible and (k+1..ord) within bounds for rows and cols.
            unsafe {
                self.slice_unchecked_mut(k + 1..ord, k + 1..ord)
                    .rank1_update_sub_unchecked_mt(&vec1, &vec2);
            }

            // Update L with the multipliers
            for (i, &val) in vec1.iter().enumerate() {
                l[(k + 1 + i, k)] = val;
                self[(k + 1 + i, k)] = 0.0;
            }

            k += 1;
        }

        Ok((p, l, self))
    }
}

/*
--------------------------------------------
* Matrix<Complex64> LU decomposition
--------------------------------------------
*/

impl Matrix<Complex64> {
    /// Returns `(P, L, U)` given a matrix `A`, where `L` is a lower
    /// triangular matrix and `U` is an upper triangular matrix
    /// such that `LU = PA`. Note that `P` is a permutation matrix used
    /// to keep track of row swaps during the decomposition. In fact,
    /// we also have `A = P^T LU`, where `P^T` is the transpose of `P`.
    ///
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::errors::TensorErrors;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)]).unwrap();
    /// let (p, l, u) = matrix.lu_decomp().unwrap();
    /// assert_eq!((p.rows(), l.rows(), u.rows()), (2, 2, 2));
    /// assert_eq!((p.cols(), l.cols(), u.cols()), (2, 2, 2));
    ///
    /// let rectangular = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
    /// assert!(matches!(
    ///     rectangular.lu_decomp(),
    ///     Err(TensorErrors::NonSquareMatrix)
    /// ));
    /// ```
    pub fn lu_decomp(
        mut self,
    ) -> Result<(Matrix<Complex64>, Matrix<Complex64>, Matrix<Complex64>), TensorErrors> {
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

            // Check for zero pivot
            if approx_eq!(f64, 0.0, value.abs()) {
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
            let vec1: Vec<Complex64> = unsafe { self.slice_unchecked(k + 1..ord, k..k + 1) }
                .iter()
                .map(|&x| x / value)
                .collect();
            // SAFETY: We are slicing within the bounds of the matrix, as `k` < ord.
            let vec2: Vec<Complex64> = unsafe { self.slice_unchecked(k..k + 1, k + 1..ord) }
                .iter()
                .copied()
                .collect();

            // SAFETY: `vec1` and `vec2` are multiplicatively compatible and (k+1..ord) within bounds for rows and cols.
            unsafe {
                self.slice_unchecked_mut(k + 1..ord, k + 1..ord)
                    .rank1_update_sub_unchecked_mt(&vec1, &vec2);
            }

            // Update L with the multipliers
            for (i, &val) in vec1.iter().enumerate() {
                l[(k + 1 + i, k)] = val;
                self[(k + 1 + i, k)] = Complex64::ZERO;
            }

            k += 1;
        }

        Ok((p, l, self))
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod lu_decomp_tests {
    use float_cmp::approx_eq;
    use num::complex::Complex64;

    use crate::definitions::{errors::TensorErrors, matrix::Matrix};

    fn assert_f64_decomposition(matrix: Matrix<f64>) {
        let (p, l, u) = matrix.clone().lu_decomp().unwrap();
        let pa = p.mat_mul(matrix.clone()).unwrap();
        let lu = l.clone().mat_mul(u.clone()).unwrap();
        assert!(
            approx_eq!(Matrix<f64>, pa.clone(), lu.clone(), epsilon = 1e-10),
            "A = {matrix:?}; P*A = {pa:?}, L*U = {lu:?}"
        );
        for row in 0..l.rows() {
            for col in 0..l.cols() {
                if col > row {
                    assert!(approx_eq!(f64, l[(row, col)], 0.0, epsilon = 1e-10));
                }
                if row > col {
                    assert!(approx_eq!(f64, u[(row, col)], 0.0, epsilon = 1e-10));
                }
            }
        }
    }

    fn assert_complex_decomposition(matrix: Matrix<Complex64>) {
        let (p, l, u) = matrix.clone().lu_decomp().unwrap();
        let pa = p.mat_mul(matrix.clone()).unwrap();
        let lu = l.clone().mat_mul(u.clone()).unwrap();
        assert!(
            approx_eq!(Matrix<Complex64>, pa.clone(), lu.clone(), epsilon = 1e-10),
            "A = {matrix:?}; P*A = {pa:?}, L*U = {lu:?}"
        );
        for row in 0..l.rows() {
            for col in 0..l.cols() {
                if col > row {
                    let value = l[(row, col)];
                    assert!(approx_eq!(f64, value.re, 0.0, epsilon = 1e-10));
                    assert!(approx_eq!(f64, value.im, 0.0, epsilon = 1e-10));
                }
                if row > col {
                    let value = u[(row, col)];
                    assert!(approx_eq!(f64, value.re, 0.0, epsilon = 1e-10));
                    assert!(approx_eq!(f64, value.im, 0.0, epsilon = 1e-10));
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
        let (p, l, u) = Matrix::<f64>::new(0, 0, vec![])
            .unwrap()
            .lu_decomp()
            .unwrap();
        assert_eq!(p, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(l, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(u, Matrix::new(0, 0, vec![]).unwrap());

        let (p, l, u) = Matrix::<Complex64>::new(0, 0, vec![])
            .unwrap()
            .lu_decomp()
            .unwrap();
        assert_eq!(p, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(l, Matrix::new(0, 0, vec![]).unwrap());
        assert_eq!(u, Matrix::new(0, 0, vec![]).unwrap());
    }
}
