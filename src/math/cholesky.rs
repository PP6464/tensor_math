use num::complex::Complex64;

use crate::definitions::{errors::TensorErrors, matrix::Matrix};

/*
--------------------------------------------
* Matrix<f64> Cholesky decomposition
--------------------------------------------
*/

impl Matrix<f64> {
    /// For a given matrix `A`, returns a lower triangular
    /// matrix `L` such that `A = LL*`, with * denoting the
    /// conjugate transpose.
    ///
    /// This fails if `A` is not square or positive definite,
    /// and has undefined behaviour for if `A` is not Hermitian.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     1.0, 2.0,
    ///     0.0, 3.0,
    /// ]).unwrap();
    /// let l = matrix.cholesky().unwrap();
    /// assert_eq!((l.rows(), l.cols()), (2, 2));
    /// let rectangular = Matrix::new(1, 2, vec![0.0; 2]).unwrap();
    /// assert!(matches!(rectangular.cholesky(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    pub fn cholesky(mut self) -> Result<Matrix<f64>, TensorErrors> {
        let ord = self.square_order()?;

        if ord == 0 {
            return Ok(self);
        }

        for m in 0..ord {
            // Considering the square [m..ord, m..ord]

            if self[(m, m)].is_nan() || self[(m, m)] <= 0.0 {
                return Err(TensorErrors::NonPositiveDefiniteMatrix);
            } else {
                self[(m, m)] = self[(m, m)].sqrt();
            }

            let pivot = self[(m, m)];

            // Update the column below this entry by dividing by the pivot value,

            // SAFETY: `m` < `ord` and `ord` >= 1 so this slice is in bounds
            let l = unsafe { self.slice_unchecked_mut(m + 1..ord, m..m + 1) }
                .iter_mut()
                .map(|x| {
                    *x /= pivot;
                    *x
                })
                .collect::<Vec<_>>();

            // Update the lower triangle only for self[m+1..ord, m+1..ord]

            // SAFETY: `m` < ord.
            unsafe { self.slice_unchecked_mut(m + 1..ord, m + 1..ord) }
                .iter_rows_mut()
                .enumerate()
                .for_each(|(r, row)| {
                    for c in 0..=r {
                        row[c] -= l[r] * l[c];
                    }
                });

            // Zero out the rest of the row to the right of (m, m) so the result is lower triangular
            // SAFETY: `m` < `ord` and `ord` >= 1 so this slice is in bounds
            unsafe { self.slice_unchecked_mut(m..m + 1, m + 1..ord) }
                .iter_mut()
                .for_each(|x| *x = 0.0);
        }

        Ok(self)
    }
}

/*
--------------------------------------------
* Matrix<Complex64> Cholesky decomposition
--------------------------------------------
*/

impl Matrix<Complex64> {
    /// For a given matrix `A`, returns a lower triangular
    /// matrix `L` such that `A = LL*`, with * denoting the
    /// conjugate transpose.
    ///
    /// This fails if `A` is not square or positive definite,
    /// and has undefined behaviour for if `A` is not Hermitian.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(4.0, 0.0), Complex64::new(2.0, -1.0),
    ///     Complex64::new(2.0, 1.0), Complex64::new(4.0, 0.0),
    /// ]).unwrap();
    /// let l = matrix.cholesky().unwrap();
    /// assert_eq!((l.rows(), l.cols()), (2, 2));
    /// let rectangular = Matrix::new(1, 2, vec![0.0; 2]).unwrap();
    /// assert!(matches!(rectangular.cholesky(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    pub fn cholesky(mut self) -> Result<Matrix<Complex64>, TensorErrors> {
        let ord = self.square_order()?;

        if ord == 0 {
            return Ok(self);
        }

        for m in 0..ord {
            // Considering the square [m..ord, m..ord]

            if self[(m, m)].is_nan() || self[(m, m)].re <= 0.0 {
                return Err(TensorErrors::NonPositiveDefiniteMatrix);
            } else {
                self[(m, m)] = self[(m, m)].sqrt();
            }

            let pivot = self[(m, m)];

            // Update the column below this entry by dividing by the pivot value,

            // SAFETY: `m` < `ord` and `ord` >= 1 so this slice is in bounds
            let l = unsafe { self.slice_unchecked_mut(m + 1..ord, m..m + 1) }
                .iter_mut()
                .map(|x| {
                    *x /= pivot;
                    *x
                })
                .collect::<Vec<_>>();

            // Update the lower triangle only for self[m+1..ord, m+1..ord]

            // SAFETY: `m` < ord.
            unsafe { self.slice_unchecked_mut(m + 1..ord, m + 1..ord) }
                .iter_rows_mut()
                .enumerate()
                .for_each(|(r, row)| {
                    for c in 0..=r {
                        row[c] -= l[r] * l[c].conj();
                    }
                });

            // Zero out the rest of the row to the right of (m, m) so the result is lower triangular
            // SAFETY: `m` < `ord` and `ord` >= 1 so this slice is in bounds
            unsafe { self.slice_unchecked_mut(m..m + 1, m + 1..ord) }
                .iter_mut()
                .for_each(|x| *x = Complex64::ZERO);
        }

        Ok(self)
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod cholesky_tests {
    use num::complex::Complex64;

    use crate::definitions::{errors::TensorErrors, matrix::Matrix};

    fn assert_real_cholesky_reconstructs(a: Matrix<f64>) {
        let l = a.clone().cholesky().unwrap();

        for i in 0..l.rows() {
            for j in i + 1..l.cols() {
                assert!(l[(i, j)].abs() <= 1e-12);
            }
        }

        for i in 0..a.rows() {
            for j in 0..a.cols() {
                let reconstructed: f64 = (0..=i.min(j)).map(|k| l[(i, k)] * l[(j, k)]).sum();
                let tolerance = 1e-12 * a[(i, j)].abs().max(1.0);
                assert!((reconstructed - a[(i, j)]).abs() <= tolerance);
            }
        }
    }

    fn assert_complex_cholesky_reconstructs(a: Matrix<Complex64>) {
        let l = a.clone().cholesky().unwrap();

        for i in 0..l.rows() {
            for j in i + 1..l.cols() {
                assert!(l[(i, j)].re.abs().max(l[(i, j)].im.abs()) <= 1e-12);
            }
        }

        for i in 0..a.rows() {
            for j in 0..a.cols() {
                let reconstructed: Complex64 =
                    (0..=i.min(j)).map(|k| l[(i, k)] * l[(j, k)].conj()).sum();
                let error = (reconstructed.re - a[(i, j)].re)
                    .abs()
                    .max((reconstructed.im - a[(i, j)].im).abs());
                let scale = a[(i, j)].re.abs().max(a[(i, j)].im.abs()).max(1.0);
                assert!(error <= 1e-12 * scale);
            }
        }
    }

    #[test]
    fn fails_on_non_square_matrices() {
        for (rows, cols) in [(2, 1), (2, 3), (0, 1), (2, 0)] {
            let f = Matrix::new(rows, cols, vec![0.0; rows * cols]).unwrap();
            let c = Matrix::new(rows, cols, vec![Complex64::ZERO; rows * cols]).unwrap();

            assert!(matches!(
                f.cholesky().unwrap_err(),
                TensorErrors::NonSquareMatrix
            ));
            assert!(matches!(
                c.cholesky().unwrap_err(),
                TensorErrors::NonSquareMatrix
            ));
        }
    }

    #[test]
    fn fails_on_non_positive_definite_square_matrices() {
        for elements in [vec![0.0], vec![-1.0], vec![1.0, 2.0, 2.0, 1.0]] {
            let order = (elements.len() as f64).sqrt() as usize;
            let matrix = Matrix::new(order, order, elements).unwrap();
            assert!(matches!(
                matrix.cholesky(),
                Err(TensorErrors::NonPositiveDefiniteMatrix)
            ));
        }

        for elements in [
            vec![Complex64::ZERO],
            vec![Complex64::new(-1.0, 0.0)],
            vec![
                Complex64::ONE,
                Complex64::new(2.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::ONE,
            ],
        ] {
            let order = (elements.len() as f64).sqrt() as usize;
            let matrix = Matrix::new(order, order, elements).unwrap();
            assert!(matches!(
                matrix.cholesky(),
                Err(TensorErrors::NonPositiveDefiniteMatrix)
            ));
        }
    }

    #[test]
    fn reconstructs_real_positive_definite_matrices() {
        for matrix in [
            Matrix::new(1, 1, vec![4.0]).unwrap(),
            Matrix::new(2, 2, vec![4.0, 2.0, 2.0, 3.0]).unwrap(),
            Matrix::new(3, 3, vec![4.0, 2.0, 2.0, 2.0, 5.0, 1.0, 2.0, 1.0, 6.0]).unwrap(),
        ] {
            assert_real_cholesky_reconstructs(matrix);
        }
    }

    #[test]
    fn reconstructs_complex_positive_definite_matrices() {
        for matrix in [
            Matrix::new(1, 1, vec![Complex64::new(4.0, 0.0)]).unwrap(),
            Matrix::new(
                2,
                2,
                vec![
                    Complex64::new(4.0, 0.0),
                    Complex64::new(2.0, -1.0),
                    Complex64::new(2.0, 1.0),
                    Complex64::new(4.0, 0.0),
                ],
            )
            .unwrap(),
        ] {
            assert_complex_cholesky_reconstructs(matrix);
        }
    }

    #[test]
    fn works_on_zero_by_zero() {
        let empty = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        assert_eq!(empty.clone(), empty.cholesky().unwrap());
        let empty = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        assert_eq!(empty.clone(), empty.cholesky().unwrap());
    }
}
