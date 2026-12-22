//! Cholesky decomposition `A = L Lᴴ` of a Hermitian (for real matrices, symmetric)
//! positive-definite matrix, with [`Matrix::cholesky`].

use crate::definitions::traits::Scalar;
use num::Zero;

use crate::definitions::{errors::TensorErrors, matrix::Matrix};

const CHOLESKY_TILE_SIZE: usize = 32;

/// Does a Cholesky decomposition on a tile of a matrix, in place.
/// The tile is defined by the range `[tile_start, tile_end)`.
fn cholesky_tile<T: Scalar>(
    matrix: &mut Matrix<T>,
    tile_start: usize,
    tile_end: usize,
) -> Result<(), TensorErrors> {
    for m in tile_start..tile_end {
        // Factor diagonal entry m, then scale the entries below it in this tile.
        if matrix[(m, m)].is_nan() || matrix[(m, m)].re() <= T::Real::zero() {
            return Err(TensorErrors::NonPositiveDefiniteMatrix);
        }
        matrix[(m, m)] = matrix[(m, m)].sqrt();
        let pivot = matrix[(m, m)];

        for r in m + 1..tile_end {
            matrix[(r, m)] /= pivot;
        }

        // Update the lower-trailing submatrix of this diagonal tile:
        // A[r,c] -= L[r,m] * conj(L[c,m]).
        for r in m + 1..tile_end {
            let column = matrix[(r, m)];
            for c in m + 1..=r {
                let value = matrix[(r, c)] - column * matrix[(c, m)].conj();
                matrix[(r, c)] = value;
            }
        }
    }

    Ok(())
}

/*
--------------------------------------------
* Cholesky decomposition
--------------------------------------------
*/

/// Cholesky decomposition.
impl<T: Scalar> Matrix<T> {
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
    ///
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
    pub fn cholesky(mut self) -> Result<Matrix<T>, TensorErrors> {
        let ord = self.square_order()?;

        if ord == 0 {
            return Ok(self);
        }

        let mut tile_start = 0;
        while tile_start < ord {
            let tile_end = (tile_start + CHOLESKY_TILE_SIZE).min(ord);

            // Phase 1: factor this diagonal tile A[t,t] into L[t,t].
            // This is the same scalar right-looking Cholesky algorithm,
            // restricted to the entries inside [tile_start, tile_end).
            cholesky_tile(&mut self, tile_start, tile_end)?;

            // Phase 2: solve the block column below the diagonal tile.
            // Each row tile i computes L[i,t] from A[i,t] and the already
            // factored columns in the current tile:
            // L[r,c] = (A[r,c] - sum(p < c, L[r,p] * conj(L[c,p]))) / conj(L[c,c]).
            for row_tile_start in (tile_end..ord).step_by(CHOLESKY_TILE_SIZE) {
                let row_tile_end = (row_tile_start + CHOLESKY_TILE_SIZE).min(ord);

                for r in row_tile_start..row_tile_end {
                    for c in tile_start..tile_end {
                        let mut value = self[(r, c)];
                        for p in tile_start..c {
                            value -= self[(r, p)] * self[(c, p)].conj();
                        }
                        value /= self[(c, c)].conj();
                        self[(r, c)] = value;
                    }
                }
            }

            // Phase 3: trailing update for every lower block pair (i,j).
            // Subtract L[i,t] * conj(L[j,t])^T from the Schur complement
            // A[i,j] -= L[i,t] * conj(L[j,t])^T. This is tiled so that only
            // lower-triangular blocks are read and written.
            for row_tile_start in (tile_end..ord).step_by(CHOLESKY_TILE_SIZE) {
                let row_tile_end = (row_tile_start + CHOLESKY_TILE_SIZE).min(ord);

                // col_tile_start <= row_tile_start keeps this to lower blocks.
                for col_tile_start in (tile_end..=row_tile_start).step_by(CHOLESKY_TILE_SIZE) {
                    let col_tile_end = (col_tile_start + CHOLESKY_TILE_SIZE).min(ord);

                    for r in row_tile_start..row_tile_end {
                        let lower_end = if row_tile_start == col_tile_start {
                            r + 1
                        } else {
                            col_tile_end
                        };

                        for c in col_tile_start..lower_end.min(col_tile_end) {
                            let mut sum = T::zero();
                            for p in tile_start..tile_end {
                                sum += self[(r, p)] * self[(c, p)].conj();
                            }
                            self[(r, c)] -= sum;
                        }
                    }
                }
            }

            tile_start = tile_end;
        }

        for r in 0..ord {
            for c in r + 1..ord {
                self[(r, c)] = T::zero();
            }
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
    fn reconstructs_real_matrix_across_tile_boundaries() {
        let ord = 33;
        let mut lower = vec![0.0; ord * ord];
        for r in 0..ord {
            for c in 0..=r {
                lower[r * ord + c] = if r == c {
                    2.0
                } else {
                    ((r + c) % 5) as f64 / 10.0
                };
            }
        }

        let mut elements = vec![0.0; ord * ord];
        for r in 0..ord {
            for c in 0..ord {
                elements[r * ord + c] = (0..=r.min(c))
                    .fold(0.0, |sum, k| sum + lower[r * ord + k] * lower[c * ord + k]);
            }
        }

        assert_real_cholesky_reconstructs(Matrix::new(ord, ord, elements).unwrap());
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
    fn reconstructs_complex_matrix_across_tile_boundaries() {
        let ord = 33;
        let mut lower = vec![Complex64::ZERO; ord * ord];
        for r in 0..ord {
            for c in 0..=r {
                lower[r * ord + c] = if r == c {
                    Complex64::new(2.0, 0.0)
                } else {
                    Complex64::new(((r + c) % 5) as f64 / 10.0, ((r * 3 + c) % 3) as f64 / 20.0)
                };
            }
        }

        let mut elements = vec![Complex64::ZERO; ord * ord];
        for r in 0..ord {
            for c in 0..ord {
                elements[r * ord + c] = (0..=r.min(c)).fold(Complex64::ZERO, |sum, k| {
                    sum + lower[r * ord + k] * lower[c * ord + k].conj()
                });
            }
        }

        assert_complex_cholesky_reconstructs(Matrix::new(ord, ord, elements).unwrap());
    }

    #[test]
    fn works_on_zero_by_zero() {
        let empty = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        assert_eq!(empty.clone(), empty.cholesky().unwrap());
        let empty = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        assert_eq!(empty.clone(), empty.cholesky().unwrap());
    }

    #[test]
    fn f32_and_complex32_cholesky_reconstructs() {
        use num::complex::Complex32;
        use tensor_math::definitions::approx_eq::{ApproxEq, Tol};

        let tol = Tol::absolute(1e-4);
        let a =
            Matrix::<f32>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        let l = a.clone().cholesky().unwrap();
        assert!(l.mat_mul(&l.transpose()).unwrap().approx_eq(&a, tol));

        let c = Complex32::new;
        let ac = Matrix::new(
            2,
            2,
            vec![c(4.0, 0.0), c(2.0, -1.0), c(2.0, 1.0), c(4.0, 0.0)],
        )
        .unwrap();
        let l = ac.clone().cholesky().unwrap();
        assert!(l
            .mat_mul(&l.clone().conj_transpose())
            .unwrap()
            .approx_eq(&ac, tol));

        let not_positive_definite = Matrix::<f32>::new(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap();
        assert_eq!(
            not_positive_definite.cholesky(),
            Err(TensorErrors::NonPositiveDefiniteMatrix)
        );
    }
}
