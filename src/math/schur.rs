use num::complex::{Complex64, ComplexFloat};

use crate::{
    definitions::{errors::TensorErrors, matrix::Matrix},
    math::polynomials::solve_quadratic,
    utilities::matrix::identity,
};

pub(crate) const EIGENVALUE_QR_DEFLATION_TOLERANCE: f64 = 1e-15;
pub(crate) const MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION: usize = 30;

impl Matrix<Complex64> {
    /// Returns the Schur decomposition for a given matrix A.,
    /// i.e (Z, T) where A = ZTZ* and Z unitary, T upper triangular.
    /// This fails if the input matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0),
    ///     Complex64::ZERO, Complex64::new(3.0, 0.0),
    /// ]).unwrap();
    /// let (_unitary, triangular) = matrix.schur_decompose().unwrap();
    /// assert_eq!((triangular.rows(), triangular.cols()), (2, 2));
    /// let rectangular = Matrix::new(1, 2, vec![Complex64::ZERO; 2]).unwrap();
    /// assert!(matches!(rectangular.schur_decompose(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    pub fn schur_decompose(self) -> Result<(Matrix<Complex64>, Matrix<Complex64>), TensorErrors> {
        let ord = self.square_order()?;
        if ord <= 1 {
            return Ok((identity(ord), self));
        }

        let (mut t, mut z) = self.upper_hessenberg()?;
        let mut m = ord;
        let mut iters_since_deflation = 0;

        // The leading m-by-m Hessenberg block is active; trailing eigenvalues are converged.
        while m > 1 {
            // A negligible subdiagonal isolates the final eigenvalue of the active block.
            if t[(m - 1, m - 2)].abs() < EIGENVALUE_QR_DEFLATION_TOLERANCE {
                t[(m - 1, m - 2)] = Complex64::ZERO;
                m -= 1;
                iters_since_deflation = 0;
                continue;
            }

            // Fail if we have not converged
            if iters_since_deflation >= MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION {
                return Err(TensorErrors::SchurDecompositionDidNotConverge);
            }

            iters_since_deflation += 1;

            // Calculate the Wilkinson shift
            // SAFETY: `m > 1` and `m` never exceeds the square matrix order.
            let bottom_right_mat =
                unsafe { t.slice_unchecked(m - 2..m, m - 2..m) }.clone_into_matrix();
            let bottom_right = t[(m - 1, m - 1)];

            let trace = bottom_right_mat.trace()?;

            let roots = solve_quadratic(&[bottom_right_mat.det()?, -trace, Complex64::ONE])?;

            let dist0 = (roots[0] - bottom_right).abs();
            let dist1 = (roots[1] - bottom_right).abs();

            let mut ws = roots[0];

            if dist1 < dist0 {
                ws = roots[1];
            }

            // Shift the matrix and perform a QR decomposition
            // SAFETY: `m` is bounded by the square matrix order.
            let mut shifted = unsafe { t.slice_unchecked(0..m, 0..m) }.clone_into_matrix();
            for i in 0..m {
                shifted[(i, i)] -= ws;
            }
            let (mut rs, reflectors) = shifted.householder_r();

            // Right apply the reflector to R to get rs=RQ
            // SAFETY: The reflectors were built from this `m × m` matrix.
            unsafe { reflectors.apply_right_unchecked(rs.as_matrix_slice_mut()) };

            // Apply the embedded QR similarity to T and Z together, preserving A = Z T Z*.
            // Update T so that T[0:m, 0:m] = RQ + ws * I, T[0:m, m:ord] = Q* (T[0:m, m:ord])
            rs += identity(m) * ws;
            // SAFETY: `m` is bounded by the square matrix order.
            unsafe { t.slice_unchecked_mut(0..m, 0..m) }.set_all(&rs)?;
            // SAFETY: Both slices have `m` rows and the same column extent.
            let remaining_columns = unsafe { t.slice_unchecked_mut(0..m, m..ord) };
            // SAFETY: Reflectors operate on the matching `m`-row slice.
            unsafe { reflectors.apply_conj_transpose_left_unchecked(remaining_columns) };

            // Update Z <- ZQ
            // SAFETY: The `ord × m` slice matches the reflector order.
            let z_slice = unsafe { z.slice_unchecked_mut(0..ord, 0..m) };
            // SAFETY: The slice has `ord` rows and the reflector order is `m`.
            unsafe { reflectors.apply_right_unchecked(z_slice) };
        }

        Ok((z, t))
    }
}

impl Matrix<f64> {
    /// Returns the Schur decomposition for a given matrix A.,
    /// i.e (Z, T) where A = ZTZ* and Z unitary, T upper triangular.
    /// This fails if the input matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 0.0, 3.0]).unwrap();
    /// let (_unitary, triangular) = matrix.schur_decompose().unwrap();
    /// assert_eq!((triangular.rows(), triangular.cols()), (2, 2));
    /// ```
    pub fn schur_decompose(self) -> Result<(Matrix<Complex64>, Matrix<Complex64>), TensorErrors> {
        self.into_complex().schur_decompose()
    }
}

#[cfg(test)]
mod schur_decompose_test {
    use float_cmp::{ApproxEq, F64Margin, FloatMargin};
    use num::complex::{Complex64, ComplexFloat};

    use crate::definitions::{errors::TensorErrors, matrix::Matrix};
    use crate::utilities::matrix::eye;

    fn assert_schur_decomposition(input: Matrix<Complex64>) {
        let (z, t) = input.clone().schur_decompose().unwrap();
        let margin = F64Margin::default().epsilon(1e-9);

        assert_eq!(z.shape(), input.shape());
        assert_eq!(t.shape(), input.shape());
        assert!(
            z.clone()
                .conj_transpose()
                .mat_mul(z.clone())
                .unwrap()
                .approx_eq(eye(input.rows()), margin)
        );
        assert!(
            z.clone()
                .mat_mul(t.clone())
                .unwrap()
                .mat_mul(z.conj_transpose())
                .unwrap()
                .approx_eq(input, margin)
        );

        for row in 0..t.rows() {
            for col in 0..row {
                assert!(
                    t[(row, col)].abs() <= 1e-9,
                    "expected upper-triangular T, found T[{row}, {col}] = {:?}",
                    t[(row, col)]
                );
            }
        }
    }

    fn complex_matrix(rows: usize, cols: usize, elements: &[(f64, f64)]) -> Matrix<Complex64> {
        Matrix::new(
            rows,
            cols,
            elements
                .iter()
                .map(|&(re, im)| Complex64::new(re, im))
                .collect(),
        )
        .unwrap()
    }

    #[test]
    fn invalid_schur_decomp_non_square() {
        let m1 = Matrix::new(2, 1, vec![Complex64::ONE, Complex64::ONE]).unwrap();
        assert!(matches!(
            m1.schur_decompose().unwrap_err(),
            TensorErrors::NonSquareMatrix,
        ));

        let m2 = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
        assert!(matches!(
            m2.schur_decompose().unwrap_err(),
            TensorErrors::NonSquareMatrix,
        ));
    }

    #[test]
    fn schur_decomposition_handles_empty_and_singleton_matrices() {
        assert_schur_decomposition(Matrix::<Complex64>::new(0, 0, vec![]).unwrap());
        assert_schur_decomposition(complex_matrix(1, 1, &[(2.5, -1.25)]));

        let real_empty = Matrix::<f64>::new(0, 0, vec![])
            .unwrap()
            .schur_decompose()
            .unwrap();
        assert_eq!(real_empty.0, eye(0));
        assert_eq!(
            real_empty.1,
            Matrix::<Complex64>::new(0, 0, vec![]).unwrap()
        );

        let real_singleton = Matrix::new(1, 1, vec![-3.0])
            .unwrap()
            .schur_decompose()
            .unwrap();
        assert_eq!(real_singleton.0, eye(1));
        assert_eq!(real_singleton.1, complex_matrix(1, 1, &[(-3.0, 0.0)]));
    }

    #[test]
    fn schur_decomposition_handles_normal_matrices() {
        let diagonal = complex_matrix(
            3,
            3,
            &[
                (2.0, 1.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (-1.0, 3.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (4.0, -2.0),
            ],
        );
        assert_schur_decomposition(diagonal);

        let hermitian = complex_matrix(
            3,
            3,
            &[
                (2.0, 0.0),
                (1.0, -2.0),
                (0.5, 1.0),
                (1.0, 2.0),
                (-1.0, 0.0),
                (3.0, -0.5),
                (0.5, -1.0),
                (3.0, 0.5),
                (4.0, 0.0),
            ],
        );
        assert_schur_decomposition(hermitian);

        let rotation = Matrix::new(2, 2, vec![0.0, -1.0, 1.0, 0.0])
            .unwrap()
            .into_complex();
        assert_schur_decomposition(rotation);
    }

    #[test]
    fn schur_decomposition_handles_nonsymmetric_non_normal_matrices() {
        let upper_triangular = complex_matrix(
            3,
            3,
            &[
                (1.0, 2.0),
                (4.0, -1.0),
                (-2.0, 3.0),
                (0.0, 0.0),
                (-3.0, 0.5),
                (5.0, 2.0),
                (0.0, 0.0),
                (0.0, 0.0),
                (2.0, -4.0),
            ],
        );
        assert_schur_decomposition(upper_triangular);

        let companion = Matrix::new(3, 3, vec![0.0, 0.0, 6.0, 1.0, 0.0, -11.0, 0.0, 1.0, 6.0])
            .unwrap()
            .into_complex();
        assert_schur_decomposition(companion);

        let companion = Matrix::new(
            4,
            4,
            vec![
                0.0, 0.0, 0.0, -24.0, 1.0, 0.0, 0.0, 50.0, 0.0, 1.0, 0.0, -35.0, 0.0, 0.0, 1.0,
                10.0,
            ],
        )
        .unwrap()
        .into_complex();
        assert_schur_decomposition(companion);

        let dense_complex = complex_matrix(
            3,
            3,
            &[
                (1.0, 1.0),
                (2.0, -1.0),
                (0.0, 2.0),
                (-3.0, 0.5),
                (4.0, 0.0),
                (1.0, -2.0),
                (2.0, 1.0),
                (-1.0, 3.0),
                (-2.0, -1.0),
            ],
        );
        assert_schur_decomposition(dense_complex);
    }
}
