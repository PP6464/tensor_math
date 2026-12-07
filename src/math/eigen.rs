use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::math::polynomials::solve_quadratic;
use crate::math::schur::{
    EIGENVALUE_QR_DEFLATION_TOLERANCE, MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION,
};
use float_cmp::approx_eq;
use num::complex::{Complex64, ComplexFloat};

const SCHUR_BACKSUBSTITUTION_TOLERANCE: f64 = 1e-14;

/*
--------------------------------------------
* Eigenvalue calculations
--------------------------------------------
*/

impl Matrix<Complex64> {
    /// Returns the eigendecomposition for a matrix in the form `(values, vectors)`
    /// where `vectors` is an n-by-n matrix and column `i` is an eigenvector
    /// corresponding to `values[i]`. Defective repeated eigenvalues may cause
    /// columns to repeat an earlier eigenvector for that eigenvalue.
    /// This fails if the matrix is not square or if the process could not converge on eigenvalues.
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(2.0, 0.0), Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(3.0, 0.0),
    /// ]).unwrap();
    /// let (values, vectors) = matrix.eigendecompose().unwrap();
    /// assert_eq!(values.len(), 2);
    /// assert_eq!((vectors.rows(), vectors.cols()), (2, 2));
    /// ```
    pub fn eigendecompose(self) -> Result<(Vec<Complex64>, Matrix<Complex64>), TensorErrors> {
        let (q, h) = self.schur_decompose()?;
        let eigenvalues = (0..h.rows)
            .map(|i|
                // SAFETY: The index is valid by the surrounding bounds checks or bounded iteration.
                unsafe { *h.get_unchecked((i, i)) })
            .collect::<Vec<_>>();

        let eigenvectors = eigenvectors_from_schur_form(&h, &q, &eigenvalues)?;
        Ok((eigenvalues, eigenvectors))
    }

    /// Returns the eigenvalues for a matrix.
    /// This fails if the matrix is not square or if the process could not converge on eigenvalues.
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(2.0, 0.0), Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(3.0, 0.0),
    /// ]).unwrap();
    /// assert_eq!(matrix.eigenvalues().unwrap().len(), 2);
    /// let rectangular = Matrix::new(1, 2, vec![Complex64::ZERO; 2]).unwrap();
    /// assert!(matches!(rectangular.eigenvalues(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    pub fn eigenvalues(self) -> Result<Vec<Complex64>, TensorErrors> {
        if !self.is_square() {
            return Err(TensorErrors::NonSquareMatrix);
        }

        if self.rows <= 1 {
            return Ok(self.elements.clone());
        }

        let ord = self.rows;
        let (mut h, _) = self.upper_hessenberg_h()?;
        let mut m = ord;
        let mut iters_since_deflation = 0;

        let mut eigenvalues = Vec::with_capacity(ord);
        let buf = eigenvalues.spare_capacity_mut();

        while m > 1 {
            // Check if we can deflate
            if h[(m - 1, m - 2)].abs() < EIGENVALUE_QR_DEFLATION_TOLERANCE {
                buf[m - 1].write(h[(m - 1, m - 1)]);
                m -= 1;
                iters_since_deflation = 0;
                continue;
            }

            // Fail if we have not converged
            if iters_since_deflation >= MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION {
                return Err(TensorErrors::EigenDecompositionDidNotConverge);
            }

            iters_since_deflation += 1;

            // Calculate the Wilkinson shift
            // SAFETY: `m > 1` and `m` never exceeds the square matrix order.
            let bottom_right_mat =
                unsafe { h.slice_unchecked(m - 2..m, m - 2..m) }.clone_into_matrix();
            let bottom_right = h[(m - 1, m - 1)];

            let trace = bottom_right_mat.trace()?;
            let roots = solve_quadratic(&[bottom_right_mat.det()?, -trace, Complex64::ONE])?;

            let dist0 = (roots[0] - bottom_right).abs();
            let dist1 = (roots[1] - bottom_right).abs();

            let mut ws = roots[0];

            if dist1 < dist0 {
                ws = roots[1]
            }

            // SAFETY: `m` is bounded by the square matrix order.
            let mut shifted = unsafe { h.slice_unchecked(0..m, 0..m) }.clone_into_matrix();
            for i in 0..m {
                shifted[(i, i)] -= ws;
            }
            let (mut rs, reflectors) = shifted.householder_r();
            // SAFETY: The reflectors were built from this `m × m` matrix.
            unsafe { reflectors.apply_right_unchecked(rs.as_matrix_slice_mut()) };
            for i in 0..m {
                rs[(i, i)] += ws;
            }

            // We only need to update h[0:m, 0:m] as we only
            // need the diagonal entries to be correct.
            // SAFETY: `m` is bounded by the square matrix order.
            unsafe { h.slice_unchecked_mut(0..m, 0..m) }.set_all(&rs)?;
        }

        // At this point we must have converged on all eigenvalues
        buf[0].write(h[(0, 0)]);

        // SAFETY: Every element below the new length is initialized before the vector is exposed.
        unsafe {
            eigenvalues.set_len(ord);
        }

        Ok(eigenvalues)
    }
}

/*
--------------------------------------------
* Eigenvector reconstruction
--------------------------------------------
*/

/// Constructs an `n`-by-`n` eigenvector matrix from the Schur form `h` and
/// its unitary factor `q`, preserving the order of `eigenvalues` by column.
/// If back-substitution shows that a repeated eigenvalue has no independent
/// eigenvector for a column, that column reuses an earlier eigenvector for it.
fn eigenvectors_from_schur_form(
    h: &Matrix<Complex64>,
    q: &Matrix<Complex64>,
    eigenvalues: &[Complex64],
) -> Result<Matrix<Complex64>, TensorErrors> {
    let ord = eigenvalues.len();
    let mut eigenvectors = Matrix::new(ord, ord, vec![Complex64::ZERO; ord * ord])?;

    for (col, &eigenvalue) in eigenvalues.iter().enumerate() {
        let mut schur_vector = vec![Complex64::ZERO; ord];
        schur_vector[col] = Complex64::ONE;
        let mut duplicate_from = None;

        for row in (0..col).rev() {
            let mut sum = Complex64::ZERO;
            let mut sum_scale: f64 = 0.0;
            for next_col in row + 1..=col {
                let term = h[(row, next_col)] * schur_vector[next_col];
                sum += term;
                sum_scale += term.abs();
            }
            let denominator = h[(row, row)] - eigenvalue;
            let denominator_scale = h[(row, row)].abs().max(eigenvalue.abs()).max(1.0);
            if approx_eq!(
                f64,
                denominator.abs(),
                0.0,
                epsilon = SCHUR_BACKSUBSTITUTION_TOLERANCE * denominator_scale
            ) {
                // This triangular equation is singular: a negligible numerator leaves the
                // component unconstrained, while a nonzero one prevents an independent vector.
                if approx_eq!(
                    f64,
                    sum.abs(),
                    0.0,
                    epsilon = SCHUR_BACKSUBSTITUTION_TOLERANCE * sum_scale.max(1.0)
                ) {
                    continue;
                }

                duplicate_from = Some(
                    (0..col)
                        .rev()
                        .find(|&previous_col| {
                            approx_eq!(
                                f64,
                                (eigenvalues[previous_col] - eigenvalue).abs(),
                                0.0,
                                epsilon = SCHUR_BACKSUBSTITUTION_TOLERANCE * denominator_scale
                            )
                        })
                        .unwrap_or(row),
                );
                break;
            } else {
                schur_vector[row] = -sum / denominator;
            }
        }

        if let Some(previous_col) = duplicate_from {
            for row in 0..ord {
                eigenvectors[(row, col)] = eigenvectors[(row, previous_col)];
            }
            continue;
        }

        let norm = schur_vector
            .iter()
            .map(|value| value.norm_sqr())
            .sum::<f64>()
            .sqrt();

        for row in 0..ord {
            let mut value = Complex64::ZERO;
            for schur_row in 0..ord {
                value += q[(row, schur_row)] * schur_vector[schur_row];
            }
            eigenvectors[(row, col)] = value / norm;
        }
    }

    Ok(eigenvectors)
}

/*
--------------------------------------------
* Real matrix adapters
--------------------------------------------
*/

impl Matrix<f64> {
    /// Returns the eigendecomposition for a matrix in the form `(values, vectors)`
    /// where `vectors` is an n-by-n matrix and column `i` is an eigenvector
    /// corresponding to `values[i]`. Defective repeated eigenvalues may cause
    /// columns to repeat an earlier eigenvector for that eigenvalue. The entries
    /// of both will be `Complex64`.
    /// This fails if the matrix is not square.
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap();
    /// let (values, vectors) = matrix.eigendecompose().unwrap();
    /// assert_eq!(values.len(), 2);
    /// assert_eq!((vectors.rows(), vectors.cols()), (2, 2));
    /// ```
    pub fn eigendecompose(self) -> Result<(Vec<Complex64>, Matrix<Complex64>), TensorErrors> {
        self.par_map_refs(|x| Complex64 { re: *x, im: 0.0 })
            .eigendecompose()
    }

    /// Returns the eigenvalues for a matrix.
    /// This fails if the matrix is not square or if the process could not converge on eigenvalues.
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap();
    /// assert_eq!(matrix.eigenvalues().unwrap().len(), 2);
    /// ```
    pub fn eigenvalues(self) -> Result<Vec<Complex64>, TensorErrors> {
        self.par_map_refs(|x| Complex64 { re: *x, im: 0.0 })
            .eigenvalues()
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod eigen_tests {
    use float_cmp::approx_eq;
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::utilities::matrix::eye;

    fn assert_eigenvalues_match(mut actual: Vec<Complex64>, expected: &[Complex64]) {
        assert_eq!(actual.len(), expected.len());

        for expected_value in expected {
            let (index, distance) = actual
                .iter()
                .enumerate()
                .map(|(index, actual_value)| (index, (*actual_value - *expected_value).norm()))
                .min_by(|left, right| left.1.total_cmp(&right.1))
                .unwrap();
            assert!(
                distance <= 1e-10,
                "expected eigenvalue {expected_value:?}, got {:?}",
                actual[index]
            );
            actual.remove(index);
        }
    }

    #[test]
    fn zero_by_zero_case() {
        let m = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        let (vals, vecs) = m.clone().eigendecompose().unwrap();
        assert!(vals.is_empty());
        assert_eq!(vecs.rows(), 0);
        assert_eq!(vecs.cols(), 0);

        let vals_only = m.clone().eigenvalues().unwrap();
        assert_eq!(vals, vals_only);
    }

    #[test]
    fn one_by_one_case() {
        let m1 = Matrix::<f64>::new(1, 1, vec![1.0]).unwrap();
        let mc = m1.clone().map(Complex64::from);

        let (vals, vecs) = mc.clone().eigendecompose().unwrap();
        assert_eq!(vals, vec![Complex64::ONE]);
        assert_eq!(vecs, eye(1));

        let vals_only = mc.clone().eigenvalues().unwrap();
        assert_eq!(vals.len(), vals_only.len());
        assert!(approx_eq!(
            f64,
            vals[0].re,
            vals_only[0].re,
            epsilon = 1e-15
        ));
        assert!(approx_eq!(
            f64,
            vals[0].im,
            vals_only[0].im,
            epsilon = 1e-15
        ));
    }

    #[test]
    fn eigenvalues() {
        let ms = vec![
            Matrix::<Complex64>::new(
                3,
                3,
                vec![
                    Complex64::new(1.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(ComplexFloat::sqrt(0.5), 0.0),
                    Complex64::new(-ComplexFloat::sqrt(0.5), 0.0),
                    Complex64::new(0.0, 0.0),
                    Complex64::new(ComplexFloat::sqrt(0.5), 0.0),
                    Complex64::new(ComplexFloat::sqrt(0.5), 0.0),
                ],
            )
            .unwrap(),
            Matrix::<Complex64>::new(
                2,
                2,
                vec![
                    Complex64::new(1.0, 0.0),
                    Complex64::new(1.0, 0.0),
                    Complex64::new(1.0, 0.0),
                    Complex64::new(1.0, 0.0),
                ],
            )
            .unwrap(),
            eye(2),
        ];

        for m in ms {
            let (vals, vecs) = m.clone().eigendecompose().unwrap();
            let vals_only = m.clone().eigenvalues().unwrap();
            assert_eq!(vals.len(), vals_only.len());
            for (&v1, &v2) in vals.iter().zip(vals_only.iter()) {
                assert!(approx_eq!(f64, v1.re, v2.re, epsilon = 1e-15));
                assert!(approx_eq!(f64, v1.im, v2.im, epsilon = 1e-15));
            }

            let ord = m.rows();
            assert_eq!(vals.len(), ord);
            assert_eq!(vecs.rows(), ord);
            assert_eq!(vecs.cols(), ord);

            for i in 0..ord {
                let vec = vecs.slice(0..ord, i..i + 1).unwrap();
                let val = vals[i];

                assert!(approx_eq!(
                    Matrix<Complex64>,
                    vec.clone_into_matrix() * val,
                    m.clone().mat_mul_mt(vec.clone_into_matrix()).unwrap(),
                    epsilon = 1e-10
                ));
            }
        }
    }

    #[test]
    fn eigendecompose_handles_nonsymmetric_non_orthogonal_f64_matrices() {
        let m = Matrix::<f64>::new(2, 2, vec![-1.0, 2.0, -4.0, 5.0]).unwrap();
        let (vals, vecs) = m.clone().eigendecompose().unwrap();
        let complex_m = m.clone().map(Complex64::from);

        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(1.0, 0.0), Complex64::new(3.0, 0.0)],
        );
        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!(approx_eq!(
                Matrix<Complex64>,
                vec.clone() * vals[i],
                complex_m.clone().mat_mul_mt(vec).unwrap(),
                epsilon = 1e-10
            ));
        }
    }

    #[test]
    fn eigendecompose_handles_nonsymmetric_non_orthogonal_complex_matrices() {
        let m = Matrix::<Complex64>::new(
            2,
            2,
            vec![
                Complex64::new(-1.0, 5.0),
                Complex64::new(2.0, -3.0),
                Complex64::new(-4.0, 6.0),
                Complex64::new(5.0, -4.0),
            ],
        )
        .unwrap();
        let (vals, vecs) = m.clone().eigendecompose().unwrap();

        assert_eq!(vals.len(), 2);
        assert_eq!(vecs.rows(), 2);
        assert_eq!(vecs.cols(), 2);
        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
        );
        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!(approx_eq!(
                Matrix<Complex64>,
                vec.clone() * vals[i],
                m.clone().mat_mul_mt(vec).unwrap(),
                epsilon = 1e-10
            ));
        }
    }

    #[test]
    fn eigendecompose_reuses_eigenvectors_for_defective_repeated_eigenvalues() {
        let m = Matrix::<Complex64>::new(
            2,
            2,
            vec![
                Complex64::new(2.0, 1.0),
                Complex64::new(3.0, -2.0),
                Complex64::ZERO,
                Complex64::new(2.0, 1.0),
            ],
        )
        .unwrap();
        let (vals, vecs) = m.clone().eigendecompose().unwrap();

        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(2.0, 1.0), Complex64::new(2.0, 1.0)],
        );
        let first = vecs.slice(0..2, 0..1).unwrap().clone_into_matrix();
        let second = vecs.slice(0..2, 1..2).unwrap().clone_into_matrix();
        assert!(approx_eq!(
            Matrix<Complex64>,
            first.clone(),
            second,
            epsilon = 1e-10
        ));

        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!(approx_eq!(
                Matrix<Complex64>,
                vec.clone() * vals[i],
                m.clone().mat_mul_mt(vec).unwrap(),
                epsilon = 1e-10
            ));
        }
    }

    #[test]
    fn invalid_eigendecomposition_non_square() {
        let m = Matrix::<Complex64>::new(2, 1, vec![Complex64::ONE, Complex64::ZERO]).unwrap();

        let err = m.clone().eigendecompose().unwrap_err();
        assert_eq!(err, TensorErrors::NonSquareMatrix);

        let err_only = m.clone().eigenvalues().unwrap_err();
        assert_eq!(err_only, TensorErrors::NonSquareMatrix);
    }

    #[test]
    fn f64_eigenvalues_only_handles_empty_singleton_and_diagonal_matrices() {
        let empty = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        assert!(empty.eigenvalues().unwrap().is_empty());

        let singleton = Matrix::<f64>::new(1, 1, vec![-2.5]).unwrap();
        assert_eigenvalues_match(
            singleton.eigenvalues().unwrap(),
            &[Complex64::new(-2.5, 0.0)],
        );

        let diagonal =
            Matrix::<f64>::new(3, 3, vec![4.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.5]).unwrap();
        assert_eigenvalues_match(
            diagonal.eigenvalues().unwrap(),
            &[
                Complex64::new(4.0, 0.0),
                Complex64::new(-2.0, 0.0),
                Complex64::new(0.5, 0.0),
            ],
        );
    }

    #[test]
    fn f64_eigenvalues_only_handles_real_and_complex_spectra() {
        let symmetric = Matrix::<f64>::new(2, 2, vec![2.0, 1.0, 1.0, 2.0]).unwrap();
        assert_eigenvalues_match(
            symmetric.eigenvalues().unwrap(),
            &[Complex64::new(3.0, 0.0), Complex64::new(1.0, 0.0)],
        );

        let rotation = Matrix::<f64>::new(2, 2, vec![0.0, -1.0, 1.0, 0.0]).unwrap();
        assert_eigenvalues_match(
            rotation.eigenvalues().unwrap(),
            &[Complex64::new(0.0, 1.0), Complex64::new(0.0, -1.0)],
        );
    }

    #[test]
    fn complex_eigenvalues_only_handles_empty_singleton_and_triangular_matrices() {
        let empty = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        assert!(empty.eigenvalues().unwrap().is_empty());

        let singleton = Matrix::<Complex64>::new(1, 1, vec![Complex64::new(2.0, -3.0)]).unwrap();
        assert_eigenvalues_match(
            singleton.eigenvalues().unwrap(),
            &[Complex64::new(2.0, -3.0)],
        );

        let triangular = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::new(-3.0, 0.5),
                Complex64::new(-2.0, -1.0),
                Complex64::ZERO,
                Complex64::new(4.0, -2.0),
                Complex64::new(0.25, 3.0),
                Complex64::new(0.5, 4.0),
            ],
        )
        .unwrap();
        assert_eigenvalues_match(
            triangular.eigenvalues().unwrap(),
            &[
                Complex64::new(1.0, 2.0),
                Complex64::new(-2.0, -1.0),
                Complex64::new(0.5, 4.0),
            ],
        );
    }

    #[test]
    fn eigenvalues_only_rejects_non_square_f64_matrices() {
        let rectangular = Matrix::<f64>::new(2, 1, vec![1.0, 2.0]).unwrap();
        assert_eq!(
            rectangular.eigenvalues().unwrap_err(),
            TensorErrors::NonSquareMatrix
        );
    }
}
