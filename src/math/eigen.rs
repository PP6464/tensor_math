use crate::definitions::approx_eq::Tol;
use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::RealField;
use crate::math::householder::QrRaw;
use crate::math::polynomials::solve_quadratic;
use crate::math::schur::{
    negligible_subdiagonal, Schur, MAX_EIGENVALUE_QR_ITERATIONS_WITHOUT_DEFLATION,
};
use crate::utilities::internal_functions::norm2;
use num::complex::ComplexFloat;
use num::{Complex, One, Zero};

/*
--------------------------------------------
* Eigenvalue calculations
--------------------------------------------
*/

/// The eigendecomposition given by [`Matrix::eigendecompose`]: column `i` of `vectors` is an
/// eigenvector for the eigenvalue `values[i]`.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::eigen::Eigen;
///
/// let matrix = Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap().into_complex();
/// let Eigen { values, vectors } = matrix.eigendecompose().unwrap();
/// assert_eq!((values.len(), vectors.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Eigen<T> {
    /// The eigenvalues.
    pub values: Vec<T>,
    /// An n-by-n matrix whose column `i` is an eigenvector for `values[i]`.
    pub vectors: Matrix<T>,
}

impl<R: RealField> Matrix<Complex<R>> {
    /// Returns the [`Eigen`] decomposition for a matrix, with `values` and `vectors`
    /// where `vectors` is an n-by-n matrix and column `i` is an eigenvector
    /// corresponding to `values[i]`. Defective repeated eigenvalues may cause
    /// columns to repeat an earlier eigenvector for that eigenvalue.
    /// This fails if the matrix is not square or if the process could not converge on eigenvalues.
    ///
    /// This is only defined for complex matrices: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::eigen::Eigen;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(2.0, 0.0), Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(3.0, 0.0),
    /// ]).unwrap();
    /// let Eigen { values, vectors } = matrix.eigendecompose().unwrap();
    /// assert_eq!(values.len(), 2);
    /// assert_eq!((vectors.rows(), vectors.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::eigen::Eigen;
    ///
    /// let matrix = Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap();
    /// let Eigen { values, vectors } = matrix.into_complex().eigendecompose().unwrap();
    /// assert_eq!(values.len(), 2);
    /// assert_eq!((vectors.rows(), vectors.cols()), (2, 2));
    /// ```
    pub fn eigendecompose(self) -> Result<Eigen<Complex<R>>, TensorErrors> {
        let Schur { z, t } = self.schur_decompose()?;
        let values = (0..t.rows)
            .map(|i|
                // SAFETY: The index is valid by the surrounding bounds checks or bounded iteration.
                unsafe { *t.get_unchecked((i, i)) })
            .collect::<Vec<_>>();

        let vectors = eigenvectors_from_schur_form(&t, &z, &values)?;
        Ok(Eigen { values, vectors })
    }

    /// Returns the eigenvalues for a matrix.
    /// This fails if the matrix is not square or if the process could not converge on eigenvalues.
    ///
    /// This is only defined for complex matrices: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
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
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![2.0, 0.0, 0.0, 3.0]).unwrap();
    /// assert_eq!(matrix.into_complex().eigenvalues().unwrap().len(), 2);
    /// ```
    pub fn eigenvalues(self) -> Result<Vec<Complex<R>>, TensorErrors> {
        let ord = self.square_order()?;
        if ord <= 1 {
            return Ok(self.elements.clone());
        }

        let mut h = self.upper_hessenberg_h()?.h;
        let mut m = ord;
        let mut iters_since_deflation = 0;

        let mut eigenvalues = Vec::with_capacity(ord);
        let buf = eigenvalues.spare_capacity_mut();

        while m > 1 {
            // Check if we can deflate
            if negligible_subdiagonal(&h, m - 1, m) {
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
            let roots = solve_quadratic(&[bottom_right_mat.det()?, -trace, Complex::one()])?;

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
            let QrRaw {
                r: mut rs,
                reflectors,
            } = shifted.householder_r();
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
fn eigenvectors_from_schur_form<R: RealField>(
    h: &Matrix<Complex<R>>,
    q: &Matrix<Complex<R>>,
    eigenvalues: &[Complex<R>],
) -> Result<Matrix<Complex<R>>, TensorErrors> {
    let ord = eigenvalues.len();
    let mut eigenvectors = Matrix::new(ord, ord, vec![Complex::zero(); ord * ord])?;

    // The Schur form is only accurate up to the backward error of the QR algorithm, a modest
    // multiple of `n * eps * ||H||`, so differences smaller than that cannot be told apart from 0:
    // the default tolerance scaled by the order is used relative to `||H||_F`.
    let tol = Tol::eps(16.0 * ord as f64);
    let h_norm = norm2(h.elements.iter().copied());

    for (col, &eigenvalue) in eigenvalues.iter().enumerate() {
        let mut schur_vector = vec![Complex::zero(); ord];
        schur_vector[col] = Complex::one();
        let mut duplicate_from = None;

        for row in (0..col).rev() {
            let mut sum = Complex::<R>::zero();
            // The largest component of the solution so far, so the errors in `sum` (from the
            // errors in `H`) are about `||H|| * vector_scale`.
            let mut vector_scale = R::zero();
            for next_col in row + 1..=col {
                sum += h[(row, next_col)] * schur_vector[next_col];
                vector_scale = vector_scale.max(schur_vector[next_col].abs());
            }
            let denominator = h[(row, row)] - eigenvalue;
            if tol.negligible(denominator.abs(), h_norm) {
                // This triangular equation is singular: a negligible numerator leaves the
                // component unconstrained, while a nonzero one prevents an independent vector.
                if tol.negligible(sum.abs(), h_norm * vector_scale) {
                    continue;
                }

                duplicate_from = Some(
                    (0..col)
                        .rev()
                        .find(|&previous_col| {
                            tol.negligible((eigenvalues[previous_col] - eigenvalue).abs(), h_norm)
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

        let norm = norm2(schur_vector.iter().copied());

        for row in 0..ord {
            let mut value = Complex::zero();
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
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod eigen_tests {
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::math::eigen::Eigen;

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
        let Eigen {
            values: vals,
            vectors: vecs,
        } = m.clone().eigendecompose().unwrap();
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

        let Eigen {
            values: vals,
            vectors: vecs,
        } = mc.clone().eigendecompose().unwrap();
        assert_eq!(vals, vec![Complex64::ONE]);
        assert_eq!(vecs, Matrix::eye(1));

        let vals_only = mc.clone().eigenvalues().unwrap();
        assert_eq!(vals.len(), vals_only.len());
        assert!(vals[0].re.approx_eq(&vals_only[0].re, Tol::absolute(1e-15)));
        assert!(vals[0].im.approx_eq(&vals_only[0].im, Tol::absolute(1e-15)));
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
            Matrix::eye(2),
        ];

        for m in ms {
            let Eigen {
                values: vals,
                vectors: vecs,
            } = m.clone().eigendecompose().unwrap();
            let vals_only = m.clone().eigenvalues().unwrap();
            assert_eq!(vals.len(), vals_only.len());
            for (&v1, &v2) in vals.iter().zip(vals_only.iter()) {
                assert!(v1.re.approx_eq(&v2.re, Tol::absolute(1e-15)));
                assert!(v1.im.approx_eq(&v2.im, Tol::absolute(1e-15)));
            }

            let ord = m.rows();
            assert_eq!(vals.len(), ord);
            assert_eq!(vecs.rows(), ord);
            assert_eq!(vecs.cols(), ord);

            for i in 0..ord {
                let vec = vecs.slice(0..ord, i..i + 1).unwrap();
                let val = vals[i];

                assert!((vec.clone_into_matrix() * val).approx_eq(
                    &m.clone().mat_mul_mt(vec.clone_into_matrix()).unwrap(),
                    Tol::absolute(1e-10)
                ));
            }
        }
    }

    #[test]
    fn eigendecompose_handles_nonsymmetric_non_orthogonal_f64_matrices() {
        let m = Matrix::<f64>::new(2, 2, vec![-1.0, 2.0, -4.0, 5.0]).unwrap();
        let Eigen {
            values: vals,
            vectors: vecs,
        } = m.clone().into_complex().eigendecompose().unwrap();
        let complex_m = m.clone().map(Complex64::from);

        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(1.0, 0.0), Complex64::new(3.0, 0.0)],
        );
        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!((vec.clone() * vals[i]).approx_eq(
                &complex_m.clone().mat_mul_mt(vec).unwrap(),
                Tol::absolute(1e-10)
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
        let Eigen {
            values: vals,
            vectors: vecs,
        } = m.clone().eigendecompose().unwrap();

        assert_eq!(vals.len(), 2);
        assert_eq!(vecs.rows(), 2);
        assert_eq!(vecs.cols(), 2);
        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)],
        );
        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!((vec.clone() * vals[i])
                .approx_eq(&m.clone().mat_mul_mt(vec).unwrap(), Tol::absolute(1e-10)));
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
        let Eigen {
            values: vals,
            vectors: vecs,
        } = m.clone().eigendecompose().unwrap();

        assert_eigenvalues_match(
            vals.clone(),
            &[Complex64::new(2.0, 1.0), Complex64::new(2.0, 1.0)],
        );
        let first = vecs.slice(0..2, 0..1).unwrap().clone_into_matrix();
        let second = vecs.slice(0..2, 1..2).unwrap().clone_into_matrix();
        assert!(first.clone().approx_eq(&second, Tol::absolute(1e-10)));

        for i in 0..vals.len() {
            let vec = vecs.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!((vec.clone() * vals[i])
                .approx_eq(&m.clone().mat_mul_mt(vec).unwrap(), Tol::absolute(1e-10)));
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
        assert!(empty.into_complex().eigenvalues().unwrap().is_empty());

        let singleton = Matrix::<f64>::new(1, 1, vec![-2.5]).unwrap();
        assert_eigenvalues_match(
            singleton.into_complex().eigenvalues().unwrap(),
            &[Complex64::new(-2.5, 0.0)],
        );

        let diagonal =
            Matrix::<f64>::new(3, 3, vec![4.0, 0.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 0.5]).unwrap();
        assert_eigenvalues_match(
            diagonal.into_complex().eigenvalues().unwrap(),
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
            symmetric.into_complex().eigenvalues().unwrap(),
            &[Complex64::new(3.0, 0.0), Complex64::new(1.0, 0.0)],
        );

        let rotation = Matrix::<f64>::new(2, 2, vec![0.0, -1.0, 1.0, 0.0]).unwrap();
        assert_eigenvalues_match(
            rotation.into_complex().eigenvalues().unwrap(),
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
            rectangular.into_complex().eigenvalues().unwrap_err(),
            TensorErrors::NonSquareMatrix
        );
    }

    #[test]
    fn complex32_eigendecomposition_satisfies_av_eq_lambda_v() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let c = Complex32::new;
        let a = Matrix::new(
            2,
            2,
            vec![c(4.0, 0.0), c(2.0, -1.0), c(2.0, 1.0), c(4.0, 0.0)],
        )
        .unwrap();
        let Eigen { values, vectors } = a.clone().eigendecompose().unwrap();
        // This Hermitian matrix has eigenvalues 4 ± √5.
        let mut sorted = values.iter().map(|x| x.re).collect::<Vec<f32>>();
        sorted.sort_by(f32::total_cmp);
        assert!(sorted[0].approx_eq(&(4.0 - 5f32.sqrt()), tol));
        assert!(sorted[1].approx_eq(&(4.0 + 5f32.sqrt()), tol));
        for (i, value) in values.iter().enumerate() {
            let v = vectors.slice(0..2, i..i + 1).unwrap().clone_into_matrix();
            assert!(a
                .clone()
                .mat_mul(v.clone())
                .unwrap()
                .approx_eq(&(v * *value), tol));
        }

        // Real matrices go through `into_complex`.
        let rotation = Matrix::<f32>::new(2, 2, vec![0.0, -1.0, 1.0, 0.0]).unwrap();
        let mut values = rotation.into_complex().eigenvalues().unwrap();
        values.sort_by(|x, y| x.im.total_cmp(&y.im));
        assert!(values[0].approx_eq(&c(0.0, -1.0), tol));
        assert!(values[1].approx_eq(&c(0.0, 1.0), tol));
    }

    #[test]
    fn eigenvalues_do_not_depend_on_scale() {
        let a =
            Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        let mut expected = a.clone().into_complex().eigenvalues().unwrap();
        expected.sort_by(|x, y| x.re.total_cmp(&y.re));

        for scale in [1e-30, 1e-12, 1e12, 1e30] {
            let mut values = (a.clone() * scale).into_complex().eigenvalues().unwrap();
            values.sort_by(|x, y| x.re.total_cmp(&y.re));
            for (value, expected) in values.iter().zip(&expected) {
                assert!((value / scale).approx_eq(expected, Tol::absolute(1e-12)));
            }
        }
    }

    #[test]
    fn eigendecompose_finds_independent_eigenvectors_for_non_defective_repeated_eigenvalues() {
        // A = Q diag(1, 1, 2) Q^T for an orthogonal Q, so the repeated eigenvalue has a
        // two-dimensional eigenspace even though rounding makes the Schur form slightly inexact.
        let q = Matrix::<f64>::new(
            3,
            3,
            vec![0.6, -0.8, 0.0, 0.48, 0.36, -0.8, 0.64, 0.48, 0.6],
        )
        .unwrap();
        let d =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0]).unwrap();
        let m = q
            .clone()
            .mat_mul(d)
            .unwrap()
            .mat_mul(q.transpose())
            .unwrap()
            .into_complex();

        let Eigen { values, vectors } = m.clone().eigendecompose().unwrap();
        assert_eq!(vectors.clone().transformation_rank(), 3);
        for (i, value) in values.iter().enumerate() {
            let v = vectors.slice(0..3, i..i + 1).unwrap().clone_into_matrix();
            assert!(m
                .clone()
                .mat_mul(v.clone())
                .unwrap()
                .approx_eq(&(v * *value), Tol::absolute(1e-12)));
        }
    }
}
