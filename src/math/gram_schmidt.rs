use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;
use crate::math::householder::Qr;

/// Computes the Gram-Schmidt orthogonalisation of a set of vectors.
/// The matrix `vectors` is expected to be a 2D array where each column represents a vector.
/// Returns a matrix where the columns are the orthogonal vectors.
/// This fails if the input is not square or if the vectors are linearly dependent.
///
/// The vectors are computed from a Householder QR decomposition rather than by subtracting
/// projections. They are the same vectors as the Gram-Schmidt process gives, but stay orthonormal
/// to working precision even when the input vectors are close to linearly dependent.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::gram_schmidt::gram_schmidt;
///
/// let vectors = Matrix::new(2, 2, vec![1.0, 1.0, 0.0, 1.0]).unwrap();
/// let orthonormal = gram_schmidt(vectors).unwrap();
/// assert_eq!((orthonormal.rows(), orthonormal.cols()), (2, 2));
/// assert!(gram_schmidt(Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap()).is_err());
/// ```
///
/// ```
/// use num::complex::Complex64;
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::gram_schmidt::gram_schmidt;
///
/// let vectors = Matrix::new(2, 2, vec![
///     Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0),
///     Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0),
/// ]).unwrap();
/// let orthonormal = gram_schmidt(vectors).unwrap();
/// assert_eq!((orthonormal.rows(), orthonormal.cols()), (2, 2));
/// ```
pub fn gram_schmidt<T: Scalar>(vectors: Matrix<T>) -> Result<Matrix<T>, TensorErrors> {
    let ord = vectors.square_order()?;

    if ord == 0 {
        return Ok(vectors);
    }

    let tolerance = vectors.rank_tolerance();

    // Gram-Schmidt computes the QR decomposition A = QR whose R has a positive real diagonal,
    // and that decomposition is unique when the columns of A are independent. Any other QR
    // decomposition A = Q'R' differs from it only by the phase of each column: with
    // d_k = r'_kk / |r'_kk|, multiplying column k of Q' by d_k (and row k of R' by conj(d_k)) makes
    // the diagonal of R positive, giving the Gram-Schmidt vectors. Note that the columns of Q' are
    // already unit vectors, so they do not need to be normalised.
    let Qr { mut q, r } = vectors.householder();

    for k in 0..ord {
        // SAFETY: `k < ord` and `r` is `ord × ord`.
        let r_kk = unsafe { *r.get_unchecked((k, k)) };

        // |r_kk| is the distance from the k-th vector to the span of the vectors before it, so
        // the vectors are linearly dependent if it is negligible.
        if tolerance.negligible(r_kk.abs()) {
            return Err(TensorErrors::DeterminantZero);
        }

        // This is exactly ±1 for real values.
        let phase = r_kk / r_kk.abs();
        for row in 0..ord {
            // SAFETY: `row < ord`, `k < ord` and `q` is `ord × ord`.
            unsafe { *q.get_unchecked_mut((row, k)) *= phase };
        }
    }

    Ok(q)
}

#[cfg(test)]
mod gram_schmidt_tests {
    use crate::definitions::errors::TensorErrors;
    use crate::definitions::matrix::Matrix;
    use crate::math::gram_schmidt::gram_schmidt;
    use num::complex::Complex64;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};

    #[test]
    fn invalid_gram_schmidt_non_square() {
        let vectors = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = gram_schmidt(vectors);
        assert!(matches!(result.unwrap_err(), TensorErrors::NonSquareMatrix));

        let vectors = Matrix::<Complex64>::new(
            2,
            3,
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let result = gram_schmidt(vectors);
        assert!(matches!(result.unwrap_err(), TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn gram_schmidt_invalid_linearly_dependent() {
        let vectors = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        let result = gram_schmidt(vectors.clone());
        assert!(matches!(result.unwrap_err(), TensorErrors::DeterminantZero));

        let result2 = gram_schmidt(
            vectors
                .map(Complex64::from)
                .map(|x| Complex64 { re: x.re, im: x.re }),
        );
        assert!(matches!(
            result2.unwrap_err(),
            TensorErrors::DeterminantZero
        ));
    }

    #[test]
    fn gram_schmidt_is_orthogonal() {
        let vectors =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        let orthogonal_vectors = gram_schmidt(vectors.clone()).unwrap();
        let dot_product = orthogonal_vectors
            .clone()
            .transpose_mt()
            .mat_mul_mt(orthogonal_vectors.clone())
            .unwrap();
        let id = Matrix::identity(3);
        assert!(dot_product.approx_eq(&id, Tol::absolute(1e-10)));

        let vectors_c64 = vectors
            .map(Complex64::from)
            .map(|x| Complex64 { re: x.re, im: x.re });
        let orthogonal_vectors_c64 = gram_schmidt(vectors_c64.clone()).unwrap();
        let dot_product_c64 = orthogonal_vectors_c64
            .clone()
            .conj_transpose_mt()
            .mat_mul_mt(orthogonal_vectors_c64.clone())
            .unwrap();
        let id_c64 = Matrix::identity(3);
        assert!(dot_product_c64.approx_eq(&id_c64, Tol::absolute(1e-10)));
    }

    #[test]
    fn gram_schmidt_empty() {
        let vectors = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        let orthogonal_vectors = gram_schmidt(vectors.clone()).unwrap();
        assert_eq!(orthogonal_vectors.rows, 0);
        assert_eq!(orthogonal_vectors.cols, 0);

        let vectors_c64 = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        let orthogonal_vectors_c64 = gram_schmidt(vectors_c64.clone()).unwrap();
        assert_eq!(orthogonal_vectors_c64.rows, 0);
        assert_eq!(orthogonal_vectors_c64.cols, 0);
    }

    #[test]
    fn gram_schmidt_f32_and_complex32_is_orthonormal() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-5);
        let vectors =
            Matrix::<f32>::new(3, 3, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        let orthonormal = gram_schmidt(vectors.clone()).unwrap();
        assert!(orthonormal
            .clone()
            .transpose()
            .mat_mul(orthonormal)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));

        let vectors_c32 = vectors.map(|x| Complex32::new(x, x));
        let orthonormal = gram_schmidt(vectors_c32).unwrap();
        assert!(orthonormal
            .clone()
            .conj_transpose()
            .mat_mul(orthonormal)
            .unwrap()
            .approx_eq(&Matrix::identity(3), tol));
    }

    #[test]
    fn gram_schmidt_does_not_depend_on_scale() {
        let vectors =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]).unwrap();
        for scale in [1e-30, 1e30] {
            let orthonormal = gram_schmidt(vectors.clone() * scale).unwrap();
            assert!(orthonormal
                .clone()
                .transpose()
                .mat_mul(orthonormal)
                .unwrap()
                .approx_eq(&Matrix::identity(3), Tol::absolute(1e-12)));
        }

        let dependent = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        for scale in [1e-30, 1e30] {
            assert!(matches!(
                gram_schmidt(dependent.clone() * scale),
                Err(TensorErrors::DeterminantZero)
            ));
        }
    }

    /// Checks that `q` is what Gram-Schmidt gives for `vectors`: `q` is unitary and
    /// `R = Q* A` is upper triangular with a positive real diagonal.
    fn assert_gram_schmidt_of(vectors: &Matrix<Complex64>, q: &Matrix<Complex64>, tol: f64) {
        let n = vectors.rows();
        let tol = Tol::absolute(tol);
        assert!(q
            .clone()
            .conj_transpose()
            .mat_mul(q.clone())
            .unwrap()
            .approx_eq(&Matrix::identity(n), tol));
        let r = q.clone().conj_transpose().mat_mul(vectors.clone()).unwrap();
        for row in 0..n {
            assert!(r[(row, row)].re > 0.0);
            assert!(r[(row, row)].im.approx_eq(&0.0, tol));
            for col in 0..row {
                assert!(r[(row, col)].approx_eq(&Complex64::ZERO, tol));
            }
        }
    }

    #[test]
    fn gram_schmidt_matches_the_gram_schmidt_process() {
        // This matrix needs row swaps if eliminating on the dot products, which used to give NaN.
        let real =
            Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        let q = gram_schmidt(real.clone()).unwrap();
        assert_gram_schmidt_of(&real.clone().into_complex(), &q.into_complex(), 1e-12);
        // The first vector is just normalised.
        let q = gram_schmidt(real).unwrap();
        let norm = 21f64.sqrt();
        assert!(q[(0, 0)].approx_eq(&(4.0 / norm), Tol::eps(4.0)));
        assert!(q[(1, 0)].approx_eq(&(1.0 / norm), Tol::eps(4.0)));
        assert!(q[(2, 0)].approx_eq(&(2.0 / norm), Tol::eps(4.0)));

        let c = Complex64::new;
        let complex = Matrix::new(
            3,
            3,
            vec![
                c(1.0, 1.0),
                c(2.0, 0.0),
                c(0.0, -1.0),
                c(3.0, 2.0),
                c(-1.0, 0.0),
                c(1.0, 1.0),
                c(0.5, -2.0),
                c(2.0, 2.0),
                c(1.0, 0.0),
            ],
        )
        .unwrap();
        let q = gram_schmidt(complex.clone()).unwrap();
        assert_gram_schmidt_of(&complex, &q, 1e-12);
    }

    #[test]
    fn gram_schmidt_stays_orthonormal_for_ill_conditioned_vectors() {
        // The 8 x 8 Hilbert matrix has condition number ~1.5e10, so any method whose loss of
        // orthogonality grows like eps * cond^2 would give no orthogonality at all.
        let n = 8;
        let hilbert = Matrix::<f64>::new(
            n,
            n,
            (0..n * n)
                .map(|i| 1.0 / ((i / n + i % n + 1) as f64))
                .collect(),
        )
        .unwrap();
        let q = gram_schmidt(hilbert.clone()).unwrap();
        assert!(q
            .clone()
            .transpose()
            .mat_mul(q.clone())
            .unwrap()
            .approx_eq(&Matrix::identity(n), Tol::absolute(1e-14)));
        assert_gram_schmidt_of(&hilbert.into_complex(), &q.into_complex(), 1e-10);
    }
}
