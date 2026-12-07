use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use float_cmp::approx_eq;
use num::complex::{Complex64, ComplexFloat};

/// Computes the Gram-Schmidt orthogonalisation of a set of vectors.
/// The matrix `vectors` is expected to be a 2D array where each column represents a vector.
/// Returns a matrix where the columns are the orthogonal vectors.
/// This fails if the input is not square or if the vectors are linearly dependent.
///
/// ```
/// use num::complex::Complex64;
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::gram_schmidt::gram_schmidt_c64;
///
/// let vectors = Matrix::new(2, 2, vec![
///     Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0),
///     Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0),
/// ]).unwrap();
/// let orthonormal = gram_schmidt_c64(vectors).unwrap();
/// assert_eq!((orthonormal.rows(), orthonormal.cols()), (2, 2));
/// ```
pub fn gram_schmidt_c64(vectors: Matrix<Complex64>) -> Result<Matrix<Complex64>, TensorErrors> {
    if !vectors.is_square() {
        return Err(TensorErrors::NonSquareMatrix);
    }

    let ord = vectors.rows;

    if ord == 0 {
        return Ok(vectors);
    }

    let conj_transpose = vectors.clone().conj_transpose_mt();
    let dot_products =
        // SAFETY: Both operands are square with the same order, so their inner dimensions match.
        unsafe { conj_transpose.clone().mat_mul_unchecked_mt(vectors) };
    let adjoined =
        // SAFETY: Both matrices have `ord` columns.
        unsafe { dot_products.concat_along_rows_unchecked(conj_transpose) };
    // Note this REF reduction does not normalise the rows and only forward eliminates.
    let mut ref_form = adjoined.row_echelon();

    // Check the invertibility of the matrix by checking if any diagonal element is zero.
    for i in 0..ord {
        if approx_eq!(
            f64,
            0.0,
            // SAFETY: `i < ord`, and `ref_form` has `2 * ord` rows and columns.
            unsafe { ref_form.get_unchecked((i, i)) }.abs()
        ) {
            return Err(TensorErrors::DeterminantZero);
        }
    }

    // Normalise the rows of the right half of the matrix to get orthonormal vectors.
    for i in 0..ord {
        // The diagonal entries of the LHS square end up being the squared norms of the orthogonalised vectors.
        // We take only the real part of the diagonal entry to remove any possible tiny errors,
        // as the number should be real, but due to floating-point arithmetic, there could be a small imaginary part.
        let mag =
            // SAFETY: `i < ord`, and `ref_form` has `2 * ord` rows and columns.
            unsafe { ref_form.get_unchecked((i, i)).re }.sqrt();

        // SAFETY: `i < ord`; the selected row and right-half columns are within `ref_form`.
        let mut row = unsafe { ref_form.slice_unchecked_mut(i..i + 1, ord..ord + ord) };
        row.iter_mut().for_each(|x| *x /= mag);
    }

    // The right half is the orthogonalised vectors.

    // SAFETY: `ref_form` is `2 * ord` square, so the right-half range is in bounds.
    let right_half = unsafe { ref_form.slice_unchecked(0..ord, ord..ord + ord) };
    Ok(right_half.clone_into_matrix().conj_transpose_mt())
}

/// Computes the Gram-Schmidt orthogonalisation of a set of vectors.
/// The matrix `vectors` is expected to be a 2D array where each column represents a vector.
/// Returns a matrix where the columns are the orthogonal vectors.
/// This fails if the input is not square or if the vectors are linearly dependent.
///
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::gram_schmidt::gram_schmidt_f64;
///
/// let vectors = Matrix::new(2, 2, vec![1.0, 1.0, 0.0, 1.0]).unwrap();
/// let orthonormal = gram_schmidt_f64(vectors).unwrap();
/// assert_eq!((orthonormal.rows(), orthonormal.cols()), (2, 2));
/// assert!(gram_schmidt_f64(Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap()).is_err());
/// ```
pub fn gram_schmidt_f64(vectors: Matrix<f64>) -> Result<Matrix<f64>, TensorErrors> {
    if !vectors.is_square() {
        return Err(TensorErrors::NonSquareMatrix);
    }

    let ord = vectors.rows;

    if ord == 0 {
        return Ok(vectors);
    }

    let transpose = vectors.clone().transpose_mt();
    let dot_products =
        // SAFETY: Both operands are square with the same order, so their inner dimensions match.
        unsafe { transpose.clone().mat_mul_unchecked_mt(vectors) };
    let adjoined =
        // SAFETY: Both matrices have `ord` columns.
        unsafe { dot_products.concat_along_rows_unchecked(transpose) };
    // Note this REF reduction does not normalise the rows and only forward eliminates.
    let mut ref_form = adjoined.row_echelon();

    // Check the invertibility of the matrix by checking if any diagonal element is zero.
    for i in 0..ord {
        if approx_eq!(
            f64,
            0.0,
            // SAFETY: `i < ord`, and `ref_form` has `2 * ord` rows and columns.
            unsafe { *ref_form.get_unchecked((i, i)) }
        ) {
            return Err(TensorErrors::DeterminantZero);
        }
    }

    // Normalise the rows of the right half of the matrix to get orthonormal vectors.
    for i in 0..ord {
        // The diagonal entries of the LHS square end up being the squared norms of the orthogonalised vectors.
        let mag =
            // SAFETY: `i < ord`, and `ref_form` has `2 * ord` rows and columns.
            unsafe { ref_form.get_unchecked((i, i)) }.sqrt();

        // SAFETY: `i < ord`; the selected row and right-half columns are within `ref_form`.
        let mut row = unsafe { ref_form.slice_unchecked_mut(i..i + 1, ord..ord + ord) };
        row.iter_mut().for_each(|x| *x /= mag);
    }

    // The right half is the orthogonalised vectors.

    // SAFETY: `ref_form` is `2 * ord` square, so the right-half range is in bounds.
    let right_half = unsafe { ref_form.slice_unchecked(0..ord, ord..ord + ord) };
    Ok(right_half.clone_into_matrix().transpose_mt())
}

#[cfg(test)]
mod gram_schmidt_tests {
    use crate::definitions::errors::TensorErrors;
    use crate::definitions::matrix::Matrix;
    use crate::math::gram_schmidt::{gram_schmidt_c64, gram_schmidt_f64};
    use crate::utilities::matrix::identity;
    use float_cmp::approx_eq;
    use num::complex::Complex64;

    #[test]
    fn invalid_gram_schmidt_non_square() {
        let vectors = Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let result = gram_schmidt_f64(vectors);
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
        let result = gram_schmidt_c64(vectors);
        assert!(matches!(result.unwrap_err(), TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn gram_schmidt_invalid_linearly_dependent() {
        let vectors = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
        let result = gram_schmidt_f64(vectors.clone());
        assert!(matches!(result.unwrap_err(), TensorErrors::DeterminantZero));

        let result2 = gram_schmidt_c64(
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
        let orthogonal_vectors = gram_schmidt_f64(vectors.clone()).unwrap();
        let dot_product = orthogonal_vectors
            .clone()
            .transpose_mt()
            .mat_mul_mt(orthogonal_vectors.clone())
            .unwrap();
        let id = identity::<f64>(3);
        assert!(approx_eq!(Matrix<f64>, dot_product, id, epsilon = 1e-10));

        let vectors_c64 = vectors
            .map(Complex64::from)
            .map(|x| Complex64 { re: x.re, im: x.re });
        let orthogonal_vectors_c64 = gram_schmidt_c64(vectors_c64.clone()).unwrap();
        let dot_product_c64 = orthogonal_vectors_c64
            .clone()
            .conj_transpose_mt()
            .mat_mul_mt(orthogonal_vectors_c64.clone())
            .unwrap();
        let id_c64 = identity::<Complex64>(3);
        assert!(approx_eq!(
            Matrix<Complex64>,
            dot_product_c64,
            id_c64,
            epsilon = 1e-10
        ));
    }

    #[test]
    fn gram_schmidt_empty() {
        let vectors = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        let orthogonal_vectors = gram_schmidt_f64(vectors.clone()).unwrap();
        assert_eq!(orthogonal_vectors.rows, 0);
        assert_eq!(orthogonal_vectors.cols, 0);

        let vectors_c64 = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();
        let orthogonal_vectors_c64 = gram_schmidt_c64(vectors_c64.clone()).unwrap();
        assert_eq!(orthogonal_vectors_c64.rows, 0);
        assert_eq!(orthogonal_vectors_c64.cols, 0);
    }
}
