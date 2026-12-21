use crate::definitions::approx_eq::Tol;
use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;

impl<T: Scalar> Matrix<T> {
    /// Gives the numerical rank of the transformation represented by this matrix (of shape
    /// (m, n)): the number of its singular values `σ_i` above `max(m, n) · eps · σ_0`, where
    /// `σ_0` is the largest one and `eps` the machine epsilon (the same cutoff as NumPy's
    /// `matrix_rank`).
    ///
    /// The singular values are a reliable measure of rank because each one is the distance, in
    /// the 2-norm, from the matrix to the nearest matrix of lower rank: so this counts the
    /// singular values that are not within rounding error of zero. Gaussian elimination is not
    /// rank-revealing in this way: a matrix can be within rounding error of a singular matrix
    /// while every pivot stays large.
    ///
    /// Returns [`TensorErrors::SVDDidNotConverge`] if computing the singular values fails.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]).unwrap();
    /// assert_eq!(matrix.transformation_rank().unwrap(), 1);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::ONE, Complex64::new(2.0, 0.0),
    ///     Complex64::new(2.0, 0.0), Complex64::new(4.0, 0.0),
    /// ]).unwrap();
    /// assert_eq!(matrix.transformation_rank().unwrap(), 1);
    /// ```
    pub fn transformation_rank(self) -> Result<usize, TensorErrors<T::Real>> {
        let tol = Tol::<T::Real>::eps(self.rows.max(self.cols) as f64);
        // Sorted in descending order, so the first value is the scale and the values above the
        // cutoff are a prefix. If the matrix is zero (or empty), every value is negligible
        // (against the absolute floor of `tol`) and the rank is 0.
        let sigma = self.singular_values()?;
        let Some(&largest) = sigma.first() else {
            return Ok(0);
        };
        Ok(sigma
            .iter()
            .take_while(|&&x| !tol.negligible(x, largest))
            .count())
    }
}

#[cfg(test)]
mod transformation_rank_tests {
    use num::complex::Complex64;
    use tensor_math::definitions::matrix::Matrix;

    #[test]
    fn transformation_rank() {
        let m1: Matrix<f64> = Matrix::identity(3);
        assert_eq!(m1.transformation_rank().unwrap(), 3);

        let mut m2 = Matrix::identity(4);
        m2.slice_mut(1..3, 0..4)
            .unwrap()
            .set_all(&Matrix::<f64>::zeros(2, 4))
            .unwrap();
        assert_eq!(m2.transformation_rank().unwrap(), 2);

        let m3 = Matrix::<Complex64>::new(
            3,
            4,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 3.0),
                Complex64::new(-4.0, 1.0),
                Complex64::new(3.2, -1.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 4.0),
                Complex64::new(-3.0, 0.0),
                Complex64::new(3.1, 1.5),
                Complex64::new(3.0, 1.0),
            ],
        )
        .unwrap();
        assert_eq!(m3.transformation_rank().unwrap(), 3);

        let m4 = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 3.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 4.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(3.0, 1.0),
            ],
        )
        .unwrap();

        assert_eq!(m4.transformation_rank().unwrap(), 2);

        let m5 = Matrix::<f64>::zeros(3, 3);
        assert_eq!(m5.transformation_rank().unwrap(), 0);

        let m6 = Matrix::<Complex64>::zeros(3, 3);
        assert_eq!(m6.transformation_rank().unwrap(), 0);
    }

    #[test]
    fn test_empty_matrices() {
        let m1 = Matrix::<f64>::zeros(0, 0);
        assert_eq!(m1.transformation_rank().unwrap(), 0);

        let m2 = Matrix::<f64>::zeros(0, 3);
        assert_eq!(m2.transformation_rank().unwrap(), 0);

        let m3 = Matrix::<f64>::zeros(3, 0);
        assert_eq!(m3.transformation_rank().unwrap(), 0);
    }

    #[test]
    fn transformation_rank_f32_and_complex32() {
        use num::complex::Complex32;

        let full = Matrix::<f32>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(full.transformation_rank().unwrap(), 2);
        let deficient = Matrix::<f32>::new(2, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]).unwrap();
        assert_eq!(deficient.transformation_rank().unwrap(), 1);

        let c = Complex32::new;
        let complex_deficient = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, 0.0), c(0.0, 2.0), c(2.0, 2.0)],
        )
        .unwrap();
        assert_eq!(complex_deficient.transformation_rank().unwrap(), 1);
    }

    #[test]
    fn transformation_rank_does_not_depend_on_scale() {
        let full =
            Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        let deficient =
            Matrix::<f64>::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0]).unwrap();
        for scale in [1e-30, 1e-12, 1.0, 1e12, 1e30] {
            assert_eq!((full.clone() * scale).transformation_rank().unwrap(), 3);
            assert_eq!(
                (deficient.clone() * scale).transformation_rank().unwrap(),
                2
            );
        }

        let full_f32 = full.map(|x| x as f32);
        let deficient_f32 = deficient.map(|x| x as f32);
        for scale in [1e-20f32, 1.0, 1e20] {
            assert_eq!((full_f32.clone() * scale).transformation_rank().unwrap(), 3);
            assert_eq!(
                (deficient_f32.clone() * scale)
                    .transformation_rank()
                    .unwrap(),
                2
            );
        }
    }
}

#[cfg(test)]
mod numerical_rank_tests {
    use tensor_math::definitions::matrix::Matrix;

    /// The n x n Kahan matrix: upper triangular, with row i equal to `s^i · (0, ..., 0, 1, -c,
    /// ..., -c)`, where `s = sqrt(1 - c²)`. Its smallest singular value is far smaller than any
    /// of its diagonal entries, which are the pivots of Gaussian elimination.
    fn kahan(n: usize, c: f64) -> Matrix<f64> {
        let s = (1.0 - c * c).sqrt();
        let mut elements = vec![0.0; n * n];
        for i in 0..n {
            let scale = s.powi(i as i32);
            elements[i * n + i] = scale;
            for j in i + 1..n {
                elements[i * n + j] = -c * scale;
            }
        }
        Matrix::new(n, n, elements).unwrap()
    }

    #[test]
    fn rank_finds_deficiency_that_elimination_misses() {
        // All of the pivots are at least 1.8e-4, but the smallest singular value is about
        // 1e-18, far below the cutoff of about 2e-13, and the next is about 2e-4: the matrix is
        // within rounding error of one of rank 99.
        let k = kahan(100, 0.4);
        let smallest_pivot = (0..100).map(|i| k[(i, i)]).fold(f64::INFINITY, f64::min);
        assert!(smallest_pivot > 1e-4);
        assert_eq!(k.transformation_rank().unwrap(), 99);
    }

    #[test]
    fn rank_of_a_product_of_rounded_factors() {
        // A 6 x 4 product of a 6 x 2 and a 2 x 4 matrix has rank 2, but rounding in the
        // product leaves the other singular values at about eps, not 0.
        let a = Matrix::<f64>::new(
            6,
            2,
            vec![
                0.3, 1.7, -2.1, 0.4, 1.1, 1.3, 0.7, -0.9, 2.3, 0.2, -0.6, 1.9,
            ],
        )
        .unwrap();
        let b = Matrix::<f64>::new(
            2,
            4,
            vec![1.0 / 3.0, 0.7, -1.9, 2.2, 1.4, -0.1, 0.9, 1.0 / 7.0],
        )
        .unwrap();
        let product = a.mat_mul(b).unwrap();
        assert_eq!(product.clone().transformation_rank().unwrap(), 2);
        assert_eq!(product.transpose().transformation_rank().unwrap(), 2);
    }

    #[test]
    fn rank_counts_small_but_meaningful_singular_values() {
        // diag(1, 1e-10, 0): 1e-10 is far above the cutoff of 3 eps, so it counts.
        let d =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1e-10, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert_eq!(d.transformation_rank().unwrap(), 2);
        // diag(1, 1e-17): 1e-17 is below the cutoff, so it does not.
        let d = Matrix::<f64>::new(2, 2, vec![1.0, 0.0, 0.0, 1e-17]).unwrap();
        assert_eq!(d.transformation_rank().unwrap(), 1);
    }
}
