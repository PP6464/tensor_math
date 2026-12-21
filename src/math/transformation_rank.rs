use crate::definitions::matrix::Matrix;
use crate::definitions::traits::Scalar;

impl<T: Scalar> Matrix<T> {
    /// Gives the rank of the transformation represented by this matrix.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]).unwrap();
    /// assert_eq!(matrix.transformation_rank(), 1);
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
    /// assert_eq!(matrix.transformation_rank(), 1);
    /// ```
    pub fn transformation_rank(self) -> usize {
        self.tracked_row_echelon().pivots.len()
    }
}

#[cfg(test)]
mod transformation_rank_tests {
    use num::complex::Complex64;
    use tensor_math::definitions::matrix::Matrix;

    #[test]
    fn transformation_rank() {
        let m1: Matrix<f64> = Matrix::identity(3);
        assert_eq!(m1.transformation_rank(), 3);

        let mut m2 = Matrix::identity(4);
        m2.slice_mut(1..3, 0..4)
            .unwrap()
            .set_all(&Matrix::<f64>::zeros(2, 4))
            .unwrap();
        assert_eq!(m2.transformation_rank(), 2);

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
        assert_eq!(m3.transformation_rank(), 3);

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

        assert_eq!(m4.transformation_rank(), 2);

        let m5 = Matrix::<f64>::zeros(3, 3);
        assert_eq!(m5.transformation_rank(), 0);

        let m6 = Matrix::<Complex64>::zeros(3, 3);
        assert_eq!(m6.transformation_rank(), 0);
    }

    #[test]
    fn test_empty_matrices() {
        let m1 = Matrix::<f64>::zeros(0, 0);
        assert_eq!(m1.transformation_rank(), 0);

        let m2 = Matrix::<f64>::zeros(0, 3);
        assert_eq!(m2.transformation_rank(), 0);

        let m3 = Matrix::<f64>::zeros(3, 0);
        assert_eq!(m3.transformation_rank(), 0);
    }

    #[test]
    fn transformation_rank_f32_and_complex32() {
        use num::complex::Complex32;

        let full = Matrix::<f32>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert_eq!(full.transformation_rank(), 2);
        let deficient = Matrix::<f32>::new(2, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0]).unwrap();
        assert_eq!(deficient.transformation_rank(), 1);

        let c = Complex32::new;
        let complex_deficient = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, 0.0), c(0.0, 2.0), c(2.0, 2.0)],
        )
        .unwrap();
        assert_eq!(complex_deficient.transformation_rank(), 1);
    }

    #[test]
    fn transformation_rank_does_not_depend_on_scale() {
        let full =
            Matrix::<f64>::new(3, 3, vec![4.0, 1.0, 2.0, 1.0, 5.0, 3.0, 2.0, 3.0, 6.0]).unwrap();
        let deficient =
            Matrix::<f64>::new(3, 3, vec![1.0, 2.0, 3.0, 2.0, 4.0, 6.0, 1.0, 0.0, 1.0]).unwrap();
        for scale in [1e-30, 1e-12, 1.0, 1e12, 1e30] {
            assert_eq!((full.clone() * scale).transformation_rank(), 3);
            assert_eq!((deficient.clone() * scale).transformation_rank(), 2);
        }

        let full_f32 = full.map(|x| x as f32);
        let deficient_f32 = deficient.map(|x| x as f32);
        for scale in [1e-20f32, 1.0, 1e20] {
            assert_eq!((full_f32.clone() * scale).transformation_rank(), 3);
            assert_eq!((deficient_f32.clone() * scale).transformation_rank(), 2);
        }
    }
}
