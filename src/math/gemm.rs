//! General matrix multiply-accumulate, as in BLAS's `gemm`: `C ← α·(A·B) + β·C`, updating `C`
//! in place.
//!
//! Available on a whole matrix ([`Matrix::gemm`]) or on a region of one
//! ([`MatrixSliceMut::gemm`]), with multi-threaded `_mt` forms.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::definitions::shape::Shape;
use crate::shape;
use crate::utilities::internal_functions::{dot_vectors, Beta};
use num::{One, Zero};
use rayon::iter::{IndexedParallelIterator, IntoParallelIterator};
use rayon::iter::{IntoParallelRefMutIterator, ParallelIterator};
use std::ops::{Add, AddAssign, Mul};

/// Checks that `m1 * m2` is defined and has the shape `(rows, cols)` of the output.
fn validate_gemm_shapes<T>(
    output_shape: Shape,
    rows: usize,
    cols: usize,
    m1: &Matrix<T>,
    m2: &Matrix<T>,
    op: &'static str,
) -> Result<(), TensorErrors> {
    if m1.cols != m2.rows {
        return Err(TensorErrors::IncompatibleShapes {
            shape_1: m1.shape(),
            shape_2: m2.shape(),
            op,
        });
    }

    if m1.rows != rows || m2.cols != cols {
        return Err(TensorErrors::IncompatibleShapes {
            shape_1: shape![m1.rows, m2.cols],
            shape_2: output_shape,
            op,
        });
    }

    Ok(())
}

/*
--------------------------------------------
GEMM functions
--------------------------------------------
*/

/// Matrix multiply-accumulate (`gemm`).
impl<T: Add<Output = T> + AddAssign + Mul<Output = T> + Zero + One + PartialEq + Clone> Matrix<T> {
    /// Computes the general matrix product update `self ← alpha·(m1·m2) + beta·self`, as in
    /// BLAS's `gemm`.
    ///
    /// Each entry becomes `alpha * (m1·m2)[(i, j)] + beta * self[(i, j)]`, with `alpha` and `beta`
    /// multiplying from the left (which only matters for non-commutative types). For example:
    /// * `alpha = 1, beta = 1` adds the product to `self`.
    /// * `alpha = -1, beta = 1` subtracts the product from `self`.
    /// * `alpha = 1, beta = 0` overwrites `self` with the product.
    ///
    /// As in BLAS, when `beta` is zero `self` is overwritten without being read, so a NaN or
    /// infinity already in `self` does not carry over. Likewise, when `alpha` is zero the product
    /// is not computed, and `self` is only scaled by `beta`.
    ///
    /// `m1` and `m2` are borrowed and left unchanged, so they can be reused across calls.
    ///
    /// This fails if the matrices are not multiplicatively compatible or if the product does not
    /// have the same shape as this matrix.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let left = Matrix::new(2, 1, vec![1, 2]).unwrap();
    /// let right = Matrix::new(1, 2, vec![3, 4]).unwrap();
    ///
    /// // Add the product
    /// let mut accumulator = Matrix::new(2, 2, vec![1, 1, 1, 1]).unwrap();
    /// accumulator.gemm(1, &left, &right, 1).unwrap();
    /// assert_eq!(accumulator, Matrix::new(2, 2, vec![4, 5, 7, 9]).unwrap());
    ///
    /// // Subtract twice the product from 10 times the matrix
    /// accumulator.gemm(-2, &left, &right, 10).unwrap();
    /// assert_eq!(accumulator, Matrix::new(2, 2, vec![34, 42, 58, 74]).unwrap());
    /// ```
    pub fn gemm(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) -> Result<(), TensorErrors> {
        validate_gemm_shapes(self.shape(), self.rows, self.cols, m1, m2, "gemm")?;

        // SAFETY: The preceding checks require compatible inner dimensions and match the product shape to `self`.
        unsafe { self.gemm_unchecked(alpha, m1, m2, beta) };
        Ok(())
    }

    /// Computes `self ← alpha·(m1·m2) + beta·self` without checking the shapes.
    ///
    /// # Safety
    /// `m1.cols` must equal `m2.rows`, and `(m1.rows, m2.cols)` must be the shape of `self`.
    pub(crate) unsafe fn gemm_unchecked(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) {
        debug_assert!(
            m1.cols() == m2.rows() && m1.rows() == self.rows() && m2.cols() == self.cols(),
            "gemm_unchecked: incompatible shapes {:?} = {:?} x {:?}",
            self.shape(),
            m1.shape(),
            m2.shape()
        );
        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.iter_mut().for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        let m2_transpose = m2.transpose();

        self.iter_rows_mut()
            .zip(m1.iter_rows())
            .for_each(|(out_row, row)| {
                out_row
                    .iter_mut()
                    .zip(m2_transpose.iter_rows())
                    .for_each(|(out, col)| {
                        beta_kind.update(out, &beta, alpha.clone() * dot_vectors(row, col));
                    })
            });
    }

    /// Computes the general matrix product update `self ← alpha·(m1·m2) + beta·self` using many
    /// threads. See [`Matrix::gemm`] for the details.
    ///
    /// This fails if the matrices are not multiplicatively compatible or if the product does not
    /// have the same shape as this matrix.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut accumulator = Matrix::new(1, 1, vec![1.0]).unwrap();
    /// accumulator.gemm_mt(
    ///     1.0,
    ///     &Matrix::new(1, 2, vec![1.0, 2.0]).unwrap(),
    ///     &Matrix::new(2, 1, vec![3.0, 4.0]).unwrap(),
    ///     1.0,
    /// ).unwrap();
    /// assert_eq!(accumulator[(0, 0)], 12.0);
    ///
    /// // A zero `beta` ignores what was in the matrix, even a NaN.
    /// let mut overwritten = Matrix::new(1, 1, vec![f64::NAN]).unwrap();
    /// overwritten.gemm_mt(
    ///     0.5,
    ///     &Matrix::new(1, 2, vec![1.0, 2.0]).unwrap(),
    ///     &Matrix::new(2, 1, vec![3.0, 4.0]).unwrap(),
    ///     0.0,
    /// ).unwrap();
    /// assert_eq!(overwritten[(0, 0)], 5.5);
    /// ```
    pub fn gemm_mt(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Send + Sync,
    {
        validate_gemm_shapes(self.shape(), self.rows, self.cols, m1, m2, "gemm_mt")?;

        // SAFETY: The preceding checks require compatible inner dimensions and match the product shape to `self`.
        unsafe { self.gemm_unchecked_mt(alpha, m1, m2, beta) };
        Ok(())
    }

    /// Computes `self ← alpha·(m1·m2) + beta·self` using many threads without checking the shapes.
    ///
    /// # Safety
    /// `m1.cols` must equal `m2.rows`, and `(m1.rows, m2.cols)` must be the shape of `self`.
    pub(crate) unsafe fn gemm_unchecked_mt(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) where
        T: Send + Sync,
    {
        debug_assert!(
            m1.cols() == m2.rows() && m1.rows() == self.rows() && m2.cols() == self.cols(),
            "gemm_unchecked_mt: incompatible shapes {:?} = {:?} x {:?}",
            self.shape(),
            m1.shape(),
            m2.shape()
        );
        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.par_iter_mut()
                .for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        let m2_transpose = m2.transpose_mt();

        self.par_iter_rows_mut()
            .zip(m1.par_iter_rows())
            .for_each(|(out_row, row)| {
                out_row
                    .par_iter_mut()
                    .zip(m2_transpose.par_iter_rows())
                    .for_each(|(out, col)| {
                        beta_kind.update(out, &beta, alpha.clone() * dot_vectors(row, col));
                    })
            });
    }
}

/// Matrix multiply-accumulate (`gemm`) into a region of a matrix.
impl<T: Add<Output = T> + AddAssign + Mul<Output = T> + Zero + One + PartialEq + Clone>
    MatrixSliceMut<'_, T>
{
    /// Computes the general matrix product update `self ← alpha·(m1·m2) + beta·self` on this
    /// matrix slice, as in BLAS's `gemm`. See [`Matrix::gemm`] for the details.
    ///
    /// This fails if the matrices are not multiplicatively compatible or if the product does not
    /// have the same shape as this matrix slice.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut backing = Matrix::new(2, 2, vec![1, 0, 0, 0]).unwrap();
    /// backing.slice_mut(0..1, 0..1).unwrap()
    ///     .gemm(1, &Matrix::new(1, 1, vec![2]).unwrap(), &Matrix::new(1, 1, vec![3]).unwrap(), 1)
    ///     .unwrap();
    /// assert_eq!(backing[(0, 0)], 7);
    ///
    /// backing.slice_mut(0..1, 0..1).unwrap()
    ///     .gemm(-1, &Matrix::new(1, 1, vec![2]).unwrap(), &Matrix::new(1, 1, vec![3]).unwrap(), 1)
    ///     .unwrap();
    /// assert_eq!(backing[(0, 0)], 1);
    /// ```
    pub fn gemm(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) -> Result<(), TensorErrors> {
        validate_gemm_shapes(self.shape(), self.rows(), self.cols(), m1, m2, "gemm")?;

        // SAFETY: The preceding checks require compatible inner dimensions and match the product shape to `self`.
        unsafe { self.gemm_unchecked(alpha, m1, m2, beta) };
        Ok(())
    }

    /// Computes `self ← alpha·(m1·m2) + beta·self` on this matrix slice without checking the
    /// shapes.
    ///
    /// # Safety
    /// `m1.cols` must equal `m2.rows`, and `(m1.rows, m2.cols)` must be the shape of `self`.
    pub(crate) unsafe fn gemm_unchecked(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) {
        debug_assert!(
            m1.cols() == m2.rows() && m1.rows() == self.rows() && m2.cols() == self.cols(),
            "gemm_unchecked: incompatible shapes {:?} = {:?} x {:?}",
            self.shape(),
            m1.shape(),
            m2.shape()
        );
        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.iter_mut().for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        let m2_transpose = m2.transpose();

        self.iter_rows_mut()
            .zip(m1.iter_rows())
            .for_each(|(out_row, row)| {
                out_row
                    .iter_mut()
                    .zip(m2_transpose.iter_rows())
                    .for_each(|(out, col)| {
                        beta_kind.update(out, &beta, alpha.clone() * dot_vectors(row, col));
                    })
            });
    }

    /// Computes the general matrix product update `self ← alpha·(m1·m2) + beta·self` on this
    /// matrix slice using many threads. See [`Matrix::gemm`] for the details.
    ///
    /// This fails if the matrices are not multiplicatively compatible or if the product does not
    /// have the same shape as this matrix slice.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut backing = Matrix::new(1, 1, vec![10.0]).unwrap();
    /// backing.slice_mut(0..1, 0..1).unwrap().gemm_mt(
    ///     -1.0,
    ///     &Matrix::new(1, 1, vec![2.0]).unwrap(),
    ///     &Matrix::new(1, 1, vec![3.0]).unwrap(),
    ///     1.0,
    /// ).unwrap();
    /// assert_eq!(backing[(0, 0)], 4.0);
    /// ```
    pub fn gemm_mt(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Send + Sync,
    {
        validate_gemm_shapes(self.shape(), self.rows(), self.cols(), m1, m2, "gemm_mt")?;

        // SAFETY: The preceding checks require compatible inner dimensions and match the product shape to `self`.
        unsafe { self.gemm_unchecked_mt(alpha, m1, m2, beta) };
        Ok(())
    }

    /// Computes `self ← alpha·(m1·m2) + beta·self` on this matrix slice using many threads
    /// without checking the shapes.
    ///
    /// # Safety
    /// `m1.cols` must equal `m2.rows`, and `(m1.rows, m2.cols)` must be the shape of `self`.
    pub(crate) unsafe fn gemm_unchecked_mt(
        &mut self,
        alpha: T,
        m1: &Matrix<T>,
        m2: &Matrix<T>,
        beta: T,
    ) where
        T: Send + Sync,
    {
        debug_assert!(
            m1.cols() == m2.rows() && m1.rows() == self.rows() && m2.cols() == self.cols(),
            "gemm_unchecked_mt: incompatible shapes {:?} = {:?} x {:?}",
            self.shape(),
            m1.shape(),
            m2.shape()
        );
        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.par_iter_mut()
                .for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        let m2_transpose = m2.transpose_mt();

        self.par_iter_rows_mut()
            .zip(m1.par_iter_rows())
            .for_each(|(out_row, row)| {
                out_row
                    .into_par_iter()
                    .zip(m2_transpose.par_iter_rows())
                    .for_each(|(out, col)| {
                        beta_kind.update(out, &beta, alpha.clone() * dot_vectors(row, col));
                    })
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn operands() -> (Matrix<i32>, Matrix<i32>) {
        (
            Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap(),
            Matrix::new(2, 2, vec![5, 6, 7, 8]).unwrap(),
        )
    }

    #[test]
    fn gemm_leaves_both_operands_unchanged() {
        let (left, right) = operands();
        let (left_before, right_before) = (left.clone(), right.clone());

        let mut output = Matrix::new(2, 2, vec![0, 0, 0, 0]).unwrap();
        output.gemm(1, &left, &right, 0).unwrap();
        output.gemm_mt(1, &left, &right, 1).unwrap();
        let mut backing = Matrix::new(3, 3, vec![0; 9]).unwrap();
        let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
        slice.gemm(1, &left, &right, 0).unwrap();
        slice.gemm_mt(1, &left, &right, 1).unwrap();

        assert_eq!(left, left_before);
        assert_eq!(right, right_before);
        // Each target received the product twice.
        assert_eq!(output.elements(), &[38, 44, 86, 100]);
        assert_eq!(backing.elements(), &[0, 0, 0, 0, 38, 44, 0, 86, 100]);

        // The same matrix may be both operands.
        let mut squared = Matrix::new(2, 2, vec![0, 0, 0, 0]).unwrap();
        squared.gemm(1, &left, &left, 0).unwrap();
        assert_eq!(squared.elements(), &[7, 10, 15, 22]);
    }

    #[test]
    fn matrix_gemm_add_and_sub_serial_and_parallel() {
        let (left, right) = operands();
        let mut output = Matrix::new(2, 2, vec![10, 10, 10, 10]).unwrap();
        output.gemm(1, &left, &right, 1).unwrap();
        assert_eq!(output.elements(), &[29, 32, 53, 60]);
        output.gemm(-1, &left, &right, 1).unwrap();
        assert_eq!(output.elements(), &[10, 10, 10, 10]);

        output.gemm_mt(1, &left, &right, 1).unwrap();
        assert_eq!(output.elements(), &[29, 32, 53, 60]);
        output.gemm_mt(-1, &left, &right, 1).unwrap();
        assert_eq!(output.elements(), &[10, 10, 10, 10]);

        let mut empty = Matrix::<i32>::new(0, 2, vec![]).unwrap();
        empty
            .gemm(
                1,
                &Matrix::new(0, 3, vec![]).unwrap(),
                &Matrix::new(3, 2, vec![0; 6]).unwrap(),
                1,
            )
            .unwrap();
        empty
            .gemm_mt(
                -1,
                &Matrix::new(0, 3, vec![]).unwrap(),
                &Matrix::new(3, 2, vec![0; 6]).unwrap(),
                1,
            )
            .unwrap();
        assert!(empty.elements().is_empty());

        assert!(matches!(
            output.gemm(
                1,
                &Matrix::new(2, 3, vec![0; 6]).unwrap(),
                &Matrix::new(2, 2, vec![0; 4]).unwrap(),
                1
            ),
            Err(TensorErrors::IncompatibleShapes { op: "gemm", .. })
        ));
        assert!(matches!(
            output.gemm_mt(
                -1,
                &Matrix::new(2, 2, vec![0; 4]).unwrap(),
                &Matrix::new(2, 3, vec![0; 6]).unwrap(),
                1
            ),
            Err(TensorErrors::IncompatibleShapes { op: "gemm_mt", .. })
        ));
        // A failed update leaves the matrix untouched.
        assert_eq!(output.elements(), &[10, 10, 10, 10]);
    }

    #[test]
    fn matrix_slice_gemm_add_and_sub_serial_and_parallel() {
        let (left, right) = operands();
        let mut backing = Matrix::new(4, 4, vec![0; 16]).unwrap();
        {
            let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
            slice.gemm(1, &left, &right, 1).unwrap();
            assert_eq!(slice.clone_into_matrix().elements(), &[19, 22, 43, 50]);
            slice.gemm(-1, &left, &right, 1).unwrap();
            assert_eq!(slice.clone_into_matrix().elements(), &[0, 0, 0, 0]);
            slice.gemm_mt(1, &left, &right, 1).unwrap();
            slice.gemm_mt(-1, &left, &right, 1).unwrap();
            assert_eq!(slice.clone_into_matrix().elements(), &[0, 0, 0, 0]);

            assert!(matches!(
                slice.gemm(
                    1,
                    &Matrix::new(2, 3, vec![0; 6]).unwrap(),
                    &Matrix::new(2, 2, vec![0; 4]).unwrap(),
                    1
                ),
                Err(TensorErrors::IncompatibleShapes { .. })
            ));
            assert!(matches!(
                slice.gemm_mt(
                    -1,
                    &Matrix::new(2, 2, vec![0; 4]).unwrap(),
                    &Matrix::new(2, 3, vec![0; 6]).unwrap(),
                    1
                ),
                Err(TensorErrors::IncompatibleShapes { .. })
            ));
        }
        assert_eq!(backing.elements().len(), 16);
    }

    #[test]
    fn gemm_scales_by_alpha_and_beta_serial_parallel_and_slices() {
        let (left, right) = operands();
        let start = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        // 3 * [[19, 22], [43, 50]] - 2 * [[1, 2], [3, 4]]
        let expected = [55, 62, 123, 142];

        let mut serial = start.clone();
        serial.gemm(3, &left, &right, -2).unwrap();
        assert_eq!(serial.elements(), &expected);

        let mut parallel = start.clone();
        parallel.gemm_mt(3, &left, &right, -2).unwrap();
        assert_eq!(parallel.elements(), &expected);

        let mut backing = Matrix::new(4, 4, vec![7; 16]).unwrap();
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .set_all(&start)
            .unwrap();
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .gemm(3, &left, &right, -2)
            .unwrap();
        assert_eq!(
            backing
                .slice(1..3, 1..3)
                .unwrap()
                .clone_into_matrix()
                .elements(),
            &expected
        );
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .set_all(&start)
            .unwrap();
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .gemm_mt(3, &left, &right, -2)
            .unwrap();
        assert_eq!(
            backing
                .slice(1..3, 1..3)
                .unwrap()
                .clone_into_matrix()
                .elements(),
            &expected
        );
        // Entries outside the slice are untouched.
        assert_eq!(backing.elements().iter().filter(|&&x| x == 7).count(), 12);
    }

    #[test]
    fn gemm_with_zero_beta_overwrites_without_reading_the_output() {
        let left = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let right = Matrix::new(2, 2, vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let expected = [9.5, 11.0, 21.5, 25.0];

        let mut serial =
            Matrix::new(2, 2, vec![f64::NAN, f64::INFINITY, -f64::INFINITY, 1.0]).unwrap();
        serial.gemm(0.5, &left, &right, 0.0).unwrap();
        assert_eq!(serial.elements(), &expected);

        let mut parallel =
            Matrix::new(2, 2, vec![f64::NAN, f64::INFINITY, -f64::INFINITY, 1.0]).unwrap();
        parallel.gemm_mt(0.5, &left, &right, 0.0).unwrap();
        assert_eq!(parallel.elements(), &expected);

        let mut backing = Matrix::new(3, 3, vec![f64::NAN; 9]).unwrap();
        backing
            .slice_mut(0..2, 1..3)
            .unwrap()
            .gemm(0.5, &left, &right, 0.0)
            .unwrap();
        assert_eq!(
            backing
                .slice(0..2, 1..3)
                .unwrap()
                .clone_into_matrix()
                .elements(),
            &expected
        );
        let mut backing = Matrix::new(3, 3, vec![f64::NAN; 9]).unwrap();
        backing
            .slice_mut(1..3, 0..2)
            .unwrap()
            .gemm_mt(0.5, &left, &right, 0.0)
            .unwrap();
        assert_eq!(
            backing
                .slice(1..3, 0..2)
                .unwrap()
                .clone_into_matrix()
                .elements(),
            &expected
        );
    }

    #[test]
    fn gemm_with_zero_alpha_only_scales_the_output() {
        // With alpha = 0 the product is never formed, so NaNs in the operands do not carry over.
        let left = Matrix::new(2, 2, vec![f64::NAN; 4]).unwrap();
        let right = Matrix::new(2, 2, vec![f64::INFINITY; 4]).unwrap();

        let mut serial = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        serial.gemm(0.0, &left, &right, 2.0).unwrap();
        assert_eq!(serial.elements(), &[2.0, 4.0, 6.0, 8.0]);
        serial.gemm_mt(0.0, &left, &right, 1.0).unwrap();
        assert_eq!(serial.elements(), &[2.0, 4.0, 6.0, 8.0]);
        serial.gemm_mt(0.0, &left, &right, -0.5).unwrap();
        assert_eq!(serial.elements(), &[-1.0, -2.0, -3.0, -4.0]);
        serial.gemm(0.0, &left, &right, 0.0).unwrap();
        assert_eq!(serial.elements(), &[0.0; 4]);

        let mut backing = Matrix::new(3, 3, vec![1.0; 9]).unwrap();
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .gemm(0.0, &left, &right, 3.0)
            .unwrap();
        backing
            .slice_mut(0..2, 0..2)
            .unwrap()
            .gemm_mt(0.0, &left, &right, 0.0)
            .unwrap();
        assert_eq!(
            backing.elements(),
            &[0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 1.0, 3.0, 3.0]
        );
    }

    #[test]
    fn gemm_handles_zero_inner_and_empty_output_dimensions() {
        let mut output = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let left = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let right = Matrix::<i32>::new(0, 3, vec![]).unwrap();

        output.gemm(1, &left, &right, 1).unwrap();
        output.gemm_mt(-1, &left, &right, 1).unwrap();
        assert_eq!(output.elements(), &[1, 2, 3, 4, 5, 6]);
        // An empty inner dimension gives a zero product, so only the beta scaling remains.
        output.gemm(5, &left, &right, 2).unwrap();
        assert_eq!(output.elements(), &[2, 4, 6, 8, 10, 12]);
        output.gemm_mt(5, &left, &right, 0).unwrap();
        assert_eq!(output.elements(), &[0; 6]);

        let mut empty_rows = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        empty_rows
            .gemm_mt(
                1,
                &Matrix::new(0, 2, vec![]).unwrap(),
                &Matrix::new(2, 3, vec![1; 6]).unwrap(),
                1,
            )
            .unwrap();
        let mut empty_cols = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        empty_cols
            .gemm(
                -1,
                &Matrix::new(2, 3, vec![1; 6]).unwrap(),
                &Matrix::new(3, 0, vec![]).unwrap(),
                1,
            )
            .unwrap();
        assert!(empty_rows.elements().is_empty());
        assert!(empty_cols.elements().is_empty());

        let mut slice_backing = Matrix::new(4, 5, vec![9; 20]).unwrap();
        let mut slice = slice_backing.slice_mut(1..3, 1..4).unwrap();
        slice
            .gemm_mt(
                1,
                &Matrix::new(2, 0, vec![]).unwrap(),
                &Matrix::new(0, 3, vec![]).unwrap(),
                1,
            )
            .unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &[9; 6]);
    }
}

#[cfg(test)]
mod noncommutative_gemm_tests {
    use num::{One, Zero};
    use std::ops::{Add, AddAssign, Mul};

    use tensor_math::definitions::matrix::Matrix;

    /// A non-commutative (but associative) type: `NC(a, b)` is the map `x ↦ a·x + b`, and
    /// multiplication is composition.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct NC(i32, i32);

    impl Mul for NC {
        type Output = Self;
        fn mul(self, rhs: Self) -> Self {
            Self(self.0 * rhs.0, self.1 * rhs.0 + rhs.1)
        }
    }

    impl Add for NC {
        type Output = Self;
        fn add(self, rhs: Self) -> Self {
            Self(self.0 + rhs.0, self.1 + rhs.1)
        }
    }

    impl AddAssign for NC {
        fn add_assign(&mut self, rhs: Self) {
            self.0 += rhs.0;
            self.1 += rhs.1;
        }
    }

    impl Zero for NC {
        fn zero() -> Self {
            Self(0, 0)
        }

        fn is_zero(&self) -> bool {
            *self == Self::zero()
        }
    }

    impl One for NC {
        fn one() -> Self {
            Self(1, 0)
        }
    }

    fn nc(value: i32) -> NC {
        NC(value, 1)
    }

    fn operands() -> (Matrix<NC>, Matrix<NC>) {
        (
            Matrix::new(2, 3, vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)]).unwrap(),
            Matrix::new(3, 2, vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)]).unwrap(),
        )
    }

    fn expected() -> Matrix<NC> {
        Matrix::new(2, 2, vec![NC(58, 30), NC(64, 33), NC(139, 30), NC(154, 33)]).unwrap()
    }

    #[test]
    fn gemm_preserves_noncommutative_operand_order_serial_parallel_and_slices() {
        let (left, right) = operands();
        let expected = expected();
        let zeros = Matrix::new(2, 2, vec![NC::zero(); 4]).unwrap();

        let mut out = zeros.clone();
        out.gemm(NC::one(), &left, &right, NC::one()).unwrap();
        assert_eq!(out, expected);
        out.gemm(NC::one(), &left, &right, NC::zero()).unwrap();
        assert_eq!(out, expected);
        let mut out = zeros.clone();
        out.gemm_mt(NC::one(), &left, &right, NC::one()).unwrap();
        assert_eq!(out, expected);

        let mut backing = Matrix::new(4, 4, vec![NC::zero(); 16]).unwrap();
        let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
        slice.gemm(NC::one(), &left, &right, NC::one()).unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
        slice.gemm_mt(NC::one(), &left, &right, NC::zero()).unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
    }

    #[test]
    fn gemm_multiplies_by_alpha_and_beta_from_the_left() {
        let (left, right) = operands();
        let alpha = NC(2, 1);
        let beta = NC(3, 5);
        let start = Matrix::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();

        // Each entry is alpha * (left·right)[(i, j)] + beta * start[(i, j)], e.g.
        // NC(2, 1) * NC(58, 30) + NC(3, 5) * NC(1, 1) = NC(116, 88) + NC(3, 6).
        let expected = Matrix::new(
            2,
            2,
            vec![NC(119, 94), NC(134, 108), NC(287, 185), NC(320, 208)],
        )
        .unwrap();

        let mut serial = start.clone();
        serial
            .gemm(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(serial, expected);

        let mut parallel = start.clone();
        parallel
            .gemm_mt(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(parallel, expected);

        let mut backing = Matrix::new(3, 3, vec![NC::zero(); 9]).unwrap();
        let mut slice = backing.slice_mut(0..2, 0..2).unwrap();
        slice.set_all(&start).unwrap();
        slice
            .gemm(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
        slice.set_all(&start).unwrap();
        slice.gemm_mt(alpha, &left, &right, beta).unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
    }
}
