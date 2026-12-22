//! Outer products and rank-1 updates.
//!
//! - [`outer_product`] returns the matrix `v1 v2ᵀ` of every pairing of two vectors.
//! - [`Matrix::rank1_update`] and [`MatrixSliceMut::rank1_update`] update a matrix in place:
//!   `A ← α·(v1 v2ᵀ) + β·A`, as in BLAS's `ger`.
//!
//! All have multi-threaded `_mt` forms.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::definitions::shape::Shape;
use crate::shape;
use crate::utilities::internal_functions::Beta;
use num::{One, Zero};
use rayon::iter::ParallelIterator;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefIterator, IntoParallelRefMutIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::{AddAssign, Mul};

fn validate_rank1_update_shape(
    matrix_shape: Shape,
    rows: usize,
    cols: usize,
    v1_len: usize,
    v2_len: usize,
) -> Result<(), TensorErrors> {
    if rows != v1_len || cols != v2_len {
        return Err(TensorErrors::IncompatibleShapes {
            shape_1: matrix_shape,
            shape_2: shape![v1_len, v2_len],
            op: "rank1_update",
        });
    }

    Ok(())
}

/*
--------------------------------------------
* Outer product functions
--------------------------------------------
*/

/// Computes the outer product of two vectors.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::outer_product::outer_product;
///
/// let product = outer_product(&[1, 2], &[3, 4, 5]);
/// assert_eq!(product, Matrix::new(2, 3, vec![3, 4, 5, 6, 8, 10]).unwrap());
/// ```
pub fn outer_product<T: Mul<Output = T> + Clone>(v1: &[T], v2: &[T]) -> Matrix<T> {
    let (l1, l2) = (v1.len(), v2.len());
    let mut elements = Vec::with_capacity(l1 * l2);

    for e1 in v1.iter() {
        for e2 in v2.iter() {
            elements.push(e1.clone() * e2.clone());
        }
    }

    Matrix {
        rows: l1,
        cols: l2,
        elements,
    }
}

/// Computes the outer product of two vectors.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::outer_product::outer_product_mt;
///
/// let product = outer_product_mt(&[1.0, 2.0], &[3.0, 4.0]);
/// assert_eq!(product, Matrix::new(2, 2, vec![3.0, 4.0, 6.0, 8.0]).unwrap());
/// ```
pub fn outer_product_mt<T: Mul<Output = T> + Clone + Send + Sync>(v1: &[T], v2: &[T]) -> Matrix<T> {
    let (l1, l2) = (v1.len(), v2.len());
    if l1 == 0 || l2 == 0 {
        return Matrix {
            rows: l1,
            cols: l2,
            elements: Vec::new(),
        };
    }

    let mut elements = Vec::with_capacity(l1 * l2);
    let buf = elements.spare_capacity_mut();

    v1.par_iter()
        .zip(buf.par_chunks_mut(l2))
        .for_each(|(e1, row)| {
            for (e2, out) in v2.iter().zip(row.iter_mut()) {
                out.write(e1.clone() * e2.clone());
            }
        });

    // SAFETY: Every element below the new length is initialized before the vector is exposed.
    unsafe {
        elements.set_len(l1 * l2);
    }

    Matrix {
        rows: l1,
        cols: l2,
        elements,
    }
}

/*
--------------------------------------------
* Matrix rank-1 updates
--------------------------------------------
*/

/// Rank-1 updates.
impl<T> Matrix<T> {
    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self`, as in BLAS's `ger` (with an
    /// added `beta`), where `v1 ⊗ v2` is the outer product of `v1` and `v2`.
    ///
    /// Each entry becomes `alpha * v1[i] * v2[j] + beta * self[(i, j)]`, evaluated left to right
    /// with `alpha` and `beta` multiplying from the left (which only matters for non-commutative
    /// types). For example:
    /// * `alpha = 1, beta = 1` adds the outer product to `self`.
    /// * `alpha = -1, beta = 1` subtracts the outer product from `self`.
    /// * `alpha = 1, beta = 0` overwrites `self` with the outer product.
    ///
    /// As in BLAS, when `beta` is zero `self` is overwritten without being read, so a NaN or
    /// infinity already in `self` does not carry over. Likewise, when `alpha` is zero the outer
    /// product is not computed, and `self` is only scaled by `beta`.
    ///
    /// This fails if the outer product of `v1` and `v2` would not match the shape of `self`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// // Add the outer product
    /// let mut matrix = Matrix::new(2, 2, vec![0.0; 4]).unwrap();
    /// matrix.rank1_update(1.0, &[1.0, 2.0], &[3.0, 4.0], 1.0).unwrap();
    /// assert_eq!(matrix, Matrix::new(2, 2, vec![3.0, 4.0, 6.0, 8.0]).unwrap());
    ///
    /// // Subtract it again
    /// matrix.rank1_update(-1.0, &[1.0, 2.0], &[3.0, 4.0], 1.0).unwrap();
    /// assert_eq!(matrix, Matrix::new(2, 2, vec![0.0; 4]).unwrap());
    ///
    /// assert!(matrix.rank1_update(1.0, &[1.0], &[1.0], 1.0).is_err());
    /// ```
    pub fn rank1_update(
        &mut self,
        alpha: T,
        v1: &[T],
        v2: &[T],
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq,
    {
        validate_rank1_update_shape(self.shape(), self.rows, self.cols, v1.len(), v2.len())?;

        // SAFETY: The preceding checks match each vector length to the corresponding matrix dimension.
        unsafe { self.rank1_update_unchecked(alpha, v1, v2, beta) };
        Ok(())
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` without checking the shapes.
    ///
    /// # Safety
    /// `v1.len()` must equal the number of rows and `v2.len()` the number of columns of `self`.
    pub(crate) unsafe fn rank1_update_unchecked(&mut self, alpha: T, v1: &[T], v2: &[T], beta: T)
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq,
    {
        debug_assert!(
            v1.len() == self.rows() && v2.len() == self.cols(),
            "rank1_update_unchecked: vectors of lengths ({}, {}) do not match shape {:?}",
            v1.len(),
            v2.len(),
            self.shape()
        );
        if self.rows == 0 || self.cols == 0 {
            return;
        }

        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.iter_mut().for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        for (row, a) in self.chunks_mut(v2.len()).zip(v1) {
            let a = alpha.clone() * a.clone();
            beta_kind.update_row(row, &beta, v2.iter().map(|b| a.clone() * b.clone()));
        }
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` using many threads. See
    /// [`Matrix::rank1_update`] for the details.
    ///
    /// This fails if the outer product of `v1` and `v2` would not match the shape of `self`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::new(2, 2, vec![1.0; 4]).unwrap();
    /// matrix.rank1_update_mt(2.0, &[1.0, 2.0], &[3.0, 4.0], 0.5).unwrap();
    /// assert_eq!(matrix, Matrix::new(2, 2, vec![6.5, 8.5, 12.5, 16.5]).unwrap());
    /// ```
    pub fn rank1_update_mt(
        &mut self,
        alpha: T,
        v1: &[T],
        v2: &[T],
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq + Send + Sync,
    {
        validate_rank1_update_shape(self.shape(), self.rows, self.cols, v1.len(), v2.len())?;

        // SAFETY: The preceding checks match each vector length to the corresponding matrix dimension.
        unsafe { self.rank1_update_unchecked_mt(alpha, v1, v2, beta) };
        Ok(())
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` using many threads without
    /// checking the shapes.
    ///
    /// # Safety
    /// `v1.len()` must equal the number of rows and `v2.len()` the number of columns of `self`.
    pub(crate) unsafe fn rank1_update_unchecked_mt(&mut self, alpha: T, v1: &[T], v2: &[T], beta: T)
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq + Send + Sync,
    {
        debug_assert!(
            v1.len() == self.rows() && v2.len() == self.cols(),
            "rank1_update_unchecked_mt: vectors of lengths ({}, {}) do not match shape {:?}",
            v1.len(),
            v2.len(),
            self.shape()
        );
        if self.rows == 0 || self.cols == 0 {
            return;
        }

        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.par_iter_mut()
                .for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        self.par_chunks_mut(v2.len())
            .zip(v1.par_iter())
            .for_each(|(out_row, e1)| {
                let a = alpha.clone() * e1.clone();
                beta_kind.update_row(out_row, &beta, v2.iter().map(|b| a.clone() * b.clone()));
            });
    }
}

/*
--------------------------------------------
* Mutable matrix-slice rank-1 updates
--------------------------------------------
*/

/// Rank-1 updates of a region of a matrix.
impl<T> MatrixSliceMut<'_, T> {
    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` on this matrix slice, as in
    /// BLAS's `ger` (with an added `beta`). See [`Matrix::rank1_update`] for the details.
    ///
    /// This fails if the outer product of `v1` and `v2` would not match the shape of `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::zeros(2, 2);
    /// matrix.slice_mut(0..2, 0..2).unwrap()
    ///     .rank1_update(1, &[1, 2], &[3, 4], 1).unwrap();
    /// assert_eq!(matrix[(1, 1)], 8);
    ///
    /// matrix.slice_mut(0..2, 0..2).unwrap()
    ///     .rank1_update(-1, &[1, 2], &[3, 4], 1).unwrap();
    /// assert_eq!(matrix[(1, 1)], 0);
    /// ```
    pub fn rank1_update(
        &mut self,
        alpha: T,
        v1: &[T],
        v2: &[T],
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq,
    {
        validate_rank1_update_shape(self.shape(), self.rows(), self.cols(), v1.len(), v2.len())?;

        // SAFETY: The preceding checks match each vector length to the corresponding matrix dimension.
        unsafe { self.rank1_update_unchecked(alpha, v1, v2, beta) };
        Ok(())
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` on this matrix slice without
    /// checking the shapes.
    ///
    /// # Safety
    /// `v1.len()` must equal the number of rows and `v2.len()` the number of columns of `self`.
    pub(crate) unsafe fn rank1_update_unchecked(&mut self, alpha: T, v1: &[T], v2: &[T], beta: T)
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq,
    {
        debug_assert!(
            v1.len() == self.rows() && v2.len() == self.cols(),
            "rank1_update_unchecked: vectors of lengths ({}, {}) do not match shape {:?}",
            v1.len(),
            v2.len(),
            self.shape()
        );
        if self.rows() == 0 || self.cols() == 0 {
            return;
        }

        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.iter_mut().for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        for (row, a) in self.iter_rows_mut().zip(v1) {
            let a = alpha.clone() * a.clone();
            beta_kind.update_row(row, &beta, v2.iter().map(|b| a.clone() * b.clone()));
        }
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` on this matrix slice using
    /// many threads. See [`Matrix::rank1_update`] for the details.
    ///
    /// This fails if the outer product of `v1` and `v2` would not match the shape of `self`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::new(2, 2, vec![3.0, 4.0, 6.0, 8.0]).unwrap();
    /// matrix.slice_mut(0..2, 0..2).unwrap()
    ///     .rank1_update_mt(-1.0, &[1.0, 2.0], &[3.0, 4.0], 1.0).unwrap();
    /// assert_eq!(matrix[(0, 0)], 0.0);
    /// ```
    pub fn rank1_update_mt(
        &mut self,
        alpha: T,
        v1: &[T],
        v2: &[T],
        beta: T,
    ) -> Result<(), TensorErrors>
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq + Send + Sync,
    {
        validate_rank1_update_shape(self.shape(), self.rows(), self.cols(), v1.len(), v2.len())?;

        // SAFETY: The preceding checks match each vector length to the corresponding matrix dimension.
        unsafe { self.rank1_update_unchecked_mt(alpha, v1, v2, beta) };
        Ok(())
    }

    /// Does the rank 1 update `self ← alpha·(v1 ⊗ v2) + beta·self` on this matrix slice using
    /// many threads without checking the shapes.
    ///
    /// # Safety
    /// `v1.len()` must equal the number of rows and `v2.len()` the number of columns of `self`.
    pub(crate) unsafe fn rank1_update_unchecked_mt(&mut self, alpha: T, v1: &[T], v2: &[T], beta: T)
    where
        T: Mul<Output = T> + Clone + AddAssign + Zero + One + PartialEq + Send + Sync,
    {
        debug_assert!(
            v1.len() == self.rows() && v2.len() == self.cols(),
            "rank1_update_unchecked_mt: vectors of lengths ({}, {}) do not match shape {:?}",
            v1.len(),
            v2.len(),
            self.shape()
        );
        if self.rows() == 0 || self.cols() == 0 {
            return;
        }

        let beta_kind = Beta::of(&beta);

        if alpha.is_zero() {
            self.par_iter_mut()
                .for_each(|out| beta_kind.scale(out, &beta));
            return;
        }

        self.par_iter_rows_mut()
            .zip(v1.par_iter())
            .for_each(|(row, e1)| {
                let a = alpha.clone() * e1.clone();
                beta_kind.update_row(row, &beta, v2.iter().map(|b| a.clone() * b.clone()));
            });
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outer_products_cover_normal_and_empty_vectors() {
        let expected = Matrix::new(2, 3, vec![4, 4, 6, 8, 8, 12]).unwrap();
        assert_eq!(outer_product(&[2, 4], &[2, 2, 3]), expected);
        assert_eq!(outer_product_mt(&[2, 4], &[2, 2, 3]), expected);

        let empty = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        assert_eq!(outer_product(&[1, 2], &[]), empty);
        assert_eq!(outer_product_mt(&[1, 2], &[]), empty);
        assert_eq!(
            outer_product::<i32>(&[], &[1, 2]),
            Matrix::new(0, 2, vec![]).unwrap()
        );
        assert_eq!(
            outer_product_mt::<i32>(&[], &[1, 2]),
            Matrix::new(0, 2, vec![]).unwrap()
        );
        assert_eq!(
            outer_product::<i32>(&[], &[]),
            Matrix::new(0, 0, vec![]).unwrap()
        );
        assert_eq!(
            outer_product_mt::<i32>(&[], &[]),
            Matrix::new(0, 0, vec![]).unwrap()
        );
    }

    #[test]
    fn matrix_rank_one_updates_serial_parallel_and_shape_errors() {
        let (v1, v2) = ([1, 2], [3, 4]);
        let mut matrix = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        matrix.rank1_update(1, &v1, &v2, 1).unwrap();
        assert_eq!(matrix.elements(), &[13, 24, 36, 48]);
        matrix.rank1_update(-1, &v1, &v2, 1).unwrap();
        assert_eq!(matrix.elements(), &[10, 20, 30, 40]);
        matrix.rank1_update_mt(1, &v1, &v2, 1).unwrap();
        assert_eq!(matrix.elements(), &[13, 24, 36, 48]);
        matrix.rank1_update_mt(-1, &v1, &v2, 1).unwrap();
        assert_eq!(matrix.elements(), &[10, 20, 30, 40]);

        assert!(matches!(
            matrix.rank1_update(1, &[1], &v2, 1),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            matrix.rank1_update_mt(-1, &v1, &[1], 1),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        // A failed update leaves the matrix untouched.
        assert_eq!(matrix.elements(), &[10, 20, 30, 40]);

        let mut backing = Matrix::new(4, 4, vec![0; 16]).unwrap();
        let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
        slice.rank1_update(1, &v1, &v2, 1).unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &[3, 4, 6, 8]);
        slice.rank1_update(-1, &v1, &v2, 1).unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &[0, 0, 0, 0]);
        slice.rank1_update_mt(1, &v1, &v2, 1).unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &[3, 4, 6, 8]);
        slice.rank1_update_mt(-1, &v1, &v2, 1).unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &[0, 0, 0, 0]);
        assert!(matches!(
            slice.rank1_update_mt(1, &[1], &v2, 1),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            slice.rank1_update(1, &v1, &[1, 2, 3], 1),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn rank_one_updates_scale_by_alpha_and_beta_serial_parallel_and_slices() {
        let (v1, v2) = ([1, 2], [3, 4]);
        let start = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        // 3 * [[3, 4], [6, 8]] - 2 * [[1, 2], [3, 4]]
        let expected = [7, 8, 12, 16];

        let mut serial = start.clone();
        serial.rank1_update(3, &v1, &v2, -2).unwrap();
        assert_eq!(serial.elements(), &expected);

        let mut parallel = start.clone();
        parallel.rank1_update_mt(3, &v1, &v2, -2).unwrap();
        assert_eq!(parallel.elements(), &expected);

        let mut backing = Matrix::new(4, 4, vec![-99; 16]).unwrap();
        {
            let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
            slice.set_all(&start).unwrap();
            slice.rank1_update(3, &v1, &v2, -2).unwrap();
            assert_eq!(slice.clone_into_matrix().elements(), &expected);
            slice.set_all(&start).unwrap();
            slice.rank1_update_mt(3, &v1, &v2, -2).unwrap();
            assert_eq!(slice.clone_into_matrix().elements(), &expected);
        }
        // Entries outside the slice are untouched.
        assert_eq!(backing.elements().iter().filter(|&&x| x == -99).count(), 12);
    }

    #[test]
    fn rank_one_updates_with_zero_beta_overwrite_without_reading_the_output() {
        let (v1, v2) = ([1.0, 2.0], [3.0, 4.0]);
        let expected = [1.5, 2.0, 3.0, 4.0];
        let poisoned =
            || Matrix::new(2, 2, vec![f64::NAN, f64::INFINITY, -f64::INFINITY, 1.0]).unwrap();

        let mut serial = poisoned();
        serial.rank1_update(0.5, &v1, &v2, 0.0).unwrap();
        assert_eq!(serial.elements(), &expected);

        let mut parallel = poisoned();
        parallel.rank1_update_mt(0.5, &v1, &v2, 0.0).unwrap();
        assert_eq!(parallel.elements(), &expected);

        let mut backing = Matrix::new(3, 3, vec![f64::NAN; 9]).unwrap();
        backing
            .slice_mut(0..2, 1..3)
            .unwrap()
            .rank1_update(0.5, &v1, &v2, 0.0)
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
            .rank1_update_mt(0.5, &v1, &v2, 0.0)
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
    fn rank_one_updates_with_zero_alpha_only_scale_the_output() {
        // With alpha = 0 the outer product is never formed, so NaNs in the vectors do not carry over.
        let (v1, v2) = ([f64::NAN; 2], [f64::INFINITY; 2]);

        let mut matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        matrix.rank1_update(0.0, &v1, &v2, 2.0).unwrap();
        assert_eq!(matrix.elements(), &[2.0, 4.0, 6.0, 8.0]);
        matrix.rank1_update_mt(0.0, &v1, &v2, 1.0).unwrap();
        assert_eq!(matrix.elements(), &[2.0, 4.0, 6.0, 8.0]);
        matrix.rank1_update_mt(0.0, &v1, &v2, -0.5).unwrap();
        assert_eq!(matrix.elements(), &[-1.0, -2.0, -3.0, -4.0]);
        matrix.rank1_update(0.0, &v1, &v2, 0.0).unwrap();
        assert_eq!(matrix.elements(), &[0.0; 4]);

        let mut backing = Matrix::new(3, 3, vec![1.0; 9]).unwrap();
        backing
            .slice_mut(1..3, 1..3)
            .unwrap()
            .rank1_update(0.0, &v1, &v2, 3.0)
            .unwrap();
        backing
            .slice_mut(0..2, 0..2)
            .unwrap()
            .rank1_update_mt(0.0, &v1, &v2, 0.0)
            .unwrap();
        assert_eq!(
            backing.elements(),
            &[0.0, 0.0, 1.0, 0.0, 0.0, 3.0, 1.0, 3.0, 3.0]
        );
    }

    #[test]
    fn rank_one_updates_handle_zero_dimensions() {
        let mut zero_columns = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        zero_columns.rank1_update(1, &[1, 2], &[], 1).unwrap();
        zero_columns.rank1_update_mt(-1, &[1, 2], &[], 1).unwrap();
        assert!(zero_columns.elements().is_empty());

        let mut zero_rows = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        zero_rows.rank1_update_mt(1, &[], &[1, 2, 3], 1).unwrap();
        zero_rows.rank1_update(-1, &[], &[1, 2, 3], 0).unwrap();
        assert!(zero_rows.elements().is_empty());

        let mut backing = Matrix::<i32>::new(3, 4, vec![0; 12]).unwrap();
        let mut slice = backing.slice_mut(1..3, 2..2).unwrap();
        slice.rank1_update_mt(1, &[1, 2], &[], 1).unwrap();
        slice.rank1_update(-1, &[1, 2], &[], 0).unwrap();
        assert_eq!(slice.clone_into_matrix().elements(), &Vec::<i32>::new());
    }
}

#[cfg(test)]
mod noncommutative_outer_product_tests {
    use num::{One, Zero};
    use std::ops::{Add, AddAssign, Mul};

    use tensor_math::definitions::matrix::Matrix;

    use super::{outer_product, outer_product_mt};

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

    fn vectors() -> ([NC; 2], [NC; 2]) {
        ([nc(1), nc(2)], [nc(3), nc(4)])
    }

    fn expected() -> Matrix<NC> {
        Matrix::new(2, 2, vec![NC(3, 4), NC(4, 5), NC(6, 4), NC(8, 5)]).unwrap()
    }

    #[test]
    fn outer_products_preserve_noncommutative_operand_order() {
        let (left, right) = vectors();
        assert_eq!(outer_product(&left, &right), expected());
        assert_eq!(outer_product_mt(&left, &right), expected());
        assert_ne!(outer_product(&left, &right), outer_product(&right, &left));
    }

    #[test]
    fn rank_one_updates_preserve_noncommutative_operand_order() {
        let (left, right) = vectors();
        let added = Matrix::new(2, 2, vec![NC(13, 5), NC(14, 6), NC(16, 5), NC(18, 6)]).unwrap();

        let mut matrix = Matrix::new(2, 2, vec![nc(10); 4]).unwrap();
        matrix
            .rank1_update(NC::one(), &left, &right, NC::one())
            .unwrap();
        assert_eq!(matrix, added);

        let mut matrix = Matrix::new(2, 2, vec![nc(10); 4]).unwrap();
        matrix
            .rank1_update_mt(NC::one(), &left, &right, NC::one())
            .unwrap();
        assert_eq!(matrix, added);
        matrix
            .rank1_update(NC::one(), &left, &right, NC::zero())
            .unwrap();
        assert_eq!(matrix, expected());

        let mut backing = Matrix::new(4, 4, vec![NC(0, 0); 16]).unwrap();
        let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
        slice
            .rank1_update_mt(NC::one(), &left, &right, NC::one())
            .unwrap();
        assert_eq!(slice.clone_into_matrix(), expected());
        slice
            .rank1_update(NC::one(), &left, &right, NC::zero())
            .unwrap();
        assert_eq!(slice.clone_into_matrix(), expected());
    }

    #[test]
    fn rank_one_updates_multiply_by_alpha_and_beta_from_the_left() {
        let (left, right) = vectors();
        let alpha = NC(2, 1);
        let beta = NC(3, 5);
        let start = Matrix::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();

        // Each entry is alpha * left[i] * right[j] + beta * start[(i, j)], e.g.
        // NC(2, 1) * NC(1, 1) * NC(3, 1) + NC(3, 5) * NC(1, 1) = NC(6, 7) + NC(3, 6).
        let expected =
            Matrix::new(2, 2, vec![NC(9, 13), NC(14, 20), NC(21, 26), NC(28, 34)]).unwrap();

        let mut serial = start.clone();
        serial
            .rank1_update(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(serial, expected);

        let mut parallel = start.clone();
        parallel
            .rank1_update_mt(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(parallel, expected);

        let mut backing = Matrix::new(3, 3, vec![NC::zero(); 9]).unwrap();
        let mut slice = backing.slice_mut(1..3, 1..3).unwrap();
        slice.set_all(&start).unwrap();
        slice
            .rank1_update(alpha.clone(), &left, &right, beta.clone())
            .unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
        slice.set_all(&start).unwrap();
        slice.rank1_update_mt(alpha, &left, &right, beta).unwrap();
        assert_eq!(slice.clone_into_matrix(), expected);
    }
}
