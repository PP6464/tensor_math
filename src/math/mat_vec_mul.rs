use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice::MatrixSlice;
use crate::definitions::shape::Shape;
use crate::shape;
use crate::utilities::internal_functions::{dot_vectors, PARALLEL_THRESHOLD};
use num::Zero;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::{Add, AddAssign, Mul, Range};

fn validate_input_length(
    matrix_shape: Shape,
    expected: usize,
    actual: usize,
    op: &'static str,
) -> Result<(), TensorErrors> {
    if expected == actual {
        return Ok(());
    }

    Err(TensorErrors::IncompatibleShapes {
        shape_1: matrix_shape,
        shape_2: shape![actual],
        op,
    })
}

fn validate_output_length(
    expected: usize,
    actual: usize,
    op: &'static str,
) -> Result<(), TensorErrors> {
    if expected == actual {
        return Ok(());
    }

    Err(TensorErrors::IncompatibleShapes {
        shape_1: shape![expected],
        shape_2: shape![actual],
        op,
    })
}

/*
--------------------------------------------
* Matrix vector products
--------------------------------------------
*/

/// Smallest number of output columns handed to one parallel task in [`par_accumulate_scaled_rows`],
/// so that each task still reads reasonably long contiguous runs of every row.
const VEC_MAT_MIN_COLUMN_BLOCK: usize = 64;
/// Aim for this many column blocks per thread, so uneven progress between threads evens out.
const VEC_MAT_BLOCKS_PER_THREAD: usize = 4;

/// Computes `out = vᵀB` restricted to the columns `cols` of `B`, where `rows` yields the rows of `B`,
/// as the weighted row sum `out = Σᵢ v[i] · B[i, cols]`.
///
/// Every row is read contiguously, so this needs no copy or transpose of `B`. Each entry of `out` is
/// accumulated over the rows in order, starting from zero, and `v[i]` is always the left operand.
fn accumulate_scaled_rows<'a, T>(
    v: &[T],
    rows: impl Iterator<Item = &'a [T]>,
    cols: Range<usize>,
    out: &mut [T],
) where
    T: 'a + Clone + Mul<Output = T> + AddAssign + Zero,
{
    out.iter_mut().for_each(|o| *o = T::zero());
    for (vi, row) in v.iter().zip(rows) {
        for (o, b) in out.iter_mut().zip(&row[cols.clone()]) {
            *o += vi.clone() * b.clone();
        }
    }
}

/// Parallel version of [`accumulate_scaled_rows`] over all the columns of `b`.
///
/// The columns of `out` are split into contiguous blocks, one per task; each task loops over every
/// row of `b` and reads only its block of the row. Tasks never share output entries, and every entry
/// is summed in the same order as the serial kernel, so the result is identical to it.
fn par_accumulate_scaled_rows<T>(v: &[T], b: &MatrixSlice<'_, T>, out: &mut [T])
where
    T: Clone + Mul<Output = T> + AddAssign + Zero + Send + Sync,
{
    let cols = out.len();
    let threads = rayon::current_num_threads();
    if threads <= 1 || b.rows() * cols < PARALLEL_THRESHOLD || cols < 2 * VEC_MAT_MIN_COLUMN_BLOCK {
        accumulate_scaled_rows(v, b.iter_rows(), 0..cols, out);
        return;
    }

    let block = cols
        .div_ceil(threads * VEC_MAT_BLOCKS_PER_THREAD)
        .max(VEC_MAT_MIN_COLUMN_BLOCK);
    out.par_chunks_mut(block)
        .enumerate()
        .for_each(|(k, out_block)| {
            let start = k * block;
            accumulate_scaled_rows(v, b.iter_rows(), start..start + out_block.len(), out_block);
        });
}

impl<T> Matrix<T> {
    /// Computes the product of this matrix with a vector.
    /// This fails if the length of the vector does not match `self.cols`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(matrix.clone().mat_vec_mul(&[5, 6]).unwrap(), vec![17, 39]);
    /// assert!(matrix.mat_vec_mul(&[1]).is_err());
    /// ```
    pub fn mat_vec_mul(self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.cols, v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.mat_vec_mul_unchecked(v) },
        )
    }

    /// Computes the product of this matrix with a vector without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked(self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.cols(),
            "mat_vec_mul_unchecked: vector length {} does not match {} columns",
            v.len(),
            self.cols()
        );
        let mut res: Vec<T> = Vec::with_capacity(self.rows);

        self.iter_rows()
            .for_each(|chunk| res.push(dot_vectors(chunk, v)));

        res
    }

    /// Computes the product of this matrix with a vector.
    /// This fails if the length of the vector does not match `self.cols`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(matrix.mat_vec_mul_mt(&[5.0, 6.0]).unwrap(), vec![17.0, 39.0]);
    /// ```
    pub fn mat_vec_mul_mt(self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.cols, v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.mat_vec_mul_unchecked_mt(v) },
        )
    }

    /// Computes the product of this matrix with a vector without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_mt(self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.cols(),
            "mat_vec_mul_unchecked_mt: vector length {} does not match {} columns",
            v.len(),
            self.cols()
        );
        let mut res: Vec<T> = Vec::with_capacity(self.rows);
        let buf = res.spare_capacity_mut();

        self.par_iter_rows()
            .zip(buf.par_iter_mut())
            .for_each(|(chunk, out)| {
                out.write(dot_vectors(chunk, v));
            });

        // SAFETY: Every element below the new length is initialized before the vector is exposed.
        unsafe {
            res.set_len(self.rows);
        }

        res
    }

    /// Computes the product of a vector with this matrix.
    /// This fails if the length of the vector does not match `self.rows`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(matrix.vec_mat_mul(&[5, 6]).unwrap(), vec![23, 34]);
    /// ```
    pub fn vec_mat_mul(self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.rows, v.len(), "vec_mat_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.vec_mat_mul_unchecked(v) },
        )
    }

    /// Computes the product of a vector with this matrix without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked(self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.rows(),
            "vec_mat_mul_unchecked: vector length {} does not match {} rows",
            v.len(),
            self.rows()
        );
        let mut res = vec![T::zero(); self.cols];
        accumulate_scaled_rows(v, self.iter_rows(), 0..self.cols, &mut res);
        res
    }

    /// Computes the product of a vector with this matrix.
    /// This fails if the length of the vector does not match `self.rows`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// assert_eq!(matrix.vec_mat_mul_mt(&[5.0, 6.0]).unwrap(), vec![23.0, 34.0]);
    /// ```
    pub fn vec_mat_mul_mt(self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.rows, v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.vec_mat_mul_unchecked_mt(v) },
        )
    }

    /// Computes the product of a vector with this matrix without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_mt(self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.rows(),
            "vec_mat_mul_unchecked_mt: vector length {} does not match {} rows",
            v.len(),
            self.rows()
        );
        let mut res = vec![T::zero(); self.cols];
        par_accumulate_scaled_rows(v, &self.as_matrix_slice(), &mut res);
        res
    }

    /// Computes the product of this matrix with a vector, and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.cols` or if the length of `out.len() != self.rows`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let mut output = [0, 0];
    /// matrix.mat_vec_mul_into_slice(&[5, 6], &mut output).unwrap();
    /// assert_eq!(output, [17, 39]);
    /// ```
    pub fn mat_vec_mul_into_slice(self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.cols, v.len(), "mat_vec_mul_into_slice")?;
        validate_output_length(self.rows, out.len(), "mat_vec_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.mat_vec_mul_unchecked_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of this matrix with a vector and stores into `out` without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_into_slice(self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.cols() && out.len() == self.rows(),
            "mat_vec_mul_unchecked_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        out.iter_mut()
            .zip(self.iter_rows())
            .for_each(|(out_elem, chunk)| *out_elem = dot_vectors(chunk, v));
    }

    /// Computes the product of this matrix with a vector and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.cols` or if `out.len() != self.rows`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let mut out = [0.0, 0.0];
    /// matrix.mat_vec_mul_mt_into_slice(&[5.0, 6.0], &mut out).unwrap();
    /// assert_eq!(out, [17.0, 39.0]);
    /// ```
    pub fn mat_vec_mul_mt_into_slice(self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.cols, v.len(), "mat_vec_mul_into_slice")?;
        validate_output_length(self.rows, out.len(), "mat_vec_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.mat_vec_mul_unchecked_mt_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of this matrix with a vector and stores the result into `out` without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_mt_into_slice(self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.cols() && out.len() == self.rows(),
            "mat_vec_mul_unchecked_mt_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        self.par_iter_rows()
            .zip(out.par_iter_mut())
            .for_each(|(chunk, out)| {
                *out = dot_vectors(chunk, v);
            });
    }

    /// Computes the product of a vector with this matrix and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.rows` or if `out.len() != self.cols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let mut out = [0, 0];
    /// matrix.vec_mat_mul_into_slice(&[5, 6], &mut out).unwrap();
    /// assert_eq!(out, [23, 34]);
    /// ```
    pub fn vec_mat_mul_into_slice(self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.rows, v.len(), "vec_mat_mul_into_slice")?;
        validate_output_length(self.cols, out.len(), "vec_mat_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.vec_mat_mul_unchecked_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of a vector with this matrix and stores it into `out` without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_into_slice(self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.rows() && out.len() == self.cols(),
            "vec_mat_mul_unchecked_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        accumulate_scaled_rows(v, self.iter_rows(), 0..self.cols, out);
    }

    /// Computes the product of a vector with this matrix and stores it into `out`.
    /// This fails if the length of the vector does not match `self.rows` or if `out.len() != self.cols`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let mut out = [0.0, 0.0];
    /// matrix.vec_mat_mul_mt_into_slice(&[5.0, 6.0], &mut out).unwrap();
    /// assert_eq!(out, [23.0, 34.0]);
    /// ```
    pub fn vec_mat_mul_mt_into_slice(self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.rows, v.len(), "vec_mat_mul_into_slice")?;
        validate_output_length(self.cols, out.len(), "vec_mat_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.vec_mat_mul_unchecked_mt_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of a vector with this matrix and stores it into `out` without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_mt_into_slice(self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.rows() && out.len() == self.cols(),
            "vec_mat_mul_unchecked_mt_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        par_accumulate_scaled_rows(v, &self.as_matrix_slice(), out);
    }
}

/*
--------------------------------------------
* Matrix-slice vector products
--------------------------------------------
*/

impl<T> MatrixSlice<'_, T> {
    /// Computes the product of this matrix slice with a vector.
    /// This fails if the length of the vector does not match `self.cols()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// assert_eq!(slice.mat_vec_mul(&[5, 6]).unwrap(), vec![17, 39]);
    /// ```
    pub fn mat_vec_mul(&self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.cols(), v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.mat_vec_mul_unchecked(v) },
        )
    }

    /// Computes the product of this matrix slice with a vector without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked(&self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.cols(),
            "mat_vec_mul_unchecked: vector length {} does not match {} columns",
            v.len(),
            self.cols()
        );
        let mut res: Vec<T> = Vec::with_capacity(self.rows());

        self.iter_rows()
            .for_each(|chunk| res.push(dot_vectors(chunk, v)));

        res
    }

    /// Computes the product of this matrix slice with a vector.
    /// This fails if the length of the vector does not match `self.cols()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// assert_eq!(slice.mat_vec_mul_mt(&[5.0, 6.0]).unwrap(), vec![17.0, 39.0]);
    /// ```
    pub fn mat_vec_mul_mt(&self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.cols(), v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.mat_vec_mul_unchecked_mt(v) },
        )
    }

    /// Computes the product of this matrix slice with a vector without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_mt(&self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.cols(),
            "mat_vec_mul_unchecked_mt: vector length {} does not match {} columns",
            v.len(),
            self.cols()
        );
        let mut res: Vec<T> = Vec::with_capacity(self.rows());
        let buf = res.spare_capacity_mut();

        self.par_iter_rows()
            .zip(buf.par_iter_mut())
            .for_each(|(chunk, out)| {
                out.write(dot_vectors(chunk, v));
            });

        // SAFETY: Every element below the new length is initialized before the vector is exposed.
        unsafe {
            res.set_len(self.rows());
        }

        res
    }

    /// Computes the product of a vector with this matrix slice.
    /// This fails if the length of the vector does not match `self.rows()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// assert_eq!(slice.vec_mat_mul(&[5, 6]).unwrap(), vec![23, 34]);
    /// ```
    pub fn vec_mat_mul(&self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.rows(), v.len(), "vec_mat_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.vec_mat_mul_unchecked(v) },
        )
    }

    /// Computes the product of a vector with this matrix slice without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked(&self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.rows(),
            "vec_mat_mul_unchecked: vector length {} does not match {} rows",
            v.len(),
            self.rows()
        );
        let mut res = vec![T::zero(); self.cols()];
        accumulate_scaled_rows(v, self.iter_rows(), 0..self.cols(), &mut res);
        res
    }

    /// Computes the product of a vector with this matrix slice.
    /// This fails if the length of the vector does not match `self.rows()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// assert_eq!(slice.vec_mat_mul_mt(&[5.0, 6.0]).unwrap(), vec![23.0, 34.0]);
    /// ```
    pub fn vec_mat_mul_mt(&self, v: &[T]) -> Result<Vec<T>, TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.rows(), v.len(), "mat_vec_mul")?;

        Ok(
            // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
            unsafe { self.vec_mat_mul_unchecked_mt(v) },
        )
    }

    /// Computes the product of a vector with this matrix slice without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_mt(&self, v: &[T]) -> Vec<T>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.rows(),
            "vec_mat_mul_unchecked_mt: vector length {} does not match {} rows",
            v.len(),
            self.rows()
        );
        let mut res = vec![T::zero(); self.cols()];
        par_accumulate_scaled_rows(v, self, &mut res);
        res
    }

    /// Computes the product of this matrix slice with a vector, and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.cols()` or if the length of `out.len() != self.rows()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// let mut out = [0, 0];
    /// slice.mat_vec_mul_into_slice(&[5, 6], &mut out).unwrap();
    /// assert_eq!(out, [17, 39]);
    /// ```
    pub fn mat_vec_mul_into_slice(&self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.cols(), v.len(), "mat_vec_mul_into_slice")?;
        validate_output_length(self.rows(), out.len(), "mat_vec_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.mat_vec_mul_unchecked_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of this matrix slice with a vector and stores into `out` without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_into_slice(&self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.cols() && out.len() == self.rows(),
            "mat_vec_mul_unchecked_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        out.iter_mut()
            .zip(self.iter_rows())
            .for_each(|(out_elem, chunk)| *out_elem = dot_vectors(chunk, v));
    }

    /// Computes the product of this matrix slice with a vector and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.cols()` or if `out.len() != self.rows()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// let mut out = [0.0, 0.0];
    /// slice.mat_vec_mul_mt_into_slice(&[5.0, 6.0], &mut out).unwrap();
    /// assert_eq!(out, [17.0, 39.0]);
    /// ```
    pub fn mat_vec_mul_mt_into_slice(&self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.cols(), v.len(), "mat_vec_mul_into_slice")?;
        validate_output_length(self.rows(), out.len(), "mat_vec_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.mat_vec_mul_unchecked_mt_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of this matrix slice with a vector and stores the result into `out` without bounds checking.
    pub(crate) unsafe fn mat_vec_mul_unchecked_mt_into_slice(&self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.cols() && out.len() == self.rows(),
            "mat_vec_mul_unchecked_mt_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        self.par_iter_rows()
            .zip(out.par_iter_mut())
            .for_each(|(chunk, out)| {
                *out = dot_vectors(chunk, v);
            });
    }

    /// Computes the product of a vector with this matrix slice and stores the result into `out`.
    /// This fails if the length of the vector does not match `self.rows()` or if `out.len() != self.cols()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// let mut out = [0, 0];
    /// slice.vec_mat_mul_into_slice(&[5, 6], &mut out).unwrap();
    /// assert_eq!(out, [23, 34]);
    /// ```
    pub fn vec_mat_mul_into_slice(&self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        validate_input_length(self.shape(), self.rows(), v.len(), "vec_mat_mul_into_slice")?;
        validate_output_length(self.cols(), out.len(), "vec_mat_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.vec_mat_mul_unchecked_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of a vector with this matrix slice and stores it into `out` without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_into_slice(&self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero,
    {
        debug_assert!(
            v.len() == self.rows() && out.len() == self.cols(),
            "vec_mat_mul_unchecked_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        accumulate_scaled_rows(v, self.iter_rows(), 0..self.cols(), out);
    }

    /// Computes the product of a vector with this matrix slice and stores it into `out`.
    /// This fails if the length of the vector does not match `self.rows()` or if `out.len() != self.cols()`.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let slice = matrix.slice(0..2, 0..2).unwrap();
    /// let mut out = [0.0, 0.0];
    /// slice.vec_mat_mul_mt_into_slice(&[5.0, 6.0], &mut out).unwrap();
    /// assert_eq!(out, [23.0, 34.0]);
    /// ```
    pub fn vec_mat_mul_mt_into_slice(&self, v: &[T], out: &mut [T]) -> Result<(), TensorErrors>
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        validate_input_length(self.shape(), self.rows(), v.len(), "vec_mat_mul_into_slice")?;
        validate_output_length(self.cols(), out.len(), "vec_mat_mul_into_slice")?;

        // SAFETY: The preceding checks match the vector length to the matrix’s contracted dimension and validate the output length.
        unsafe { self.vec_mat_mul_unchecked_mt_into_slice(v, out) };
        Ok(())
    }

    /// Computes the product of a vector with this matrix slice and stores it into `out` without bounds checking.
    pub(crate) unsafe fn vec_mat_mul_unchecked_mt_into_slice(&self, v: &[T], out: &mut [T])
    where
        T: Clone + Mul<Output = T> + AddAssign + Add<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            v.len() == self.rows() && out.len() == self.cols(),
            "vec_mat_mul_unchecked_mt_into_slice: lengths (v: {}, out: {}) do not match shape {:?}",
            v.len(),
            out.len(),
            self.shape()
        );
        par_accumulate_scaled_rows(v, self, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> Matrix<i32> {
        Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap()
    }

    #[test]
    fn matrix_vector_products_and_output_slices() {
        let m = matrix();
        assert_eq!(m.clone().mat_vec_mul(&[2, 3, 4]), Ok(vec![20, 47]));
        assert_eq!(m.clone().mat_vec_mul_mt(&[2, 3, 4]), Ok(vec![20, 47]));
        assert_eq!(m.clone().vec_mat_mul(&[2, 3]), Ok(vec![14, 19, 24]));
        assert_eq!(m.clone().vec_mat_mul_mt(&[2, 3]), Ok(vec![14, 19, 24]));

        let mut out = [0, 0];
        m.clone()
            .mat_vec_mul_into_slice(&[2, 3, 4], &mut out)
            .unwrap();
        assert_eq!(out, [20, 47]);
        m.clone()
            .mat_vec_mul_mt_into_slice(&[2, 3, 4], &mut out)
            .unwrap();
        assert_eq!(out, [20, 47]);

        let mut out = [0, 0, 0];
        m.clone().vec_mat_mul_into_slice(&[2, 3], &mut out).unwrap();
        assert_eq!(out, [14, 19, 24]);
        m.clone()
            .vec_mat_mul_mt_into_slice(&[2, 3], &mut out)
            .unwrap();
        assert_eq!(out, [14, 19, 24]);

        let empty_rows = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(empty_rows.clone().mat_vec_mul(&[1, 2, 3]), Ok(vec![]));
        assert_eq!(empty_rows.clone().mat_vec_mul_mt(&[1, 2, 3]), Ok(vec![]));
        empty_rows
            .mat_vec_mul_into_slice(&[1, 2, 3], &mut [])
            .unwrap();

        assert!(matches!(
            m.clone().mat_vec_mul(&[1, 2]),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            m.vec_mat_mul_mt(&[1]),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn matrix_slice_vector_products_and_output_slices() {
        let m = matrix();
        let slice = m.slice(0..2, 1..3).unwrap();
        assert_eq!(slice.mat_vec_mul(&[2, 3]), Ok(vec![13, 28]));
        assert_eq!(slice.mat_vec_mul_mt(&[2, 3]), Ok(vec![13, 28]));
        assert_eq!(slice.vec_mat_mul(&[2, 3]), Ok(vec![19, 24]));
        assert_eq!(slice.vec_mat_mul_mt(&[2, 3]), Ok(vec![19, 24]));

        let mut out = [0, 0];
        slice.mat_vec_mul_into_slice(&[2, 3], &mut out).unwrap();
        assert_eq!(out, [13, 28]);
        slice.mat_vec_mul_mt_into_slice(&[2, 3], &mut out).unwrap();
        assert_eq!(out, [13, 28]);

        let mut out = [0, 0];
        slice.vec_mat_mul_into_slice(&[2, 3], &mut out).unwrap();
        assert_eq!(out, [19, 24]);
        slice.vec_mat_mul_mt_into_slice(&[2, 3], &mut out).unwrap();
        assert_eq!(out, [19, 24]);

        assert!(matches!(
            slice.mat_vec_mul(&[1]),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            slice.vec_mat_mul_mt(&[1]),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            slice.mat_vec_mul_into_slice(&[1, 2], &mut []),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn matrix_and_slice_vector_operations_reject_all_incompatible_lengths() {
        let matrix = matrix();
        assert!(matrix.clone().mat_vec_mul(&[1, 2]).is_err());
        assert!(matrix.clone().mat_vec_mul_mt(&[1, 2]).is_err());
        assert!(matrix.clone().vec_mat_mul(&[1]).is_err());
        assert!(matrix.clone().vec_mat_mul_mt(&[1]).is_err());

        assert!(matrix
            .clone()
            .mat_vec_mul_into_slice(&[1, 2], &mut [0, 0])
            .is_err());
        assert!(matrix
            .clone()
            .mat_vec_mul_into_slice(&[1, 2, 3], &mut [0])
            .is_err());
        assert!(matrix
            .clone()
            .mat_vec_mul_mt_into_slice(&[1, 2], &mut [0, 0])
            .is_err());
        assert!(matrix
            .clone()
            .mat_vec_mul_mt_into_slice(&[1, 2, 3], &mut [0])
            .is_err());
        assert!(matrix
            .clone()
            .vec_mat_mul_into_slice(&[1], &mut [0, 0, 0])
            .is_err());
        assert!(matrix
            .clone()
            .vec_mat_mul_into_slice(&[1, 2], &mut [0])
            .is_err());
        assert!(matrix
            .clone()
            .vec_mat_mul_mt_into_slice(&[1], &mut [0, 0, 0])
            .is_err());
        assert!(matrix
            .clone()
            .vec_mat_mul_mt_into_slice(&[1, 2], &mut [0])
            .is_err());

        let slice = matrix.slice(0..2, 0..3).unwrap();
        assert!(slice.mat_vec_mul(&[1, 2]).is_err());
        assert!(slice.mat_vec_mul_mt(&[1, 2]).is_err());
        assert!(slice.vec_mat_mul(&[1]).is_err());
        assert!(slice.vec_mat_mul_mt(&[1]).is_err());
        assert!(slice.mat_vec_mul_into_slice(&[1, 2], &mut [0, 0]).is_err());
        assert!(slice.mat_vec_mul_into_slice(&[1, 2, 3], &mut [0]).is_err());
        assert!(slice
            .mat_vec_mul_mt_into_slice(&[1, 2], &mut [0, 0])
            .is_err());
        assert!(slice
            .mat_vec_mul_mt_into_slice(&[1, 2, 3], &mut [0])
            .is_err());
        assert!(slice.vec_mat_mul_into_slice(&[1], &mut [0, 0, 0]).is_err());
        assert!(slice.vec_mat_mul_into_slice(&[1, 2], &mut [0]).is_err());
        assert!(slice
            .vec_mat_mul_mt_into_slice(&[1], &mut [0, 0, 0])
            .is_err());
        assert!(slice.vec_mat_mul_mt_into_slice(&[1, 2], &mut [0]).is_err());
    }

    #[test]
    fn vector_matrix_products_match_reference_on_large_matrices_and_offset_slices() {
        // Large enough (and wide enough) to take the parallel column-block path, with a column
        // count that does not divide evenly into blocks.
        let (rows, cols) = (37, 1001);
        let backing = Matrix::new(
            rows + 3,
            cols + 5,
            (0..(rows + 3) * (cols + 5))
                .map(|k| ((k * 7919) % 201) as i64 - 100)
                .collect(),
        )
        .unwrap();
        let v: Vec<i64> = (0..rows).map(|i| (i as i64 * 13) % 17 - 8).collect();

        // Reference: out[j] = Σᵢ v[i] · B[i, j] over the slice starting at (2, 3).
        let reference: Vec<i64> = (0..cols)
            .map(|j| (0..rows).map(|i| v[i] * backing[(i + 2, j + 3)]).sum())
            .collect();

        let slice = backing.slice(2..rows + 2, 3..cols + 3).unwrap();
        assert_eq!(slice.vec_mat_mul(&v).unwrap(), reference);
        assert_eq!(slice.vec_mat_mul_mt(&v).unwrap(), reference);
        let mut out = vec![i64::MAX; cols];
        slice.vec_mat_mul_into_slice(&v, &mut out).unwrap();
        assert_eq!(out, reference);
        let mut out = vec![i64::MAX; cols];
        slice.vec_mat_mul_mt_into_slice(&v, &mut out).unwrap();
        assert_eq!(out, reference);

        let owned = slice.clone_into_matrix();
        assert_eq!(owned.clone().vec_mat_mul(&v).unwrap(), reference);
        assert_eq!(owned.clone().vec_mat_mul_mt(&v).unwrap(), reference);
        let mut out = vec![i64::MAX; cols];
        owned.clone().vec_mat_mul_into_slice(&v, &mut out).unwrap();
        assert_eq!(out, reference);
        let mut out = vec![i64::MAX; cols];
        owned.vec_mat_mul_mt_into_slice(&v, &mut out).unwrap();
        assert_eq!(out, reference);
    }

    #[test]
    fn serial_and_parallel_vector_matrix_products_are_bit_identical() {
        let (rows, cols) = (64, 777);
        let matrix = Matrix::new(
            rows,
            cols,
            (0..rows * cols)
                .map(|k| ((k as f64) * 0.618_033_988_75).sin() * 1e3)
                .collect(),
        )
        .unwrap();
        let v: Vec<f64> = (0..rows).map(|i| ((i as f64) * 1.3).cos()).collect();

        let serial = matrix.clone().vec_mat_mul(&v).unwrap();
        let parallel = matrix.vec_mat_mul_mt(&v).unwrap();
        let bits = |x: &[f64]| x.iter().map(|e| e.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&serial), bits(&parallel));
    }

    #[test]
    fn vector_products_handle_zero_dimensions_for_matrices_and_slices() {
        let matrix = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        assert_eq!(matrix.clone().mat_vec_mul(&[]), Ok(vec![0, 0]));
        assert_eq!(matrix.clone().mat_vec_mul_mt(&[]), Ok(vec![0, 0]));
        assert_eq!(matrix.clone().vec_mat_mul(&[3, 4]), Ok(vec![]));
        assert_eq!(matrix.clone().vec_mat_mul_mt(&[3, 4]), Ok(vec![]));
        let mut mat_out = [1, 1];
        matrix
            .clone()
            .mat_vec_mul_into_slice(&[], &mut mat_out)
            .unwrap();
        matrix
            .clone()
            .mat_vec_mul_mt_into_slice(&[], &mut mat_out)
            .unwrap();
        assert_eq!(mat_out, [0, 0]);
        let mut vec_out: [i32; 0] = [];
        matrix
            .clone()
            .vec_mat_mul_into_slice(&[3, 4], &mut vec_out)
            .unwrap();
        matrix
            .vec_mat_mul_mt_into_slice(&[3, 4], &mut vec_out)
            .unwrap();

        let matrix = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(matrix.clone().mat_vec_mul(&[1, 2, 3]), Ok(vec![]));
        assert_eq!(matrix.clone().mat_vec_mul_mt(&[1, 2, 3]), Ok(vec![]));
        assert_eq!(matrix.clone().vec_mat_mul(&[]), Ok(vec![0, 0, 0]));
        assert_eq!(matrix.clone().vec_mat_mul_mt(&[]), Ok(vec![0, 0, 0]));
        let mut vec_out = [1, 1, 1];
        matrix
            .clone()
            .vec_mat_mul_into_slice(&[], &mut vec_out)
            .unwrap();
        matrix.vec_mat_mul_mt_into_slice(&[], &mut vec_out).unwrap();
        assert_eq!(vec_out, [0, 0, 0]);

        let backing = Matrix::<i32>::new(3, 4, vec![0; 12]).unwrap();
        for (rows, cols) in [(0..0, 1..4), (1..3, 2..2), (0..0, 0..0)] {
            let slice = backing.slice(rows, cols).unwrap();
            let lhs = vec![1; slice.cols()];
            let rhs = vec![1; slice.rows()];
            assert_eq!(slice.mat_vec_mul(&lhs).unwrap().len(), slice.rows());
            assert_eq!(slice.mat_vec_mul_mt(&lhs).unwrap().len(), slice.rows());
            assert_eq!(slice.vec_mat_mul(&rhs).unwrap().len(), slice.cols());
            assert_eq!(slice.vec_mat_mul_mt(&rhs).unwrap().len(), slice.cols());
        }
    }
}

#[cfg(test)]
mod noncommutative_mat_vec_tests {
    use num::Zero;
    use std::ops::{Add, AddAssign, Mul};

    use tensor_math::definitions::matrix::Matrix;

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

    fn nc(value: i32) -> NC {
        NC(value, 1)
    }

    #[test]
    fn matrix_vector_multiplication_preserves_noncommutative_operand_order() {
        let matrix = Matrix::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();
        let vector = [nc(5), nc(6)];

        let mat_vec = vec![NC(17, 13), NC(39, 13)];
        let vec_mat = vec![NC(23, 6), NC(34, 8)];
        assert_eq!(matrix.clone().mat_vec_mul(&vector).unwrap(), mat_vec);
        assert_eq!(matrix.clone().mat_vec_mul_mt(&vector).unwrap(), mat_vec);
        assert_eq!(matrix.clone().vec_mat_mul(&vector).unwrap(), vec_mat);
        assert_eq!(matrix.clone().vec_mat_mul_mt(&vector).unwrap(), vec_mat);

        let mut output = [NC::zero(), NC::zero()];
        matrix
            .clone()
            .mat_vec_mul_into_slice(&vector, &mut output)
            .unwrap();
        assert_eq!(output.as_slice(), mat_vec);
        matrix
            .clone()
            .mat_vec_mul_mt_into_slice(&vector, &mut output)
            .unwrap();
        assert_eq!(output.as_slice(), mat_vec);
        matrix
            .clone()
            .vec_mat_mul_into_slice(&vector, &mut output)
            .unwrap();
        assert_eq!(output.as_slice(), vec_mat);
        matrix
            .vec_mat_mul_mt_into_slice(&vector, &mut output)
            .unwrap();
        assert_eq!(output.as_slice(), vec_mat);

        let mut slice_backing = Matrix::new(4, 4, vec![NC(0, 0); 16]).unwrap();
        slice_backing[(1, 1)] = nc(1);
        slice_backing[(1, 2)] = nc(2);
        slice_backing[(2, 1)] = nc(3);
        slice_backing[(2, 2)] = nc(4);
        let slice = slice_backing.slice(1..3, 1..3).unwrap();
        assert_eq!(slice.mat_vec_mul(&vector).unwrap(), mat_vec);
        assert_eq!(slice.mat_vec_mul_mt(&vector).unwrap(), mat_vec);
        assert_eq!(slice.vec_mat_mul(&vector).unwrap(), vec_mat);
        assert_eq!(slice.vec_mat_mul_mt(&vector).unwrap(), vec_mat);
    }

    #[test]
    fn parallel_vector_matrix_multiplication_preserves_noncommutative_operand_order() {
        // Wide enough to take the parallel column-block path.
        let (rows, cols) = (3, 2000);
        let matrix = Matrix::new(
            rows,
            cols,
            (0..rows * cols).map(|k| nc((k % 11) as i32 - 5)).collect(),
        )
        .unwrap();
        let vector = [nc(2), nc(-3), nc(4)];
        let expected: Vec<NC> = (0..cols)
            .map(|j| {
                let mut acc = NC::zero();
                for (i, vi) in vector.iter().enumerate() {
                    acc += vi.clone() * matrix[(i, j)].clone();
                }
                acc
            })
            .collect();

        assert_eq!(matrix.clone().vec_mat_mul_mt(&vector).unwrap(), expected);
        let mut output = vec![NC::zero(); cols];
        matrix
            .as_matrix_slice()
            .vec_mat_mul_mt_into_slice(&vector, &mut output)
            .unwrap();
        assert_eq!(output, expected);
    }
}
