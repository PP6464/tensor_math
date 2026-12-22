//! Construction and manipulation methods for [`Matrix`], and helper functions for pooling.
//!
//! - Constructors: [`Matrix::zeros`], [`Matrix::identity`], [`Matrix::from_value`],
//!   [`Matrix::from_shape`] and [`Matrix::rand`].
//! - Reshaping and mapping: [`Matrix::reshape`], [`Matrix::map`], [`Matrix::map_refs`] and their
//!   parallel `par_` forms.
//! - Iteration and assignment: [`Matrix::enumerated_iter`], [`Matrix::enumerated_iter_mut`] and
//!   [`Matrix::set_all`].
//! - Slicing: [`Matrix::slice`] and [`Matrix::slice_mut`].
//! - Rearranging: [`Matrix::transpose`], [`Matrix::into_transpose`], [`Matrix::flip_rows`],
//!   [`Matrix::flip_cols`], [`Matrix::flip`], [`Matrix::concat_along_rows`] and
//!   [`Matrix::concat_along_cols`].
//! - Pooling and clipping: [`Matrix::pool`], [`Matrix::pool_indexed`] and [`Matrix::clip`], with
//!   the pooling functions [`pool_sum_mat`], [`pool_min_mat`], [`pool_max_mat`] and
//!   [`pool_avg_mat`].
//!
//! Most of these also have a multi-threaded `_mt` or `par_` form.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice::MatrixSlice;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::definitions::traits::Scalar;
use num::{NumCast, One, Zero};
use rand::distr::{Distribution, StandardUniform};
use rand::RngExt;
use rayon::iter::{
    IndexedParallelIterator, IntoParallelIterator, IntoParallelRefIterator,
    IntoParallelRefMutIterator, ParallelIterator,
};
use rayon::slice::ParallelSliceMut;
use std::cmp::min;
use std::mem::MaybeUninit;
use std::ops::{Add, Range};

/// Collects the elements of a `rows` x `cols` matrix, given in row-major order, into a new
/// buffer holding them in the row-major order of the transpose.
///
/// # Panics
/// Panics if `elements` does not yield exactly `rows * cols` elements.
fn scatter_transpose<T>(
    rows: usize,
    cols: usize,
    elements: impl ExactSizeIterator<Item = T>,
) -> Vec<T> {
    let len = rows * cols;
    assert_eq!(
        elements.len(),
        len,
        "scatter_transpose: wrong element count"
    );

    let mut new_elements = Vec::<T>::with_capacity(len);
    let buf = new_elements.spare_capacity_mut();

    elements.enumerate().for_each(|(index, e)| {
        let i = index / cols;
        let j = index % cols;
        let new_index = j * rows + i;
        buf[new_index].write(e);
    });

    // SAFETY: There are exactly `len` elements, and transposition assigns each a unique slot
    // below `len`.
    unsafe { new_elements.set_len(len) };
    new_elements
}

/// Collects the elements of a `rows` x `cols` matrix, given in row-major order, into a new
/// buffer holding them in the row-major order of the transpose, using many threads.
///
/// # Panics
/// Panics if `elements` does not yield exactly `rows * cols` elements.
fn scatter_transpose_mt<T: Send>(
    rows: usize,
    cols: usize,
    elements: impl IndexedParallelIterator<Item = T>,
) -> Vec<T> {
    struct ThreadSafePtr<O>(*mut O);

    impl<O> ThreadSafePtr<O> {
        fn add(&self, offset: usize) -> ThreadSafePtr<O> {
            // SAFETY: Callers pass only output offsets proven to be within the allocated buffer.
            unsafe { ThreadSafePtr(self.0.add(offset)) }
        }

        fn write(&self, value: O) {
            // SAFETY: Callers write only to their uniquely assigned, uninitialized output slot.
            unsafe { self.0.write(value) }
        }
    }

    // SAFETY: Each thread only moves its own `O` values into distinct, in-bounds slots, so sharing
    // the pointer is sound whenever the values themselves may be sent between threads.
    unsafe impl<O: Send> Sync for ThreadSafePtr<O> {}
    // SAFETY: As above.
    unsafe impl<O: Send> Send for ThreadSafePtr<O> {}

    let len = rows * cols;
    assert_eq!(
        elements.len(),
        len,
        "scatter_transpose_mt: wrong element count"
    );

    let mut new_elements = Vec::<T>::with_capacity(len);
    let buf = new_elements.spare_capacity_mut();
    let buf_start = ThreadSafePtr(buf.as_mut_ptr());

    elements.enumerate().for_each(|(index, e)| {
        let i = index / cols;
        let j = index % cols;
        let new_index = j * rows + i;
        let to_insert = MaybeUninit::new(e);
        buf_start.add(new_index).write(to_insert);
    });

    // SAFETY: There are exactly `len` elements, and transposition assigns each a unique slot
    // below `len`.
    unsafe { new_elements.set_len(len) };
    new_elements
}

fn validate_slice_ranges(
    rows: usize,
    cols: usize,
    rows_range: &Range<usize>,
    cols_range: &Range<usize>,
) -> Result<(), TensorErrors> {
    if rows_range.end > rows {
        return Err(TensorErrors::SliceIndicesOutOfBounds {
            start: rows_range.start,
            end: rows_range.end,
            length: rows,
            axis: 0,
        });
    }

    if rows_range.start > rows_range.end {
        return Err(TensorErrors::InvalidInterval {
            max: rows_range.end as f64,
            min: rows_range.start as f64,
        });
    }

    if cols_range.end > cols {
        return Err(TensorErrors::SliceIndicesOutOfBounds {
            start: cols_range.start,
            end: cols_range.end,
            length: cols,
            axis: 1,
        });
    }

    if cols_range.start > cols_range.end {
        return Err(TensorErrors::InvalidInterval {
            max: cols_range.end as f64,
            min: cols_range.start as f64,
        });
    }

    Ok(())
}

/*
--------------------------------------------
* Matrix utility constructors
--------------------------------------------
*/

/// Constructors.
impl<T> Matrix<T> {
    /// Creates a matrix filled with a single value.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::from_value(2, 2, 7);
    /// assert_eq!(matrix.elements(), &[7, 7, 7, 7]);
    /// ```
    pub fn from_value(rows: usize, cols: usize, value: T) -> Self
    where
        T: Clone,
    {
        let elements = vec![value; rows * cols];
        Matrix {
            rows,
            cols,
            elements,
        }
    }

    /// Generate a tensor of the specified shape filled with random values.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::<i32>::rand(2, 3);
    /// assert_eq!((matrix.rows(), matrix.cols()), (2, 3));
    /// assert_eq!(matrix.elements().len(), 6);
    /// ```
    pub fn rand(rows: usize, cols: usize) -> Matrix<T>
    where
        StandardUniform: Distribution<T>,
    {
        let mut elements = Vec::with_capacity(rows * cols);
        let buf = elements.spare_capacity_mut();
        let mut rng = rand::rng();

        buf.iter_mut().for_each(|e| {
            e.write(rng.random());
        });

        // SAFETY: Every element below the new length is initialized before the vector is exposed.
        unsafe {
            elements.set_len(rows * cols);
        }

        Matrix {
            rows,
            cols,
            elements,
        }
    }

    /// Constructs a matrix filled with `T::default()`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::<i32>::from_shape(2, 1);
    /// assert_eq!((matrix.rows(), matrix.cols()), (2, 1));
    /// assert_eq!(matrix.elements(), &[0, 0]);
    /// ```
    pub fn from_shape(rows: usize, cols: usize) -> Matrix<T>
    where
        T: Default + Clone,
    {
        let elements = vec![T::default(); rows * cols];
        Matrix {
            rows,
            cols,
            elements,
        }
    }

    /// Returns a matrix of the specified shape filled with `T::zero()`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::<i32>::zeros(2, 2);
    /// assert_eq!(matrix.elements(), &[0, 0, 0, 0]);
    /// ```
    pub fn zeros(rows: usize, cols: usize) -> Matrix<T>
    where
        T: Zero + Clone,
    {
        Matrix::from_value(rows, cols, T::zero())
    }

    /// Returns n for an nxn matrix, or fails otherwise.
    pub(crate) fn square_order(&self) -> Result<usize, TensorErrors> {
        if !self.is_square() {
            return Err(TensorErrors::NonSquareMatrix);
        }

        Ok(self.rows)
    }

    /// Constructs an identity matrix of `T` values of the given size.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::identity(3);
    /// assert_eq!(matrix.get((1, 1)), Some(&1));
    /// assert_eq!(matrix.get((0, 1)), Some(&0));
    /// ```
    pub fn identity(n: usize) -> Matrix<T>
    where
        T: Zero + One + Clone,
    {
        let mut t = Matrix::zeros(n, n);

        for i in 0..n {
            t[&[i, i]] = T::one();
        }

        t
    }

    /// Constructs an identity matrix of `T` values of the given size.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// assert_eq!(Matrix::<i32>::eye(2).elements(), &[1, 0, 0, 1]);
    /// ```
    pub fn eye(n: usize) -> Matrix<T>
    where
        T: Zero + One + Clone,
    {
        let mut t = Matrix::zeros(n, n);

        for i in 0..n {
            t[&[i, i]] = T::one();
        }

        t
    }
}

impl<T: Default> Default for Matrix<T> {
    fn default() -> Self {
        Matrix {
            rows: 1,
            cols: 1,
            elements: vec![T::default()],
        }
    }
}

/*
--------------------------------------------
* Basic matrix utility functions
--------------------------------------------
*/

/// Reshaping, mapping, iteration, slicing, flips, transposes, concatenation, pooling and clipping.
impl<T> Matrix<T> {
    /// Reshapes the matrix.
    /// This will fail if `new_rows * new_cols != self.element_count()`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::from_value(2, 3, 1).reshape(3, 2).unwrap();
    /// assert_eq!((matrix.rows(), matrix.cols()), (3, 2));
    /// assert!(matrix.reshape(5, 2).is_err());
    /// ```
    pub fn reshape(self, new_rows: usize, new_cols: usize) -> Result<Matrix<T>, TensorErrors> {
        if new_rows * new_cols != self.shape().element_count() {
            return Err(TensorErrors::ShapeSizeDoesNotMatch);
        }

        Ok(
            // SAFETY: The preceding check establishes that the new and existing element counts are equal.
            unsafe { self.reshape_unchecked(new_rows, new_cols) },
        )
    }

    /// Reshapes the tensor without checking compatibility of shapes.
    pub(crate) unsafe fn reshape_unchecked(self, new_rows: usize, new_cols: usize) -> Matrix<T> {
        debug_assert_eq!(
            new_rows * new_cols,
            self.elements.len(),
            "Matrix::reshape_unchecked: element count mismatch"
        );
        Matrix {
            elements: self.elements,
            rows: new_rows,
            cols: new_cols,
        }
    }

    /// Applies the given function over the matrix elementwise, consuming its elements.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let doubled = Matrix::new(1, 2, vec![2, 3]).unwrap().map(|x| x * 2);
    /// assert_eq!(doubled.elements(), &[4, 6]);
    /// ```
    pub fn map<F>(self, f: impl FnMut(T) -> F) -> Matrix<F> {
        let rows = self.rows;
        let cols = self.cols;

        Matrix {
            elements: self.elements.into_iter().map(f).collect(),
            rows,
            cols,
        }
    }

    /// Applies the given function over the matrix elementwise by reference.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(1, 2, vec![2, 3]).unwrap();
    /// let formatted = matrix.map_refs(ToString::to_string);
    /// assert_eq!(formatted.elements(), &["2", "3"]);
    /// ```
    pub fn map_refs<F>(&self, f: impl FnMut(&T) -> F) -> Matrix<F> {
        let rows = self.rows;
        let cols = self.cols;

        Matrix {
            elements: self.iter().map(f).collect(),
            rows,
            cols,
        }
    }

    /// Applies the given function over the matrix elementwise, consuming its elements in parallel.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let doubled = Matrix::new(1, 2, vec![2, 3]).unwrap().par_map(|x| x * 2);
    /// assert_eq!(doubled.elements(), &[4, 6]);
    /// ```
    pub fn par_map<F: Send>(self, f: impl Fn(T) -> F + Send + Sync) -> Matrix<F>
    where
        T: Send + Sync,
    {
        let rows = self.rows;
        let cols = self.cols;

        Matrix {
            elements: self.elements.into_par_iter().map(f).collect(),
            rows,
            cols,
        }
    }

    /// Applies the given function over the entire tensor elementwise by consuming the elements.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// use rayon::iter::ParallelIterator;
    /// assert_eq!(m.par_map_refs(|x| *x + 1).elements(), &[2, 3, 4, 5]);
    /// ```
    pub fn par_map_refs<F: Send>(&self, f: impl Fn(&T) -> F + Send + Sync) -> Matrix<F>
    where
        T: Send + Sync,
    {
        let rows = self.rows;
        let cols = self.cols;

        Matrix {
            elements: self.par_iter().map(f).collect(),
            rows,
            cols,
        }
    }

    /// Returns an iterator that is enumerated with matrix indices.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
    /// let entries: Vec<_> = matrix.enumerated_iter()
    ///     .map(|(index, value)| (index, *value)).collect();
    /// assert_eq!(entries, vec![((0, 0), 10), ((0, 1), 20),
    ///                          ((1, 0), 30), ((1, 1), 40)]);
    /// ```
    pub fn enumerated_iter(&self) -> impl Iterator<Item = ((usize, usize), &T)> {
        let cols = self.cols();
        self.iter()
            .enumerate()
            .map(move |(index, elem)| ((index / cols, index % cols), elem))
    }

    /// Returns a parallel iterator that is enumerated with matrix indices.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// use rayon::iter::ParallelIterator;
    /// assert_eq!(m.enumerated_par_iter().count(), 4);
    /// ```
    pub fn enumerated_par_iter(&self) -> impl ParallelIterator<Item = ((usize, usize), &T)>
    where
        T: Send + Sync,
    {
        let cols = self.cols();
        self.par_iter()
            .enumerate()
            .map(move |(index, elem)| ((index / cols, index % cols), elem))
    }

    /// Returns a mutable iterator that is enumerated with matrix indices.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// m.enumerated_iter_mut().for_each(|(_, x)| *x = 5);
    /// assert_eq!(m.elements()[0], 5);
    /// ```
    pub fn enumerated_iter_mut(&mut self) -> impl Iterator<Item = ((usize, usize), &mut T)> {
        let cols = self.cols();
        self.iter_mut()
            .enumerate()
            .map(move |(index, elem)| ((index / cols, index % cols), elem))
    }

    /// Returns a parallel mutable iterator that is enumerated with matrix indices.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// use rayon::iter::ParallelIterator;
    /// m.enumerated_par_iter_mut().for_each(|(_, x)| *x = 5);
    /// assert_eq!(m.elements()[0], 5);
    /// ```
    pub fn enumerated_par_iter_mut(
        &mut self,
    ) -> impl ParallelIterator<Item = ((usize, usize), &mut T)>
    where
        T: Send + Sync,
    {
        let cols = self.cols();
        self.par_iter_mut()
            .enumerate()
            .map(move |(index, elem)| ((index / cols, index % cols), elem))
    }

    /// Sets all the values in the mutable matrix to the given values.
    /// This fails if the shape of the values does not match the matrix's shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::from_value(1, 2, 0);
    /// matrix.set_all(&Matrix::new(1, 2, vec![4, 5]).unwrap()).unwrap();
    /// assert_eq!(matrix.elements(), &[4, 5]);
    /// assert!(matrix.set_all(&Matrix::from_value(2, 1, 9)).is_err());
    /// ```
    pub fn set_all(&mut self, values: &Matrix<T>) -> Result<(), TensorErrors>
    where
        T: Clone,
    {
        if self.rows() != values.rows() || self.cols() != values.cols() {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: values.shape(),
                op: "set_all",
            });
        }

        self.elements.clone_from_slice(values);

        Ok(())
    }

    /// Sets all the values in the mutable matrix to the given values.
    /// This fails if the shape of the values does not match the matrix's shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::from_value(1, 2, 0);
    /// let source = Matrix::new(1, 2, vec![7, 8]).unwrap();
    /// matrix.set_all_from_slice(&source.as_matrix_slice()).unwrap();
    /// assert_eq!(matrix.elements(), &[7, 8]);
    /// let wrong_shape = Matrix::from_value(2, 1, 5);
    /// assert!(matrix.set_all_from_slice(&wrong_shape.as_matrix_slice()).is_err());
    /// ```
    pub fn set_all_from_slice(&mut self, values: &MatrixSlice<T>) -> Result<(), TensorErrors>
    where
        T: Clone,
    {
        if self.rows() != values.rows() || self.cols() != values.cols() {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: values.shape(),
                op: "set_all",
            });
        }

        for (index, value) in values.enumerated_iter() {
            // SAFETY: The index is valid by the surrounding bounds checks or bounded iteration.
            unsafe { *self.get_unchecked_mut(index) = value.clone() }
        }

        Ok(())
    }

    /*
    --------------------------------------------
    * Matrix slicing
    --------------------------------------------
    */

    /// Returns an immutable cloned slice to a specified region of the matrix.
    /// This fails if for either range, `range.start > range.end`,
    /// or if the indices include an out-of-bounds index.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 3, (1..=6).collect()).unwrap();
    /// let slice = matrix.slice(0..2, 1..3).unwrap();
    /// assert_eq!(slice.iter().copied().collect::<Vec<_>>(), vec![2, 3, 5, 6]);
    /// assert!(matrix.slice(0..3, 0..1).is_err());
    /// ```
    pub fn slice(
        &self,
        rows_range: Range<usize>,
        cols_range: Range<usize>,
    ) -> Result<MatrixSlice<'_, T>, TensorErrors> {
        validate_slice_ranges(self.rows, self.cols, &rows_range, &cols_range)?;

        Ok(
            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe { self.slice_unchecked(rows_range, cols_range) },
        )
    }

    /// Slices the matrix without checking bounds.
    pub(crate) unsafe fn slice_unchecked(
        &self,
        rows_range: Range<usize>,
        cols_range: Range<usize>,
    ) -> MatrixSlice<'_, T> {
        debug_assert!(
            rows_range.start <= rows_range.end
                && rows_range.end <= self.rows
                && cols_range.start <= cols_range.end
                && cols_range.end <= self.cols,
            "Matrix::slice_unchecked: ranges ({rows_range:?}, {cols_range:?}) invalid for shape ({}, {})",
            self.rows,
            self.cols
        );
        MatrixSlice {
            orig: self,
            start: (rows_range.start, cols_range.start),
            end: (rows_range.end, cols_range.end),
        }
    }

    /// Returns a slice covering the entire matrix.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.as_matrix_slice().get((0, 0)), Some(&1));
    /// ```
    pub fn as_matrix_slice(&self) -> MatrixSlice<'_, T> {
        MatrixSlice {
            orig: self,
            start: (0, 0),
            end: (self.rows, self.cols),
        }
    }

    /// Returns a mutable slice to a specific region of the matrix.
    /// This fails if for either range, `range.start > range.end`,
    /// or if the indices include an out-of-bounds index.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let mut matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// matrix.slice_mut(0..1, 0..2).unwrap().iter_mut()
    ///     .for_each(|value| *value *= 10);
    /// assert_eq!(matrix.elements(), &[10, 20, 3, 4]);
    /// assert!(matrix.slice_mut(0..3, 0..1).is_err());
    /// ```
    pub fn slice_mut(
        &mut self,
        rows_range: Range<usize>,
        cols_range: Range<usize>,
    ) -> Result<MatrixSliceMut<'_, T>, TensorErrors> {
        validate_slice_ranges(self.rows, self.cols, &rows_range, &cols_range)?;

        Ok(
            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe { self.slice_unchecked_mut(rows_range, cols_range) },
        )
    }

    /// Slices the matrix mutably without checking bounds.
    pub(crate) unsafe fn slice_unchecked_mut(
        &'_ mut self,
        rows_range: Range<usize>,
        cols_range: Range<usize>,
    ) -> MatrixSliceMut<'_, T> {
        debug_assert!(
            rows_range.start <= rows_range.end
                && rows_range.end <= self.rows
                && cols_range.start <= cols_range.end
                && cols_range.end <= self.cols,
            "Matrix::slice_unchecked_mut: ranges ({rows_range:?}, {cols_range:?}) invalid for shape ({}, {})",
            self.rows,
            self.cols
        );
        MatrixSliceMut {
            orig: self,
            start: (rows_range.start, cols_range.start),
            end: (rows_range.end, cols_range.end),
        }
    }

    /// Returns a mutable slice covering the entire matrix.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.as_matrix_slice_mut().get((0, 0)), Some(&1));
    /// ```
    pub fn as_matrix_slice_mut(&mut self) -> MatrixSliceMut<'_, T> {
        MatrixSliceMut {
            start: (0, 0),
            end: (self.rows, self.cols),
            orig: self,
        }
    }

    /*
    --------------------------------------------
    * Matrix flips and transposition
    --------------------------------------------
    */

    /// Reverses the elements within each row.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let flipped = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap().flip_rows();
    /// assert_eq!(flipped.elements(), &[2, 1, 4, 3]);
    /// ```
    pub fn flip_rows(mut self) -> Matrix<T> {
        let cols = self.cols;

        if cols == 0 || self.rows == 0 {
            return self;
        }

        self.elements.chunks_mut(cols).for_each(|c| c.reverse());

        self
    }

    /// Flips the contents of the rows of a matrix.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.flip_rows_mt().elements(), &[2, 1, 4, 3]);
    /// ```
    pub fn flip_rows_mt(mut self) -> Matrix<T>
    where
        T: Send + Sync,
    {
        let cols = self.cols;

        if cols == 0 || self.rows == 0 {
            return self;
        }

        self.elements.par_chunks_mut(cols).for_each(|c| c.reverse());

        self
    }

    /// Reverses the order of the matrix rows.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let flipped = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap().flip_cols();
    /// assert_eq!(flipped.elements(), &[3, 4, 1, 2]);
    /// ```
    pub fn flip_cols(mut self) -> Matrix<T> {
        let cols = self.cols;
        let rows = self.rows;

        if rows == 0 || cols == 0 {
            return self;
        }

        let (mut low, mut high) = (0, rows - 1);

        while low < high {
            let (top, bottom) = self.elements.split_at_mut(high * cols);
            let row_low = top.get_mut(low * cols..low * cols + cols).unwrap();
            let row_high = bottom.get_mut(..cols).unwrap();
            row_low.swap_with_slice(row_high);
            low += 1;
            high -= 1;
        }

        self
    }

    /// Flips the contents of the columns of a matrix.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.flip_cols_mt().elements(), &[3, 4, 1, 2]);
    /// ```
    pub fn flip_cols_mt(mut self) -> Matrix<T>
    where
        T: Send + Sync,
    {
        let cols = self.cols;
        let mid = self.rows / 2;

        if self.rows == 0 || self.cols == 0 {
            return self;
        }

        let (top, rest) = self.elements.split_at_mut(mid * cols);
        let bottom = rest.get_mut(rest.len() - mid * cols..).unwrap();

        top.par_chunks_mut(cols)
            .zip(bottom.par_chunks_mut(cols).rev())
            .for_each(|(t, b)| t.swap_with_slice(b));

        self
    }

    /// Flips a matrix along both the rows and the columns.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.flip().elements(), &[4, 3, 2, 1]);
    /// ```
    pub fn flip(mut self) -> Matrix<T> {
        let cols = self.cols;
        let rows = self.rows;

        if self.rows == 0 || self.cols == 0 {
            return self;
        }

        let (mut low, mut high) = (0, rows - 1);

        while low < high {
            let (top, bottom) = self.elements.split_at_mut(high * cols);
            let row_low = top.get_mut(low * cols..low * cols + cols).unwrap();
            let row_high = bottom.get_mut(..cols).unwrap();
            row_low.swap_with_slice(row_high);

            // Flip the row contents as well
            row_low.reverse();
            row_high.reverse();

            low += 1;
            high -= 1;
        }

        if low == high {
            // Need to flip the middle row
            self.elements
                .get_mut(low * cols..low * cols + cols)
                .unwrap()
                .reverse();
        }

        self
    }

    /// Flips a matrix along both the rows and the columns.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.flip_mt().elements(), &[4, 3, 2, 1]);
    /// ```
    pub fn flip_mt(mut self) -> Matrix<T>
    where
        T: Send + Sync,
    {
        let cols = self.cols;
        let mid = self.rows / 2;

        if self.rows == 0 || self.cols == 0 {
            return self;
        }

        let (top, rest) = self.elements.split_at_mut(mid * cols);
        let bottom = rest.get_mut(rest.len() - mid * cols..).unwrap();

        top.par_chunks_mut(cols)
            .zip(bottom.par_chunks_mut(cols).rev())
            .for_each(|(t, b)| {
                t.swap_with_slice(b);
                // Need to flip the rows too
                t.reverse();
                b.reverse();
            });

        if !self.rows.is_multiple_of(2) {
            // Need to flip the middle row
            self.elements
                .get_mut(mid * cols..mid * cols + cols)
                .unwrap()
                .reverse();
        }

        self
    }

    /// Returns the transpose of the matrix, exchanging rows and columns, and leaves the matrix
    /// as it is.
    ///
    /// The elements are cloned into the new matrix. To move them instead, which also works when
    /// `T` is not [`Clone`], use [`Matrix::into_transpose`].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let m = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
    /// let transposed = m.transpose();
    /// assert_eq!((transposed.rows(), transposed.cols()), (3, 2));
    /// assert_eq!(transposed.elements(), &[1, 4, 2, 5, 3, 6]);
    ///
    /// // The original matrix can still be used.
    /// assert_eq!(m.elements(), &[1, 2, 3, 4, 5, 6]);
    /// ```
    pub fn transpose(&self) -> Matrix<T>
    where
        T: Clone,
    {
        let elements = if self.is_vector_shape() {
            // A row or column vector keeps its elements in the same order when transposed.
            self.elements.clone()
        } else {
            scatter_transpose(self.rows, self.cols, self.elements.iter().cloned())
        };

        Matrix {
            elements,
            rows: self.cols,
            cols: self.rows,
        }
    }

    /// Transposes the matrix, exchanging rows and columns, by moving its elements into the new
    /// matrix.
    ///
    /// Unlike [`Matrix::transpose`], this consumes the matrix and never clones an element, so it
    /// also works when `T` is not [`Clone`]. A row or column vector is transposed without moving
    /// any element, since its elements stay in the same order.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let transposed = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap().into_transpose();
    /// assert_eq!((transposed.rows(), transposed.cols()), (3, 2));
    /// assert_eq!(transposed.elements(), &[1, 4, 2, 5, 3, 6]);
    ///
    /// // A type that cannot be cloned can still be transposed.
    /// struct Token(u8);
    /// let tokens = Matrix::new(2, 2, (0..4).map(Token).collect()).unwrap();
    /// let ids: Vec<u8> = tokens.into_transpose().elements().iter().map(|t| t.0).collect();
    /// assert_eq!(ids, vec![0, 2, 1, 3]);
    /// ```
    pub fn into_transpose(self) -> Matrix<T> {
        let elements = if self.is_vector_shape() {
            // A row or column vector keeps its elements in the same order when transposed.
            self.elements
        } else {
            scatter_transpose(self.rows, self.cols, self.elements.into_iter())
        };

        Matrix {
            elements,
            rows: self.cols,
            cols: self.rows,
        }
    }

    /// Returns the transpose of the matrix using many threads, and leaves the matrix as it is.
    ///
    /// The elements are cloned into the new matrix. To move them instead, which also works when
    /// `T` is not [`Clone`], use [`Matrix::into_transpose_mt`].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.transpose_mt().elements(), &[1, 3, 2, 4]);
    /// assert_eq!(m.elements(), &[1, 2, 3, 4]);
    /// ```
    pub fn transpose_mt(&self) -> Matrix<T>
    where
        T: Clone + Send + Sync,
    {
        let elements = if self.is_vector_shape() {
            // A row or column vector keeps its elements in the same order when transposed.
            self.elements.clone()
        } else {
            scatter_transpose_mt(self.rows, self.cols, self.elements.par_iter().cloned())
        };

        Matrix {
            elements,
            rows: self.cols,
            cols: self.rows,
        }
    }

    /// Transposes the matrix using many threads, by moving its elements into the new matrix.
    ///
    /// Unlike [`Matrix::transpose_mt`], this consumes the matrix and never clones an element, so
    /// it also works when `T` is not [`Clone`]. A row or column vector is transposed without
    /// moving any element, since its elements stay in the same order.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.into_transpose_mt().elements(), &[1, 3, 2, 4]);
    /// ```
    pub fn into_transpose_mt(self) -> Matrix<T>
    where
        T: Send,
    {
        let elements = if self.is_vector_shape() {
            // A row or column vector keeps its elements in the same order when transposed.
            self.elements
        } else {
            scatter_transpose_mt(self.rows, self.cols, self.elements.into_par_iter())
        };

        Matrix {
            elements,
            rows: self.cols,
            cols: self.rows,
        }
    }

    /// Whether the matrix has at most one row or at most one column, so that its row-major and
    /// column-major element orders are the same.
    fn is_vector_shape(&self) -> bool {
        self.rows <= 1 || self.cols <= 1
    }

    /*
    --------------------------------------------
    * Matrix concatenation
    --------------------------------------------
    */

    /// Concatenates two matrices along the columns.
    /// This fails if the number of columns do not match.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let top = Matrix::new(1, 2, vec![1, 2]).unwrap();
    /// let bottom = Matrix::new(1, 2, vec![3, 4]).unwrap();
    /// let joined = top.concat_along_cols(bottom).unwrap();
    /// assert_eq!((joined.rows(), joined.cols()), (2, 2));
    /// assert_eq!(joined.elements(), &[1, 2, 3, 4]);
    /// assert!(Matrix::from_value(1, 2, 0)
    ///     .concat_along_cols(Matrix::from_value(2, 1, 0)).is_err());
    /// ```
    pub fn concat_along_cols(self, other: Matrix<T>) -> Result<Matrix<T>, TensorErrors> {
        if self.cols != other.cols {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "concat_cols",
            });
        }

        Ok(
            // SAFETY: The preceding checks establish equal ranks and matching dimensions outside the concatenation axis.
            unsafe { self.concat_along_cols_unchecked(other) },
        )
    }

    /// Concatenates two matrices along the columns without checking for shape compatibility.
    pub(crate) unsafe fn concat_along_cols_unchecked(mut self, other: Matrix<T>) -> Matrix<T> {
        debug_assert_eq!(
            self.cols, other.cols,
            "Matrix::concat_along_cols_unchecked: column counts differ"
        );
        self.elements.extend(other.elements);

        Matrix {
            rows: self.rows + other.rows,
            cols: self.cols,
            elements: self.elements,
        }
    }

    /// Concatenates two matrices along the rows.
    /// This fails if the number of rows do not match.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let left = Matrix::new(2, 1, vec![1, 2]).unwrap();
    /// let right = Matrix::new(2, 2, vec![3, 4, 5, 6]).unwrap();
    /// let joined = left.concat_along_rows(right).unwrap();
    /// assert_eq!((joined.rows(), joined.cols()), (2, 3));
    /// assert_eq!(joined.elements(), &[1, 3, 4, 2, 5, 6]);
    /// assert!(Matrix::from_value(1, 1, 0)
    ///     .concat_along_rows(Matrix::from_value(2, 1, 0)).is_err());
    /// ```
    pub fn concat_along_rows(self, other: Matrix<T>) -> Result<Matrix<T>, TensorErrors> {
        if self.rows != other.rows {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "concat_rows",
            });
        }

        Ok(
            // SAFETY: The preceding checks establish equal ranks and matching dimensions outside the concatenation axis.
            unsafe { self.concat_along_rows_unchecked(other) },
        )
    }

    /// Concatenates two matrices along the rows without checking for shape compatibility.
    pub(crate) unsafe fn concat_along_rows_unchecked(self, other: Matrix<T>) -> Matrix<T> {
        debug_assert_eq!(
            self.rows, other.rows,
            "Matrix::concat_along_rows_unchecked: row counts differ"
        );
        let mut new_elements = Vec::with_capacity(self.elements.len() + other.elements.len());
        let mut self_iter = self.elements.into_iter();
        let mut other_iter = other.elements.into_iter();

        (0..self.rows).for_each(|_| {
            new_elements.extend(self_iter.by_ref().take(self.cols));
            new_elements.extend(other_iter.by_ref().take(other.cols));
        });

        Matrix {
            rows: self.rows,
            cols: self.cols + other.cols,
            elements: new_elements,
        }
    }

    /*
    --------------------------------------------
    * Matrix pooling and clipping
    --------------------------------------------
    */

    /// Pools a `Matrix<T>` into a `Matrix<O>` using a custom pooling function.
    /// The custom function will take a `MatrixSlice<T>` that corresponds to the slice that the kernel covers.
    /// If the kernel is hanging over the edge of the matrix, then only the bit of the matrix that fits is included.
    /// This will fail if either the kernel or stride shape contains 0, or if the matrix is empty.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let sums = matrix.pool(
    ///     |window| window.iter().copied().sum::<i32>(),
    ///     (2, 2),
    ///     (2, 2),
    /// ).unwrap();
    /// assert_eq!(sums.elements(), &[10]);
    /// assert!(matrix.pool(|_| 0, (0, 1), (1, 1)).is_err());
    /// ```
    pub fn pool<O>(
        &self,
        pool_fn: impl Fn(MatrixSlice<T>) -> O,
        kernel_shape: (usize, usize),
        stride_shape: (usize, usize),
    ) -> Result<Matrix<O>, TensorErrors> {
        if kernel_shape.0 == 0 || kernel_shape.1 == 0 || stride_shape.0 == 0 || stride_shape.1 == 0
        {
            return Err(TensorErrors::ShapeContainsZero);
        }

        if self.elements.is_empty() {
            return Err(TensorErrors::TensorEmpty { op: "Pooling" });
        }

        let res_shape = (
            self.rows.div_ceil(stride_shape.0),
            self.cols.div_ceil(stride_shape.1),
        );
        let mut elements = Vec::with_capacity(res_shape.0 * res_shape.1);
        for row in 0..res_shape.0 {
            for col in 0..res_shape.1 {
                let start_pos = (row * stride_shape.0, col * stride_shape.1);
                let end_pos = (
                    min(start_pos.0 + kernel_shape.0, self.rows),
                    min(start_pos.1 + kernel_shape.1, self.cols),
                );

                let indices = (start_pos.0..end_pos.0, start_pos.1..end_pos.1);
                let slice = self
                    .slice(indices.0, indices.1)
                    .expect("pool range is in bounds");
                elements.push(pool_fn(slice));
            }
        }

        Ok(Matrix {
            rows: res_shape.0,
            cols: res_shape.1,
            elements,
        })
    }

    /// Pools a `Matrix<T>` into a `Matrix<O>` using a custom pooling function with the index.
    /// The custom function will take a `MatrixSlice<T>` that corresponds to the slice that the kernel covers.
    /// If the kernel is hanging over the edge of the matrix, then only the bit of the matrix that fits is included.
    /// This will fail if either the kernel or stride shape contains 0, or if the matrix is empty.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.pool_indexed(|_, s| s.iter().copied().sum::<i32>(), (2, 2), (2, 2)).unwrap().elements(), &[10]);
    /// ```
    pub fn pool_indexed<O>(
        &self,
        pool_fn: impl Fn((usize, usize), MatrixSlice<T>) -> O,
        kernel_shape: (usize, usize),
        stride_shape: (usize, usize),
    ) -> Result<Matrix<O>, TensorErrors> {
        if kernel_shape.0 == 0 || kernel_shape.1 == 0 || stride_shape.0 == 0 || stride_shape.1 == 0
        {
            return Err(TensorErrors::ShapeContainsZero);
        }

        if self.elements.is_empty() {
            return Err(TensorErrors::TensorEmpty { op: "Pooling" });
        }

        let res_shape = (
            self.rows.div_ceil(stride_shape.0),
            self.cols.div_ceil(stride_shape.1),
        );
        let mut elements = Vec::with_capacity(res_shape.0 * res_shape.1);
        for row in 0..res_shape.0 {
            for col in 0..res_shape.1 {
                let start_pos = (row * stride_shape.0, col * stride_shape.1);
                let end_pos = (
                    min(start_pos.0 + kernel_shape.0, self.rows),
                    min(start_pos.1 + kernel_shape.1, self.cols),
                );

                let indices = (start_pos.0..end_pos.0, start_pos.1..end_pos.1);
                let slice = self
                    .slice(indices.0, indices.1)
                    .expect("pool range is in bounds");
                elements.push(pool_fn(start_pos, slice));
            }
        }

        Ok(Matrix {
            rows: res_shape.0,
            cols: res_shape.1,
            elements,
        })
    }

    /// Pools a `Matrix<T>` into a `Matrix<O>` using a custom pooling function.
    /// The custom function will take a `MatrixSlice<T>` that corresponds to the slice that the kernel covers.
    /// If the kernel is hanging over the edge of the matrix, then only the bit of the matrix that fits is included.
    /// As this is multithreaded, a reference to the pooling function is expected.
    /// This will fail if either the kernel or stride shape contains 0, or if the matrix is empty.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.pool_mt(&|s| s.iter().copied().sum::<i32>(), (2, 2), (2, 2)).unwrap().elements(), &[10]);
    /// ```
    pub fn pool_mt<O: Send + Sync>(
        &self,
        pool_fn: &(impl Fn(MatrixSlice<T>) -> O + Sync),
        kernel_shape: (usize, usize),
        stride_shape: (usize, usize),
    ) -> Result<Matrix<O>, TensorErrors>
    where
        T: Send + Sync,
    {
        if kernel_shape.0 == 0 || kernel_shape.1 == 0 || stride_shape.0 == 0 || stride_shape.1 == 0
        {
            return Err(TensorErrors::ShapeContainsZero);
        }

        if self.elements.is_empty() {
            return Err(TensorErrors::TensorEmpty { op: "Pooling" });
        }

        let res_shape = (
            self.rows.div_ceil(stride_shape.0),
            self.cols.div_ceil(stride_shape.1),
        );

        let elements = (0..res_shape.0 * res_shape.1)
            .into_par_iter()
            .map(|flat_index| {
                let index = (flat_index / res_shape.1, flat_index % res_shape.1);
                let self_pos = (index.0 * stride_shape.0, index.1 * stride_shape.1);
                let self_end_pos = (
                    min(self_pos.0 + kernel_shape.0, self.rows),
                    min(self_pos.1 + kernel_shape.1, self.cols),
                );

                let slice = self
                    .slice(self_pos.0..self_end_pos.0, self_pos.1..self_end_pos.1)
                    .expect("pool range is in bounds");
                pool_fn(slice)
            })
            .collect();

        Ok(Matrix {
            rows: res_shape.0,
            cols: res_shape.1,
            elements,
        })
    }

    /// Pools a `Matrix<T>` into a `Matrix<O>` using a custom pooling function with the index.
    /// The custom function will take a `MatrixSlice<T>` that corresponds to the slice that the kernel covers.
    /// If the kernel is hanging over the edge of the matrix, then only the bit of the matrix that fits is included.
    /// As this is multithreaded, a reference to the pooling function is expected.
    /// This will fail if either the kernel or stride shape contains 0, or if the matrix is empty.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(m.pool_indexed_mt(&|_, s| s.iter().copied().sum::<i32>(), (2, 2), (2, 2)).unwrap().elements(), &[10]);
    /// ```
    pub fn pool_indexed_mt<O: Clone + Send + Sync>(
        &self,
        pool_fn: &(impl Fn((usize, usize), MatrixSlice<T>) -> O + Sync),
        kernel_shape: (usize, usize),
        stride_shape: (usize, usize),
    ) -> Result<Matrix<O>, TensorErrors>
    where
        T: Send + Sync,
    {
        if kernel_shape.0 == 0 || kernel_shape.1 == 0 || stride_shape.0 == 0 || stride_shape.1 == 0
        {
            return Err(TensorErrors::ShapeContainsZero);
        }

        if self.elements.is_empty() {
            return Err(TensorErrors::TensorEmpty { op: "Pooling" });
        }

        let res_shape = (
            self.rows.div_ceil(stride_shape.0),
            self.cols.div_ceil(stride_shape.1),
        );

        let elements = (0..res_shape.0 * res_shape.1)
            .into_par_iter()
            .map(|flat_index| {
                let index = (flat_index / res_shape.1, flat_index % res_shape.1);
                let self_pos = (index.0 * stride_shape.0, index.1 * stride_shape.1);
                let self_end_pos = (
                    min(self_pos.0 + kernel_shape.0, self.rows),
                    min(self_pos.1 + kernel_shape.1, self.cols),
                );

                let slice = self
                    .slice(self_pos.0..self_end_pos.0, self_pos.1..self_end_pos.1)
                    .expect("pool range is in bounds");
                pool_fn(index, slice)
            })
            .collect();

        Ok(Matrix {
            rows: res_shape.0,
            cols: res_shape.1,
            elements,
        })
    }

    /// Clips the values in the matrix between `[min, max]`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let clipped = Matrix::new(1, 3, vec![-2, 5, 12]).unwrap().clip(0, 10);
    /// assert_eq!(clipped.elements(), &[0, 5, 10]);
    /// ```
    pub fn clip(self, min: T, max: T) -> Matrix<T>
    where
        T: PartialOrd + Clone,
    {
        self.map(|val| {
            if val <= min {
                min.clone()
            } else if val >= max {
                max.clone()
            } else {
                val
            }
        })
    }

    /// Clips the values in the matrix between `[min, max]`.
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::shape;
    /// let mut m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// use rayon::iter::ParallelIterator;
    /// assert_eq!(m.par_clip(2, 3).elements(), &[2, 2, 3, 3]);
    /// ```
    pub fn par_clip(self, min: T, max: T) -> Matrix<T>
    where
        T: PartialOrd + Clone + Send + Sync,
    {
        self.par_map(|val| {
            if val <= min {
                min.clone()
            } else if val >= max {
                max.clone()
            } else {
                val
            }
        })
    }
}

/// Default pooling function to sum the values.
/// Sums all values in a matrix pooling window, returning `None` for an empty window.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::utilities::matrix::pool_sum_mat;
///
/// let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
/// let window = matrix.slice(0..2, 0..2).unwrap();
/// assert_eq!(pool_sum_mat(window), Some(10));
/// ```
pub fn pool_sum_mat<T: Add<Output = T> + Clone>(m: MatrixSlice<T>) -> Option<T> {
    m.iter().cloned().reduce(T::add)
}

/// Default pooling function to find the minimum.
/// Returns the minimum value in a matrix pooling window, or `None` if it is empty.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::utilities::matrix::pool_min_mat;
///
/// let matrix = Matrix::new(1, 2, vec![3, 8]).unwrap();
/// assert_eq!(pool_min_mat(matrix.slice(0..1, 0..2).unwrap()), Some(3));
/// ```
pub fn pool_min_mat<T: PartialOrd + Clone>(m: MatrixSlice<T>) -> Option<T> {
    m.iter().reduce(|a, b| if a < b { a } else { b }).cloned()
}

/// Default pooling function to find the maximum.
/// Returns the maximum value in a matrix pooling window, or `None` if it is empty.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::utilities::matrix::pool_max_mat;
///
/// let matrix = Matrix::new(1, 2, vec![3, 8]).unwrap();
/// assert_eq!(pool_max_mat(matrix.slice(0..1, 0..2).unwrap()), Some(8));
/// ```
pub fn pool_max_mat<T: PartialOrd + Clone>(m: MatrixSlice<T>) -> Option<T> {
    m.iter().reduce(|a, b| if a > b { a } else { b }).cloned()
}

/// Default pooling function to find the average.
/// The total number of elements is the total number of elements in the input
/// so this may vary if the kernel is hanging over the edge of the tensor.
/// Averages values in a matrix pooling window, returning `None` for an empty window.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::utilities::matrix::pool_avg_mat;
///
/// let matrix = Matrix::new(1, 2, vec![2.0, 4.0]).unwrap();
/// assert_eq!(pool_avg_mat(matrix.slice(0..1, 0..2).unwrap()), Some(3.0));
/// ```
pub fn pool_avg_mat<T: Scalar>(m: MatrixSlice<T>) -> Option<T> {
    let count = <T::Real as NumCast>::from(m.shape().element_count());
    let sum = pool_sum_mat(m);
    match (sum, count) {
        (Some(s), Some(c)) => Some(s / T::from_real(c)),
        _ => None,
    }
}

#[cfg(test)]
mod matrix_utils_tests {
    use rayon::iter::ParallelIterator;
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::utilities::matrix::{pool_avg_mat, pool_max_mat, pool_min_mat, pool_sum_mat};

    #[test]
    fn concat() {
        let m1 = Matrix::new(3, 3, (0..9).collect()).unwrap();
        let m2 = Matrix::new(3, 2, (9..15).collect()).unwrap();
        let res = m1.clone().concat_along_rows(m2.clone()).unwrap();
        let ans =
            Matrix::new(3, 5, vec![0, 1, 2, 9, 10, 3, 4, 5, 11, 12, 6, 7, 8, 13, 14]).unwrap();
        assert_eq!(ans, res);
    }

    #[test]
    fn concat_with_empty_matrix() {
        let m1 = Matrix::new(3, 3, (0..9).collect()).unwrap();
        let m2 = Matrix::new(3, 0, vec![]).unwrap();
        let res = m1.clone().concat_along_rows(m2.clone()).unwrap();
        assert_eq!(res, m1);

        let m3 = Matrix::new(0, 3, vec![]).unwrap();
        let res = m1.clone().concat_along_cols(m3.clone()).unwrap();
        assert_eq!(res, m1);
    }

    #[test]
    fn concat_multithreaded_with_empty_matrix() {
        let m1 = Matrix::new(30, 30, (0..900).collect()).unwrap();
        let m2 = Matrix::new(30, 0, vec![]).unwrap();
        let res = m1.clone().concat_along_rows(m2.clone()).unwrap();
        assert_eq!(res, m1);

        let m3 = Matrix::new(0, 30, vec![]).unwrap();
        let res = m1.clone().concat_along_cols(m3.clone()).unwrap();
        assert_eq!(res, m1);
    }

    #[test]
    fn invalid_concat() {
        let m1 = Matrix::new(3, 3, (0..9).collect()).unwrap();
        let m2 = Matrix::new(3, 2, (0..6).collect()).unwrap();
        assert!(matches!(
            m1.clone().concat_along_cols(m2.clone()).unwrap_err(),
            TensorErrors::IncompatibleShapes { .. }
        ));

        let m3 = Matrix::new(2, 3, (0..6).collect()).unwrap();
        assert!(matches!(
            m1.clone().concat_along_rows(m3.clone()).unwrap_err(),
            TensorErrors::IncompatibleShapes { .. }
        ));
    }

    #[test]
    fn reshape_correctly() {
        let m1 = (0..6).collect::<Matrix<_>>();
        let ans = Matrix::new(2, 3, (0..6).collect()).unwrap();
        assert_eq!(m1.clone().reshape(2, 3).unwrap(), ans);

        let m2 = Matrix::<usize>::new(0, 2, vec![]).unwrap();
        let ans = m2.clone().reshape(0, 100).unwrap();
        assert_eq!(ans, Matrix::new(0, 100, vec![]).unwrap());
    }

    #[test]
    fn invalid_reshape() {
        let m1 = Matrix::new(3, 3, (0..9).collect()).unwrap();
        assert_eq!(
            m1.clone().reshape(2, 3).unwrap_err(),
            TensorErrors::ShapeSizeDoesNotMatch
        );

        let m2 = Matrix::<usize>::new(3, 0, vec![]).unwrap();
        assert_eq!(
            m2.clone().reshape(3, 1).unwrap_err(),
            TensorErrors::ShapeSizeDoesNotMatch
        )
    }

    #[test]
    fn flip_axes_with_empty_matrix() {
        let m1 = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(m1.clone().flip_cols(), m1);
        assert_eq!(m1.clone().flip_rows(), m1);
        assert_eq!(m1.clone().flip(), m1);

        assert_eq!(m1.clone().flip_cols_mt(), m1);
        assert_eq!(m1.clone().flip_rows_mt(), m1);
        assert_eq!(m1.clone().flip_mt(), m1);

        let m2 = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        assert_eq!(m2.clone().flip_cols(), m2);
        assert_eq!(m2.clone().flip_rows(), m2);
        assert_eq!(m2.clone().flip(), m2);
    }

    #[test]
    fn collect_empty_matrix() {
        let empty_vec: Vec<i32> = vec![];
        let m: Matrix<i32> = empty_vec.into_iter().collect();

        assert_eq!(m.rows(), 1);
        assert_eq!(m.cols(), 0);
        assert!(m.is_empty());
    }

    #[test]
    fn random() {
        Matrix::<i32>::rand(2, 3);
    }

    #[test]
    fn transform_elementwise() {
        let m1 = Matrix::<f64>::new(2, 2, (0..4).map(f64::from).collect()).unwrap();
        let m1 = m1.clone().map(f64::sqrt);
        let ans = Matrix::<f64>::new(2, 2, vec![0.0, 1.0, 2.0_f64.sqrt(), 3.0_f64.sqrt()]).unwrap();
        assert!((ans - m1).into_iter().map(f64::abs).sum::<f64>() < 1e-15);
    }

    #[test]
    fn slicing() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let slice = m1.slice(1..3, 1..3).unwrap();
        let ans = Matrix::<f64>::new(2, 2, vec![5.0, 6.0, 9.0, 10.0]).unwrap();
        assert_eq!(slice.clone_into_matrix(), ans);
    }

    #[test]
    fn invalid_slice_out_of_bounds() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let err = m1.slice(1..5, 1..2).unwrap_err();
        assert!(matches!(err, TensorErrors::SliceIndicesOutOfBounds { .. }));
        let err = m1.slice(1..2, 1..5).unwrap_err();
        assert!(matches!(err, TensorErrors::SliceIndicesOutOfBounds { .. }));
    }

    #[test]
    fn slicing_mut() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let mut slice = m1.slice_mut(1..3, 1..3).unwrap();
        slice[(0, 0)] = 69.0;
        slice[(0, 1)] = 42.0;
        slice[&[1, 0]] = -20.0;
        slice[&[1, 1]] = 91.0;
        let ans = Matrix::<f64>::new(
            4,
            4,
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 69.0, 42.0, 7.0, 8.0, -20.0, 91.0, 11.0, 12.0, 13.0, 14.0,
                15.0,
            ],
        )
        .unwrap();
        assert_eq!(m1, ans);
    }

    #[test]
    fn set_all() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let mut slice_mut = m1.slice_mut(1..3, 1..3).unwrap();
        let inserted = Matrix::<f64>::new(2, 2, (0..4).map(f64::from).collect()).unwrap();
        slice_mut.set_all(&inserted).unwrap();

        let ans = Matrix::<f64>::new(
            4,
            4,
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 0.0, 1.0, 7.0, 8.0, 2.0, 3.0, 11.0, 12.0, 13.0, 14.0, 15.0,
            ],
        )
        .unwrap();
        assert_eq!(m1, ans);
    }

    #[test]
    #[should_panic]
    fn set_all_fail() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let mut slice_mut = m1.slice_mut(1..3, 1..3).unwrap();

        slice_mut.set_all(&Matrix::zeros(2, 1)).unwrap();
    }

    #[test]
    #[should_panic]
    fn slice_mut_out_of_bounds() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let mut slice = m1.slice_mut(1..3, 1..3).unwrap();
        slice[&[3, 1]] = 69.0;
    }
    #[test]
    fn transpose() {
        let m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();
        let t = m1.transpose();
        let ans = Matrix::<i32>::new(3, 3, vec![0, 3, 6, 1, 4, 7, 2, 5, 8]).unwrap();

        assert_eq!(ans, t);
    }

    #[test]
    fn transpose_mt() {
        let m1 = Matrix::<i32>::rand(10, 5);

        let ans = m1.transpose();
        let mt_ans = m1.transpose_mt();

        assert_eq!(mt_ans, ans);
    }

    /// The transpose of `m`, built by indexing, to check the other implementations against.
    fn naive_transpose(m: &Matrix<i32>) -> Matrix<i32> {
        let elements = (0..m.cols())
            .flat_map(|j| (0..m.rows()).map(move |i| (i, j)))
            .map(|(i, j)| m[(i, j)])
            .collect();
        Matrix::new(m.cols(), m.rows(), elements).unwrap()
    }

    #[test]
    fn every_transpose_variant_agrees_on_every_shape() {
        // Empty, vector, square, non-square and large enough for rayon to split the work.
        for (rows, cols) in [
            (0, 0),
            (0, 3),
            (3, 0),
            (1, 1),
            (1, 7),
            (7, 1),
            (3, 3),
            (2, 5),
            (5, 2),
            (129, 67),
        ] {
            let m = Matrix::new(rows, cols, (0..(rows * cols) as i32).collect()).unwrap();
            let expected = naive_transpose(&m);
            let shape = format!("{rows}x{cols}");

            assert_eq!(m.transpose(), expected, "transpose {shape}");
            assert_eq!(m.transpose_mt(), expected, "transpose_mt {shape}");
            assert_eq!(
                m.clone().into_transpose(),
                expected,
                "into_transpose {shape}"
            );
            assert_eq!(
                m.clone().into_transpose_mt(),
                expected,
                "into_transpose_mt {shape}"
            );
            assert_eq!(m.transpose().transpose(), m, "double transpose {shape}");
        }
    }

    #[test]
    fn borrowing_transpose_leaves_the_matrix_unchanged() {
        let m = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let before = m.clone();
        let _ = m.transpose();
        let _ = m.transpose_mt();
        assert_eq!(m, before);
    }

    #[test]
    fn into_transpose_moves_elements_that_cannot_be_cloned() {
        // Deliberately neither `Clone` nor `Copy`.
        #[derive(Debug, PartialEq)]
        struct Token(usize);

        for (rows, cols) in [(0, 4), (1, 5), (5, 1), (3, 4), (64, 33)] {
            let make = || Matrix::new(rows, cols, (0..rows * cols).map(Token).collect()).unwrap();
            let expected: Vec<usize> = (0..cols)
                .flat_map(|j| (0..rows).map(move |i| i * cols + j))
                .collect();

            for transposed in [make().into_transpose(), make().into_transpose_mt()] {
                assert_eq!((transposed.rows(), transposed.cols()), (cols, rows));
                let ids: Vec<usize> = transposed.elements().iter().map(|t| t.0).collect();
                assert_eq!(ids, expected, "{rows}x{cols}");
            }
        }
    }

    #[test]
    fn into_transpose_drops_each_element_exactly_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        // One counter per variant, used by no other test, so the counts cannot interfere.
        static SERIAL_DROPS: AtomicUsize = AtomicUsize::new(0);
        static PARALLEL_DROPS: AtomicUsize = AtomicUsize::new(0);

        struct Counted(&'static AtomicUsize);
        impl Drop for Counted {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }

        let (rows, cols) = (17, 23);
        let make = |counter: &'static AtomicUsize| {
            Matrix::new(
                rows,
                cols,
                (0..rows * cols).map(|_| Counted(counter)).collect(),
            )
            .unwrap()
        };

        let serial = make(&SERIAL_DROPS).into_transpose();
        assert_eq!(SERIAL_DROPS.load(Ordering::SeqCst), 0);
        drop(serial);
        assert_eq!(SERIAL_DROPS.load(Ordering::SeqCst), rows * cols);

        let parallel = make(&PARALLEL_DROPS).into_transpose_mt();
        assert_eq!(PARALLEL_DROPS.load(Ordering::SeqCst), 0);
        drop(parallel);
        assert_eq!(PARALLEL_DROPS.load(Ordering::SeqCst), rows * cols);
    }

    #[test]
    fn clipping() {
        let m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();
        let res = m1.clone().clip(3, 6);
        let ans = Matrix::new(3, 3, vec![3, 3, 3, 3, 4, 5, 6, 6, 6]).unwrap();

        assert_eq!(res, ans);
    }

    #[test]
    fn clipping_empty() {
        let m1 = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        let res = m1.clone().clip(3, 6);
        let ans = Matrix::new(0, 3, vec![]).unwrap();

        assert_eq!(res, ans);

        let m1 = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        let res = m1.clone().clip(3, 6);
        let ans = Matrix::new(3, 0, vec![]).unwrap();

        assert_eq!(res, ans);

        let m1 = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        let res = m1.clone().clip(3, 6);
        let ans = Matrix::new(0, 0, vec![]).unwrap();

        assert_eq!(res, ans);
    }

    #[test]
    fn pool() {
        let m1 = Matrix::<f64>::new(3, 3, (0..9).map(f64::from).collect()).unwrap();
        let sum = m1.clone().pool(pool_sum_mat, (2, 2), (2, 2)).unwrap();
        let min = m1.clone().pool(pool_min_mat, (2, 2), (1, 2)).unwrap();
        let avg = m1.clone().pool(pool_avg_mat, (1, 1), (1, 1)).unwrap();
        let max = m1.clone().pool(pool_max_mat, (1, 1), (2, 2)).unwrap();

        let sum_ans = Matrix::<f64>::new(2, 2, vec![8.0, 7.0, 13.0, 8.0])
            .unwrap()
            .map(Some);
        let min_ans = Matrix::<f64>::new(3, 2, vec![0.0, 2.0, 3.0, 5.0, 6.0, 8.0])
            .unwrap()
            .map(Some);
        let avg_ans = m1.clone().map(Some);
        let max_ans = Matrix::<f64>::new(2, 2, vec![0.0, 2.0, 6.0, 8.0])
            .unwrap()
            .map(Some);

        assert_eq!(sum, sum_ans);
        assert_eq!(min, min_ans);
        assert_eq!(avg, avg_ans);
        assert_eq!(max, max_ans);
    }

    #[test]
    fn pool_mt() {
        let m1 = Matrix::<f64>::rand(20, 20);

        let ans = m1.clone().pool(pool_avg_mat, (5, 4), (2, 3)).unwrap();
        let mt_ans = m1.clone().pool_mt(&pool_avg_mat, (5, 4), (2, 3)).unwrap();

        assert_eq!(ans, mt_ans);
    }

    #[test]
    fn flip() {
        let m1 = Matrix::<i32>::new(2, 3, vec![0, 1, 2, 3, 4, 5]).unwrap();
        let res_cols = m1.clone().flip_cols();
        let res_rows = m1.clone().flip_rows();
        let res = m1.clone().flip();

        let ans_cols = Matrix::<i32>::new(2, 3, vec![3, 4, 5, 0, 1, 2]).unwrap();
        let ans_rows = Matrix::<i32>::new(2, 3, vec![2, 1, 0, 5, 4, 3]).unwrap();
        let ans = Matrix::<i32>::new(2, 3, vec![5, 4, 3, 2, 1, 0]).unwrap();

        assert_eq!(res_cols, ans_cols);
        assert_eq!(res_rows, ans_rows);
        assert_eq!(res, ans);
    }

    #[test]
    fn flip_mt() {
        let m1 = Matrix::<i32>::rand(10, 20);
        let m2 = Matrix::<i32>::rand(10, 21);
        let m3 = Matrix::<i32>::rand(11, 11);
        let m4 = Matrix::<i32>::rand(11, 10);

        let res_cols_1 = m1.clone().flip_cols();
        let res_cols_2 = m2.clone().flip_cols();
        let res_cols_3 = m3.clone().flip_cols();
        let res_cols_4 = m4.clone().flip_cols();
        let res_rows_1 = m1.clone().flip_rows();
        let res_rows_2 = m2.clone().flip_rows();
        let res_rows_3 = m3.clone().flip_rows();
        let res_rows_4 = m4.clone().flip_rows();
        let res_1 = m1.clone().flip();
        let res_2 = m2.clone().flip();
        let res_3 = m3.clone().flip();
        let res_4 = m4.clone().flip();

        let res_cols_mt_1 = m1.clone().flip_cols_mt();
        let res_cols_mt_2 = m2.clone().flip_cols_mt();
        let res_cols_mt_3 = m3.clone().flip_cols_mt();
        let res_cols_mt_4 = m4.clone().flip_cols_mt();
        let res_rows_mt_1 = m1.clone().flip_rows_mt();
        let res_rows_mt_2 = m2.clone().flip_rows_mt();
        let res_rows_mt_3 = m3.clone().flip_rows_mt();
        let res_rows_mt_4 = m4.clone().flip_rows_mt();
        let res_mt_1 = m1.clone().flip_mt();
        let res_mt_2 = m2.clone().flip_mt();
        let res_mt_3 = m3.clone().flip_mt();
        let res_mt_4 = m4.clone().flip_mt();

        assert_eq!(res_cols_1, res_cols_mt_1);
        assert_eq!(res_cols_2, res_cols_mt_2);
        assert_eq!(res_cols_3, res_cols_mt_3);
        assert_eq!(res_cols_4, res_cols_mt_4);
        assert_eq!(res_rows_1, res_rows_mt_1);
        assert_eq!(res_rows_2, res_rows_mt_2);
        assert_eq!(res_rows_3, res_rows_mt_3);
        assert_eq!(res_rows_4, res_rows_mt_4);
        assert_eq!(res_1, res_mt_1);
        assert_eq!(res_2, res_mt_2);
        assert_eq!(res_3, res_mt_3);
        assert_eq!(res_4, res_mt_4);
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)] // reversed ranges are the invalid input under test
    fn invalid_slice_mut_index_ranges_invalid() {
        let mut m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();

        let err = m1.slice_mut(10..2, 1..2).unwrap_err();
        assert!(matches!(err, TensorErrors::InvalidInterval { .. }));

        let err = m1.slice_mut(1..2, 10..2).unwrap_err();
        assert!(matches!(err, TensorErrors::InvalidInterval { .. }));
    }

    #[test]
    fn invalid_slice_mut_indices_out_of_bounds() {
        let mut m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();

        let err = m1.slice_mut(4..10, 1..2).unwrap_err();
        assert!(matches!(err, TensorErrors::SliceIndicesOutOfBounds { .. }));

        let err = m1.slice_mut(1..2, 4..10).unwrap_err();
        assert!(matches!(err, TensorErrors::SliceIndicesOutOfBounds { .. }));
    }

    #[test]
    fn pooling_invalid_shape() {
        let m1 = Matrix::<f64>::new(3, 3, (0..9).map(f64::from).collect()).unwrap();

        let err = m1.clone().pool(pool_avg_mat, (0, 1), (1, 1)).unwrap_err();
        assert!(matches!(err, TensorErrors::ShapeContainsZero));

        let err = m1
            .pool_indexed(|_, m| pool_max_mat(m), (1, 1), (0, 1))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::ShapeContainsZero));

        let err = m1
            .clone()
            .pool_mt(&pool_min_mat, (1, 0), (1, 1))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::ShapeContainsZero));

        let err = m1
            .pool_indexed_mt(&|_, m| pool_sum_mat(m), (1, 1), (1, 0))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::ShapeContainsZero));

        let m2 = Matrix::<f64>::new(0, 3, vec![]).unwrap();

        let err = m2.clone().pool(pool_avg_mat, (1, 1), (1, 1)).unwrap_err();
        assert!(matches!(err, TensorErrors::TensorEmpty { .. }));

        let err = m2
            .pool_indexed(|_, m| pool_sum_mat(m), (1, 1), (1, 1))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::TensorEmpty { .. }));

        let err = m2
            .clone()
            .pool_mt(&pool_min_mat, (1, 1), (1, 1))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::TensorEmpty { .. }));

        let err = m2
            .pool_indexed_mt(&|_, m| pool_max_mat(m), (1, 1), (1, 1))
            .unwrap_err();
        assert!(matches!(err, TensorErrors::TensorEmpty { .. }));
    }

    #[test]
    fn slice_with_empty_indices() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let slice = m1.slice(1..1, 1..3).unwrap();
        assert_eq!(slice.rows(), 0);
        assert_eq!(slice.cols(), 2);

        let slice = m1.slice(1..3, 1..1).unwrap();
        assert_eq!(slice.rows(), 2);
        assert_eq!(slice.cols(), 0);
    }

    #[test]
    fn enumerated_iter() {
        let m1 = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        let expected = vec![((0, 0), 10), ((0, 1), 20), ((1, 0), 30), ((1, 1), 40)];
        let res: Vec<_> = m1.enumerated_iter().map(|(idx, x)| (idx, *x)).collect();
        assert_eq!(res, expected);

        let m2 = Matrix::new(0, 2, vec![]).unwrap();
        let res2: Vec<((usize, usize), i32)> =
            m2.enumerated_iter().map(|(idx, x)| (idx, *x)).collect();
        assert!(res2.is_empty());
    }

    #[test]
    fn enumerated_iter_mut() {
        let mut m1 = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        for ((r, c), val) in m1.enumerated_iter_mut() {
            *val += r + c;
        }
        let ans = Matrix::new(2, 2, vec![10, 21, 31, 42]).unwrap();
        assert_eq!(m1, ans);

        let mut m2 = Matrix::<usize>::new(0, 2, vec![]).unwrap();
        let res2 = m2.enumerated_iter_mut().collect::<Vec<_>>();
        assert!(res2.is_empty());
    }

    #[test]
    fn enumerated_iter_empty_variants() {
        let m_row_empty = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(m_row_empty.enumerated_iter().count(), 0);

        let m_col_empty = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        assert_eq!(m_col_empty.enumerated_iter().count(), 0);

        let m_both_empty = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        assert_eq!(m_both_empty.enumerated_iter().count(), 0);
    }

    #[test]
    fn enumerated_iter_mut_empty_variants() {
        let mut m_row_empty = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(m_row_empty.enumerated_iter_mut().count(), 0);

        let mut m_col_empty = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        assert_eq!(m_col_empty.enumerated_iter_mut().count(), 0);

        let mut m_both_empty = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        assert_eq!(m_both_empty.enumerated_iter_mut().count(), 0);
    }

    #[test]
    fn enumerated_par_iter() {
        let m1 = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        let expected = vec![((0, 0), 10), ((0, 1), 20), ((1, 0), 30), ((1, 1), 40)];
        let res: Vec<_> = m1.enumerated_par_iter().map(|(idx, x)| (idx, *x)).collect();
        assert_eq!(res, expected);

        let m2 = Matrix::new(0, 2, vec![]).unwrap();
        let res2: Vec<((usize, usize), i32)> =
            m2.enumerated_par_iter().map(|(idx, x)| (idx, *x)).collect();
        assert!(res2.is_empty());
    }

    #[test]
    fn enumerated_par_iter_mut() {
        let mut m1 = Matrix::new(2, 2, vec![10, 20, 30, 40]).unwrap();
        m1.enumerated_par_iter_mut()
            .for_each(|((r, c), val)| *val += r + c);
        let ans = Matrix::new(2, 2, vec![10, 21, 31, 42]).unwrap();
        assert_eq!(m1, ans);

        let mut m2 = Matrix::<usize>::new(0, 2, vec![]).unwrap();
        let res2 = m2.enumerated_par_iter_mut().collect::<Vec<_>>();
        assert!(res2.is_empty());
    }

    #[test]
    fn enumerated_par_iter_empty_variants() {
        let m_row_empty = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(m_row_empty.enumerated_par_iter().count(), 0);

        let m_col_empty = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        assert_eq!(m_col_empty.enumerated_par_iter().count(), 0);

        let m_both_empty = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        assert_eq!(m_both_empty.enumerated_par_iter().count(), 0);
    }

    #[test]
    fn enumerated_par_iter_mut_empty_variants() {
        let mut m_row_empty = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        assert_eq!(m_row_empty.enumerated_par_iter_mut().count(), 0);

        let mut m_col_empty = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        assert_eq!(m_col_empty.enumerated_par_iter_mut().count(), 0);

        let mut m_both_empty = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        assert_eq!(m_both_empty.enumerated_par_iter_mut().count(), 0);
    }

    #[test]
    fn default_matrix() {
        let m: Matrix<i32> = Default::default();
        assert_eq!(m.rows(), 1);
        assert_eq!(m.cols(), 1);
        assert_eq!(m.elements(), &vec![0]);
    }

    #[test]
    fn identity_and_eye_empty() {
        let identity: Matrix<i32> = Matrix::identity(0);
        assert_eq!(identity.rows(), 0);
        assert_eq!(identity.cols(), 0);
        assert_eq!(identity.elements(), &Vec::<i32>::new());

        let eye: Matrix<i32> = Matrix::eye(0);
        assert_eq!(eye.rows(), 0);
        assert_eq!(eye.cols(), 0);
        assert_eq!(eye.elements(), &Vec::<i32>::new());
    }

    #[test]
    fn identity_and_eye_normal() {
        let identity: Matrix<i32> = Matrix::identity(3);
        assert_eq!(identity.rows(), 3);
        assert_eq!(identity.cols(), 3);
        assert_eq!(identity.elements(), &vec![1, 0, 0, 0, 1, 0, 0, 0, 1]);

        let eye: Matrix<i32> = Matrix::eye(3);
        assert_eq!(eye.rows(), 3);
        assert_eq!(eye.cols(), 3);
        assert_eq!(eye.elements(), &vec![1, 0, 0, 0, 1, 0, 0, 0, 1]);
    }

    #[test]
    fn from_shape_empty() {
        let m: Matrix<i32> = Matrix::from_shape(0, 0);
        assert_eq!(m.rows(), 0);
        assert_eq!(m.cols(), 0);
        assert_eq!(m.elements(), &Vec::<i32>::new());

        let m: Matrix<i32> = Matrix::from_shape(0, 5);
        assert_eq!(m.rows(), 0);
        assert_eq!(m.cols(), 5);
        assert_eq!(m.elements(), &Vec::<i32>::new());

        let m: Matrix<i32> = Matrix::from_shape(5, 0);
        assert_eq!(m.rows(), 5);
        assert_eq!(m.cols(), 0);
        assert_eq!(m.elements(), &Vec::<i32>::new());
    }

    #[test]
    fn from_shape_normal() {
        let m: Matrix<i32> = Matrix::from_shape(2, 3);
        assert_eq!(m.rows(), 2);
        assert_eq!(m.cols(), 3);
        assert_eq!(m.elements(), &vec![0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn map_tests() {
        let m: Matrix<i32> = Matrix::from_shape(2, 3);
        let m_mapped = m.clone().map(|x| x + 1);
        assert_eq!(m_mapped.rows(), 2);
        assert_eq!(m_mapped.cols(), 3);
        assert_eq!(m_mapped.elements(), &vec![1, 1, 1, 1, 1, 1]);

        let m_par_mapped = m.clone().par_map(|x| x + 1);
        assert_eq!(m_par_mapped.rows(), 2);
        assert_eq!(m_par_mapped.cols(), 3);
        assert_eq!(m_par_mapped.elements(), &vec![1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn map_ref_tests() {
        let m: Matrix<i32> = Matrix::from_shape(2, 3);
        let m_mapped = m.clone().map_refs(|x| x + 1);
        assert_eq!(m_mapped.rows(), 2);
        assert_eq!(m_mapped.cols(), 3);
        assert_eq!(m_mapped.elements(), &vec![1, 1, 1, 1, 1, 1]);

        let m_par_mapped = m.clone().par_map_refs(|x| x + 1);
        assert_eq!(m_par_mapped.rows(), 2);
        assert_eq!(m_par_mapped.cols(), 3);
        assert_eq!(m_par_mapped.elements(), &vec![1, 1, 1, 1, 1, 1]);
    }

    #[test]
    fn valid_set_all() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let m2 = Matrix::<f64>::new(4, 4, (16..32).map(f64::from).collect()).unwrap();
        m1.set_all(&m2).unwrap();
        assert_eq!(m1, m2);
    }

    #[test]
    fn invalid_set_all() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let m2 = Matrix::<f64>::new(2, 2, (16..20).map(f64::from).collect()).unwrap();
        let result = m1.set_all(&m2);
        assert!(matches!(
            result,
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn valid_set_all_from_slice() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let m2 = Matrix::<f64>::new(4, 4, (16..32).map(f64::from).collect()).unwrap();
        m1.set_all_from_slice(&m2.as_matrix_slice()).unwrap();
        assert_eq!(m1, m2);
    }

    #[test]
    fn invalid_set_all_from_slice() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let m2 = Matrix::<f64>::new(2, 2, (16..20).map(f64::from).collect()).unwrap();
        let result = m1.set_all_from_slice(&m2.as_matrix_slice());
        assert!(matches!(
            result,
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn as_matrix_slice() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let slice = m1.as_matrix_slice();
        assert_eq!(slice.rows(), 4);
        assert_eq!(slice.cols(), 4);
        assert_eq!(
            slice.iter().copied().collect::<Vec<_>>(),
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0
            ]
        );
    }

    #[test]
    fn as_matrix_slice_mut() {
        let mut m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let mut slice_mut = m1.as_matrix_slice_mut();
        assert_eq!(slice_mut.rows(), 4);
        assert_eq!(slice_mut.cols(), 4);
        assert_eq!(
            slice_mut.iter().copied().collect::<Vec<_>>(),
            vec![
                0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
                15.0
            ]
        );
        slice_mut.iter_mut().for_each(|x| *x += 1.0);
        assert_eq!(
            m1.iter().copied().collect::<Vec<_>>(),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0,
                16.0
            ]
        );
    }

    #[test]
    fn par_clip_empty() {
        let m1 = Matrix::<i32>::new(0, 3, vec![]).unwrap();
        let res = m1.clone().par_clip(3, 6);
        assert_eq!(res.rows(), 0);
        assert_eq!(res.cols(), 3);
        assert_eq!(res.elements(), &Vec::<i32>::new());

        let m1 = Matrix::<i32>::new(3, 0, vec![]).unwrap();
        let res = m1.clone().par_clip(3, 6);
        assert_eq!(res.rows(), 3);
        assert_eq!(res.cols(), 0);
        assert_eq!(res.elements(), &Vec::<i32>::new());

        let m1 = Matrix::<i32>::new(0, 0, vec![]).unwrap();
        let res = m1.clone().par_clip(3, 6);
        assert_eq!(res.rows(), 0);
        assert_eq!(res.cols(), 0);
        assert_eq!(res.elements(), &Vec::<i32>::new());
    }

    #[test]
    fn par_clip_normal() {
        let m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();
        let res = m1.clone().par_clip(3, 6);
        let ans = Matrix::new(3, 3, vec![3, 3, 3, 3, 4, 5, 6, 6, 6]).unwrap();
        assert_eq!(res, ans);
    }

    #[test]
    #[allow(clippy::reversed_empty_ranges)] // reversed ranges are the invalid input under test
    fn slice_invalid_intervals() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let err = m1.slice(3..2, 1..3).unwrap_err();
        assert!(matches!(err, TensorErrors::InvalidInterval { .. }));

        let err = m1.slice(1..3, 3..2).unwrap_err();
        assert!(matches!(err, TensorErrors::InvalidInterval { .. }));
    }

    #[test]
    fn all_pools_produce_same_result() {
        let m1 = Matrix::<f64>::new(4, 4, (0..16).map(f64::from).collect()).unwrap();
        let normal = m1.clone().pool(pool_sum_mat, (2, 2), (2, 2)).unwrap();
        let normal_mt = m1.clone().pool_mt(&pool_sum_mat, (2, 2), (2, 2)).unwrap();
        let indexed = m1
            .clone()
            .pool_indexed(|_, s| pool_sum_mat(s), (2, 2), (2, 2))
            .unwrap();
        let indexed_mt = m1
            .clone()
            .pool_indexed_mt(&|_, s| pool_sum_mat(s), (2, 2), (2, 2))
            .unwrap();

        assert_eq!(normal, normal_mt);
        assert_eq!(normal, indexed);
        assert_eq!(normal, indexed_mt);
    }
}
