//! Sums of elements and the trace: [`Tensor::sum`], [`Matrix::sum`] and [`Matrix::trace`], with
//! multi-threaded `_mt` forms.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;
use num::Zero;
use rayon::iter::ParallelIterator;
use rayon::prelude::ParallelSlice;
use std::ops::{Add, AddAssign};

fn sum_slice<T: AddAssign + Add<Output = T> + Clone + Zero>(slice: &[T]) -> T {
    // Use four accumulators to help auto vectorisation
    let mut acc = [T::zero(), T::zero(), T::zero(), T::zero()];

    for chunk in slice.chunks_exact(4) {
        acc[0] += chunk[0].clone();
        acc[1] += chunk[1].clone();
        acc[2] += chunk[2].clone();
        acc[3] += chunk[3].clone();
    }

    let mut sum = acc.into_iter().reduce(T::add).unwrap_or_else(T::zero);

    let remainder = slice.len() % 4;

    for i in 0..remainder {
        sum += slice[slice.len() - remainder + i].clone();
    }

    sum
}

fn sum_slice_mt<T: AddAssign + Add<Output = T> + Clone + Zero + Send + Sync>(slice: &[T]) -> T {
    slice
        .par_chunks(4096)
        .map(|chunk| sum_slice(chunk))
        .reduce(|| T::zero(), |acc, x| acc + x)
}

/// Sum of elements.
impl<T: AddAssign + Add<Output = T> + Clone + Zero> Tensor<T> {
    /// Compute the sum of a tensor
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(values.sum(), 10);
    /// ```
    pub fn sum(&self) -> T {
        sum_slice(&self.elements)
    }
}

/// Sum of elements, multi-threaded.
impl<T: AddAssign + Add<Output = T> + Clone + Zero + Send + Sync> Tensor<T> {
    /// Compute the sum of a tensor
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![1.0, 2.0]).unwrap();
    /// assert_eq!(values.sum_mt(), 3.0);
    /// ```
    pub fn sum_mt(&self) -> T {
        sum_slice_mt(&self.elements)
    }
}

/// Sum of elements and trace.
impl<T: AddAssign + Add<Output = T> + Clone + Zero> Matrix<T> {
    /// Compute the sum of a matrix
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(values.sum(), 10);
    /// ```
    pub fn sum(&self) -> T {
        sum_slice(&self.elements)
    }

    /// Computes the trace of a matrix
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::definitions::errors::TensorErrors;
    ///
    /// let square = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(square.trace().unwrap(), 5);
    /// let rectangular = Matrix::new(1, 2, vec![1, 2]).unwrap();
    /// assert!(matches!(rectangular.trace(), Err(TensorErrors::NonSquareMatrix)));
    /// ```
    pub fn trace(self: &Matrix<T>) -> Result<T, TensorErrors> {
        let ord = self.square_order()?;
        let mut diag_slice = Vec::with_capacity(ord);
        for i in 0..ord {
            diag_slice.push(self[&[i, i]].clone());
        }

        Ok(sum_slice(&diag_slice))
    }
}

/// Sum of elements and trace, multi-threaded.
impl<T: AddAssign + Add<Output = T> + Clone + Zero + Send + Sync> Matrix<T> {
    /// Compute the sum of a matrix
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
    /// assert_eq!(values.sum_mt(), 3.0);
    /// ```
    pub fn sum_mt(&self) -> T {
        sum_slice_mt(&self.elements)
    }

    /// Computes the trace of a matrix
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// assert_eq!(values.trace_mt().unwrap(), 5);
    /// ```
    pub fn trace_mt(self: &Matrix<T>) -> Result<T, TensorErrors> {
        let ord = self.square_order()?;
        let mut diag_slice = Vec::with_capacity(ord);
        for i in 0..ord {
            diag_slice.push(self[&[i, i]].clone());
        }

        Ok(sum_slice_mt(&diag_slice))
    }
}

#[cfg(test)]
mod sum_tests {
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::shape;

    #[test]
    fn test_tensor_sum() {
        let tensor = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
        assert_eq!(tensor.sum(), 10);
    }

    #[test]
    fn test_matrix_sum() {
        let matrix = vec![1.0, 2.0, 3.0, 4.0].into_iter().collect::<Matrix<_>>();
        assert_eq!(matrix.sum(), 10.0);
    }

    #[test]
    fn test_matrix_trace() {
        let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        assert_eq!(matrix.trace().unwrap(), 5);
    }

    #[test]
    fn test_matrix_trace_non_square() {
        let matrix = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let result = matrix.trace();
        assert!(matches!(result, Err(TensorErrors::NonSquareMatrix)));
    }

    #[test]
    fn zero_by_zero_trace() {
        let matrix = Matrix::<usize>::new(0, 0, vec![]).unwrap();
        assert_eq!(matrix.trace().unwrap(), 0);
    }

    #[test]
    fn empty_matrix_tensor_sum() {
        let tensor = Tensor::<i32>::new(shape![0], vec![]).unwrap();
        assert_eq!(tensor.sum(), 0);

        let matrix = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        assert_eq!(matrix.sum(), 0.0);
    }

    #[test]
    fn test_tensor_sum_mt() {
        let tensor = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
        assert_eq!(tensor.sum_mt(), 10);
    }

    #[test]
    fn test_matrix_sum_mt() {
        let matrix = vec![1.0, 2.0, 3.0, 4.0].into_iter().collect::<Matrix<_>>();
        assert_eq!(matrix.sum_mt(), 10.0);
    }

    #[test]
    fn test_matrix_trace_mt() {
        let matrix = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        assert_eq!(matrix.trace_mt().unwrap(), 5);
    }

    #[test]
    fn test_matrix_trace_non_square_mt() {
        let matrix = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let result = matrix.trace_mt();
        assert!(matches!(result, Err(TensorErrors::NonSquareMatrix)));
    }

    #[test]
    fn zero_by_zero_trace_mt() {
        let matrix = Matrix::<usize>::new(0, 0, vec![]).unwrap();
        assert_eq!(matrix.trace_mt().unwrap(), 0);
    }

    #[test]
    fn empty_matrix_tensor_sum_mt() {
        let tensor = Tensor::<i32>::new(shape![0], vec![]).unwrap();
        assert_eq!(tensor.sum_mt(), 0);

        let matrix = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        assert_eq!(matrix.sum_mt(), 0.0);
    }
}
