//! Dot (inner) products: [`Tensor::dot`] and [`Matrix::dot`] multiply matching elements and sum
//! the results. Both have multi-threaded `_mt` forms.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;
use crate::utilities::internal_functions::{dot_vectors, dot_vectors_mt};
use num::Zero;
use std::ops::{Add, AddAssign, Mul};

/*
--------------------------------------------
* Tensor dot products
--------------------------------------------
*/

/// Dot (inner) product.
impl<T> Tensor<T> {
    /// Computes the dot product of two tensors, i.e. the element-wise product, then the sum of the result.
    /// This fails if the tensors do not have the same shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let a = Tensor::new(shape![2], vec![1, 2]).unwrap();
    /// let b = Tensor::new(shape![2], vec![3, 4]).unwrap();
    /// assert_eq!(a.dot(&b).unwrap(), 11);
    /// assert!(a.dot(&Tensor::new(shape![1, 2], vec![3, 4]).unwrap()).is_err());
    /// ```
    pub fn dot(&self, other: &Tensor<T>) -> Result<T, TensorErrors>
    where
        T: AddAssign + Clone + Mul<Output = T> + Zero,
    {
        if self.shape != other.shape {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape.clone(),
                shape_2: other.shape.clone(),
                op: "dot",
            });
        }

        Ok(
            // SAFETY: The preceding checks require both operands to have the same element count.
            unsafe { self.dot_unchecked(other) },
        )
    }

    /// Computes the dot product of two tensors, i.e. the element-wise product, then the sum of the result, without validity checking.
    pub(crate) unsafe fn dot_unchecked(&self, other: &Tensor<T>) -> T
    where
        T: AddAssign + Clone + Mul<Output = T> + Zero,
    {
        debug_assert!(
            self.shape() == other.shape(),
            "dot_unchecked: shapes {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        dot_vectors(self.elements(), other.elements())
    }

    /// Computes the dot product of two tensors, i.e. the element-wise product, then the sum of the result.
    /// This fails if the tensors do not have the same shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let a = Tensor::new(shape![2], vec![1, 2]).unwrap();
    /// let b = Tensor::new(shape![2], vec![3, 4]).unwrap();
    /// assert_eq!(a.dot_mt(&b).unwrap(), 11);
    /// ```
    pub fn dot_mt(&self, other: &Tensor<T>) -> Result<T, TensorErrors>
    where
        T: AddAssign + Clone + Add<Output = T> + Mul<Output = T> + Zero + Send + Sync,
    {
        if self.shape != other.shape {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape.clone(),
                shape_2: other.shape.clone(),
                op: "dot",
            });
        }

        Ok(
            // SAFETY: The preceding checks require both operands to have the same element count.
            unsafe { self.dot_unchecked_mt(other) },
        )
    }

    /// Computes the dot product of two tensors, i.e. the element-wise product, then the sum of the result, without validity checking.
    pub(crate) unsafe fn dot_unchecked_mt(&self, other: &Tensor<T>) -> T
    where
        T: AddAssign + Clone + Add<Output = T> + Mul<Output = T> + Zero + Send + Sync,
    {
        debug_assert!(
            self.shape() == other.shape(),
            "dot_unchecked_mt: shapes {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        dot_vectors_mt(self.elements(), other.elements())
    }
}

/*
--------------------------------------------
* Matrix dot products
--------------------------------------------
*/

/// Dot (inner) product.
impl<T> Matrix<T> {
    /// Computes the dot product of the two matrices, i.e. the elementwise product, then the sum of the result.
    /// This fails if the matrices do not have the same shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let a = Matrix::new(1, 2, vec![1, 2]).unwrap();
    /// let b = Matrix::new(1, 2, vec![3, 4]).unwrap();
    /// assert_eq!(a.dot(&b).unwrap(), 11);
    /// assert!(a.dot(&Matrix::new(2, 1, vec![3, 4]).unwrap()).is_err());
    /// ```
    pub fn dot(&self, other: &Matrix<T>) -> Result<T, TensorErrors>
    where
        T: Clone + Add<Output = T> + Mul<Output = T> + Zero + AddAssign,
    {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "dot",
            });
        }

        Ok(
            // SAFETY: The preceding checks require both operands to have the same element count.
            unsafe { self.dot_unchecked(other) },
        )
    }

    /// Computes the dot product of the two matrices, i.e. the elementwise product, then the sum of the result, without validity checking.
    pub(crate) unsafe fn dot_unchecked(&self, other: &Matrix<T>) -> T
    where
        T: Clone + Add<Output = T> + Mul<Output = T> + Zero + AddAssign,
    {
        debug_assert!(
            self.shape() == other.shape(),
            "dot_unchecked: shapes {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        dot_vectors(self.elements(), other.elements())
    }

    /// Computes the dot product of two matrices, i.e. the element-wise product, then the sum of the result.
    /// This fails if the matrices do not have the same shape.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let a = Matrix::new(1, 2, vec![1, 2]).unwrap();
    /// let b = Matrix::new(1, 2, vec![3, 4]).unwrap();
    /// assert_eq!(a.dot_mt(&b).unwrap(), 11);
    /// ```
    pub fn dot_mt(&self, other: &Matrix<T>) -> Result<T, TensorErrors>
    where
        T: AddAssign + Clone + Add<Output = T> + Mul<Output = T> + Send + Sync + Zero,
    {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "dot_mt",
            });
        }

        Ok(
            // SAFETY: The preceding checks require both operands to have the same element count.
            unsafe { self.dot_unchecked_mt(other) },
        )
    }

    /// Computes the dot product of two matrices, i.e. the element-wise product, then the sum of the result, without validity checking.
    pub(crate) unsafe fn dot_unchecked_mt(&self, other: &Matrix<T>) -> T
    where
        T: AddAssign + Clone + Add<Output = T> + Mul<Output = T> + Send + Sync + Zero,
    {
        debug_assert!(
            self.shape() == other.shape(),
            "dot_unchecked_mt: shapes {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        dot_vectors_mt(self.elements(), other.elements())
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
    use crate::shape;

    #[test]
    fn tensor_dot_normal_empty_and_incompatible_shapes() {
        let left = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
        let right = Tensor::new(shape![2, 2], vec![5, 6, 7, 8]).unwrap();
        assert_eq!(left.dot(&right), Ok(70));
        assert_eq!(left.dot_mt(&right), Ok(70));

        let empty_left = Tensor::<i32>::new(shape![0], vec![]).unwrap();
        let empty_right = Tensor::<i32>::new(shape![0], vec![]).unwrap();
        assert_eq!(empty_left.dot(&empty_right), Ok(0));
        assert_eq!(empty_left.dot_mt(&empty_right), Ok(0));

        let wrong_shape = Tensor::new(shape![4], vec![1, 2, 3, 4]).unwrap();
        assert!(matches!(
            left.dot(&wrong_shape),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            left.dot_mt(&wrong_shape),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }

    #[test]
    fn matrix_dot_normal_empty_and_incompatible_shapes() {
        let left = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let right = Matrix::new(2, 2, vec![5, 6, 7, 8]).unwrap();
        assert_eq!(left.dot(&right), Ok(70));
        assert_eq!(left.dot_mt(&right), Ok(70));

        let empty_left = Matrix::<i32>::new(0, 2, vec![]).unwrap();
        let empty_right = Matrix::<i32>::new(0, 2, vec![]).unwrap();
        assert_eq!(empty_left.dot(&empty_right), Ok(0));
        assert_eq!(empty_left.dot_mt(&empty_right), Ok(0));

        let wrong_shape = Matrix::new(1, 4, vec![1, 2, 3, 4]).unwrap();
        assert!(matches!(
            left.dot(&wrong_shape),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
        assert!(matches!(
            left.dot_mt(&wrong_shape),
            Err(TensorErrors::IncompatibleShapes { .. })
        ));
    }
}
