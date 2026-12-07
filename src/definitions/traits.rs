use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;

/*
--------------------------------------------
Tensor Conversion Traits
--------------------------------------------
*/

/// This trait allows you to specify that something can be infallibly converted into a tensor.
/// This automatically derives an implementation for `TryIntoTensor`.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::shape::Shape;
/// use tensor_math::definitions::traits::IntoTensor;
///
/// let tensor = vec![1, 2, 3].into_tensor();
/// assert_eq!(tensor.shape(), Shape::new(vec![3]));
/// ```
pub trait IntoTensor<T> {
    fn into_tensor(self) -> Tensor<T>;
}

/// This trait allows you to specify that something can be fallibly converted into a tensor.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::traits::TryIntoTensor;
///
/// let tensor = vec![1, 2, 3].try_into_tensor().unwrap();
/// assert_eq!(tensor.elements(), &[1, 2, 3]);
/// ```
pub trait TryIntoTensor<T> {
    type Error;

    fn try_into_tensor(self) -> Result<Tensor<T>, Self::Error>;
}

impl<T, O: IntoTensor<T>> TryIntoTensor<T> for O {
    type Error = ();

    fn try_into_tensor(self) -> Result<Tensor<T>, Self::Error> {
        Ok(self.into_tensor())
    }
}

/*
--------------------------------------------
* Matrix Conversion Traits
--------------------------------------------
*/

/// This trait allows you to specify that something can be infallibly converted into a matrix.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::traits::IntoMatrix;
/// use tensor_math::definitions::shape::Shape;
///
/// let matrix = vec![1, 2, 3].into_matrix();
/// assert_eq!(matrix.shape(), Shape::new(vec![1, 3]));
/// ```
pub trait IntoMatrix<T> {
    fn into_matrix(self) -> Matrix<T>;
}

/// This trait allows you to specify that something can be fallibly converted into a matrix.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::definitions::shape::Shape;
/// use tensor_math::definitions::tensor::Tensor;
/// use tensor_math::definitions::traits::TryIntoMatrix;
///
/// let tensor = Tensor::new(Shape::new(vec![2, 2]), vec![1, 2, 3, 4]).unwrap();
/// let matrix = tensor.try_into_matrix().unwrap();
/// assert_eq!(matrix.shape(), Shape::new(vec![2, 2]));
///
/// let vector = Tensor::new(Shape::new(vec![4]), vec![1, 2, 3, 4]).unwrap();
/// assert!(matches!(
///     vector.try_into_matrix(),
///     Err(TensorErrors::RanksDoNotMatch(1, 2))
/// ));
/// ```
pub trait TryIntoMatrix<T> {
    type Error;

    fn try_into_matrix(self) -> Result<Matrix<T>, Self::Error>;
}
