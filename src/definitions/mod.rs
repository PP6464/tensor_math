//! The core types: [`Tensor`](tensor::Tensor), [`Matrix`](matrix::Matrix), their read-only and
//! mutable slices, [`Shape`](shape::Shape) and [`Transpose`](transpose::Transpose), together with
//! the [`TensorErrors`](errors::TensorErrors) error type and the traits that the rest of the
//! crate is built on.
//!
//! Most operations on tensors and matrices are added as methods by the
//! [`utilities`](crate::utilities) and [`math`](crate::math) modules. They are listed on each
//! type's page alongside the methods defined here.

pub mod errors;
pub mod matrix;
pub mod matrix_slice;
pub mod shape;

pub(crate) mod strides;

pub mod approx_eq;
pub mod macros;
pub mod matrix_slice_mut;
pub mod tensor;
pub mod tensor_slice;
pub mod tensor_slice_mut;
pub mod traits;
pub mod transpose;
