//! Construction and manipulation of tensors, matrices and their slices: constructors, reshaping,
//! mapping, enumerated iteration, slicing, flips, transposes, concatenation, clipping and
//! pooling.
//!
//! These are methods on [`Tensor`](crate::definitions::tensor::Tensor),
//! [`Matrix`](crate::definitions::matrix::Matrix) and the slice types, so they are listed on
//! those types' pages. Each submodule's page links to the methods it adds.

pub(crate) mod internal_functions;

pub mod matrix;
pub mod matrix_slice;
pub mod matrix_slice_mut;
pub mod tensor;
pub mod tensor_slice;
pub mod tensor_slice_mut;
