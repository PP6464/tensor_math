//! Numerical operations on [`Tensor`](crate::definitions::tensor::Tensor)s and
//! [`Matrix`](crate::definitions::matrix::Matrix) values.
//!
//! Most fallible operations return [`TensorErrors`](crate::definitions::errors::TensorErrors)
//! when shapes are incompatible or a matrix does not meet the operation's requirements.
//!
//! Most submodules add methods to [`Tensor`](crate::definitions::tensor::Tensor) and
//! [`Matrix`](crate::definitions::matrix::Matrix) rather than defining free functions, so the
//! methods are listed on those types' pages. Each submodule's page links to the methods it adds.
//!
//! # Examples
//!
//! ```
//! use tensor_math::definitions::tensor::Tensor;
//! use tensor_math::shape;
//!
//! let a = Tensor::new(shape![2], vec![1.0, 2.0]).unwrap();
//! let b = Tensor::new(shape![2], vec![3.0, 4.0]).unwrap();
//! assert_eq!(a.dot(&b).unwrap(), 11.0);
//! ```

pub mod bidiagonal;
pub mod cholesky;
pub mod contract_mul;
pub mod corr_conv;
pub mod det_inv;
pub mod dot;
pub mod eigen;
pub mod elementwise_ops;
mod fft_internals;
pub mod fft_ops;
pub mod gaussian;
pub mod gemm;
pub mod gram_schmidt;
pub mod hessenberg;
pub mod householder;
pub mod kronecker;
pub mod least_squares;
pub mod lu_decomp;
pub mod mat_vec_mul;
pub mod outer_product;
pub mod pinv;
pub mod polynomials;
pub mod reflectors;
pub mod row_echelon;
pub mod scalar_ops;
pub mod schur;
pub mod sum;
pub mod svd;
pub mod transformation_rank;
