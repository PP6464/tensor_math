# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

No unreleased changes yet.

## [0.1.1] - 2026-12-22

### Changed

- Improved API documentation: the crate's front page now shows the README, every module
  describes and links to the methods it adds, and method groups on the `Matrix` and `Tensor`
  pages are labelled by topic
- The internal `impl_bin_op!` and `impl_assign_op!` macros are hidden from the documentation.
  They remain exported, so existing uses still compile
- Internal rewrite in `sum` to satisfy a new clippy lint in Rust 1.100, with no change in
  behaviour

## [0.1.0] - 2026-12-22

Initial release.

### Added

- `Tensor<T>` (N-dimensional) and `Matrix<T>` types, with borrowed and mutable slices
- Construction helpers: `shape!` and `transpose!` macros, `IntoTensor` / `IntoMatrix`
  conversions, and zero, identity, constant and random constructors
- Element-wise arithmetic and assignment operators, maths functions (exponentials, logarithms,
  trigonometric and hyperbolic functions, roots, norms) and activation functions (sigmoid,
  ReLU, leaky ReLU, softmax)
- Reshaping, flattening, transposition, flipping, concatenation, clipping and pooling
- Matrix products: GEMM, matrix-vector, dot, outer, Kronecker and tensor contraction
- Decompositions: LU, Cholesky, QR (Householder), Gram–Schmidt, Hessenberg, Schur, eigen,
  bidiagonal and SVD (full and thin)
- Solvers: determinant, inverse, pseudoinverse, least squares, row echelon form and rank
- FFT and inverse FFT for any length, with direct and FFT-based correlation and convolution
- Roots of quadratic, cubic and quartic polynomials, and Gaussian PDFs and sampling
- Approximate equality with configurable tolerances (`ApproxEq`, `Tol`)
- Multi-threaded `_mt` / `par_` variants of expensive operations, using rayon

[Unreleased]: https://github.com/PP6464/tensor_math/compare/v0.1.1...HEAD
[0.1.1]: https://github.com/PP6464/tensor_math/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/PP6464/tensor_math/releases/tag/v0.1.0
