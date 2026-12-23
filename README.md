<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/PP6464/tensor_math/main/assets/logo-dark.svg">
    <img alt="tensor_math" src="https://raw.githubusercontent.com/PP6464/tensor_math/main/assets/logo-light.svg" width="480">
  </picture>
</h1>

[![crates.io](https://img.shields.io/crates/v/tensor_math.svg)](https://crates.io/crates/tensor_math)
[![docs.rs](https://img.shields.io/docsrs/tensor_math)](https://docs.rs/tensor_math)
[![CI](https://github.com/PP6464/tensor_math/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PP6464/tensor_math/actions/workflows/ci.yml)
[![license](https://img.shields.io/crates/l/tensor_math.svg)](https://github.com/PP6464/tensor_math/blob/main/LICENSE)

N-dimensional tensors and dense matrices for Rust, written in pure Rust. It covers linear
algebra and the standard matrix decompositions (LU, QR, Schur, eigen, SVD), FFT and
convolution, and slicing. Expensive operations have multi-threaded variants built on
[rayon](https://crates.io/crates/rayon). The types are generic over the element type, and the
numerical routines work with both real (`f32`, `f64`) and complex numbers.

## Features

- **Core types**: `Tensor<T>` of any rank and `Matrix<T>`, with borrowed read-only and mutable
  slices (`TensorSlice`, `MatrixSlice`, ...) that let you work on part of the data without
  copying
- **Construction**: the `shape!` and `transpose!` macros, conversions from `Vec`, and zero,
  identity, constant and random constructors
- **Element-wise operations**: `+ - * / %` and their assignment forms, between two tensors or
  a tensor and a scalar; maths functions (`exp`, `ln`, `sin`, `sqrt`, ...), activation
  functions (`sigmoid`, `relu`, `softmax`) and `map` for anything else
- **Products**: matrix multiplication, BLAS-style `gemm`, matrix-vector, dot, outer,
  Kronecker and tensor contraction
- **Decompositions**: LU, Cholesky, QR (Householder), Gram–Schmidt, Hessenberg, Schur,
  eigen, bidiagonal, and SVD (full and thin)
- **Solvers**: determinant, inverse, pseudoinverse, least squares, row echelon form and rank
- **Signal processing**: FFT and inverse FFT for any length, correlation and convolution
  (direct or via FFT), and pooling
- **Reshaping**: reshape, flatten, transpose, flip, concatenate and clip
- **Also**: roots of quadratic, cubic and quartic polynomials, Gaussian PDFs and sampling,
  and approximate equality with configurable tolerances

## Installation

```sh
cargo add tensor_math
```

The minimum supported Rust version is 1.87.

## Quick start

```rust
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::svd::Svd;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Matrices are built from their elements in row-major order.
    let a = Matrix::new(3, 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;

    // Element-wise arithmetic uses operators; matrix multiplication is a method.
    let b = &a * 2.0;
    let gram = a.transpose().mat_mul(&b)?;
    println!("2·aᵀa =\n{gram}");

    // Decompose it.
    let Svd { singular_values, .. } = a.clone().svd_thin()?;
    println!("singular values of a: {singular_values:?}");

    // Find the best fit x for a·x ≈ y.
    let y = Matrix::new(3, 1, vec![1.0, 2.0, 2.0])?;
    let x = a.least_square_solution(y)?;
    println!("least-squares solution: {:?}", x.elements());

    Ok(())
}
```

## Usage guide

### Where to find things

The crate has three modules:

- [`definitions`](https://docs.rs/tensor_math/latest/tensor_math/definitions/) holds the core
  types: `Tensor`, `Matrix`, their slices, `Shape`, `Transpose`, the `TensorErrors` error
  type, and the conversion and numeric traits.
- [`utilities`](https://docs.rs/tensor_math/latest/tensor_math/utilities/) adds constructors,
  reshaping, mapping, slicing, flips, transposes, concatenation, clipping and pooling.
- [`math`](https://docs.rs/tensor_math/latest/tensor_math/math/) adds the numerical
  operations: products, decompositions, solvers, FFT, convolution and element-wise functions.

Most functionality is provided as methods on `Matrix` and `Tensor`, so the
[`Matrix`](https://docs.rs/tensor_math/latest/tensor_math/definitions/matrix/struct.Matrix.html)
and [`Tensor`](https://docs.rs/tensor_math/latest/tensor_math/definitions/tensor/struct.Tensor.html)
pages list everything you can do with them, grouped by topic. Each submodule's page links to
the methods it adds.

### Creating tensors and matrices

```rust
use tensor_math::definitions::matrix::Matrix;
use tensor_math::definitions::tensor::Tensor;
use tensor_math::definitions::traits::IntoMatrix;
use tensor_math::shape;

let m = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();  // fails if the sizes don't match
let id = Matrix::<f64>::identity(3);
let noise = Matrix::<f64>::rand(4, 4);                 // uniform in [0, 1)
let row = vec![1, 2, 3].into_matrix();                 // 1 x 3

let t = Tensor::new(shape![2, 3, 4], (0..24).collect::<Vec<i32>>()).unwrap();
let zeros = Tensor::<f64>::zeros(shape![5, 5, 5]);

assert_eq!(m[(1, 0)], 3);            // index with [], which panics if out of bounds
assert_eq!(t[&[1, 2, 3][..]], 23);
assert_eq!(m.get((5, 5)), None);     // or with get(), which returns an Option
```

### Slicing

Slices borrow from their parent, so nothing is copied until you ask for an owned copy:

```rust
use tensor_math::definitions::matrix::Matrix;

let mut m = Matrix::new(3, 3, (1..=9).collect::<Vec<i32>>()).unwrap();

let block = m.slice(0..2, 1..3).unwrap();  // rows 0..2, columns 1..3
assert_eq!(block.iter().copied().collect::<Vec<_>>(), vec![2, 3, 5, 6]);
let owned = block.clone_into_matrix();

m.slice_mut(1..3, 0..3).unwrap().iter_mut().for_each(|x| *x = 0);
assert_eq!(m.elements(), &[1, 2, 3, 0, 0, 0, 0, 0, 0]);
```

### Decompositions

Each decomposition returns a struct with named fields:

```rust
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::lu_decomp::Lu;
use tensor_math::math::eigen::Eigen;

let a = Matrix::new(2, 2, vec![4.0, 1.0, 2.0, 3.0]).unwrap();

let Lu { p, l, u } = a.clone().lu_decomp().unwrap();  // P·A = L·U
assert_eq!(p.mat_mul(&a).unwrap(), l.mat_mul(&u).unwrap());

// A real matrix can have complex eigenvalues, so eigen and Schur
// decompositions work on complex matrices.
let Eigen { values, vectors } = a.into_complex().eigendecompose().unwrap();
```

### Errors

Operations that can fail return `Result<_, TensorErrors>`. `TensorErrors` implements
`std::error::Error`, so `?` works with it. For example, multiplying matrices of incompatible
shapes, inverting a singular matrix, or building a matrix from the wrong number of elements
all return an `Err`.

The arithmetic operators (`+`, `*`, ...) can't return a `Result`, so they **panic** if the
shapes of the operands differ, as does indexing with `[]` out of bounds. Use `get` when an
index might be out of range.

### Parallelism

Expensive operations come in a single-threaded form and an `_mt` form that runs on rayon's
thread pool, such as `mat_mul` / `mat_mul_mt`, `conv` / `conv_mt` and `sum` / `sum_mt`.
Closure-based operations have `par_` forms, such as `par_map`. The `_mt` forms usually win
for large inputs, but have a fixed overhead that makes them slower for small ones.

By default rayon uses one thread per CPU core. Set the `RAYON_NUM_THREADS` environment
variable to change this, or run code inside a custom pool:

```rust
use tensor_math::definitions::matrix::Matrix;

let a = Matrix::<f64>::rand(256, 256);
let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
let product = pool.install(|| a.mat_mul_mt(&a)).unwrap();  // uses at most 4 threads
```

## Examples

The [`examples`](https://github.com/PP6464/tensor_math/tree/main/examples) directory has
complete programs that print their results and check them against known answers.

| Example | Shows |
|---|---|
| [`basics`](https://github.com/PP6464/tensor_math/blob/main/examples/basics.rs) | Construction, indexing, arithmetic, reshaping and error handling |
| [`slicing`](https://github.com/PP6464/tensor_math/blob/main/examples/slicing.rs) | Read-only and mutable slices, re-slicing, flipping and concatenation |
| [`linear_system`](https://github.com/PP6464/tensor_math/blob/main/examples/linear_system.rs) | Solving `Ax = b` with LU, Cholesky, the inverse and row reduction |
| [`least_squares_fit`](https://github.com/PP6464/tensor_math/blob/main/examples/least_squares_fit.rs) | Fitting polynomials to noisy data, and choosing the degree |
| [`pca`](https://github.com/PP6464/tensor_math/blob/main/examples/pca.rs) | Principal component analysis with the thin SVD |
| [`eigen`](https://github.com/PP6464/tensor_math/blob/main/examples/eigen.rs) | Eigenvalues, the Schur form, and a Markov chain's long-run state |
| [`image_filter`](https://github.com/PP6464/tensor_math/blob/main/examples/image_filter.rs) | Blurring, Sobel edge detection and pooling, drawn as ASCII art |
| [`fft_spectrum`](https://github.com/PP6464/tensor_math/blob/main/examples/fft_spectrum.rs) | Frequency analysis, inverse FFT, and convolution via the FFT |
| [`tensor_contraction`](https://github.com/PP6464/tensor_math/blob/main/examples/tensor_contraction.rs) | Tensor contraction, and dot, outer and Kronecker products |
| [`parallel`](https://github.com/PP6464/tensor_math/blob/main/examples/parallel.rs) | Multi-threaded variants and controlling the thread count |

Run one with:

```sh
cargo run --example pca
```

Use `--release` for the `parallel` example, since its timings are not meaningful in a debug
build.

## Benchmarks

The benchmarks use [criterion](https://crates.io/crates/criterion) and live in
[`benches`](https://github.com/PP6464/tensor_math/tree/main/benches), one per operation. Run
one or all of them with:

```sh
cargo bench --bench svd
cargo bench
```

## Design notes

- **Storage**: elements are stored contiguously in row-major order, so the last index varies
  fastest.
- **Owning vs. borrowing**: methods that can reuse their input's storage take `self` and
  consume it, such as `lu_decomp`, `inv`, `svd_thin` and `into_transpose`. Clone first if you
  still need the input. Methods that only read their inputs take `&self`, such as `mat_mul`
  and `transpose`.
- **Naming of axis operations**: a matrix method's name says which lines it changes.
  `flip_rows` reverses the elements *within* each row, and `flip_cols` reverses each column,
  which turns the matrix upside down. In the same way, `concat_along_rows` makes each row
  longer (joining side by side), and `concat_along_cols` makes each column longer (stacking).
- **Complex-only operations**: eigen and Schur decompositions and the FFT are defined on
  complex matrices and tensors. Convert real data with `into_complex()`.
- **Scope**: the crate provides dense, CPU-only tensors. There is no sparse storage or GPU
  support.

## Roadmap

These features are planned for future versions, by priority. Plans may change, and there are
no fixed dates.

**High priority**

- GPU acceleration

**Medium priority**

- Jordan and rational canonical forms (JCF / RCF), with the change-of-basis matrices
- Spectral decomposition
- Broadcasting in element-wise operations between tensors of different shapes

**Low priority**

- An exact cover solver
- Matrix exponential
- Faster matrix multiplication algorithms, such as Strassen's

Help with any of these is very welcome: see
[Contributing](https://github.com/PP6464/tensor_math#contributing). To suggest a
feature that isn't listed, [open an issue](https://github.com/PP6464/tensor_math/issues/new).

## Changelog

See [CHANGELOG.md](https://github.com/PP6464/tensor_math/blob/main/CHANGELOG.md).

## Contributing

Issues and pull requests are welcome, including help with anything on the
[roadmap](https://github.com/PP6464/tensor_math#roadmap). If you'd like to work on a roadmap
item or another larger change, please [open an issue](https://github.com/PP6464/tensor_math/issues/new)
first so the approach can be discussed before you start.

Pull requests are checked by CI, which runs the same commands as below. Please make sure they
all pass locally first:

```sh
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo test
```

## License

Licensed under the [Apache License, Version 2.0](https://github.com/PP6464/tensor_math/blob/main/LICENSE).
