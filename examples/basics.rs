//! A tour of the core types: building tensors and matrices, indexing,
//! arithmetic, reshaping, and handling errors.
//!
//! Run with: `cargo run --example basics`

use tensor_math::definitions::errors::TensorErrors;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::definitions::tensor::Tensor;
use tensor_math::definitions::traits::{IntoMatrix, IntoTensor, TryIntoMatrix};
use tensor_math::{shape, transpose};

fn main() -> Result<(), TensorErrors> {
    // ---------------------------------------------------------------
    // Construction
    // ---------------------------------------------------------------

    // Elements are given in row-major order. `new` checks that the
    // element count matches the shape, so it returns a `Result`.
    let a = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])?;
    println!("a =\n{a}\n");

    let zeros = Matrix::<f64>::zeros(2, 2);
    let filled = Matrix::from_value(2, 2, 7.5);
    let identity = Matrix::<f64>::identity(3);
    let random = Matrix::<f64>::rand(2, 2); // uniform in [0, 1)
    println!("zeros =\n{zeros}\nfilled =\n{filled}\nidentity =\n{identity}");
    println!("random (uniform in [0, 1)) has shape {}\n", random.shape());

    // A `Vec` converts into a 1 x n row matrix or a rank-1 tensor.
    let row = vec![1, 2, 3].into_matrix();
    let vector = vec![1, 2, 3].into_tensor();
    println!(
        "row matrix shape = {}, vector shape = {}\n",
        row.shape(),
        vector.shape()
    );

    // Tensors can have any rank. The `shape!` macro builds a `Shape`.
    let cube = Tensor::new(shape![2, 2, 2], (1..=8).collect())?;
    println!("cube (rank {}) =\n{cube}\n", cube.rank());

    // ---------------------------------------------------------------
    // Indexing
    // ---------------------------------------------------------------

    // `[]` panics when out of bounds; `get` returns an `Option` instead.
    println!("a[(1, 2)] = {}", a[(1, 2)]);
    println!("a.get((5, 5)) = {:?}", a.get((5, 5)));
    println!("cube[[1, 0, 1]] = {}\n", cube[&[1, 0, 1][..]]);

    let mut b = a.clone();
    b[(0, 0)] = 100.0;
    if let Some(x) = b.get_mut((1, 1)) {
        *x *= -1.0;
    }
    println!("b after edits =\n{b}\n");

    // ---------------------------------------------------------------
    // Arithmetic
    // ---------------------------------------------------------------

    // Operators work element by element. Use references to avoid moving
    // the operands, or values to reuse their storage.
    let sum = &a + &b;
    let scaled = &a * 2.0;
    let hadamard = &a * &a;
    println!("a + b =\n{sum}\na * 2 =\n{scaled}\na ∘ a =\n{hadamard}\n");

    // Matrix multiplication is a method, not `*`.
    let a_at = a.mat_mul(&a.transpose())?;
    println!("a · aᵀ =\n{a_at}");
    println!("sum(a) = {}, trace(a · aᵀ) = {}\n", a.sum(), a_at.trace()?);

    // Element-wise maths functions and `map` for anything else.
    let roots = a.clone().sqrt();
    let labels = a.map_refs(|x| if *x > 3.0 { "big" } else { "small" });
    println!("sqrt(a) (rounded) =\n{}", roots.map(|x| format!("{x:.3}")));
    println!("labels =\n{labels}\n");

    // ---------------------------------------------------------------
    // Reshaping
    // ---------------------------------------------------------------

    let reshaped = a.clone().reshape(3, 2)?;
    println!("a reshaped to 3 x 2 =\n{reshaped}");

    // A tensor transpose takes a permutation of the axes:
    // `transpose![2, 0, 1]` moves axis 2 to the front.
    let permuted = cube.clone().transpose(&transpose![2, 0, 1])?;
    println!("cube with axes permuted (2, 0, 1) =\n{permuted}\n");

    // Converting between tensors and matrices.
    let as_tensor = a.clone().into_tensor();
    let back: Matrix<f64> = as_tensor.try_into_matrix()?;
    assert_eq!(back, a);

    // ---------------------------------------------------------------
    // Errors
    // ---------------------------------------------------------------

    // Fallible operations return `TensorErrors`, which implements
    // `std::error::Error`, so `?` works in any function that returns it
    // or a boxed error.
    match a.mat_mul(&a) {
        Ok(_) => unreachable!("2x3 · 2x3 is not defined"),
        Err(e) => println!("a · a failed as expected: {e}"),
    }
    match Matrix::new(2, 2, vec![1, 2, 3]) {
        Ok(_) => unreachable!(),
        Err(e) => println!("Matrix::new with 3 elements for 2x2 failed: {e}"),
    }

    Ok(())
}
