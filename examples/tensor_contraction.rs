//! Products of higher-rank tensors: contraction, dot (inner) products,
//! outer products and Kronecker products.
//!
//! `contract_mul` generalises matrix multiplication: it sums over the
//! *last* axis of the left tensor and the *first* axis of the right one.
//! For shapes (a, b, c) and (c, d) the result has shape (a, b, d), with
//!     out[i, j, k] = Σₓ left[i, j, x] · right[x, k].
//! To contract a different axis, transpose it into place first.
//!
//! Run with: `cargo run --example tensor_contraction`

use std::error::Error;

use tensor_math::definitions::matrix::Matrix;
use tensor_math::definitions::tensor::Tensor;
use tensor_math::definitions::traits::{IntoTensor, TryIntoMatrix};
use tensor_math::math::outer_product::outer_product;
use tensor_math::{shape, transpose};

fn main() -> Result<(), Box<dyn Error>> {
    // ---------------------------------------------------------------
    // Contraction: a batch of matrices times one matrix
    // ---------------------------------------------------------------
    // Think of `batch` as 2 matrices, each 3 x 4, stacked along axis 0.
    let batch = Tensor::new(shape![2, 3, 4], (1..=24).map(f64::from).collect())?;
    let w = Tensor::new(shape![4, 2], vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0])?;

    let out = batch.clone().contract_mul(w.clone())?;
    println!("(2, 3, 4) contracted with (4, 2) -> {}", out.shape());

    // Check one entry against the definition.
    let (i, j, k) = (1, 2, 1);
    let by_hand: f64 = (0..4).map(|x| batch[&[i, j, x][..]] * w[&[x, k][..]]).sum();
    println!(
        "out[1, 2, 1] = {} (by hand: {by_hand})",
        out[&[i, j, k][..]]
    );

    // Every 3 x 4 slice of the batch gets multiplied by w, so this is the
    // same as a matrix product per batch entry.
    for b in 0..2 {
        let m = batch
            .slice(&[b..b + 1, 0..3, 0..4])?
            .clone_into_tensor()
            .reshape(shape![3, 4])?;
        let m = m.try_into_matrix()?;
        let wm = w.clone().try_into_matrix()?;
        let expected = m.mat_mul(&wm)?;
        let got = out
            .slice(&[b..b + 1, 0..3, 0..2])?
            .iter()
            .copied()
            .collect::<Vec<_>>();
        assert_eq!(got, expected.elements());
    }
    println!("matches a per-batch matrix product ✓\n");

    // ---------------------------------------------------------------
    // Contracting a different axis
    // ---------------------------------------------------------------
    // To sum over axis 0 of `batch` (length 2) with a length-2 vector,
    // move axis 0 to the end: (2, 3, 4) -> (3, 4, 2).
    let weights = Tensor::new(shape![2], vec![0.25, 0.75])?;
    let moved = batch.clone().transpose(&transpose![1, 2, 0])?;
    let blended = moved.contract_mul(weights)?;
    println!(
        "0.25 · batch[0] + 0.75 · batch[1] (shape {}):\n{blended}\n",
        blended.shape()
    );

    // ---------------------------------------------------------------
    // Dot product: sum over all matching elements
    // ---------------------------------------------------------------
    let a = vec![1.0, 2.0, 3.0].into_tensor();
    let b = vec![4.0, -5.0, 6.0].into_tensor();
    println!("[1, 2, 3] · [4, -5, 6] = {}", a.dot(&b)?);
    // For higher ranks it is the Frobenius inner product: Σ aᵢⱼ bᵢⱼ.
    let frob = batch.dot(&batch)?;
    println!("⟨batch, batch⟩ = ‖batch‖² = {frob}\n");

    // ---------------------------------------------------------------
    // Outer product: every pairing of two vectors
    // ---------------------------------------------------------------
    let u = [1, 2, 3];
    let v = [10, 20];
    println!("outer([1, 2, 3], [10, 20]) =\n{}\n", outer_product(&u, &v));

    // ---------------------------------------------------------------
    // Kronecker product
    // ---------------------------------------------------------------
    // A ⊗ B replaces each entry aᵢⱼ of A with the block aᵢⱼ · B.
    let i2 = Matrix::<i64>::identity(2);
    let m = Matrix::new(2, 2, vec![1, 2, 3, 4])?;
    println!("I₂ ⊗ M (block diagonal) =\n{}", i2.kronecker(&m));
    println!("M ⊗ I₂ (interleaved) =\n{}\n", m.kronecker(&i2));

    // The mixed-product property: (A ⊗ B)(C ⊗ D) = (AC) ⊗ (BD).
    let (a, b) = (
        Matrix::<i64>::new(2, 2, vec![1, 2, 0, 1])?,
        Matrix::new(2, 2, vec![0, 1, 1, 0])?,
    );
    let (c, d) = (
        Matrix::<i64>::new(2, 2, vec![2, 0, 1, 3])?,
        Matrix::new(2, 2, vec![1, 1, 0, 1])?,
    );
    let lhs = a.kronecker(&b).mat_mul(&c.kronecker(&d))?;
    let rhs = a.mat_mul(&c)?.kronecker(&b.mat_mul(&d)?);
    assert_eq!(lhs, rhs);
    println!("(A ⊗ B)(C ⊗ D) == (AC) ⊗ (BD) ✓");

    // It works for tensors of any rank: shapes multiply axis by axis.
    let t1 = Tensor::from_value(shape![2, 1, 3], 1);
    let t2 = Tensor::from_value(shape![1, 4, 2], 2);
    println!(
        "kronecker of shapes (2, 1, 3) and (1, 4, 2) -> {}",
        t1.kronecker(&t2).shape()
    );

    Ok(())
}
