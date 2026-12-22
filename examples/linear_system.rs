//! Solving a square linear system `A x = b` several ways, and checking
//! each answer.
//!
//! - LU decomposition with partial pivoting (`P A = L U`), then forward and
//!   back substitution.
//! - Cholesky (`A = L Lᴴ`) for a symmetric positive-definite system.
//! - The explicit inverse (fine for small systems, avoid it for large ones).
//! - Gauss–Jordan elimination of the augmented matrix `[A | b]`.
//!
//! Run with: `cargo run --example linear_system`

use tensor_math::definitions::errors::TensorErrors;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::lu_decomp::Lu;

/// Formats a matrix with fixed-width, 4 d.p. entries.
fn show(m: &Matrix<f64>) -> Matrix<String> {
    m.map_refs(|x| format!("{:8.4}", x + 0.0)) // `+ 0.0` turns -0.0 into 0.0
}

/// Largest absolute difference between two equally sized vectors.
fn max_err(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// Solves `L y = b` for unit lower-triangular `L`.
fn forward_substitute(l: &Matrix<f64>, b: &[f64]) -> Vec<f64> {
    let n = b.len();
    let mut y = vec![0.0; n];
    for i in 0..n {
        let s: f64 = (0..i).map(|j| l[(i, j)] * y[j]).sum();
        y[i] = (b[i] - s) / l[(i, i)];
    }
    y
}

/// Solves `U x = y` for upper-triangular `U`.
fn back_substitute(u: &Matrix<f64>, y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut x = vec![0.0; n];
    for i in (0..n).rev() {
        let s: f64 = (i + 1..n).map(|j| u[(i, j)] * x[j]).sum();
        x[i] = (y[i] - s) / u[(i, i)];
    }
    x
}

fn main() -> Result<(), TensorErrors> {
    // A system with the known solution x = [1, -2, 3, 0.5].
    #[rustfmt::skip]
    let a = Matrix::new(4, 4, vec![
         2.0,  1.0, -1.0,  4.0,
        -3.0, -1.0,  2.0,  1.0,
        -2.0,  1.0,  2.0, -2.0,
         1.0,  3.0,  0.0,  1.0,
    ])?;
    let x_true = vec![1.0, -2.0, 3.0, 0.5];
    let b = a.mat_vec_mul(&x_true)?;

    println!("A =\n{}", show(&a));
    println!("b = {b:?}\n");

    // Determinant and rank: a non-zero determinant means a unique solution.
    println!("det(A) = {:.4}", a.clone().det()?);
    println!("rank(A) = {}\n", a.clone().transformation_rank().unwrap());

    // ---------------------------------------------------------------
    // 1. LU decomposition: P A = L U
    // ---------------------------------------------------------------
    let Lu { p, l, u } = a.clone().lu_decomp()?;
    println!("L =\n{}\nU =\n{}", show(&l), show(&u));

    let pb = p.mat_vec_mul(&b)?;
    let y = forward_substitute(&l, &pb);
    let x_lu = back_substitute(&u, &y);
    println!(
        "x (LU)        = {:?}  max error {:.1e}",
        rounded(&x_lu),
        max_err(&x_lu, &x_true)
    );

    // ---------------------------------------------------------------
    // 2. Inverse: x = A⁻¹ b
    // ---------------------------------------------------------------
    let a_inv = a.clone().inv()?;
    let x_inv = a_inv.mat_vec_mul(&b)?;
    println!(
        "x (inverse)   = {:?}  max error {:.1e}",
        rounded(&x_inv),
        max_err(&x_inv, &x_true)
    );

    // ---------------------------------------------------------------
    // 3. Gauss–Jordan: reduce [A | b] until A becomes the identity
    // ---------------------------------------------------------------
    // `concat_along_rows` puts the column on the right of each row.
    let augmented = a.clone().concat_along_rows(b.clone().into_column())?;
    let rref = augmented.reduced_row_echelon();
    let x_rref: Vec<f64> = (0..4).map(|i| rref[(i, 4)]).collect();
    println!(
        "x (RREF)      = {:?}  max error {:.1e}\n",
        rounded(&x_rref),
        max_err(&x_rref, &x_true)
    );

    // ---------------------------------------------------------------
    // 4. Cholesky, for a symmetric positive-definite matrix
    // ---------------------------------------------------------------
    // AᵀA is always symmetric positive semi-definite, and definite here
    // because A has full rank. Solving AᵀA x = Aᵀb gives the same x.
    let ata = a.transpose().mat_mul(&a)?;
    let atb = a.transpose().mat_vec_mul(&b)?;
    let chol = ata.clone().cholesky()?;
    let l_lt = chol.mat_mul(&chol.transpose())?;
    println!("Cholesky factor L of AᵀA =\n{}", show(&chol));
    println!(
        "max |L·Lᵀ − AᵀA| = {:.1e}",
        max_err(l_lt.elements(), ata.elements())
    );

    // L Lᵀ x = Aᵀb: forward-substitute with L, then back-substitute with Lᵀ.
    let y = forward_substitute(&chol, &atb);
    let x_chol = back_substitute(&chol.transpose(), &y);
    println!(
        "x (Cholesky)  = {:?}  max error {:.1e}",
        rounded(&x_chol),
        max_err(&x_chol, &x_true)
    );

    // ---------------------------------------------------------------
    // Singular systems are reported, not silently mis-solved.
    // ---------------------------------------------------------------
    let singular = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0])?;
    println!("\ninv of a singular matrix -> {:?}", singular.inv().err());

    Ok(())
}

fn rounded(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| (x * 1e6).round() / 1e6 + 0.0).collect()
}

/// Small extension so a `Vec` can become an n x 1 column matrix.
trait IntoColumn {
    fn into_column(self) -> Matrix<f64>;
}

impl IntoColumn for Vec<f64> {
    fn into_column(self) -> Matrix<f64> {
        let n = self.len();
        Matrix::new(n, 1, self).expect("length matches n x 1")
    }
}
