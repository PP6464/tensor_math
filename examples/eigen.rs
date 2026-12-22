//! Eigenvalues, eigenvectors and the Schur decomposition.
//!
//! Even a real matrix can have complex eigenvalues (a rotation has none
//! that are real), so `eigendecompose` and `schur_decompose` work on
//! `Matrix<Complex<R>>`. Convert a real matrix with `into_complex()` first.
//!
//! Run with: `cargo run --example eigen`

use std::error::Error;

use num::complex::Complex64;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::eigen::Eigen;
use tensor_math::math::polynomials::solve_quadratic;
use tensor_math::math::schur::Schur;

fn fmt_c(z: &Complex64) -> String {
    // Hide rounding noise like 1e-17 so the output is readable.
    let clean = |x: f64| if x.abs() < 1e-12 { 0.0 } else { x };
    let (re, im) = (clean(z.re), clean(z.im));
    if im == 0.0 {
        format!("{re:.4}")
    } else {
        format!(
            "{re:.4}{}{:.4}i",
            if im < 0.0 { "-" } else { "+" },
            im.abs()
        )
    }
}

fn show(m: &Matrix<Complex64>) -> Matrix<String> {
    m.map_refs(|z| format!("{:>16}", fmt_c(z)))
}

/// max over i of ‖A vᵢ − λᵢ vᵢ‖∞: how well each (λ, v) pair satisfies the definition.
fn eigen_residual(a: &Matrix<Complex64>, e: &Eigen<Complex64>) -> Result<f64, Box<dyn Error>> {
    let mut worst: f64 = 0.0;
    for (i, &lambda) in e.values.iter().enumerate() {
        let v: Vec<Complex64> = (0..a.rows()).map(|r| e.vectors[(r, i)]).collect();
        let av = a.mat_vec_mul(&v)?;
        for (x, y) in av.iter().zip(&v) {
            worst = worst.max((x - lambda * y).norm());
        }
    }
    Ok(worst)
}

fn main() -> Result<(), Box<dyn Error>> {
    // ---------------------------------------------------------------
    // 1. A symmetric matrix: real eigenvalues, orthogonal eigenvectors
    // ---------------------------------------------------------------
    #[rustfmt::skip]
    let sym = Matrix::new(3, 3, vec![
        4.0, 1.0, 2.0,
        1.0, 3.0, 0.0,
        2.0, 0.0, 5.0,
    ])?
    .into_complex();

    let e = sym.clone().eigendecompose()?;
    println!("Symmetric matrix:");
    println!(
        "  eigenvalues: {:?}",
        e.values.iter().map(fmt_c).collect::<Vec<_>>()
    );
    println!("  max |A v − λ v| = {:.1e}", eigen_residual(&sym, &e)?);
    // VᴴV should be the identity.
    let vhv = e.vectors.clone().conj_transpose().mat_mul(&e.vectors)?;
    println!("  VᴴV (should be I) =\n{}\n", show(&vhv));

    // ---------------------------------------------------------------
    // 2. A rotation: complex eigenvalues
    // ---------------------------------------------------------------
    // Rotating by θ leaves no real direction unchanged, so its eigenvalues
    // are e^{±iθ}.
    let theta = std::f64::consts::FRAC_PI_3;
    let rot = Matrix::new(
        2,
        2,
        vec![theta.cos(), -theta.sin(), theta.sin(), theta.cos()],
    )?;
    let e = rot.clone().into_complex().eigendecompose()?;
    println!("Rotation by 60°:");
    println!(
        "  eigenvalues: {:?}",
        e.values.iter().map(fmt_c).collect::<Vec<_>>()
    );
    println!(
        "  expected   : e^(±iθ) = {:.4} ± {:.4}i",
        theta.cos(),
        theta.sin()
    );

    // For a 2 x 2 matrix these are also the roots of the characteristic
    // polynomial λ² − tr(A) λ + det(A). Coefficients go lowest degree first.
    let tr = rot.trace()?;
    let det = rot.det()?;
    let roots = solve_quadratic(&[
        Complex64::from(det),
        Complex64::from(-tr),
        Complex64::from(1.0),
    ])?;
    println!(
        "  roots of λ² − tr·λ + det: {:?}\n",
        roots.iter().map(fmt_c).collect::<Vec<_>>()
    );

    // ---------------------------------------------------------------
    // 3. Schur decomposition: A = Z T Zᴴ
    // ---------------------------------------------------------------
    // Every square matrix has one, with Z unitary and T upper triangular.
    // The eigenvalues appear on the diagonal of T. Unlike the eigenvector
    // matrix, Z is always well conditioned, which makes Schur the stable
    // foundation for eigenvalue algorithms.
    #[rustfmt::skip]
    let a = Matrix::new(3, 3, vec![
        1.0, 2.0, 3.0,
        0.0, 4.0, 5.0,
        1.0, 0.0, 6.0,
    ])?
    .into_complex();
    let Schur { z, t } = a.clone().schur_decompose()?;
    println!("Schur form of a non-symmetric matrix, T =\n{}", show(&t));
    let back = z.mat_mul(&t)?.mat_mul(&z.clone().conj_transpose())?;
    let err = (&back - &a)
        .elements()
        .iter()
        .map(|d| d.norm())
        .fold(0.0, f64::max);
    println!("  max |Z T Zᴴ − A| = {err:.1e}\n");

    // ---------------------------------------------------------------
    // 4. Application: the long-run state of a Markov chain
    // ---------------------------------------------------------------
    // Column j holds the probabilities of moving from state j to each state.
    // The stationary distribution π satisfies P π = π: it is the eigenvector
    // for eigenvalue 1, scaled so its entries sum to 1.
    #[rustfmt::skip]
    let p = Matrix::new(3, 3, vec![
        0.9, 0.2, 0.1,  // to "sunny"
        0.075, 0.7, 0.3, // to "cloudy"
        0.025, 0.1, 0.6, // to "rainy"
    ])?;
    let Eigen { values, vectors } = p.clone().into_complex().eigendecompose()?;
    let k = (0..values.len())
        .min_by(|&i, &j| {
            let dist = |z: Complex64| (z - 1.0).norm();
            dist(values[i]).total_cmp(&dist(values[j]))
        })
        .expect("non-empty");
    // An eigenvector is only defined up to a (complex) scale factor, so
    // divide by the complex sum: that fixes both the scale and the phase.
    let v: Vec<Complex64> = (0..3).map(|r| vectors[(r, k)]).collect();
    let total: Complex64 = v.iter().sum();
    let pi: Vec<f64> = v.iter().map(|x| (x / total).re).collect();
    println!(
        "Weather Markov chain, eigenvalues: {:?}",
        values.iter().map(fmt_c).collect::<Vec<_>>()
    );
    println!(
        "  stationary distribution [sunny, cloudy, rainy] = [{:.4}, {:.4}, {:.4}]",
        pi[0], pi[1], pi[2]
    );

    // Check against the brute-force approach: apply P many times.
    let mut state = vec![1.0, 0.0, 0.0];
    for _ in 0..200 {
        state = p.mat_vec_mul(&state)?;
    }
    println!(
        "  after 200 steps from 'sunny'                   = [{:.4}, {:.4}, {:.4}]",
        state[0], state[1], state[2]
    );

    Ok(())
}
