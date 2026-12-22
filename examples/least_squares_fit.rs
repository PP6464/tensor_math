//! Fitting polynomials to noisy data with linear least squares.
//!
//! For samples `(tᵢ, yᵢ)`, a degree-d polynomial fit solves
//! `min ‖V c − y‖`, where `V` is the Vandermonde matrix with
//! `V[i][j] = tᵢʲ` and `c` holds the coefficients. `least_square_solution`
//! solves this through the SVD, so it stays accurate when `V` is badly
//! conditioned, and it returns the minimum-norm answer when it is
//! rank-deficient.
//!
//! Run with: `cargo run --example least_squares_fit`

use std::error::Error;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use tensor_math::definitions::matrix::Matrix;

/// The polynomial the data is sampled from: 0.5 − 1.2t + 0.3t² + 0.05t³.
const TRUE_COEFFS: [f64; 4] = [0.5, -1.2, 0.3, 0.05];

fn eval_poly(coeffs: &[f64], t: f64) -> f64 {
    // Horner's method.
    coeffs.iter().rev().fold(0.0, |acc, c| acc * t + c)
}

/// Standard normal samples by the Box–Muller transform.
fn normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Builds the n x (degree + 1) Vandermonde matrix for the sample points.
fn vandermonde(ts: &[f64], degree: usize) -> Matrix<f64> {
    let cols = degree + 1;
    let elements = ts
        .iter()
        .flat_map(|&t| (0..cols).map(move |j| t.powi(j as i32)))
        .collect();
    Matrix::new(ts.len(), cols, elements).expect("element count matches shape")
}

fn rms(v: &[f64]) -> f64 {
    (v.iter().map(|x| x * x).sum::<f64>() / v.len() as f64).sqrt()
}

fn main() -> Result<(), Box<dyn Error>> {
    // A fixed seed keeps the output the same from run to run.
    let mut rng = StdRng::seed_from_u64(42);
    let noise_sd = 0.2;

    // 40 evenly spaced samples on [-3, 3] with Gaussian noise added.
    let n = 40;
    let ts: Vec<f64> = (0..n)
        .map(|i| -3.0 + 6.0 * i as f64 / (n - 1) as f64)
        .collect();
    let ys: Vec<f64> = ts
        .iter()
        .map(|&t| eval_poly(&TRUE_COEFFS, t) + noise_sd * normal(&mut rng))
        .collect();
    let y = Matrix::new(n, 1, ys.clone())?;

    // ---------------------------------------------------------------
    // Cubic fit
    // ---------------------------------------------------------------
    let v = vandermonde(&ts, 3);
    let c = v.clone().least_square_solution(y.clone())?;
    let coeffs: Vec<f64> = c.elements().to_vec();

    println!("Fitting a cubic to {n} noisy samples (noise sd = {noise_sd})\n");
    println!("{:>6} {:>10} {:>10}", "term", "true", "fitted");
    for (j, (t, f)) in TRUE_COEFFS.iter().zip(&coeffs).enumerate() {
        println!("{:>6} {t:>10.4} {f:>10.4}", format!("t^{j}"));
    }

    // The residual r = y − V c is orthogonal to every column of V at the
    // least-squares optimum, i.e. Vᵀ r ≈ 0.
    let fitted = v.mat_vec_mul(&coeffs)?;
    let residual: Vec<f64> = ys.iter().zip(&fitted).map(|(y, f)| y - f).collect();
    let vt_r = v.vec_mat_mul(&residual)?;
    println!(
        "\nRMS residual = {:.4} (close to the noise level)",
        rms(&residual)
    );
    println!(
        "max |Vᵀr|   = {:.1e} (≈ 0: the normal equations hold)",
        vt_r.iter().map(|x| x.abs()).fold(0.0, f64::max)
    );

    // The pseudoinverse gives the same answer: c = V⁺ y.
    let c_pinv = v.clone().pinv()?.mat_mul(&y)?;
    let diff = c_pinv
        .elements()
        .iter()
        .zip(&coeffs)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f64::max);
    println!("max |V⁺y − c| = {diff:.1e}\n");

    // ---------------------------------------------------------------
    // Choosing the degree
    // ---------------------------------------------------------------
    // The training residual always falls as the degree grows, but past the
    // true degree (3) the extra terms only fit the noise. Checking against
    // fresh points from the same curve shows this.
    let test_ts: Vec<f64> = (0..200)
        .map(|i| -3.0 + 6.0 * (i as f64 + 0.5) / 200.0)
        .collect();
    let test_true: Vec<f64> = test_ts
        .iter()
        .map(|&t| eval_poly(&TRUE_COEFFS, t))
        .collect();

    println!(
        "{:>6} {:>14} {:>18}",
        "degree", "train RMS", "error vs. truth"
    );
    for degree in 0..=9 {
        let v = vandermonde(&ts, degree);
        let c = v.clone().least_square_solution(y.clone())?;
        let fitted = v.mat_vec_mul(c.elements())?;
        let train: Vec<f64> = ys.iter().zip(&fitted).map(|(y, f)| y - f).collect();
        let test: Vec<f64> = test_ts
            .iter()
            .zip(&test_true)
            .map(|(&t, truth)| eval_poly(c.elements(), t) - truth)
            .collect();
        let marker = if degree == 3 { "  <- true degree" } else { "" };
        println!(
            "{degree:>6} {:>14.4} {:>18.4}{marker}",
            rms(&train),
            rms(&test)
        );
    }

    // ---------------------------------------------------------------
    // Rank-deficient problems
    // ---------------------------------------------------------------
    // Two identical columns: infinitely many coefficient vectors fit the
    // data equally well. The minimum-norm one splits the weight evenly.
    let dup = Matrix::new(3, 2, vec![1.0, 1.0, 2.0, 2.0, 3.0, 3.0])?;
    let target = Matrix::new(3, 1, vec![2.0, 4.0, 6.0])?;
    let x = dup.clone().least_square_solution(target)?;
    println!(
        "\nDuplicate columns, rank {}: minimum-norm solution = [{:.4}, {:.4}]",
        dup.transformation_rank()?,
        x[(0, 0)],
        x[(1, 0)]
    );

    Ok(())
}
