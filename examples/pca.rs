//! Principal component analysis (PCA) with the thin SVD.
//!
//! For a centred data matrix `X` (one sample per row), `X = U Σ Vᵀ`:
//! - the columns of `V` are the principal directions,
//! - `σᵢ² / (n − 1)` is the variance along direction `i`,
//! - `X V` gives each sample's coordinates in the principal basis.
//!
//! This builds 3-D data that really lies close to a 2-D plane, then checks
//! that PCA finds that plane.
//!
//! Run with: `cargo run --example pca`

use std::error::Error;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::eigen::Eigen;
use tensor_math::math::svd::Svd;

fn normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.random_range(f64::EPSILON..1.0);
    let u2: f64 = rng.random();
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let n = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    v.map(|x| x / n)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut rng = StdRng::seed_from_u64(7);
    let n = 500;

    // Two orthogonal directions with standard deviations 3 and 1, a little
    // isotropic noise (sd 0.1), and an offset that centring must remove.
    let d1 = normalize([1.0, 1.0, 0.0]);
    let d2 = normalize([-1.0, 1.0, 2.0]);
    let (sd1, sd2, noise) = (3.0, 1.0, 0.1);
    let offset = [5.0, -2.0, 1.0];

    let mut data = Vec::with_capacity(n * 3);
    for _ in 0..n {
        let (z1, z2) = (sd1 * normal(&mut rng), sd2 * normal(&mut rng));
        for k in 0..3 {
            data.push(offset[k] + z1 * d1[k] + z2 * d2[k] + noise * normal(&mut rng));
        }
    }
    let x = Matrix::new(n, 3, data)?;

    // ---------------------------------------------------------------
    // Centre each column
    // ---------------------------------------------------------------
    let ones = vec![1.0 / n as f64; n];
    let means = x.vec_mat_mul(&ones)?; // column means = (1/n) 1ᵀ X
    let mut centred = x.clone();
    for row in centred.iter_rows_mut() {
        row.iter_mut().zip(&means).for_each(|(v, m)| *v -= m);
    }
    println!(
        "column means = [{:.3}, {:.3}, {:.3}]  (true offset {offset:?})\n",
        means[0], means[1], means[2]
    );

    // ---------------------------------------------------------------
    // Thin SVD
    // ---------------------------------------------------------------
    // For an n x 3 matrix the thin SVD gives U as n x 3 rather than n x n,
    // which matters here: the full U would be 500 x 500.
    let Svd {
        u,
        singular_values,
        v,
    } = centred.clone().svd_thin()?;
    println!(
        "U is {} x {}, V is {} x {}",
        u.rows(),
        u.cols(),
        v.rows(),
        v.cols()
    );

    let variances: Vec<f64> = singular_values
        .iter()
        .map(|s| s * s / (n - 1) as f64)
        .collect();
    let total: f64 = variances.iter().sum();
    println!(
        "\n{:>9} {:>10} {:>10} {:>10}",
        "component", "std dev", "expected", "explained"
    );
    let expected = [sd1, sd2, noise];
    for (i, var) in variances.iter().enumerate() {
        println!(
            "{:>9} {:>10.3} {:>10.3} {:>9.2}%",
            i + 1,
            var.sqrt(),
            expected[i],
            100.0 * var / total
        );
    }

    // The direction found should match the true one up to sign, so compare
    // with |cos θ| = |⟨vᵢ, dᵢ⟩|, which is 1 for a perfect match.
    for (i, d) in [d1, d2].iter().enumerate() {
        let cos = (0..3).map(|k| v[(k, i)] * d[k]).sum::<f64>().abs();
        println!("component {} vs. true direction: |cos θ| = {cos:.5}", i + 1);
    }

    // ---------------------------------------------------------------
    // Reduce to 2-D and reconstruct
    // ---------------------------------------------------------------
    let v2 = v.slice(0..3, 0..2)?.clone_into_matrix(); // first two directions
    let scores = centred.mat_mul(&v2)?; // n x 2 coordinates in the plane
    let reconstructed = scores.mat_mul(&v2.transpose())?; // back to 3-D
    let err = &centred - &reconstructed;
    let rms = (err.elements().iter().map(|e| e * e).sum::<f64>() / (n * 3) as f64).sqrt();
    println!("\nfirst three samples projected to 2-D:");
    for row in scores.iter_rows().take(3) {
        println!("  [{:>7.3}, {:>7.3}]", row[0], row[1]);
    }
    println!(
        "RMS reconstruction error from 2 components: {rms:.4}  (≈ noise left in the 3rd direction)"
    );

    // ---------------------------------------------------------------
    // Cross-check with the covariance matrix
    // ---------------------------------------------------------------
    // The eigenvalues of C = XᵀX / (n − 1) are the same variances. Eigen
    // decomposition is defined on complex matrices, so convert first.
    let cov = centred.transpose().mat_mul(&centred)? * (1.0 / (n - 1) as f64);
    let Eigen { values, .. } = cov.into_complex().eigendecompose()?;
    let mut eig: Vec<f64> = values.iter().map(|z| z.re).collect();
    eig.sort_by(|a, b| b.total_cmp(a));
    println!(
        "\nvariances from SVD:              {:?}",
        variances
            .iter()
            .map(|x| format!("{x:.5}"))
            .collect::<Vec<_>>()
    );
    println!(
        "eigenvalues of covariance matrix: {:?}",
        eig.iter().map(|x| format!("{x:.5}")).collect::<Vec<_>>()
    );

    Ok(())
}
