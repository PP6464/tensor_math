//! Treating a matrix as a greyscale image: blurring, edge detection with
//! Sobel filters, pooling and clipping. Images are drawn as ASCII art.
//!
//! `corr` / `conv` return the *full* result: for an r x c image and a
//! kr x kc kernel the output is (r + kr − 1) x (c + kc − 1). Slicing out
//! the middle gives a result the same size as the input.
//!
//! Run with: `cargo run --example image_filter`

use std::error::Error;

use tensor_math::definitions::matrix::Matrix;
use tensor_math::utilities::matrix::{pool_avg_mat, pool_max_mat};

/// Draws values in [0, 1] using characters of increasing density.
fn draw(title: &str, img: &Matrix<f64>) {
    const SHADES: &[u8] = b" .:-=+*#%@";
    println!("{title} ({} x {}):", img.rows(), img.cols());
    for row in img.iter_rows() {
        let line: String = row
            .iter()
            .map(|&v| {
                let i = (v.clamp(0.0, 1.0) * (SHADES.len() - 1) as f64).round() as usize;
                let c = SHADES[i] as char;
                format!("{c}{c}") // characters are about twice as tall as wide
            })
            .collect();
        println!("  |{line}|");
    }
    println!();
}

/// Cuts the "same"-sized centre out of a full correlation result.
fn same(
    full: Matrix<f64>,
    rows: usize,
    cols: usize,
    k: usize,
) -> Result<Matrix<f64>, Box<dyn Error>> {
    let pad = k / 2;
    Ok(full
        .slice(pad..pad + rows, pad..pad + cols)?
        .clone_into_matrix())
}

fn main() -> Result<(), Box<dyn Error>> {
    // A 16 x 16 test image: a bright square and a fainter diagonal stripe.
    let n = 16;
    let mut img = Matrix::<f64>::zeros(n, n);
    img.slice_mut(4..11, 3..10)?
        .iter_mut()
        .for_each(|p| *p = 1.0);
    for i in 0..n {
        let p = &mut img[(i, n - 1 - i)];
        *p = p.max(0.5); // don't dim the square where the stripe crosses it
    }
    draw("input", &img);

    // ---------------------------------------------------------------
    // Box blur: every pixel becomes the mean of its 3 x 3 neighbourhood
    // ---------------------------------------------------------------
    let box_kernel = Matrix::from_value(3, 3, 1.0 / 9.0);
    let blurred = same(img.clone().conv(box_kernel)?, n, n, 3)?;
    draw("box blur (3 x 3)", &blurred);

    // ---------------------------------------------------------------
    // Sobel edge detection
    // ---------------------------------------------------------------
    // gx responds to changes left-to-right, gy to changes top-to-bottom.
    // Correlation (not convolution) applies the kernel as written.
    #[rustfmt::skip]
    let sobel_x = Matrix::new(3, 3, vec![
        -1.0, 0.0, 1.0,
        -2.0, 0.0, 2.0,
        -1.0, 0.0, 1.0,
    ])?;
    let sobel_y = sobel_x.transpose();

    let gx = same(img.clone().corr(sobel_x)?, n, n, 3)?;
    let gy = same(img.clone().corr(sobel_y)?, n, n, 3)?;
    let magnitude = (&gx * &gx + &gy * &gy).sqrt();

    // Scale to [0, 1] for drawing. The largest possible response is 4 per
    // axis for a hard 0-to-1 edge.
    let max = magnitude.elements().iter().copied().fold(0.0, f64::max);
    draw("Sobel edge magnitude", &(&magnitude * (1.0 / max)));

    // Keeping the sign separates edge directions: positive gx means the
    // image gets brighter from left to right, so only the square's left
    // edge (and the stripe's left side) survive clipping to [0, 1].
    let vertical_edges = (&gx * 0.25).clip(0.0, 1.0);
    draw(
        "left-to-right brightening only (gx clipped to [0, 1])",
        &vertical_edges,
    );

    // ---------------------------------------------------------------
    // Pooling: downsample by taking a summary of each 2 x 2 block
    // ---------------------------------------------------------------
    // The pool function gets a `MatrixSlice` of each window. The built-in
    // helpers return `Option` (None for an empty window).
    let max_pooled = img.pool(|w| pool_max_mat(w).unwrap_or(0.0), (2, 2), (2, 2))?;
    let avg_pooled = img.pool(|w| pool_avg_mat(w).unwrap_or(0.0), (2, 2), (2, 2))?;
    draw("2 x 2 max pool", &max_pooled);
    draw("2 x 2 average pool", &avg_pooled);

    // Any closure works: count lit pixels per 4 x 4 block.
    let counts = img.pool(|w| w.iter().filter(|&&p| p > 0.0).count(), (4, 4), (4, 4))?;
    println!("lit pixels per 4 x 4 block:\n{counts}");

    Ok(())
}
