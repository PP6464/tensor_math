//! Frequency analysis with the FFT.
//!
//! - Find the frequencies and amplitudes in a sampled signal.
//! - Lengths that are not a power of two work too (Bluestein's algorithm).
//! - `ifft` inverts `fft`.
//! - FFT-based convolution matches direct convolution, shown here by
//!   multiplying polynomials.
//!
//! The FFT is defined for complex tensors: convert real data with
//! `into_complex()`.
//!
//! Run with: `cargo run --example fft_spectrum`

use std::error::Error;
use std::f64::consts::TAU;

use num::complex::Complex64;
use tensor_math::definitions::tensor::Tensor;
use tensor_math::shape;

/// (frequency in Hz, amplitude, phase as cos or sin) of each component.
const COMPONENTS: [(f64, f64, &str); 3] =
    [(5.0, 1.0, "sin"), (20.0, 0.5, "sin"), (33.0, 0.25, "cos")];

fn signal(t: f64) -> f64 {
    COMPONENTS
        .iter()
        .map(|&(f, a, kind)| {
            let x = TAU * f * t;
            a * if kind == "sin" { x.sin() } else { x.cos() }
        })
        .sum()
}

/// Samples the signal for one second and prints the peaks of its spectrum.
fn analyse(sample_rate: usize) -> Result<(), Box<dyn Error>> {
    let n = sample_rate; // one second of data, so bin k is k Hz
    let samples: Vec<f64> = (0..n)
        .map(|i| signal(i as f64 / sample_rate as f64))
        .collect();

    let spectrum = Tensor::new(shape![n], samples)?.into_complex().fft()?;

    // For a real signal the spectrum is symmetric, so only bins up to the
    // Nyquist frequency (n / 2) carry information. A sinusoid of amplitude A
    // shows up as |X_k| = A · n / 2.
    println!(
        "{n} samples at {sample_rate} Hz ({}):",
        if n.is_power_of_two() {
            "power of two: radix-2 FFT"
        } else {
            "not a power of two: Bluestein"
        }
    );
    println!("  {:>8} {:>10} {:>10}", "freq Hz", "amplitude", "phase°");
    for (k, x) in spectrum.elements().iter().enumerate().take(n / 2) {
        let amplitude = 2.0 * x.norm() / n as f64;
        if amplitude > 0.01 {
            // A cosine has phase 0°, a sine −90°.
            println!("  {k:>8} {amplitude:>10.4} {:>10.1}", x.arg().to_degrees());
        }
    }
    println!();
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!(
        "signal = {}\n",
        COMPONENTS
            .map(|(f, a, k)| format!("{a}·{k}(2π·{f}t)"))
            .join(" + ")
    );

    analyse(128)?;
    analyse(100)?;

    // ---------------------------------------------------------------
    // Round trip
    // ---------------------------------------------------------------
    let original = Tensor::<f64>::rand(shape![1000]).into_complex();
    let back = original.clone().fft()?.ifft()?;
    let err = original
        .elements()
        .iter()
        .zip(back.elements())
        .map(|(a, b)| (a - b).norm())
        .fold(0.0, f64::max);
    println!("ifft(fft(x)) for 1000 random values: max error {err:.1e}\n");

    // ---------------------------------------------------------------
    // FFT convolution: multiplying polynomials
    // ---------------------------------------------------------------
    // The coefficients of p·q are the convolution of their coefficient
    // lists. Direct convolution costs O(n·m); via the FFT it is
    // O((n + m) log(n + m)), which wins for long inputs.
    let p = vec![1.0, 2.0, 3.0]; // 1 + 2x + 3x²
    let q = vec![4.0, 5.0]; // 4 + 5x
    let as_tensor = |v: &[f64]| Tensor::new(shape![v.len()], v.to_vec());

    let direct = as_tensor(&p)?.conv(as_tensor(&q)?)?;
    let via_fft = as_tensor(&p)?
        .into_complex()
        .fft_conv(as_tensor(&q)?.into_complex())?;
    let via_fft: Vec<f64> = via_fft
        .elements()
        .iter()
        .map(|z: &Complex64| z.re)
        .collect();

    println!("(1 + 2x + 3x²)(4 + 5x) coefficients:");
    println!("  direct conv: {:?}", direct.elements());
    println!(
        "  FFT conv:    {:?}",
        via_fft
            .iter()
            .map(|x| (x * 1e9).round() / 1e9)
            .collect::<Vec<_>>()
    );
    println!("  expected:    [4, 13, 22, 15]  (4 + 13x + 22x² + 15x³)");

    Ok(())
}
