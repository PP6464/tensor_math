//! Benchmarks for `Matrix::cholesky`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;

const SIZES: [usize; 7] = [32, 64, 128, 256, 512, 1024, 2048];

fn symmetric_off_diagonal(row: usize, col: usize) -> f64 {
    let low = row.min(col);
    let high = row.max(col);
    (((low * 17 + high * 31) % 17) as f64 - 8.0) / 32.0
}

fn real_positive_definite_matrix(ord: usize) -> Matrix<f64> {
    let mut elements = Vec::with_capacity(ord * ord);
    for row in 0..ord {
        for col in 0..ord {
            let value = if row == col {
                ord as f64
            } else {
                symmetric_off_diagonal(row, col)
            };
            elements.push(value);
        }
    }

    Matrix::new(ord, ord, elements).expect("matrix dimensions must match")
}

fn complex_positive_definite_matrix(ord: usize) -> Matrix<Complex64> {
    let mut elements = Vec::with_capacity(ord * ord);
    for row in 0..ord {
        for col in 0..ord {
            let value = if row == col {
                Complex64::new(ord as f64, 0.0)
            } else {
                let low = row.min(col);
                let high = row.max(col);
                let real = symmetric_off_diagonal(row, col);
                let imaginary = (((low * 13 + high * 7) % 17) as f64 - 8.0) / 64.0;
                let sign = if row < col { 1.0 } else { -1.0 };
                Complex64::new(real, sign * imaginary)
            };
            elements.push(value);
        }
    }

    Matrix::new(ord, ord, elements).expect("matrix dimensions must match")
}

fn bench_f64_cholesky(c: &mut Criterion) {
    let mut group = c.benchmark_group("cholesky");
    for ord in SIZES {
        let matrix = real_positive_definite_matrix(ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("f64/{ord}x{ord}");
        group.bench_with_input(BenchmarkId::new("decompose", &label), &label, |bench, _| {
            bench.iter(|| {
                let decomposition = matrix
                    .clone()
                    .cholesky()
                    .expect("Cholesky decomposition must succeed");
                black_box(decomposition);
            });
        });
    }
    group.finish();
}

fn bench_c64_cholesky(c: &mut Criterion) {
    let mut group = c.benchmark_group("cholesky");
    for ord in SIZES {
        let matrix = complex_positive_definite_matrix(ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("c64/{ord}x{ord}");
        group.bench_with_input(BenchmarkId::new("decompose", &label), &label, |bench, _| {
            bench.iter(|| {
                let decomposition = matrix
                    .clone()
                    .cholesky()
                    .expect("Cholesky decomposition must succeed");
                black_box(decomposition);
            });
        });
    }
    group.finish();
}

criterion_group!(
    name = cholesky_benches;
    config = Criterion::default().sample_size(10);
    targets = bench_f64_cholesky, bench_c64_cholesky,
);

criterion_main!(cholesky_benches);
