//! Benchmarks for `Matrix::schur_decompose`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;

fn bench_f64_schur_decompose(c: &mut Criterion) {
    let mut group = c.benchmark_group("schur");
    for ord in [10, 20, 40, 80] {
        let matrix = Matrix::<f64>::rand(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("f64/{ord}x{ord}");
        group.bench_with_input(BenchmarkId::new("decompose", &label), &label, |bench, _| {
            bench.iter(|| {
                let decomposition = matrix
                    .clone()
                    .into_complex()
                    .schur_decompose()
                    .expect("Schur decomposition must succeed");
                black_box(decomposition);
            });
        });
    }
    group.finish();
}

fn bench_complex_schur_decompose(c: &mut Criterion) {
    let mut group = c.benchmark_group("schur");
    for ord in [10, 20, 40, 80] {
        let real = Matrix::<f64>::rand(ord, ord).into_complex();
        let imaginary = Matrix::<f64>::rand(ord, ord).into_complex();
        let matrix = real + imaginary * Complex64::I;
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("c64/{ord}x{ord}");
        group.bench_with_input(BenchmarkId::new("decompose", &label), &label, |bench, _| {
            bench.iter(|| {
                let decomposition = matrix
                    .clone()
                    .schur_decompose()
                    .expect("Schur decomposition must succeed");
                black_box(decomposition);
            });
        });
    }
    group.finish();
}

criterion_group!(
    name = schur_benches;
    config = Criterion::default().sample_size(10);
    targets = bench_f64_schur_decompose, bench_complex_schur_decompose,
);

criterion_main!(schur_benches);
