//! Benchmarks for `Matrix<f64>::lu_decomp` and `Matrix<Complex64>::lu_decomp`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;

fn bench_f64_lu_decomp(c: &mut Criterion) {
    let mut group = c.benchmark_group("lu_decomp");
    for &(rows, cols) in &[(32, 32), (128, 128), (512, 512), (1024, 1024), (2048, 2048)] {
        let a = Matrix::<f64>::rand(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!("{rows}x{cols}");
        let name = "f64".to_string();

        group.bench_with_input(BenchmarkId::new(name, &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a
                    .clone()
                    .lu_decomp()
                    .expect("LU decomposition must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_lu_decomp(c: &mut Criterion) {
    let mut group = c.benchmark_group("lu_decomp");
    for &(rows, cols) in &[(32, 32), (128, 128), (512, 512), (1024, 1024), (2048, 2048)] {
        let a = Matrix::<f64>::rand(rows, cols);
        let b = Matrix::<f64>::rand(rows, cols);
        let c = a.into_complex() + b.into_complex().par_map(|v| v * Complex64::I);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!("{rows}x{cols}");
        let name = "c64".to_string();

        group.bench_with_input(BenchmarkId::new(name, &label), &label, |bench, _| {
            bench.iter(|| {
                let r = c
                    .clone()
                    .lu_decomp()
                    .expect("LU decomposition must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

criterion_group!(
    name = lu_decomp_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_f64_lu_decomp,
        bench_c64_lu_decomp,
);

criterion_main!(lu_decomp_benches);
