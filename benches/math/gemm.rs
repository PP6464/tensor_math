//! Benchmarks for the BLAS-style update `C ← alpha·(A·B) + beta·C` (`gemm`) on `Matrix<f64>`
//! and on a `MatrixSliceMut<f64>` target, single-threaded (`st`) and multi-threaded (`mt`).
//!
//! The shapes match the `mat_mul` benchmarks in `contract_mul.rs`, so the two can be compared
//! directly. `A` and `B` are borrowed, so no run includes a clone.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use tensor_math::definitions::matrix::Matrix;

/// Rows of `A`, inner dimension, columns of `B`.
const SHAPES: [(usize, usize, usize); 5] = [
    (32, 32, 32),
    (64, 64, 64),
    (128, 128, 128),
    (256, 256, 256),
    (256, 64, 512),
];

/// Extra rows and columns around the slice target, so that its rows are not contiguous.
const MARGIN: usize = 16;

fn bench_gemm(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm");
    for (rows, inner, cols) in SHAPES {
        let a = Matrix::<f64>::rand(rows, inner);
        let b = Matrix::<f64>::rand(inner, cols);
        // One multiply and one add per term of each dot product.
        group.throughput(Throughput::Elements((2 * rows * inner * cols) as u64));
        let label = format!("{rows}x{inner}x{cols}");

        // `beta = 1` accumulates into the target, so its old values are read on every run.
        let mut target = Matrix::<f64>::zeros(rows, cols);
        group.bench_function(BenchmarkId::new("f64/matrix/st", &label), |bench| {
            bench.iter(|| target.gemm(1.0, &a, &b, 1.0).unwrap())
        });
        group.bench_function(BenchmarkId::new("f64/matrix/mt", &label), |bench| {
            bench.iter(|| target.gemm_mt(1.0, &a, &b, 1.0).unwrap())
        });
        // `beta = 0` overwrites the target without reading it.
        group.bench_function(BenchmarkId::new("f64/matrix/st_beta0", &label), |bench| {
            bench.iter(|| target.gemm(1.0, &a, &b, 0.0).unwrap())
        });
        group.bench_function(BenchmarkId::new("f64/matrix/mt_beta0", &label), |bench| {
            bench.iter(|| target.gemm_mt(1.0, &a, &b, 0.0).unwrap())
        });
        black_box(&target);

        let mut backing = Matrix::<f64>::zeros(rows + MARGIN, cols + MARGIN);
        group.bench_function(BenchmarkId::new("f64/slice/st", &label), |bench| {
            bench.iter(|| {
                let mut slice = backing
                    .slice_mut(MARGIN / 2..MARGIN / 2 + rows, MARGIN / 2..MARGIN / 2 + cols)
                    .unwrap();
                slice.gemm(1.0, &a, &b, 1.0).unwrap();
            })
        });
        group.bench_function(BenchmarkId::new("f64/slice/mt", &label), |bench| {
            bench.iter(|| {
                let mut slice = backing
                    .slice_mut(MARGIN / 2..MARGIN / 2 + rows, MARGIN / 2..MARGIN / 2 + cols)
                    .unwrap();
                slice.gemm_mt(1.0, &a, &b, 1.0).unwrap();
            })
        });
        black_box(&backing);
    }
    group.finish();
}

criterion_group!(
    name = gemm_benches;
    config = Criterion::default().sample_size(10);
    targets = bench_gemm,
);

criterion_main!(gemm_benches);
