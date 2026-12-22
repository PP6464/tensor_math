//! Benchmarks for the matrix-vector products `mat_vec_mul` (`A·x`) and `vec_mat_mul` (`xᵀ·A`)
//! on `Matrix<f64>` and on `MatrixSlice<f64>`, single-threaded (`st`) and multi-threaded (`mt`).
//!
//! The `matrix/*` and `slice/*` runs use the same full-size matrix, so they show the cost, if
//! any, of going through a slice view.

use std::hint::black_box;

use criterion::{criterion_group, criterion_main, Bencher, BenchmarkId, Criterion, Throughput};
use tensor_math::definitions::matrix::Matrix;

/// Square, tall and wide shapes, from cache-resident up to far larger than the last-level cache.
const SHAPES: [(usize, usize); 6] = [
    (64, 64),
    (256, 256),
    (1024, 1024),
    (4096, 4096),
    (4096, 256),
    (256, 4096),
];

fn vector(len: usize) -> Vec<f64> {
    (0..len).map(|i| (i % 17) as f64 * 0.25 - 2.0).collect()
}

/// Times `f` on `m`. The `Matrix` methods borrow, so no setup is needed.
fn time_matrix<R>(bench: &mut Bencher, m: &Matrix<f64>, f: impl Fn(&Matrix<f64>) -> R) {
    bench.iter(|| black_box(f(m)));
}

fn bench_mat_vec_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group("mat_vec_mul");
    for (rows, cols) in SHAPES {
        let m = Matrix::<f64>::rand(rows, cols);
        let x = vector(cols);
        // One multiply and one add per matrix element.
        group.throughput(Throughput::Elements((2 * rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_function(BenchmarkId::new("matrix/st", &label), |bench| {
            time_matrix(bench, &m, |m| m.mat_vec_mul(&x).unwrap())
        });
        group.bench_function(BenchmarkId::new("matrix/mt", &label), |bench| {
            time_matrix(bench, &m, |m| m.mat_vec_mul_mt(&x).unwrap())
        });
        let view = m.as_matrix_slice();
        group.bench_function(BenchmarkId::new("slice/st", &label), |bench| {
            bench.iter(|| black_box(view.mat_vec_mul(&x).unwrap()))
        });
        group.bench_function(BenchmarkId::new("slice/mt", &label), |bench| {
            bench.iter(|| black_box(view.mat_vec_mul_mt(&x).unwrap()))
        });
    }
    group.finish();
}

fn bench_vec_mat_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group("vec_mat_mul");
    for (rows, cols) in SHAPES {
        let m = Matrix::<f64>::rand(rows, cols);
        let x = vector(rows);
        group.throughput(Throughput::Elements((2 * rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_function(BenchmarkId::new("matrix/st", &label), |bench| {
            time_matrix(bench, &m, |m| m.vec_mat_mul(&x).unwrap())
        });
        group.bench_function(BenchmarkId::new("matrix/mt", &label), |bench| {
            time_matrix(bench, &m, |m| m.vec_mat_mul_mt(&x).unwrap())
        });
        let view = m.as_matrix_slice();
        group.bench_function(BenchmarkId::new("slice/st", &label), |bench| {
            bench.iter(|| black_box(view.vec_mat_mul(&x).unwrap()))
        });
        group.bench_function(BenchmarkId::new("slice/mt", &label), |bench| {
            bench.iter(|| black_box(view.vec_mat_mul_mt(&x).unwrap()))
        });
    }
    group.finish();
}

criterion_group!(
    name = mat_vec_mul_benches;
    config = Criterion::default().sample_size(10);
    targets = bench_mat_vec_mul, bench_vec_mat_mul,
);

criterion_main!(mat_vec_mul_benches);
