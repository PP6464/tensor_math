//! Benchmarks for `Matrix::<f64/Complex64>::pinv`.
//!
//! The sizes match `benches/math/svd.rs`, so the cost of `pinv` beyond the SVD can be read off
//! against `svd_full`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;

const SQUARE_SIZES: [usize; 5] = [16, 32, 64, 128, 256];
/// (rows, cols) pairs covering tall and wide matrices.
const RECT_SIZES: [(usize, usize); 4] = [(128, 32), (32, 128), (256, 64), (64, 256)];
/// (size, rank) pairs for square matrices of low rank.
const LOW_RANK: [(usize, usize); 3] = [(64, 8), (128, 16), (256, 32)];

fn random_c64(rows: usize, cols: usize) -> Matrix<Complex64> {
    let a = Matrix::<f64>::rand(rows, cols).into_complex();
    let b = Matrix::<f64>::rand(rows, cols).into_complex();
    a + b * Complex64::I
}

fn bench_pinv_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("pinv/square");
    for ord in SQUARE_SIZES {
        let a = Matrix::<f64>::rand(ord, ord);
        let z = random_c64(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().pinv().expect("pinv must succeed")));
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| black_box(z.clone().pinv().expect("pinv must succeed")));
        });
    }
    group.finish();
}

fn bench_pinv_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("pinv/rect");
    for (rows, cols) in RECT_SIZES {
        let a = Matrix::<f64>::rand(rows, cols);
        let z = random_c64(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().pinv().expect("pinv must succeed")));
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| black_box(z.clone().pinv().expect("pinv must succeed")));
        });
    }
    group.finish();
}

/// Square matrices of rank `r`, as the product of an n x r and an r x n random matrix: only `r`
/// singular values are inverted, so the final product is n x r times r x n.
fn bench_pinv_low_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("pinv/low_rank");
    for (ord, rank) in LOW_RANK {
        let a = Matrix::<f64>::rand(ord, rank)
            .mat_mul(&Matrix::<f64>::rand(rank, ord))
            .expect("shapes are compatible");
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}_rank{rank}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().pinv().expect("pinv must succeed")));
        });
    }
    group.finish();
}

criterion_group!(
    name = pinv_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_pinv_square,
        bench_pinv_rect,
        bench_pinv_low_rank,
);

criterion_main!(pinv_benches);
