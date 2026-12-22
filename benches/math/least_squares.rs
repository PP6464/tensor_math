//! Benchmarks for `Matrix::<f64/Complex64>::least_square_solution`.
//!
//! The shapes match `benches/math/svd.rs` and `benches/math/pinv.rs`, so the cost beyond the SVD
//! can be read off against `svd_full`. `least_squares/rhs` compares solving in factored form with
//! forming `A⁺` by `pinv` and multiplying it by `B`, as the number of right-hand sides grows.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;

const SQUARE_SIZES: [usize; 5] = [16, 32, 64, 128, 256];
/// (rows, cols) pairs covering tall (overdetermined) and wide (underdetermined) systems.
const RECT_SIZES: [(usize, usize); 4] = [(128, 32), (32, 128), (256, 64), (64, 256)];
/// (size, rank) pairs for square matrices of low rank.
const LOW_RANK: [(usize, usize); 3] = [(64, 8), (128, 16), (256, 32)];
/// Numbers of right-hand sides, for a fixed tall matrix.
const RHS_COUNTS: [usize; 4] = [1, 8, 64, 256];
const RHS_SHAPE: (usize, usize) = (256, 64);

fn random_c64(rows: usize, cols: usize) -> Matrix<Complex64> {
    let a = Matrix::<f64>::rand(rows, cols).into_complex();
    let b = Matrix::<f64>::rand(rows, cols).into_complex();
    a + b * Complex64::I
}

fn bench_least_squares_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_squares/square");
    for ord in SQUARE_SIZES {
        let a = Matrix::<f64>::rand(ord, ord);
        let b = Matrix::<f64>::rand(ord, 1);
        let za = random_c64(ord, ord);
        let zb = random_c64(ord, 1);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                black_box(
                    a.clone()
                        .least_square_solution(b.clone())
                        .expect("least squares must succeed"),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                black_box(
                    za.clone()
                        .least_square_solution(zb.clone())
                        .expect("least squares must succeed"),
                )
            });
        });
    }
    group.finish();
}

fn bench_least_squares_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_squares/rect");
    for (rows, cols) in RECT_SIZES {
        let a = Matrix::<f64>::rand(rows, cols);
        let b = Matrix::<f64>::rand(rows, 1);
        let za = random_c64(rows, cols);
        let zb = random_c64(rows, 1);
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                black_box(
                    a.clone()
                        .least_square_solution(b.clone())
                        .expect("least squares must succeed"),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                black_box(
                    za.clone()
                        .least_square_solution(zb.clone())
                        .expect("least squares must succeed"),
                )
            });
        });
    }
    group.finish();
}

/// Square matrices of rank `r`, as the product of an n x r and an r x n random matrix: only `r`
/// singular values are divided by, so the products after the SVD are r x n by n x 1 and
/// n x r by r x 1.
fn bench_least_squares_low_rank(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_squares/low_rank");
    for (ord, rank) in LOW_RANK {
        let a = Matrix::<f64>::rand(ord, rank)
            .mat_mul(Matrix::<f64>::rand(rank, ord))
            .expect("shapes are compatible");
        let b = Matrix::<f64>::rand(ord, 1);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}_rank{rank}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                black_box(
                    a.clone()
                        .least_square_solution(b.clone())
                        .expect("least squares must succeed"),
                )
            });
        });
    }
    group.finish();
}

/// A fixed tall matrix with a growing number of right-hand sides `k`, solved in factored form
/// (`least_square_solution`) and by forming `A⁺` and multiplying (`pinv_mat_mul`). Both pay for
/// one SVD; after it the factored form costs O((m + n) r k) and the other O(m n r + m n k).
fn bench_least_squares_rhs(c: &mut Criterion) {
    let mut group = c.benchmark_group("least_squares/rhs");
    let (rows, cols) = RHS_SHAPE;
    let a = Matrix::<f64>::rand(rows, cols);
    for k in RHS_COUNTS {
        let b = Matrix::<f64>::rand(rows, k);
        group.throughput(Throughput::Elements((rows * k) as u64));
        let label = format!("{rows}x{cols}_k{k}");

        group.bench_with_input(
            BenchmarkId::new("least_square_solution", &label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        a.clone()
                            .least_square_solution(b.clone())
                            .expect("least squares must succeed"),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("pinv_mat_mul", &label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        a.clone()
                            .pinv()
                            .expect("pinv must succeed")
                            .mat_mul_mt(b.clone())
                            .expect("shapes are compatible"),
                    )
                });
            },
        );
    }
    group.finish();
}

criterion_group!(
    name = least_squares_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_least_squares_square,
        bench_least_squares_rect,
        bench_least_squares_low_rank,
        bench_least_squares_rhs,
);

criterion_main!(least_squares_benches);
