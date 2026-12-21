//! Benchmarks for `Matrix::<f64/Complex64>::upper_bidiagonal` and `lower_bidiagonal`, their raw
//! forms, and forming `U` and `V` from the raw form.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::bidiagonal::BiDiagonalRaw;

const SHAPES: [(usize, usize); 10] = [
    (32, 32),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 512),
    (128, 64),
    (64, 128),
    (256, 128),
    (128, 256),
    (512, 128),
];

fn f64_matrix(rows: usize, cols: usize) -> Matrix<f64> {
    Matrix::<f64>::rand(rows, cols)
}

fn c64_matrix(rows: usize, cols: usize) -> Matrix<Complex64> {
    let a = Matrix::<f64>::rand(rows, cols).into_complex();
    let b = Matrix::<f64>::rand(rows, cols).into_complex();
    a + b * Complex64::I
}

fn shape_label(rows: usize, cols: usize) -> String {
    let kind = if rows > cols {
        "tall"
    } else if rows == cols {
        "square"
    } else {
        "wide"
    };
    format!("{kind}/{rows}x{cols}")
}

/// Benchmarks `run` on a clone of a random matrix of each shape in [`SHAPES`].
fn bench_reduce<T: Clone, R>(
    c: &mut Criterion,
    group: &str,
    ty: &str,
    make: fn(usize, usize) -> Matrix<T>,
    run: fn(Matrix<T>) -> R,
) {
    let mut group = c.benchmark_group(group);
    for (rows, cols) in SHAPES {
        let a = make(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = shape_label(rows, cols);
        group.bench_with_input(BenchmarkId::new(ty, &label), &label, |bench, _| {
            bench.iter(|| black_box(run(a.clone())));
        });
    }
    group.finish();
}

/// Benchmarks `run` on the raw upper bidiagonal decomposition of a random matrix of each shape
/// in [`SHAPES`], computed once outside the timed loop.
fn bench_form<T, R>(
    c: &mut Criterion,
    group: &str,
    ty: &str,
    make: fn(usize, usize) -> Matrix<T>,
    raw: fn(Matrix<T>) -> BiDiagonalRaw<T>,
    run: fn(&BiDiagonalRaw<T>) -> R,
) where
    T: tensor_math::definitions::traits::Scalar,
{
    let mut group = c.benchmark_group(group);
    for (rows, cols) in SHAPES {
        let decomposition = raw(make(rows, cols));
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = shape_label(rows, cols);
        group.bench_with_input(BenchmarkId::new(ty, &label), &label, |bench, _| {
            bench.iter(|| black_box(run(&decomposition)));
        });
    }
    group.finish();
}

fn bench_f64_upper_bidiagonal(c: &mut Criterion) {
    bench_reduce(
        c,
        "upper_bidiagonal",
        "f64",
        f64_matrix,
        Matrix::upper_bidiagonal,
    );
}

fn bench_c64_upper_bidiagonal(c: &mut Criterion) {
    bench_reduce(
        c,
        "upper_bidiagonal",
        "c64",
        c64_matrix,
        Matrix::upper_bidiagonal,
    );
}

fn bench_f64_upper_bidiagonal_raw(c: &mut Criterion) {
    bench_reduce(
        c,
        "upper_bidiagonal_raw",
        "f64",
        f64_matrix,
        Matrix::upper_bidiagonal_raw,
    );
}

fn bench_c64_upper_bidiagonal_raw(c: &mut Criterion) {
    bench_reduce(
        c,
        "upper_bidiagonal_raw",
        "c64",
        c64_matrix,
        Matrix::upper_bidiagonal_raw,
    );
}

fn bench_f64_lower_bidiagonal(c: &mut Criterion) {
    bench_reduce(
        c,
        "lower_bidiagonal",
        "f64",
        f64_matrix,
        Matrix::lower_bidiagonal,
    );
}

fn bench_c64_lower_bidiagonal(c: &mut Criterion) {
    bench_reduce(
        c,
        "lower_bidiagonal",
        "c64",
        c64_matrix,
        Matrix::lower_bidiagonal,
    );
}

fn bench_f64_lower_bidiagonal_raw(c: &mut Criterion) {
    bench_reduce(
        c,
        "lower_bidiagonal_raw",
        "f64",
        f64_matrix,
        Matrix::lower_bidiagonal_raw,
    );
}

fn bench_c64_lower_bidiagonal_raw(c: &mut Criterion) {
    bench_reduce(
        c,
        "lower_bidiagonal_raw",
        "c64",
        c64_matrix,
        Matrix::lower_bidiagonal_raw,
    );
}

fn bench_f64_bidiagonal_form_u(c: &mut Criterion) {
    bench_form(
        c,
        "bidiagonal_form_u",
        "f64",
        f64_matrix,
        Matrix::upper_bidiagonal_raw,
        BiDiagonalRaw::form_u,
    );
}

fn bench_c64_bidiagonal_form_u(c: &mut Criterion) {
    bench_form(
        c,
        "bidiagonal_form_u",
        "c64",
        c64_matrix,
        Matrix::upper_bidiagonal_raw,
        BiDiagonalRaw::form_u,
    );
}

fn bench_f64_bidiagonal_form_v(c: &mut Criterion) {
    bench_form(
        c,
        "bidiagonal_form_v",
        "f64",
        f64_matrix,
        Matrix::upper_bidiagonal_raw,
        BiDiagonalRaw::form_v,
    );
}

fn bench_c64_bidiagonal_form_v(c: &mut Criterion) {
    bench_form(
        c,
        "bidiagonal_form_v",
        "c64",
        c64_matrix,
        Matrix::upper_bidiagonal_raw,
        BiDiagonalRaw::form_v,
    );
}

criterion_group!(
    name = bidiagonal_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_f64_upper_bidiagonal,
        bench_f64_upper_bidiagonal_raw,
        bench_c64_upper_bidiagonal,
        bench_c64_upper_bidiagonal_raw,
        bench_f64_lower_bidiagonal,
        bench_f64_lower_bidiagonal_raw,
        bench_c64_lower_bidiagonal,
        bench_c64_lower_bidiagonal_raw,
        bench_f64_bidiagonal_form_u,
        bench_c64_bidiagonal_form_u,
        bench_f64_bidiagonal_form_v,
        bench_c64_bidiagonal_form_v,
);

criterion_main!(bidiagonal_benches);
