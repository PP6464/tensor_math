//! Benchmarks for `Matrix::<f64/Complex64>::svd_full`, `svd_thin`, `singular_values` and
//! `svd_form_s`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::svd::svd_form_s;

const SQUARE_SIZES: [usize; 5] = [16, 32, 64, 128, 256];
/// (rows, cols) pairs covering tall and wide matrices.
const RECT_SIZES: [(usize, usize); 4] = [(128, 32), (32, 128), (256, 64), (64, 256)];
/// Strongly rectangular (rows, cols) pairs, where the thin SVD skips most of the work of forming
/// the larger factor.
const VERY_RECT_SIZES: [(usize, usize); 3] = [(512, 32), (32, 512), (1024, 64)];

fn random_c64(rows: usize, cols: usize) -> Matrix<Complex64> {
    let a = Matrix::<f64>::rand(rows, cols).into_complex();
    let b = Matrix::<f64>::rand(rows, cols).into_complex();
    a + b * Complex64::I
}

fn bench_f64_svd_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_full/square");
    for ord in SQUARE_SIZES {
        let a = Matrix::<f64>::rand(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));

        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().svd_full().expect("SVD must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_svd_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_full/square");
    for ord in SQUARE_SIZES {
        let a = random_c64(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));

        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().svd_full().expect("SVD must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_f64_svd_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_full/rect");
    for (rows, cols) in RECT_SIZES.into_iter().chain(VERY_RECT_SIZES) {
        let a = Matrix::<f64>::rand(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().svd_full().expect("SVD must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_svd_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_full/rect");
    for (rows, cols) in RECT_SIZES.into_iter().chain(VERY_RECT_SIZES) {
        let a = random_c64(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().svd_full().expect("SVD must succeed");
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_svd_thin_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_thin/rect");
    for (rows, cols) in RECT_SIZES.into_iter().chain(VERY_RECT_SIZES) {
        let a = Matrix::<f64>::rand(rows, cols);
        let z = random_c64(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().svd_thin().expect("SVD must succeed")));
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| black_box(z.clone().svd_thin().expect("SVD must succeed")));
        });
    }
    group.finish();
}

fn bench_svd_thin_square(c: &mut Criterion) {
    // For a square matrix the thin SVD is the full one: this checks it costs the same.
    let mut group = c.benchmark_group("svd_thin/square");
    for ord in SQUARE_SIZES {
        let a = Matrix::<f64>::rand(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().svd_thin().expect("SVD must succeed")));
        });
    }
    group.finish();
}

fn bench_svd_form_s(c: &mut Criterion) {
    let mut group = c.benchmark_group("svd_form_s");
    for ord in SQUARE_SIZES {
        let singular_values: Vec<f64> = (0..ord).rev().map(|i| i as f64 + 1.0).collect();
        group.throughput(Throughput::Elements((ord * ord) as u64));

        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = svd_form_s(black_box(&singular_values), ord, ord);
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_singular_values_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("singular_values/square");
    for ord in SQUARE_SIZES {
        let a = Matrix::<f64>::rand(ord, ord);
        let z = random_c64(ord, ord);
        group.throughput(Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().singular_values().expect("SVD must succeed")));
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| black_box(z.clone().singular_values().expect("SVD must succeed")));
        });
    }
    group.finish();
}

fn bench_singular_values_rect(c: &mut Criterion) {
    let mut group = c.benchmark_group("singular_values/rect");
    for (rows, cols) in RECT_SIZES {
        let a = Matrix::<f64>::rand(rows, cols);
        let z = random_c64(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));
        let label = format!("{rows}x{cols}");

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| black_box(a.clone().singular_values().expect("SVD must succeed")));
        });
        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| black_box(z.clone().singular_values().expect("SVD must succeed")));
        });
    }
    group.finish();
}

criterion_group!(
    name = svd_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_f64_svd_square,
        bench_c64_svd_square,
        bench_f64_svd_rect,
        bench_c64_svd_rect,
        bench_svd_thin_square,
        bench_svd_thin_rect,
        bench_singular_values_square,
        bench_singular_values_rect,
        bench_svd_form_s,
);

criterion_main!(svd_benches);
