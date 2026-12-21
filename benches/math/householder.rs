//! Benchmarks for `Matrix::<f64>::householder` and `Matrix::<Complex64>::householder`.

use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use num::complex::Complex64;
use std::hint::black_box;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::householder::QrRaw;

fn bench_f64_householder(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().householder();
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_householder(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols).into_complex();
        let b = Matrix::<f64>::rand(rows, cols).into_complex();
        let c = a + b * Complex64::I;
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = c.clone().householder();
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_f64_householder_r(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder_r");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols);
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = a.clone().householder_r();
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_householder_r(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder_r");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols).into_complex();
        let b = Matrix::<f64>::rand(rows, cols).into_complex();
        let c = a + b * Complex64::I;
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = c.clone().householder_r();
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_f64_householder_accumulate_q(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder_accumulate_q");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols);
        let QrRaw { reflectors, .. } = a.householder_r();
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("f64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = reflectors.accumulate_q();
                black_box(r);
            });
        });
    }
    group.finish();
}

fn bench_c64_householder_accumulate_q(c: &mut Criterion) {
    let mut group = c.benchmark_group("householder_accumulate_q");
    for (rows, cols) in [
        (32, 16),
        (32, 32),
        (32, 64),
        (64, 32),
        (64, 64),
        (64, 128),
        (128, 64),
        (128, 128),
        (128, 256),
    ] {
        let a = Matrix::<f64>::rand(rows, cols).into_complex();
        let b = Matrix::<f64>::rand(rows, cols).into_complex();
        let c = a + b * Complex64::I;
        let QrRaw { reflectors, .. } = c.householder_r();
        group.throughput(Throughput::Elements((rows * cols) as u64));

        let label = format!(
            "{:?}/{rows}x{cols}",
            if rows > cols {
                "tall"
            } else if rows == cols {
                "square"
            } else {
                "wide"
            }
        );

        group.bench_with_input(BenchmarkId::new("c64", &label), &label, |bench, _| {
            bench.iter(|| {
                let r = reflectors.accumulate_q();
                black_box(r);
            });
        });
    }
    group.finish();
}

criterion_group!(
    name = householder_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_f64_householder,
        bench_f64_householder_r,
        bench_f64_householder_accumulate_q,
        bench_c64_householder,
        bench_c64_householder_r,
        bench_c64_householder_accumulate_q,
);

criterion_main!(householder_benches);
