use criterion::{criterion_group, criterion_main, Criterion};
use num::complex::Complex64;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::math::gram_schmidt::{gram_schmidt_c64, gram_schmidt_f64};

fn bench_f64_gram_schmidt(c: &mut Criterion) {
    let mut group = c.benchmark_group("gram_schmidt/f64");

    for ord in [25, 32, 50, 64, 100, 128] {
        let mat = Matrix::<f64>::rand(ord, ord);
        group.throughput(criterion::Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");
        group.bench_with_input(
            criterion::BenchmarkId::new("gram_schmidt", &label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    let r = gram_schmidt_f64(mat.clone()).expect("gram_schmidt must succeed");
                    std::hint::black_box(r);
                });
            },
        );
    }
}

fn bench_c64_gram_schmidt(c: &mut Criterion) {
    let mut group = c.benchmark_group("gram_schmidt/c64");

    for ord in [25, 32, 50, 64, 100, 128] {
        let re = Matrix::<f64>::rand(ord, ord);
        let im = Matrix::<f64>::rand(ord, ord);
        let mat = Matrix::<Complex64>::new(
            ord,
            ord,
            re.into_iter()
                .zip(im.into_iter())
                .map(|(r, i)| Complex64::new(r, i))
                .collect(),
        )
        .unwrap();
        group.throughput(criterion::Throughput::Elements((ord * ord) as u64));
        let label = format!("{ord}x{ord}");
        group.bench_with_input(
            criterion::BenchmarkId::new("gram_schmidt", &label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    let r = gram_schmidt_c64(mat.clone()).expect("gram_schmidt must succeed");
                    std::hint::black_box(r);
                });
            },
        );
    }
}

criterion_group!(
    name = gram_schmidt_benches;
    config = Criterion::default().sample_size(10);
    targets =
        bench_f64_gram_schmidt,
        bench_c64_gram_schmidt,
);

criterion_main!(gram_schmidt_benches);
