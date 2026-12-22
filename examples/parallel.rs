//! Multi-threading with rayon.
//!
//! Most expensive operations come in two forms: a single-threaded one and
//! an `_mt` one that splits the work across rayon's thread pool (e.g.
//! `mat_mul` / `mat_mul_mt`, `sum` / `sum_mt`, `conv` / `conv_mt`).
//! Element-wise closures have `par_` versions (`par_map`, `par_clip`, ...).
//!
//! The thread count defaults to the number of CPU cores. Change it with the
//! `RAYON_NUM_THREADS` environment variable, or run code inside a custom
//! rayon pool as shown below.
//!
//! Timings are only meaningful in release mode:
//!     cargo run --release --example parallel

use std::error::Error;
use std::hint::black_box;
use std::time::{Duration, Instant};

use tensor_math::definitions::matrix::Matrix;

/// Runs `f` a few times and returns the fastest time.
fn time<T>(mut f: impl FnMut() -> T) -> Duration {
    (0..3)
        .map(|_| {
            let start = Instant::now();
            black_box(f());
            start.elapsed()
        })
        .min()
        .expect("ran at least once")
}

fn main() -> Result<(), Box<dyn Error>> {
    if cfg!(debug_assertions) {
        println!("note: this is a debug build; use --release for realistic timings\n");
    }
    println!(
        "rayon is using {} threads by default\n",
        rayon::current_num_threads()
    );

    let n = 512;
    let a = Matrix::<f64>::rand(n, n);
    let b = Matrix::<f64>::rand(n, n);

    // ---------------------------------------------------------------
    // Same answer, different speed
    // ---------------------------------------------------------------
    let single = a.mat_mul(&b)?;
    let multi = a.mat_mul_mt(&b)?;
    let max_diff = (&single - &multi)
        .elements()
        .iter()
        .map(|d| d.abs())
        .fold(0.0, f64::max);
    println!("mat_mul vs mat_mul_mt on {n} x {n}: max difference {max_diff:.1e}");

    let t1 = time(|| a.mat_mul(&b));
    let tn = time(|| a.mat_mul_mt(&b));
    println!("  mat_mul    {t1:>10.2?}");
    println!(
        "  mat_mul_mt {tn:>10.2?}  ({:.1}x faster)\n",
        t1.as_secs_f64() / tn.as_secs_f64()
    );

    // Element-wise work: a closure applied to 4 million elements.
    let big = Matrix::<f64>::rand(2000, 2000);
    let heavy = |x: f64| (x * 10.0).sin().exp().sqrt();
    let t1 = time(|| big.map_refs(|&x| heavy(x)));
    let tn = time(|| big.par_map_refs(|&x| heavy(x)));
    println!("map_refs vs par_map_refs on 2000 x 2000:");
    println!("  map_refs     {t1:>10.2?}");
    println!(
        "  par_map_refs {tn:>10.2?}  ({:.1}x faster)\n",
        t1.as_secs_f64() / tn.as_secs_f64()
    );

    // Reductions too. Floating-point addition is not associative, so the
    // parallel sum can differ from the serial one in the last few bits.
    println!("sum = {:.6}, sum_mt = {:.6}\n", big.sum(), big.sum_mt());

    // ---------------------------------------------------------------
    // Limiting the number of threads
    // ---------------------------------------------------------------
    // `_mt` methods run on whichever rayon pool is current, so wrapping a
    // call in `pool.install` caps its threads, e.g. to leave cores free for
    // other work.
    println!("mat_mul_mt with a capped thread pool:");
    let max_threads = rayon::current_num_threads();
    let mut threads = 1;
    while threads <= max_threads {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()?;
        let t = pool.install(|| time(|| a.mat_mul_mt(&b)));
        println!("  {threads:>3} thread(s): {t:>10.2?}");
        threads *= 2;
    }

    // ---------------------------------------------------------------
    // When not to parallelise
    // ---------------------------------------------------------------
    // Splitting work has a fixed cost, so for small inputs the
    // single-threaded version is usually faster.
    let small_a = Matrix::<f64>::rand(8, 8);
    let small_b = Matrix::<f64>::rand(8, 8);
    let t1 = time(|| small_a.mat_mul(&small_b));
    let tn = time(|| small_a.mat_mul_mt(&small_b));
    println!("\n8 x 8 mat_mul: single {t1:.2?} vs multi {tn:.2?}");

    Ok(())
}
