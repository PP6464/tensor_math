use crate::definitions::traits::{RealField, Scalar};
use num::{One, Zero};
use rayon::iter::IndexedParallelIterator;
use rayon::iter::ParallelIterator;
use rayon::prelude::ParallelSliceMut;
use rayon::slice::ParallelSlice;
use std::ops::{AddAssign, Mul};

/// How the existing entries of an output are scaled by `beta` in a BLAS-style update
/// `out ← (update) + beta·out`.
///
/// Sorting `beta` once, before the loop, lets the common cases skip the multiplication. As in
/// BLAS, `beta = 0` overwrites the output without reading it, so a NaN or infinity already in the
/// output does not carry over.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Beta {
    /// `beta = 0`: the output is overwritten.
    Zero,
    /// `beta = 1`: the update is added to the output.
    One,
    /// Any other `beta`: the output is scaled by `beta` and then the update is added.
    Other,
}

impl Beta {
    pub(crate) fn of<T: Zero + One + PartialEq>(beta: &T) -> Self {
        if beta.is_zero() {
            Beta::Zero
        } else if beta.is_one() {
            Beta::One
        } else {
            Beta::Other
        }
    }

    /// Sets `out` to `update + beta·out`, where `self == Beta::of(beta)`.
    #[inline(always)]
    pub(crate) fn update<T: Mul<Output = T> + AddAssign + Clone>(
        self,
        out: &mut T,
        beta: &T,
        update: T,
    ) {
        match self {
            Beta::Zero => *out = update,
            Beta::One => *out += update,
            Beta::Other => {
                *out = beta.clone() * out.clone();
                *out += update;
            }
        }
    }

    /// Sets each `out[j]` to `updates[j] + beta·out[j]`, where `self == Beta::of(beta)`.
    ///
    /// The match is outside the loop, so each case is a plain loop that the compiler can
    /// vectorise.
    #[inline(always)]
    pub(crate) fn update_row<T: Mul<Output = T> + AddAssign + Clone>(
        self,
        out: &mut [T],
        beta: &T,
        updates: impl Iterator<Item = T>,
    ) {
        match self {
            Beta::Zero => out
                .iter_mut()
                .zip(updates)
                .for_each(|(out, update)| *out = update),
            Beta::One => out
                .iter_mut()
                .zip(updates)
                .for_each(|(out, update)| *out += update),
            Beta::Other => out.iter_mut().zip(updates).for_each(|(out, update)| {
                *out = beta.clone() * out.clone();
                *out += update;
            }),
        }
    }

    /// Sets `out` to `beta·out`, where `self == Beta::of(beta)`. This is the whole update when
    /// `alpha = 0`.
    #[inline(always)]
    pub(crate) fn scale<T: Mul<Output = T> + Zero + Clone>(self, out: &mut T, beta: &T) {
        match self {
            Beta::Zero => *out = T::zero(),
            Beta::One => {}
            Beta::Other => *out = beta.clone() * out.clone(),
        }
    }
}

pub(crate) const PARALLEL_THRESHOLD: usize = 4096;
const DOT_PRODUCT_PAR_CHUNK_SIZE: usize = 4096;
const DOT_PRODUCT_UNROLL_FACTOR: usize = 4;

/// This computes the dot product of two vectors of any type `T` that implements `Add` and `Mul`
pub(crate) fn dot_vectors<T: AddAssign + Mul<Output = T> + Zero + Clone>(
    vec1: &[T],
    vec2: &[T],
) -> T {
    debug_assert_eq!(vec1.len(), vec2.len(), "dot_vectors: length mismatch");

    // Use accumulators so that the compiler can optimise this when possible
    let mut acc: [T; DOT_PRODUCT_UNROLL_FACTOR] = std::array::from_fn(|_| T::zero());

    let chunks = vec1.len() / DOT_PRODUCT_UNROLL_FACTOR;

    for i in 0..chunks {
        let base = i * DOT_PRODUCT_UNROLL_FACTOR;
        for (offset, accumulator) in acc.iter_mut().enumerate() {
            *accumulator += vec1[base + offset].clone() * vec2[base + offset].clone();
        }
    }

    let mut total = acc[0].clone();
    for accumulator in &acc[1..] {
        total += accumulator.clone();
    }
    for i in (chunks * DOT_PRODUCT_UNROLL_FACTOR)..vec1.len() {
        total += vec1[i].clone() * vec2[i].clone();
    }
    total
}

/// This computes the dot product of two vectors using many threads.
pub(crate) fn dot_vectors_mt<T: AddAssign + Mul<Output = T> + Zero + Clone + Send + Sync>(
    vec1: &[T],
    vec2: &[T],
) -> T {
    debug_assert_eq!(vec1.len(), vec2.len(), "dot_vectors_mt: length mismatch");

    vec1.par_chunks(DOT_PRODUCT_PAR_CHUNK_SIZE)
        .zip(vec2.par_chunks(DOT_PRODUCT_PAR_CHUNK_SIZE))
        .map(|(chunk1, chunk2)| dot_vectors(chunk1, chunk2))
        .reduce(|| T::zero(), |a, b| a + b)
}

/// The `k` with `x = 2^k` for `x` a positive power of 2, or more generally the exponent of the
/// most significant bit of a positive `x`.
fn exponent<R: RealField>(x: R) -> i32 {
    let (mantissa, exponent, _) = x.integer_decode();
    i32::from(exponent) + 63 - mantissa.leading_zeros() as i32
}

/// A sum of squares that never overflows or underflows unless the final result does, computed
/// with Blue's algorithm as in LAPACK's `nrm2` (Anderson, "Algorithm 978: Safe Scaling in the
/// Level 1 BLAS", 2017).
///
/// Squaring doubles a number's exponent, so `sqrt(sum |x|^2)` overflows for `|x|` above about
/// `sqrt(max)` and loses precision for `|x|` below about `sqrt(min_positive)`, even though the
/// norm itself is representable. Values are instead sorted into three bins: mid-sized values are
/// squared and added directly, while tiny and huge values are first scaled by powers of 2 (which
/// is exact) into a range where squaring is safe. The bins are combined at the end. Complex values
/// are treated as their real and imaginary parts, so `|x|^2` is never formed unscaled.
///
/// Accumulators can be merged, so this also works for parallel sums.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SumOfSquares<R> {
    /// Values below this are scaled up by `scale_small` before squaring.
    threshold_small: R,
    /// Values above this are scaled down by `scale_big` before squaring.
    threshold_big: R,
    scale_small: R,
    scale_big: R,
    small: R,
    medium: R,
    big: R,
}

impl<R: RealField> SumOfSquares<R> {
    /// An empty sum.
    pub(crate) fn new() -> Self {
        // The constants of LAPACK's `la_constants`, in terms of the type's precision `t` and
        // exponent range `[e_min, e_max]` (Fortran's `digits`, `minexponent` and `maxexponent`).
        // `epsilon = 2^(1 - t)`, `min_positive = 2^(e_min - 1)`, and
        // `max_value = (1 - 2^-t) 2^e_max`, whose mantissa has `t` bits.
        let t = 1 - exponent(R::epsilon());
        let e_min = exponent(R::min_positive_value()) + 1;
        let e_max = exponent(R::max_value()) + 1;
        let ceil_half = |n: i32| -(-n).div_euclid(2);
        let floor_half = |n: i32| n.div_euclid(2);
        let two = R::one() + R::one();

        SumOfSquares {
            threshold_small: two.powi(ceil_half(e_min - 1)),
            threshold_big: two.powi(floor_half(e_max - t + 1)),
            scale_small: two.powi(-floor_half(e_min - t)),
            scale_big: two.powi(-ceil_half(e_max + t - 1)),
            small: R::zero(),
            medium: R::zero(),
            big: R::zero(),
        }
    }

    /// Adds `x^2`.
    pub(crate) fn add_real(&mut self, x: R) {
        let x = x.abs();
        if x > self.threshold_big {
            self.big += (x * self.scale_big).powi(2);
        } else if x < self.threshold_small {
            self.small += (x * self.scale_small).powi(2);
        } else {
            // NaN also ends up here, as every comparison with it is false.
            self.medium += x * x;
        }
    }

    /// Adds `|x|^2`.
    pub(crate) fn add<T: Scalar<Real = R>>(&mut self, x: T) {
        self.add_real(x.re());
        if !T::IS_REAL {
            self.add_real(x.im());
        }
    }

    /// Combines two sums.
    pub(crate) fn merge(mut self, other: Self) -> Self {
        self.small += other.small;
        self.medium += other.medium;
        self.big += other.big;
        self
    }

    /// Returns `(scale, sum)` such that the sum of squares is `scale^2 * sum`.
    fn scaled(self) -> (R, R) {
        let medium_nonzero = self.medium > R::zero() || self.medium.is_nan();
        if self.big > R::zero() {
            // Small values are negligible next to big ones. Medium ones may not be, so they are
            // rescaled into the big bin.
            let mut big = self.big;
            if medium_nonzero {
                big += (self.medium * self.scale_big) * self.scale_big;
            }
            (R::one() / self.scale_big, big)
        } else if self.small > R::zero() {
            if medium_nonzero {
                // Combine as `y_max^2 (1 + (y_min / y_max)^2)`, which cannot overflow or
                // underflow harmfully.
                let medium = self.medium.sqrt();
                let small = self.small.sqrt() / self.scale_small;
                let (y_min, y_max) = if small > medium {
                    (medium, small)
                } else {
                    (small, medium)
                };
                (
                    R::one(),
                    y_max * y_max * (R::one() + (y_min / y_max).powi(2)),
                )
            } else {
                (R::one() / self.scale_small, self.small)
            }
        } else {
            (R::one(), self.medium)
        }
    }

    /// The square root of the sum of squares, i.e. the 2-norm of the values added.
    pub(crate) fn norm(self) -> R {
        let (scale, sum) = self.scaled();
        scale * sum.sqrt()
    }

    /// The sum of squares, i.e. the squared 2-norm of the values added. This only overflows or
    /// underflows if the result itself does.
    pub(crate) fn norm_sqr(self) -> R {
        let (scale, sum) = self.scaled();
        (sum * scale) * scale
    }
}

impl<R: RealField> Default for SumOfSquares<R> {
    fn default() -> Self {
        Self::new()
    }
}

/// Sums the squares of the magnitudes of the values without overflow or harmful underflow. See
/// [`SumOfSquares`].
pub(crate) fn sum_of_squares<T: Scalar>(
    values: impl IntoIterator<Item = T>,
) -> SumOfSquares<T::Real> {
    let mut sum = SumOfSquares::new();
    values.into_iter().for_each(|x| sum.add(x));
    sum
}

/// The 2-norm `sqrt(sum |x|^2)` of the values, computed without overflow or harmful underflow. See
/// [`SumOfSquares`].
pub(crate) fn norm2<T: Scalar>(values: impl IntoIterator<Item = T>) -> T::Real {
    sum_of_squares(values).norm()
}

/// [`sum_of_squares`] using many threads for long slices.
pub(crate) fn sum_of_squares_mt<T: Scalar>(values: &[T]) -> SumOfSquares<T::Real> {
    if values.len() < PARALLEL_THRESHOLD {
        return sum_of_squares(values.iter().copied());
    }
    let empty = SumOfSquares::new();
    values
        .par_chunks(PARALLEL_THRESHOLD)
        .map(|chunk| sum_of_squares(chunk.iter().copied()))
        .reduce(|| empty, SumOfSquares::merge)
}

/// Splits (mutable) work between parallel and sequential processing.
/// Change `PARALLEL_THRESHOLD` to adjust the threshold for parallel processing.
pub(crate) fn for_each_chunk_mut<T, F>(data: &mut [T], func: F, chunk_size: usize)
where
    T: Send + Sync,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    if chunk_size >= PARALLEL_THRESHOLD && data.len() >= PARALLEL_THRESHOLD {
        data.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(i, chunk)| func(i, chunk));
    } else if data.len() >= PARALLEL_THRESHOLD {
        data.chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(i, chunk)| func(i, chunk));
    } else {
        func(0, data);
    }
}

/// Like for_each_chunk_mut, but for two mutable slices of the same length.
/// The function `func` is called with the index of the chunk and two mutable slices of the same length.
pub(crate) fn for_each_chunk_mut_pair<T, F>(
    first: &mut [T],
    second: &mut [T],
    func: F,
    chunk_size: usize,
) where
    T: Send + Sync,
    F: Fn(usize, &mut [T], &mut [T]) + Send + Sync,
{
    assert_eq!(first.len(), second.len());
    if chunk_size >= PARALLEL_THRESHOLD && first.len() >= PARALLEL_THRESHOLD {
        first
            .par_chunks_mut(chunk_size)
            .zip(second.par_chunks_mut(chunk_size))
            .enumerate()
            .for_each(|(i, (first, second))| func(i, first, second));
    } else if first.len() >= PARALLEL_THRESHOLD {
        first
            .chunks_mut(chunk_size)
            .zip(second.chunks_mut(chunk_size))
            .enumerate()
            .for_each(|(i, (first, second))| func(i, first, second));
    } else {
        func(0, first, second);
    }
}

#[cfg(test)]
mod internal_functions_tests {
    use crate::utilities::internal_functions::PARALLEL_THRESHOLD;
    use num::complex::Complex64;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::utilities::internal_functions::{
        dot_vectors, dot_vectors_mt, for_each_chunk_mut, for_each_chunk_mut_pair,
    };

    #[test]
    fn dot_vectors_test() {
        let v1 = vec![1.0, 2.0, 3.0];
        let v2 = vec![4.0, 5.0, 6.0];
        let res = dot_vectors(&v1, &v2);
        assert!(res.approx_eq(&32.0, Tol::absolute(1e-10)));

        let v3 = vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)];
        let v4 = vec![Complex64::new(5.0, 6.0), Complex64::new(7.0, 8.0)];

        let res2 = dot_vectors(&v3, &v4);
        assert!(res2.re.approx_eq(&(-18.0), Tol::absolute(1e-10)));
        assert!(res2.im.approx_eq(&68.0, Tol::absolute(1e-10)));

        let (v5, v6): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        let res = dot_vectors(&v5, &v6);
        assert_eq!(res, 0);
    }

    #[test]
    fn dot_vectors_mt_test() {
        let v1 = vec![1.0, 2.0, 3.0];
        let v2 = vec![4.0, 5.0, 6.0];
        let res = dot_vectors_mt(&v1, &v2);
        assert!(res.approx_eq(&32.0, Tol::absolute(1e-10)));

        let v3 = vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)];
        let v4 = vec![Complex64::new(5.0, 6.0), Complex64::new(7.0, 8.0)];

        let res2 = dot_vectors_mt(&v3, &v4);
        assert!(res2.re.approx_eq(&(-18.0), Tol::absolute(1e-10)));
        assert!(res2.im.approx_eq(&68.0, Tol::absolute(1e-10)));

        let (v5, v6): (Vec<usize>, Vec<usize>) = (vec![], vec![]);
        let res = dot_vectors_mt(&v5, &v6);
        assert_eq!(res, 0);
    }

    #[test]
    fn large_dot_test() {
        let v1 = (0..10000).map(|i| i).collect::<Vec<_>>();
        let v2 = (0..10000).map(|i| i % 10).collect::<Vec<_>>();
        let res = dot_vectors(&v1, &v2);
        let res_mt = dot_vectors_mt(&v1, &v2);
        assert_eq!(res, 225060000);
        assert_eq!(res_mt, 225060000);
    }

    #[test]
    fn split_parallel_work_larger_chunk_size_than_threshold() {
        let f = |i: usize, chunk: &mut [i32]| {
            assert_eq!(chunk.len(), PARALLEL_THRESHOLD << 1);
            for x in chunk.iter_mut() {
                *x += i as i32;
            }
        };
        let mut data = vec![0; PARALLEL_THRESHOLD << 2];
        for_each_chunk_mut(&mut data, f, PARALLEL_THRESHOLD << 1);
        assert_eq!(
            data,
            (0..(PARALLEL_THRESHOLD << 2))
                .map(|i| (i / (PARALLEL_THRESHOLD << 1)) as i32)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn split_parallel_work_smaller_chunk_size_than_threshold() {
        let f = |i: usize, chunk: &mut [i32]| {
            assert_eq!(chunk.len(), PARALLEL_THRESHOLD >> 1);
            for x in chunk.iter_mut() {
                *x += i as i32;
            }
        };
        let mut data = vec![0; PARALLEL_THRESHOLD << 2];
        for_each_chunk_mut(&mut data, f, PARALLEL_THRESHOLD >> 1);
        assert_eq!(
            data,
            (0..(PARALLEL_THRESHOLD << 2))
                .map(|i| (i / (PARALLEL_THRESHOLD >> 1)) as i32)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn split_parallel_work_across_paired_chunks() {
        let mut first = vec![1; PARALLEL_THRESHOLD << 2];
        let mut second = vec![0; PARALLEL_THRESHOLD << 2];
        for_each_chunk_mut_pair(
            &mut first,
            &mut second,
            |i, first, second| {
                for (a, b) in first.iter().zip(second.iter_mut()) {
                    *b = *a + i as i32;
                }
            },
            PARALLEL_THRESHOLD,
        );
        assert_eq!(
            second,
            (0..(PARALLEL_THRESHOLD << 2))
                .map(|i| 1 + (i / PARALLEL_THRESHOLD) as i32)
                .collect::<Vec<_>>()
        );
    }
}

#[cfg(test)]
mod noncommutative_dot_tests {
    use super::{dot_vectors, dot_vectors_mt};
    use num::traits::Zero;
    use std::ops::{Add, AddAssign, Mul};

    /// A two-component value whose `Mul` implementation is non-commutative.
    ///
    /// `NC(a, b) * NC(c, d) = NC(a*c, b*c + d)`, so swapping operands changes
    /// the second component whenever `a != c`. `Add` is the standard component-wise
    /// sum, so it is commutative — that isolates the test to the multiplication step.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct NC(i32, i32);

    impl Mul for NC {
        type Output = NC;
        fn mul(self, rhs: Self) -> Self::Output {
            NC(self.0 * rhs.0, self.1 * rhs.0 + rhs.1)
        }
    }

    impl Add for NC {
        type Output = NC;
        fn add(self, rhs: Self) -> Self::Output {
            NC(self.0 + rhs.0, self.1 + rhs.1)
        }
    }

    impl AddAssign for NC {
        fn add_assign(&mut self, rhs: Self) {
            self.0 += rhs.0;
            self.1 += rhs.1;
        }
    }

    impl Zero for NC {
        fn zero() -> Self {
            NC(0, 0)
        }
        fn is_zero(&self) -> bool {
            *self == NC(0, 0)
        }
    }

    /// Tiny constructor that keeps the call sites compact.
    fn nc(v: i32) -> NC {
        NC(v, 1)
    }

    #[test]
    fn noncommutative_dot() {
        let v1 = vec![nc(1), nc(2)];
        let v2 = vec![nc(3), nc(4)];
        let res = dot_vectors(&v1, &v2);
        let res_swapped = dot_vectors(&v2, &v1);
        assert_eq!(res, NC(11, 9));
        assert_eq!(res_swapped, NC(11, 5));
    }

    #[test]
    fn noncommutative_dot_mt() {
        let v1 = vec![nc(1), nc(2)];
        let v2 = vec![nc(3), nc(4)];
        let res = dot_vectors_mt(&v1, &v2);
        let res_swapped = dot_vectors_mt(&v2, &v1);
        assert_eq!(res, NC(11, 9));
        assert_eq!(res_swapped, NC(11, 5));
    }
}

#[cfg(test)]
mod sum_of_squares_tests {
    use super::{norm2, sum_of_squares, sum_of_squares_mt, SumOfSquares, PARALLEL_THRESHOLD};
    use crate::definitions::approx_eq::{ApproxEq, Tol};
    use num::complex::{Complex32, Complex64};

    #[test]
    fn constants_match_lapack() {
        // The values of LAPACK's `la_constants` for double and single precision.
        let f64_sum = SumOfSquares::<f64>::new();
        assert_eq!(f64_sum.threshold_small, 2f64.powi(-511));
        assert_eq!(f64_sum.threshold_big, 2f64.powi(486));
        assert_eq!(f64_sum.scale_small, 2f64.powi(537));
        assert_eq!(f64_sum.scale_big, 2f64.powi(-538));

        let f32_sum = SumOfSquares::<f32>::new();
        assert_eq!(f32_sum.threshold_small, 2f32.powi(-63));
        assert_eq!(f32_sum.threshold_big, 2f32.powi(52));
        assert_eq!(f32_sum.scale_small, 2f32.powi(75));
        assert_eq!(f32_sum.scale_big, 2f32.powi(-76));
    }

    #[test]
    fn norm2_of_ordinary_values() {
        assert_eq!(norm2([3.0_f64, 4.0]), 5.0);
        assert_eq!(norm2([Complex64::new(3.0, 4.0)]), 5.0);
        assert_eq!(norm2([Complex32::new(3.0, 4.0)]), 5.0);
        assert_eq!(norm2(Vec::<f64>::new()), 0.0);
        assert_eq!(norm2([0.0_f64, -0.0]), 0.0);
        assert_eq!(sum_of_squares([3.0_f64, -4.0]).norm_sqr(), 25.0);
    }

    #[test]
    fn norm2_does_not_overflow_or_underflow() {
        let tol = Tol::eps(4.0);
        // Squaring any of these overflows or underflows, but the norms are representable.
        for scale in [1e300, 1e-300, 1e200, 1e-200, 1e160, 1e-160] {
            assert!(norm2([3.0 * scale, 4.0 * scale]).approx_eq(&(5.0 * scale), tol));
            assert!(
                norm2([Complex64::new(3.0 * scale, -4.0 * scale)]).approx_eq(&(5.0 * scale), tol)
            );
        }
        for scale in [1e30_f32, 1e-30, 1e25, 1e-25] {
            assert!(norm2([3.0 * scale, 4.0 * scale]).approx_eq(&(5.0 * scale), Tol::eps(4.0)));
        }

        // Mixtures of the bins: tiny values next to big ones are negligible, but not next to tiny
        // ones; medium ones are not negligible next to big ones.
        assert!(norm2([1e-300, 3e200, 4e200]).approx_eq(&5e200, tol));
        assert!(norm2([3e-300, 4e-300, 1e-160]).approx_eq(&1e-160, tol));
        assert!(norm2([1e-155, 1e-155]).approx_eq(&(2f64.sqrt() * 1e-155), tol));
        assert!(norm2([3e150, 4.0]).approx_eq(&3e150, tol));
        assert!(norm2([1e146, 1e147]).approx_eq(&(101f64.sqrt() * 1e146), tol));

        // The squared norm only overflows if the result does.
        assert!(sum_of_squares([3e150, 4e150])
            .norm_sqr()
            .approx_eq(&2.5e301, tol));
        assert_eq!(sum_of_squares([3e200, 4e200]).norm_sqr(), f64::INFINITY);
    }

    #[test]
    fn norm2_propagates_infinity_and_nan() {
        assert_eq!(norm2([1.0, f64::INFINITY]), f64::INFINITY);
        assert_eq!(norm2([1e-300, f64::NEG_INFINITY]), f64::INFINITY);
        assert!(norm2([1.0, f64::NAN]).is_nan());
        assert!(norm2([1e-300, f64::NAN]).is_nan());
        assert!(norm2([1e300, f64::NAN]).is_nan());
        assert!(norm2([f64::INFINITY, f64::NAN]).is_nan());
        assert!(norm2([Complex64::new(f64::NAN, 0.0)]).is_nan());
    }

    #[test]
    fn parallel_sum_of_squares_matches_sequential() {
        let n = 4 * PARALLEL_THRESHOLD + 3;
        for scale in [1e-200, 1.0, 1e200] {
            let values = (0..n).map(|i| (i % 7) as f64 * scale).collect::<Vec<_>>();
            let parallel = sum_of_squares_mt(&values).norm();
            let sequential = norm2(values.iter().copied());
            // Summing in a different order changes the rounding by up to about n * eps.
            assert!(parallel.approx_eq(&sequential, Tol::eps(n as f64)));
            assert!(parallel.is_finite() && parallel > 0.0);
        }
    }
}
