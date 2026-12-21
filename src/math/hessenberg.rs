use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::matrix_slice_mut::MatrixSliceMut;
use crate::definitions::traits::{real, Scalar};
use crate::utilities::internal_functions::norm2;
use num::{Float, Zero};
/*
--------------------------------------------
* Helpers
--------------------------------------------
*/

/// B ← (I − 2uu*) B, in place. `w` is scratch with len >= B.cols(), and `uc` is reusable
/// scratch for conj(u) (only used for complex values, as conj(u) = u for real values).
unsafe fn reflect_left<T: Scalar>(
    b: &mut MatrixSliceMut<'_, T>,
    u: &[T],
    uc: &mut Vec<T>,
    w: &mut [T],
) {
    let w = w.get_unchecked_mut(..b.cols());
    if T::IS_REAL {
        b.as_immut().vec_mat_mul_unchecked_mt_into_slice(u, w); // w = uᵀB
    } else {
        uc.clear();
        uc.extend(u.iter().map(|x| x.conj()));
        b.as_immut().vec_mat_mul_unchecked_mt_into_slice(uc, w); // w = u*B
    }
    let minus_two = T::from_real(-real::<T::Real>(2.0));
    b.rank1_update_unchecked_mt(minus_two, u, w, T::one()); // B −= 2u·w  (no conj)
}

/// B ← B (I − 2uu*), in place. `y` is scratch with len >= B.rows(), and `uc` is reusable
/// scratch for conj(u) (only used for complex values, as conj(u) = u for real values).
unsafe fn reflect_right<T: Scalar>(
    b: &mut MatrixSliceMut<'_, T>,
    u: &[T],
    uc: &mut Vec<T>,
    y: &mut [T],
) {
    let y = &mut y[..b.rows()];
    b.as_immut().mat_vec_mul_unchecked_mt_into_slice(u, y); // y = B u   (no conj)
    let minus_two = T::from_real(-real::<T::Real>(2.0));
    if T::IS_REAL {
        b.rank1_update_unchecked_mt(minus_two, y, u, T::one()); // B −= 2y·uᵀ
    } else {
        uc.clear();
        uc.extend(u.iter().map(|x| x.conj()));
        b.rank1_update_unchecked_mt(minus_two, y, uc, T::one()); // B −= 2y·u*
    }
}

/// The capacity of the scratch buffer for conj(u): it is never used for real values.
fn conj_scratch_capacity<T: Scalar>(len: usize) -> usize {
    if T::IS_REAL {
        0
    } else {
        len
    }
}

/*
--------------------------------------------
* Hessenberg reflectors
--------------------------------------------
*/

/// # Examples
///
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::hessenberg::HessenbergRaw;
///
/// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
/// let HessenbergRaw { reflectors, .. } = matrix.upper_hessenberg_h().unwrap();
/// let q = reflectors.accumulate_q();
/// assert_eq!((q.rows(), q.cols()), (2, 2));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct HessenbergReflectors<T> {
    /// One reflector vector per step, stored at the row offset it applies from.
    /// vectors\[k\] has length (rows - k - 1).
    vectors: Vec<Matrix<T>>,
    rows: usize,
}

impl<T: Scalar> HessenbergReflectors<T> {
    /// Accumulate the reflectors into a matrix Q
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
    /// let HessenbergRaw { reflectors, .. } = matrix.upper_hessenberg_h().unwrap();
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (3, 3));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::ONE]).unwrap();
    /// let HessenbergRaw { reflectors, .. } = matrix.upper_hessenberg_h().unwrap();
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    pub fn accumulate_q(&self) -> Matrix<T> {
        let n = self.rows;
        let mut q = Matrix::identity(n);
        let mut w = vec![T::zero(); n];
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(n));

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            for (k, u) in self.vectors.iter().enumerate().rev() {
                if u.rows == 0 {
                    continue;
                } // skip no-op steps
                let mut blk = q.slice_unchecked_mut(k + 1..n, k + 1..n);
                reflect_left(&mut blk, &u.elements, &mut uc, &mut w);
            }
        }
        q
    }
}

/*
--------------------------------------------
* Hessenberg results
--------------------------------------------
*/

/// The Hessenberg decomposition `A = QHQ*` given by [`Matrix::upper_hessenberg`] and
/// [`Matrix::lower_hessenberg`].
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::hessenberg::Hessenberg;
///
/// let matrix = Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
/// let Hessenberg { h, q } = matrix.upper_hessenberg().unwrap();
/// assert_eq!((h.rows(), q.cols()), (3, 3));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct Hessenberg<T> {
    /// The (upper or lower) Hessenberg form.
    pub h: Matrix<T>,
    /// The unitary factor.
    pub q: Matrix<T>,
}

/// The Hessenberg decomposition `A = QHQ*` given by [`Matrix::upper_hessenberg_h`] and
/// [`Matrix::lower_hessenberg_h`], with `Q` kept as the Householder reflectors that it is the
/// product of. `Q` can be formed with [`HessenbergReflectors::accumulate_q`] when it is needed.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::hessenberg::HessenbergRaw;
///
/// let matrix = Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
/// let HessenbergRaw { h, reflectors } = matrix.upper_hessenberg_h().unwrap();
/// assert_eq!((h.rows(), reflectors.accumulate_q().cols()), (3, 3));
/// ```
#[derive(Debug, Clone, Eq, PartialEq, Hash)]
pub struct HessenbergRaw<T> {
    /// The (upper or lower) Hessenberg form.
    pub h: Matrix<T>,
    /// The reflectors that `Q` is the product of.
    pub reflectors: HessenbergReflectors<T>,
}

/*
--------------------------------------------
* Hessenberg methods
--------------------------------------------
*/

impl<T: Scalar> Matrix<T> {
    /// Computes the upper Hessenberg form for square matrices.
    /// Returns a [`Hessenberg`] with the Hessenberg form `h` and a unitary matrix `q` such that
    /// `q.mat_mul(h).mat_mul(q.conj_transpose()) == self`.
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::Hessenberg;
    ///
    /// let matrix = Matrix::new(3, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]).unwrap();
    /// let Hessenberg { h, q } = matrix.upper_hessenberg().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (3, 3));
    /// assert_eq!((q.rows(), q.cols()), (3, 3));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::Hessenberg;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0),
    ///     Complex64::new(3.0, -1.0), Complex64::new(4.0, 0.0),
    /// ]).unwrap();
    /// let Hessenberg { h, q } = matrix.upper_hessenberg().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (2, 2));
    /// assert_eq!((q.rows(), q.cols()), (2, 2));
    /// ```
    pub fn upper_hessenberg(self) -> Result<Hessenberg<T>, TensorErrors> {
        let HessenbergRaw { h, reflectors } = self.upper_hessenberg_h()?;
        Ok(Hessenberg {
            h,
            q: reflectors.accumulate_q(),
        })
    }

    /// Computes the upper Hessenberg form for square matrices.
    /// Returns a [`HessenbergRaw`] with the Hessenberg form `h` and the `reflectors` that `Q` is
    /// the product of. `Q` is a unitary matrix, formed with
    /// [`HessenbergReflectors::accumulate_q`], such that
    /// `Q.mat_mul(h).mat_mul(Q.conj_transpose()) == self`.
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let HessenbergRaw { h, reflectors } = matrix.upper_hessenberg_h().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, 0.0)]).unwrap();
    /// let HessenbergRaw { h, reflectors } = matrix.upper_hessenberg_h().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    pub fn upper_hessenberg_h(self) -> Result<HessenbergRaw<T>, TensorErrors> {
        self.hessenberg_reduce::<false>()
    }

    /// Computes the lower Hessenberg form for square matrices.
    /// Returns a [`Hessenberg`] with the Hessenberg form `h` and a unitary matrix `q` such that
    /// `q.mat_mul(h).mat_mul(q.conj_transpose()) == self`.
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::Hessenberg;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let Hessenberg { h, q } = matrix.lower_hessenberg().unwrap();
    /// assert_eq!((h.rows(), q.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::Hessenberg;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, 0.0)]).unwrap();
    /// let Hessenberg { h, q } = matrix.lower_hessenberg().unwrap();
    /// assert_eq!((h.rows(), q.cols()), (2, 2));
    /// ```
    pub fn lower_hessenberg(self) -> Result<Hessenberg<T>, TensorErrors> {
        let HessenbergRaw { h, reflectors } = self.lower_hessenberg_h()?;
        Ok(Hessenberg {
            h,
            q: reflectors.accumulate_q(),
        })
    }

    /// Computes the lower Hessenberg form for square matrices.
    /// Returns a [`HessenbergRaw`] with the Hessenberg form `h` and the `reflectors` that `Q` is
    /// the product of. `Q` is a unitary matrix, formed with
    /// [`HessenbergReflectors::accumulate_q`], such that
    /// `Q.mat_mul(h).mat_mul(Q.conj_transpose()) == self`.
    /// This fails if the matrix is not square.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let HessenbergRaw { h, reflectors } = matrix.lower_hessenberg_h().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    /// use tensor_math::math::hessenberg::HessenbergRaw;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::new(2.0, 0.0)]).unwrap();
    /// let HessenbergRaw { h, reflectors } = matrix.lower_hessenberg_h().unwrap();
    /// assert_eq!((h.rows(), h.cols()), (2, 2));
    /// assert_eq!((reflectors.accumulate_q().rows(), reflectors.accumulate_q().cols()), (2, 2));
    /// ```
    pub fn lower_hessenberg_h(self) -> Result<HessenbergRaw<T>, TensorErrors> {
        self.hessenberg_reduce::<true>()
    }

    /// Reduces this matrix to upper Hessenberg form, or to lower Hessenberg form with `LOWER`, by
    /// Householder similarity transformations `H = Q* A Q`.
    ///
    /// Step `i` builds a reflector `P = I - 2uu*` from the entries past the first off-diagonal:
    /// column `i` below the subdiagonal (upper), or the conjugate of row `i` right of the
    /// superdiagonal (lower). The lower reduction is the mirror image of the upper reduction of
    /// `A*`: it builds the same reflectors, so `Q` is the same, and produces `H_lower = (H_upper)*`,
    /// but it works on `A` directly instead of conjugate-transposing it before and after.
    pub(crate) fn hessenberg_reduce<const LOWER: bool>(
        self,
    ) -> Result<HessenbergRaw<T>, TensorErrors> {
        let ord = self.square_order()?;

        // All 0x0, 1x1 and 2x2 matrices are trivially upper and lower Hessenberg
        if ord < 3 {
            return Ok(HessenbergRaw {
                h: self,
                reflectors: HessenbergReflectors {
                    vectors: Vec::new(),
                    rows: ord,
                },
            });
        }

        let (mut h, mut vectors) = (self, Vec::with_capacity(ord - 2));
        let mut uc = Vec::with_capacity(conj_scratch_capacity::<T>(ord));
        let mut w = vec![T::zero(); ord];
        let mut y = vec![T::zero(); ord];

        for i in 0..ord - 2 {
            let s = i + 1;
            // The vector to reduce to a multiple of e1: column i below the diagonal for the
            // upper form, or the conjugate of row i right of the diagonal for the lower form.
            let mut u: Vec<T> = if LOWER {
                (s..ord).map(|c| h[(i, c)].conj()).collect()
            } else {
                (s..ord).map(|r| h[(r, i)]).collect()
            };
            let norm = norm2(u.iter().copied());
            let x0 = u[0];
            // Choosing alpha opposite x0's phase (its sign for real values) makes x0 - alpha
            // add magnitudes, avoiding cancellation when forming the reflector vector.
            let phase = if x0 == T::zero() {
                T::one()
            } else if T::IS_REAL {
                T::from_real(x0.re().signum())
            } else {
                x0 / x0.abs()
            };
            let alpha = -phase * norm;
            u[0] -= alpha;
            let vnorm = norm2(u.iter().copied());
            // As in LAPACK's `larfg`, the reflection is only skipped when the vector is exactly 0.
            // Any other vector, however small, gives a unit vector `u` and so a stable reflection.
            if vnorm == T::Real::zero() {
                vectors.push(Matrix::zeros(0, 0)); // an empty no-op reflector
                continue;
            }
            u.iter_mut().for_each(|x| *x /= vnorm);

            // Together these applications perform P H P for the reflector embedded in rows and
            // columns s... Entries that are already zero are skipped: for the upper form, the
            // columns before i in rows s..; for the lower form, the rows before i in columns s...
            // Column i (upper) or row i (lower) is then set to its known value below.
            if LOWER {
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe {
                    // left: H[s.., :] <- (I - 2uu*) H[s.., :]
                    let mut left = h.slice_unchecked_mut(s..ord, 0..ord);
                    reflect_left(&mut left, &u, &mut uc, &mut w);
                }

                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe {
                    // right: H[s.., s..] <- H[s.., s..] (I - 2uu*)
                    let mut right = h.slice_unchecked_mut(s..ord, s..ord);
                    reflect_right(&mut right, &u, &mut uc, &mut y);
                }

                // Restore the analytically known row exactly to avoid roundoff right of the
                // superdiagonal: row i of H P is (P x)* = (alpha e1)*.
                h[(i, s)] = alpha.conj();
                for c in s + 1..ord {
                    h[(i, c)] = T::zero();
                }
            } else {
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe {
                    // right: H[:, s..] <- H[:, s..] (I - 2uu*)
                    let mut right = h.slice_unchecked_mut(0..ord, s..ord);
                    reflect_right(&mut right, &u, &mut uc, &mut y);
                }

                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe {
                    // left: H[s.., s..] <- (I - 2uu*) H[s.., s..]
                    let mut left = h.slice_unchecked_mut(s..ord, s..ord);
                    reflect_left(&mut left, &u, &mut uc, &mut w);
                }

                // Restore the analytically known column exactly to avoid roundoff below the
                // subdiagonal.
                h[(s, i)] = alpha;
                for r in s + 1..ord {
                    h[(r, i)] = T::zero();
                }
            }

            vectors.push(Matrix {
                rows: ord - s,
                cols: 1,
                elements: u,
            });
        }
        Ok(HessenbergRaw {
            h,
            reflectors: HessenbergReflectors { vectors, rows: ord },
        })
    }
}

#[cfg(test)]
mod hessenberg_tests {
    use crate::definitions::traits::Scalar;
    use crate::math::hessenberg::Hessenberg;
    use crate::math::hessenberg::HessenbergRaw;
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;

    fn assert_f64_hessenberg_surfaces(input: Matrix<f64>) {
        let Hessenberg {
            h: upper,
            q: upper_q,
        } = input.clone().upper_hessenberg().unwrap();
        let HessenbergRaw {
            h: upper_from_reflectors,
            reflectors: upper_reflectors,
        } = input.clone().upper_hessenberg_h().unwrap();
        let upper_q_from_reflectors = upper_reflectors.accumulate_q();
        assert!(upper
            .clone()
            .approx_eq(&upper_from_reflectors, Tol::absolute(1e-10)));
        assert!(upper_q
            .clone()
            .approx_eq(&upper_q_from_reflectors, Tol::absolute(1e-10)));
        for row in 0..upper.rows() {
            for col in 0..upper.cols() {
                if row > col + 1 {
                    assert!((upper[(row, col)]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }

        let Hessenberg {
            h: lower,
            q: lower_q,
        } = input.clone().lower_hessenberg().unwrap();
        let HessenbergRaw {
            h: lower_from_reflectors,
            reflectors: lower_reflectors,
        } = input.clone().lower_hessenberg_h().unwrap();
        let lower_q_from_reflectors = lower_reflectors.accumulate_q();
        assert!(lower
            .clone()
            .approx_eq(&lower_from_reflectors, Tol::absolute(1e-10)));
        assert!(lower_q
            .clone()
            .approx_eq(&lower_q_from_reflectors, Tol::absolute(1e-10)));
        for row in 0..lower.rows() {
            for col in 0..lower.cols() {
                if col > row + 1 {
                    assert!((lower[(row, col)]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }

        if input.rows() != 0 {
            for (h, q) in [(upper, upper_q), (lower, lower_q)] {
                let reconstructed = q
                    .clone()
                    .mat_mul(h.clone())
                    .unwrap()
                    .mat_mul(q.transpose())
                    .unwrap();
                assert!(reconstructed.approx_eq(&input.clone(), Tol::absolute(1e-10)));
            }
        }
    }

    fn assert_complex_hessenberg_surfaces(input: Matrix<Complex64>) {
        let Hessenberg {
            h: upper,
            q: upper_q,
        } = input.clone().upper_hessenberg().unwrap();
        let HessenbergRaw {
            h: upper_from_reflectors,
            reflectors: upper_reflectors,
        } = input.clone().upper_hessenberg_h().unwrap();
        let upper_q_from_reflectors = upper_reflectors.accumulate_q();
        assert!(upper
            .clone()
            .approx_eq(&upper_from_reflectors, Tol::absolute(1e-10)));
        assert!(upper_q
            .clone()
            .approx_eq(&upper_q_from_reflectors, Tol::absolute(1e-10)));
        for row in 0..upper.rows() {
            for col in 0..upper.cols() {
                if row > col + 1 {
                    assert!((upper[(row, col)].abs()).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }

        let Hessenberg {
            h: lower,
            q: lower_q,
        } = input.clone().lower_hessenberg().unwrap();
        let HessenbergRaw {
            h: lower_from_reflectors,
            reflectors: lower_reflectors,
        } = input.clone().lower_hessenberg_h().unwrap();
        let lower_q_from_reflectors = lower_reflectors.accumulate_q();
        assert!(lower
            .clone()
            .approx_eq(&lower_from_reflectors, Tol::absolute(1e-10)));
        assert!(lower_q
            .clone()
            .approx_eq(&lower_q_from_reflectors, Tol::absolute(1e-10)));
        for row in 0..lower.rows() {
            for col in 0..lower.cols() {
                if col > row + 1 {
                    assert!((lower[(row, col)].abs()).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }

        if input.rows() != 0 {
            for (h, q) in [(upper, upper_q), (lower, lower_q)] {
                let reconstructed = q
                    .clone()
                    .mat_mul(h.clone())
                    .unwrap()
                    .mat_mul(q.conj_transpose())
                    .unwrap();
                assert!(reconstructed.approx_eq(&input.clone(), Tol::absolute(1e-10)));
            }
        }
    }

    #[test]
    fn upper_hessenberg() {
        let m1 = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64 { re: 3.0, im: 0.0 },
                Complex64 { re: 2.0, im: 0.0 },
                Complex64 { re: 0.0, im: 4.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 0.0, im: 5.0 },
                Complex64 { re: 0.0, im: 6.0 },
                Complex64 { re: -5.0, im: 4.0 },
                Complex64 { re: 7.0, im: 0.0 },
                Complex64 { re: 3.0, im: 0.0 },
            ],
        )
        .unwrap();
        let Hessenberg { h: h1, q: q1 } = m1.clone().upper_hessenberg().unwrap();
        let h1_ans = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64 { re: 3.0, im: 0.0 },
                Complex64 {
                    re: 2.498780190217697,
                    im: 3.123475237772121,
                },
                Complex64 {
                    re: 1.5617376188860606,
                    im: 1.2493900951088488,
                },
                Complex64 {
                    re: -6.4031242374328485,
                    im: 0.0,
                },
                Complex64 { re: 3.0, im: 0.0 },
                Complex64 {
                    re: 1.536585365853658,
                    im: 6.829268292682927,
                },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 {
                    re: 5.853658536585366,
                    im: 1.3170731707317078,
                },
                Complex64 { re: 0.0, im: 5.0 },
            ],
        )
        .unwrap();

        assert!(h1.clone().approx_eq(&h1_ans, Tol::absolute(1e-10)));
        assert!(h1.approx_eq(
            &(q1.clone()
                .conj_transpose()
                .mat_mul_mt(m1.clone())
                .unwrap()
                .mat_mul_mt(q1.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));

        let m2 = Matrix::<f64>::new(
            4,
            4,
            vec![
                1.0, 0.5, 0.25, 0.125, 0.3, 0.6, 0.9, 1.2, 0.4, 0.8, 1.2, 1.6, -5.0, 10.0, -15.0,
                20.0,
            ],
        )
        .unwrap();

        let Hessenberg { h: h2, q: q2 } = m2.clone().upper_hessenberg().unwrap();
        let h2_ans = Matrix::<f64>::new(
            4,
            4,
            vec![
                1.0,
                0.07462778926574923,
                -0.5099565599826192,
                0.25000000000000017,
                -5.024937810560445,
                20.21584158415841,
                4.158415841584154,
                16.92558260547191,
                0.0,
                -3.8415841584158397,
                1.5841584158415822,
                -1.5920595043359822,
                0.0,
                0.0,
                -6.661338147750939e-16,
                6.661338147750939e-16,
            ],
        )
        .unwrap();

        assert!(h2.clone().approx_eq(&h2_ans, Tol::absolute(1e-10)));
        assert!(h2.approx_eq(
            &(q2.clone()
                .transpose()
                .mat_mul_mt(m2.clone())
                .unwrap()
                .mat_mul_mt(q2.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
    }

    #[test]
    fn lower_hessenberg() {
        let m1 = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64 { re: 3.0, im: 0.0 },
                Complex64 { re: 2.0, im: 0.0 },
                Complex64 { re: 0.0, im: 4.0 },
                Complex64 { re: 0.0, im: 0.0 },
                Complex64 { re: 0.0, im: 5.0 },
                Complex64 { re: 0.0, im: 6.0 },
                Complex64 { re: -5.0, im: 4.0 },
                Complex64 { re: 7.0, im: 0.0 },
                Complex64 { re: 3.0, im: 0.0 },
            ],
        )
        .unwrap();
        let Hessenberg { h: h1, q: q1 } = m1.clone().lower_hessenberg().unwrap();
        let h1_ans = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64 { re: 3.0, im: 0.0 },
                Complex64 {
                    re: -4.472135954999581,
                    im: -0.0,
                },
                Complex64 {
                    re: 0.0,
                    im: -2.220446049250313e-16,
                },
                Complex64 {
                    re: 3.5777087639996643,
                    im: 4.4721359549995805,
                },
                Complex64 {
                    re: 4.800000000000005,
                    im: 3.8000000000000074,
                },
                Complex64 {
                    re: -7.600000000000007,
                    im: -2.400000000000002,
                },
                Complex64 {
                    re: -2.23606797749979,
                    im: 1.788854381999832,
                },
                Complex64 {
                    re: 0.6000000000000011,
                    im: -3.6000000000000014,
                },
                Complex64 {
                    re: -1.8000000000000005,
                    im: 1.2000000000000008,
                },
            ],
        )
        .unwrap();

        assert!(h1.clone().approx_eq(&h1_ans, Tol::absolute(1e-10)));
        assert!(h1.approx_eq(
            &(q1.clone()
                .conj_transpose()
                .mat_mul_mt(m1.clone())
                .unwrap()
                .mat_mul_mt(q1.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));

        let m2 = Matrix::<f64>::new(
            4,
            4,
            vec![
                1.0, 0.5, 0.25, 0.125, 0.3, 0.6, 0.9, 1.2, 0.4, 0.8, 1.2, 1.6, -5.0, 10.0, -15.0,
                20.0,
            ],
        )
        .unwrap();

        let Hessenberg { h: h2, q: q2 } = m2.clone().lower_hessenberg().unwrap();
        let h2_ans = Matrix::<f64>::new(
            4,
            4,
            vec![
                1.0,
                -0.57282196186948,
                0.0,
                0.0,
                0.6546536707079773,
                3.142857142857143,
                -6.375441828093274,
                0.0,
                -4.448647121025878,
                -4.805429258075459,
                21.194716078900154,
                -5.948528383276557,
                -2.242981801980734,
                -3.7073689241171914,
                12.403596185570388,
                -2.5375732217573193,
            ],
        )
        .unwrap();

        assert!(h2.clone().approx_eq(&h2_ans, Tol::absolute(1e-10)));
        assert!(h2.approx_eq(
            &(q2.clone()
                .transpose()
                .mat_mul_mt(m2.clone())
                .unwrap()
                .mat_mul_mt(q2.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
    }

    #[test]
    fn invalid_hessenberg_non_square() {
        let m1 = Matrix::<f64>::rand(2, 3);
        let m2 = m1.clone().map(Complex64::from);

        let err = m1.clone().upper_hessenberg().unwrap_err();
        assert_eq!(err, TensorErrors::NonSquareMatrix);
        assert_eq!(
            m1.clone().upper_hessenberg_h().err().unwrap(),
            TensorErrors::NonSquareMatrix
        );

        let err = m1.clone().lower_hessenberg().unwrap_err();
        assert_eq!(err, TensorErrors::NonSquareMatrix);
        assert_eq!(
            m1.clone().lower_hessenberg_h().err().unwrap(),
            TensorErrors::NonSquareMatrix
        );

        let err = m2.clone().upper_hessenberg().unwrap_err();
        assert_eq!(err, TensorErrors::NonSquareMatrix);
        assert_eq!(
            m2.clone().upper_hessenberg_h().err().unwrap(),
            TensorErrors::NonSquareMatrix
        );

        let err = m2.clone().lower_hessenberg().unwrap_err();
        assert_eq!(err, TensorErrors::NonSquareMatrix);
        assert_eq!(
            m2.clone().lower_hessenberg_h().err().unwrap(),
            TensorErrors::NonSquareMatrix
        );
    }

    #[test]
    fn hessenberg_rejects_rectangular_empty_shapes() {
        for (rows, cols) in [(0, 1), (1, 0), (0, 3), (3, 0)] {
            let real = Matrix::<f64>::zeros(rows, cols);
            assert_eq!(
                real.clone().upper_hessenberg().unwrap_err(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                real.clone().upper_hessenberg_h().err().unwrap(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                real.clone().lower_hessenberg().unwrap_err(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                real.lower_hessenberg_h().err().unwrap(),
                TensorErrors::NonSquareMatrix
            );

            let complex = Matrix::<Complex64>::zeros(rows, cols);
            assert_eq!(
                complex.clone().upper_hessenberg().unwrap_err(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                complex.clone().upper_hessenberg_h().err().unwrap(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                complex.clone().lower_hessenberg().unwrap_err(),
                TensorErrors::NonSquareMatrix
            );
            assert_eq!(
                complex.lower_hessenberg_h().err().unwrap(),
                TensorErrors::NonSquareMatrix
            );
        }
    }

    #[test]
    fn hessenberg_trivial_cases() {
        let m1 = Matrix::<f64>::rand(2, 2);
        let m2 = Matrix::<f64>::rand(1, 1);

        assert_eq!(m1.clone().upper_hessenberg().unwrap().h, m1);
        assert_eq!(m2.clone().upper_hessenberg().unwrap().h, m2);
    }

    #[test]
    fn hessenberg_of_zero() {
        let m1 = Matrix::<f64>::zeros(5, 5);

        let Hessenberg { h, q } = m1.clone().upper_hessenberg().unwrap();

        assert_eq!(h, Matrix::zeros(5, 5));
        assert_eq!(q, Matrix::eye(5));
    }

    #[test]
    fn hessenberg_of_zero_by_zero() {
        let m1 = Matrix::<f64>::zeros(0, 0);
        let Hessenberg { h, q } = m1.clone().upper_hessenberg().unwrap();
        assert_eq!(h, Matrix::zeros(0, 0));
        assert_eq!(q, Matrix::eye(0));
        let Hessenberg { h, q } = m1.clone().lower_hessenberg().unwrap();
        assert_eq!(h, Matrix::zeros(0, 0));
        assert_eq!(q, Matrix::eye(0));
    }

    #[test]
    fn hessenberg_intermediate_zero_reflector() {
        let m1 = Matrix::<f64>::new(
            5,
            5,
            vec![
                4.0, 1.0, 2.0, 3.0, 1.0, 0.0, 3.0, 1.0, 1.0, -1.0, 1.0, 1.0, 5.0, 2.0, 3.0, 2.0,
                1.0, 1.0, 4.0, 4.0, 2.0, 0.0, 1.0, 4.0, -2.0,
            ],
        )
        .unwrap();
        let Hessenberg { h: h1, q: q1 } = m1.clone().upper_hessenberg().unwrap();
        for i in 0..h1.rows() {
            for j in 0..h1.cols() {
                if i > j + 1 {
                    assert!((h1[&[i, j]]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
        assert!(h1.approx_eq(
            &(q1.clone()
                .transpose()
                .mat_mul_mt(m1.clone())
                .unwrap()
                .mat_mul_mt(q1.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!(!q1.clone().approx_eq(&Matrix::eye(5), Tol::absolute(1e-10)));

        let Hessenberg { h: h1, q: q1 } = m1.clone().transpose_mt().lower_hessenberg().unwrap();
        for i in 0..h1.rows() {
            for j in 0..h1.cols() {
                if j > i + 1 {
                    assert!((h1[&[i, j]]).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
        assert!(h1.approx_eq(
            &(q1.clone()
                .transpose()
                .mat_mul_mt(m1.clone().clone().transpose_mt())
                .unwrap()
                .mat_mul_mt(q1.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!(!q1.clone().approx_eq(&Matrix::eye(5), Tol::absolute(1e-10)));

        let m2: Matrix<Complex64> = Matrix::<Complex64>::new(
            5,
            5,
            vec![
                Complex64::new(4.0, 1.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, -1.0),
                Complex64::new(3.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(-2.0, 0.0),
                Complex64::new(0.0, 3.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(3.0, 2.0),
                Complex64::new(1.0, 1.0),
                Complex64::new(1.0, -1.0),
                Complex64::new(-1.0, 1.0),
                Complex64::new(2.0, 1.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(5.0, 0.0),
                Complex64::new(2.0, 1.0),
                Complex64::new(2.0, 2.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(4.0, 2.0),
                Complex64::new(2.0, 0.0),
            ],
        )
        .unwrap();
        let Hessenberg { h: h2, q: q2 } = m2.clone().upper_hessenberg().unwrap();
        for i in 0..h2.rows() {
            for j in 0..h2.cols() {
                if i > j + 1 {
                    assert!((h2[&[i, j]].abs()).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
        assert!(h2.approx_eq(
            &(q2.clone()
                .conj_transpose()
                .mat_mul_mt(m2.clone())
                .unwrap()
                .mat_mul_mt(q2.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!(!q2.clone().approx_eq(&Matrix::eye(5), Tol::absolute(1e-10)));

        let Hessenberg { h: h2, q: q2 } =
            m2.clone().conj_transpose_mt().upper_hessenberg().unwrap();
        for i in 0..h2.rows() {
            for j in 0..h2.cols() {
                if i > j + 1 {
                    assert!((h2[&[i, j]].abs()).approx_eq(&0.0, Tol::absolute(1e-10)));
                }
            }
        }
        assert!(h2.approx_eq(
            &(q2.clone()
                .conj_transpose()
                .mat_mul_mt(m2.clone().conj_transpose_mt())
                .unwrap()
                .mat_mul_mt(q2.clone())
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!(!q2.clone().approx_eq(&Matrix::eye(5), Tol::absolute(1e-10)));
    }

    #[test]
    fn hessenberg_public_surfaces_cover_edge_shapes_and_noop_reflectors() {
        for real in [
            Matrix::<f64>::new(0, 0, vec![]).unwrap(),
            Matrix::<f64>::new(1, 1, vec![2.0]).unwrap(),
            Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap(),
            Matrix::<f64>::zeros(4, 4),
            Matrix::<f64>::new(
                4,
                4,
                vec![
                    1.0, 2.0, 0.0, 1.0, //
                    0.0, 3.0, 4.0, 0.0, //
                    0.0, 5.0, 6.0, 2.0, //
                    0.0, 7.0, 8.0, 9.0,
                ],
            )
            .unwrap(),
        ] {
            assert_f64_hessenberg_surfaces(real);
        }

        let c = |re, im| Complex64::new(re, im);
        for complex in [
            Matrix::<Complex64>::new(0, 0, vec![]).unwrap(),
            Matrix::<Complex64>::new(1, 1, vec![c(2.0, -1.0)]).unwrap(),
            Matrix::<Complex64>::new(
                2,
                2,
                vec![c(1.0, 1.0), c(2.0, -1.0), c(3.0, 2.0), c(4.0, -2.0)],
            )
            .unwrap(),
            Matrix::<Complex64>::zeros(4, 4),
            Matrix::<Complex64>::new(
                4,
                4,
                vec![
                    c(1.0, 1.0),
                    c(2.0, 0.0),
                    c(0.0, 1.0),
                    c(1.0, -1.0),
                    c(0.0, 0.0),
                    c(3.0, -1.0),
                    c(4.0, 1.0),
                    c(0.0, 2.0),
                    c(0.0, 0.0),
                    c(5.0, 2.0),
                    c(6.0, 0.0),
                    c(2.0, -1.0),
                    c(0.0, 0.0),
                    c(7.0, -2.0),
                    c(8.0, 1.0),
                    c(9.0, 0.0),
                ],
            )
            .unwrap(),
        ] {
            assert_complex_hessenberg_surfaces(complex);
        }
    }

    #[test]
    fn f32_and_complex32_hessenberg_reconstructs() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let a = Matrix::<f32>::new(
            4,
            4,
            vec![
                4.0, 1.0, -2.0, 2.0, 1.0, 2.0, 0.0, 1.0, -2.0, 0.0, 3.0, -2.0, 2.0, 1.0, -2.0, -1.0,
            ],
        )
        .unwrap();
        let Hessenberg { h, q } = a.clone().upper_hessenberg().unwrap();
        assert!(q
            .clone()
            .mat_mul(h.clone())
            .unwrap()
            .mat_mul(q.transpose())
            .unwrap()
            .approx_eq(&a, tol));
        for r in 2..4 {
            for c in 0..r - 1 {
                assert!(h[(r, c)].approx_eq(&0.0, tol));
            }
        }

        let c = Complex32::new;
        let ac = Matrix::new(
            3,
            3,
            vec![
                c(1.0, 1.0),
                c(2.0, 0.0),
                c(0.0, -1.0),
                c(3.0, 2.0),
                c(-1.0, 0.0),
                c(1.0, 1.0),
                c(0.5, -2.0),
                c(2.0, 2.0),
                c(1.0, 0.0),
            ],
        )
        .unwrap();
        let Hessenberg { h, q } = ac.clone().upper_hessenberg().unwrap();
        assert!(q
            .clone()
            .mat_mul(h.clone())
            .unwrap()
            .mat_mul(q.conj_transpose())
            .unwrap()
            .approx_eq(&ac, tol));
        assert!(h[(2, 0)].approx_eq(&Complex32::ZERO, tol));
    }

    #[test]
    fn direct_lower_hessenberg_matches_conjugate_transposed_upper_reduction() {
        fn check<T: Scalar + std::fmt::Debug>(a: Matrix<T>, tol: T::Real) {
            // The lower form is defined as the mirror of the upper reduction of A*.
            let Hessenberg {
                h: upper,
                q: upper_q,
            } = a.clone().conj_transpose().upper_hessenberg().unwrap();
            let Hessenberg { h, q } = a.clone().lower_hessenberg().unwrap();
            assert!(h.approx_eq(&upper.conj_transpose(), Tol::absolute(tol)));
            assert!(q.approx_eq(&upper_q, Tol::absolute(tol)));

            let HessenbergRaw {
                h: h_raw,
                reflectors,
            } = a.lower_hessenberg_h().unwrap();
            assert_eq!(h_raw, h);
            assert_eq!(reflectors.accumulate_q(), q);
            // Entries right of the superdiagonal are set to exactly zero.
            for row in 0..h.rows() {
                for col in row + 2..h.cols() {
                    assert!(h[(row, col)] == T::zero());
                }
            }
        }

        for n in [3, 4, 7, 33, 150] {
            let real = Matrix::<f64>::rand(n, n);
            check(real.clone(), 1e-9);
            let complex =
                real.into_complex() + Matrix::<f64>::rand(n, n).into_complex() * Complex64::I;
            check(complex, 1e-9);
        }

        // Rows 0 and 1 are zero beyond column 1. Step 0's reflector only flips the sign of row
        // and column 1, so row 1 stays exactly zero right of the superdiagonal and step 1's
        // reflector is skipped, between two real reflections.
        let zero_row = Matrix::<f64>::new(
            5,
            5,
            vec![
                1.0, 2.0, 0.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 2.0, 1.0, 5.0, 1.0, 1.0, 3.0,
                1.0, 2.0, 4.0, 4.0, 1.0, -1.0, 3.0, 4.0, -2.0,
            ],
        )
        .unwrap();
        let HessenbergRaw { reflectors, .. } = zero_row.clone().lower_hessenberg_h().unwrap();
        let skipped: Vec<bool> = reflectors.vectors.iter().map(|u| u.rows == 0).collect();
        assert_eq!(skipped, [false, true, false]);
        check(zero_row.clone(), 1e-10);
        check(zero_row.into_complex(), 1e-10);
    }

    #[test]
    fn hessenberg_does_not_depend_on_scale() {
        let a = Matrix::<f64>::new(
            4,
            4,
            vec![
                4.0, 1.0, -2.0, 2.0, 1.0, 2.0, 0.0, 1.0, -2.0, 0.0, 3.0, -2.0, 2.0, 1.0, -2.0, -1.0,
            ],
        )
        .unwrap();
        for scale in [1e-30, 1e30] {
            let scaled = a.clone() * scale;
            let Hessenberg { h, q } = scaled.clone().upper_hessenberg().unwrap();
            assert!(q
                .clone()
                .mat_mul(h.clone())
                .unwrap()
                .mat_mul(q.transpose())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-12 * scale)));
            assert_eq!((h[(2, 0)], h[(3, 0)], h[(3, 1)]), (0.0, 0.0, 0.0));
        }
    }

    #[test]
    fn hessenberg_handles_values_whose_squares_overflow_or_underflow() {
        let elements = vec![
            4.0, 1.0, -2.0, 2.0, 1.0, 2.0, 0.0, 1.0, -2.0, 0.0, 3.0, -2.0, 2.0, 1.0, -2.0, -1.0,
        ];
        let a = Matrix::<f64>::new(4, 4, elements.clone()).unwrap();
        for scale in [1e-200, 1e200] {
            let scaled = a.clone() * scale;
            let Hessenberg { h, q } = scaled.clone().upper_hessenberg().unwrap();
            assert!(q
                .clone()
                .mat_mul(h.clone())
                .unwrap()
                .mat_mul(q.transpose())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-12 * scale)));
            assert_eq!((h[(2, 0)], h[(3, 0)], h[(3, 1)]), (0.0, 0.0, 0.0));
        }

        let a = Matrix::<f32>::new(4, 4, elements.iter().map(|&x| x as f32).collect()).unwrap();
        for scale in [1e-25, 1e25] {
            let scaled = a.clone() * scale;
            let Hessenberg { h, q } = scaled.clone().upper_hessenberg().unwrap();
            assert!(q
                .clone()
                .mat_mul(h.clone())
                .unwrap()
                .mat_mul(q.transpose())
                .unwrap()
                .approx_eq(&scaled, Tol::absolute(1e-5 * scale)));
            assert_eq!((h[(2, 0)], h[(3, 0)], h[(3, 1)]), (0.0, 0.0, 0.0));
        }
    }
}
