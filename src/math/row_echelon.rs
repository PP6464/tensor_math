//! Row echelon forms, computed by Gaussian elimination: [`Matrix::row_echelon`] and
//! [`Matrix::reduced_row_echelon`], and the checks [`Matrix::is_row_echelon`] and
//! [`Matrix::is_reduced_row_echelon`].

use crate::definitions::approx_eq::{ApproxEq, Tol};
use crate::definitions::matrix::Matrix;
use crate::definitions::traits::{RealField, Scalar};
use num::traits::float::TotalOrder;
use num::{Float, One, Zero};

/*
--------------------------------------------
* Row echelon results
--------------------------------------------
*/

/// The tolerance used to decide whether an entry is zero when computing or checking row echelon
/// forms: an entry `x` is treated as zero if `tol.negligible(|x|, scale)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RankTolerance<R> {
    pub(crate) tol: Tol<R>,
    /// The size of the matrix that entries are compared against.
    pub(crate) scale: R,
}

impl<R: RealField> RankTolerance<R> {
    /// Whether `magnitude` is negligible next to `scale`, i.e. should be treated as zero.
    pub(crate) fn negligible(&self, magnitude: R) -> bool {
        self.tol.negligible(magnitude, self.scale)
    }
}

/// A row echelon form, along with what is needed to reuse the elimination.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct RowEchelon<T> {
    /// The row echelon form.
    pub(crate) form: Matrix<T>,
    /// The sign of the row permutation (`1` or `-1`), i.e. the factor that the row swaps
    /// multiplied the determinant by.
    pub(crate) sign: i32,
    /// The (row, column) position of each pivot, in order.
    pub(crate) pivots: Vec<(usize, usize)>,
}

/// A reduced row echelon form, along with the positions of its pivots.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ReducedRowEchelon<T> {
    /// The reduced row echelon form.
    pub(crate) form: Matrix<T>,
    /// The (row, column) position of each pivot, in order.
    pub(crate) pivots: Vec<(usize, usize)>,
}

/*
--------------------------------------------
* Row echelon operations
--------------------------------------------
*/

/// Row echelon forms.
impl<T: Scalar> Matrix<T> {
    /// The infinity norm of the matrix, i.e. its largest absolute row sum.
    pub(crate) fn norm_inf(&self) -> T::Real {
        (0..self.rows)
            .map(|row| {
                (0..self.cols)
                    // SAFETY: `row < self.rows` and `col < self.cols`.
                    .map(|col| unsafe { self.get_unchecked((row, col)) }.abs())
                    .sum::<T::Real>()
            })
            .fold(T::Real::zero(), Float::max)
    }

    /// The tolerance and scale used to decide whether an entry is zero when computing or
    /// checking row echelon forms. Following the convention of MATLAB's `rref`, an entry is
    /// treated as zero if it is at most `max(rows, cols) * eps * ||A||_inf`, which is the size of
    /// the rounding errors that Gaussian elimination can introduce.
    pub(crate) fn rank_tolerance(&self) -> RankTolerance<T::Real> {
        RankTolerance {
            tol: Tol::eps(self.rows.max(self.cols) as f64),
            scale: self.norm_inf(),
        }
    }

    /// Gives whether the matrix is in row echelon form or not.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 0.0, 3.0]).unwrap();
    /// assert!(matrix.is_row_echelon());
    /// assert!(!matrix.is_reduced_row_echelon());
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::ONE,
    /// ]).unwrap();
    /// assert!(matrix.is_row_echelon());
    /// ```
    pub fn is_row_echelon(&self) -> bool {
        let tolerance = self.rank_tolerance();
        let is_zero = |x: &T| tolerance.negligible(x.abs());
        let mut all_zero_rows = false;
        let mut prev_pivot_col: i32 = -1;

        for i in 0..self.rows {
            let current_row =
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe { self.slice_unchecked(i..i + 1, 0..self.cols) };

            if all_zero_rows && !current_row.iter().all(is_zero) {
                return false; // There is a row below a row of all 0 that is not itself all 0
            }

            if current_row.iter().all(is_zero) {
                all_zero_rows = true;
                continue;
            }

            let current_pivot_col = current_row.iter().position(|x| !is_zero(x)).unwrap();

            if current_pivot_col as i32 <= prev_pivot_col {
                return false;
            }

            prev_pivot_col = current_pivot_col as i32;
        }

        true
    }

    /// Gives whether the matrix is in reduced row echelon form or not.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
    /// assert!(matrix.is_reduced_row_echelon());
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::ONE,
    /// ]).unwrap();
    /// assert!(matrix.is_reduced_row_echelon());
    /// ```
    pub fn is_reduced_row_echelon(&self) -> bool {
        let tolerance = self.rank_tolerance();
        let is_zero = |x: &T| tolerance.negligible(x.abs());
        let mut pivot = (0, 0);

        while pivot.0 < self.rows && pivot.1 < self.cols {
            let pivot_val = self[pivot];

            // Note everything below must be 0
            if pivot.0 < self.rows - 1 {
                let below_slice =

                    // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                    unsafe { self.slice_unchecked(pivot.0 + 1..self.rows, pivot.1..pivot.1 + 1) };

                if !below_slice.iter().all(is_zero) {
                    return false;
                }
            }

            if is_zero(&pivot_val) {
                // If this is the last element in the row then there are no suitable other pivots
                if pivot.1 == self.cols - 1 {
                    // This row is all 0 so just check everything below is all 0 as well

                    // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                    unsafe {
                        return self
                            .slice_unchecked(pivot.0 + 1..self.rows, 0..self.cols)
                            .iter()
                            .all(is_zero);
                    }
                }

                // Check for all 0, otherwise just move to the first non-zero element
                let right_slice =

                    // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                    unsafe { self.slice_unchecked(pivot.0..pivot.0 + 1, pivot.1 + 1..self.cols) };
                let option_pivot = right_slice.iter().enumerate().find(|(_, x)| !is_zero(x));

                match option_pivot {
                    Some((index, _)) => {
                        pivot = (pivot.0, pivot.1 + 1 + index);
                        continue;
                    }
                    None => {
                        // This row is all 0, check rows below

                        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                        unsafe {
                            return self
                                .slice_unchecked(pivot.0 + 1..self.rows, 0..self.cols)
                                .iter()
                                .all(is_zero);
                        }
                    }
                }
            }

            // Note everything to the left should be 0
            if pivot.1 > 0 {
                let left_slice =
                    // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                    unsafe { self.slice_unchecked(pivot.0..pivot.0 + 1, 0..pivot.1) };

                if !left_slice.iter().all(is_zero) {
                    return false;
                }
            }

            // Similarly everything above must be 0
            if pivot.0 > 0 {
                let above_slice =
                    // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                    unsafe { self.slice_unchecked(0..pivot.0, pivot.1..pivot.1 + 1) };

                if !above_slice.iter().all(is_zero) {
                    return false;
                }
            }

            // The pivot value must also be normalised
            if !pivot_val.re().approx_eq(&T::Real::one(), tolerance.tol)
                || !tolerance.tol.negligible(pivot_val.im(), T::Real::one())
            {
                return false;
            }

            // Move pivot by 1 diagonally since as we have reached here this is a normal pivot
            pivot = (pivot.0 + 1, pivot.1 + 1);
        }

        true
    }

    /// Computes the REF form of a matrix.
    /// As this is REF the leading entries will not be normalised.
    pub(crate) fn tracked_row_echelon(self) -> RowEchelon<T> {
        let tolerance = self.rank_tolerance();
        self.tracked_row_echelon_with_tolerance(tolerance)
    }

    /// Computes the REF form of a matrix, treating a pivot as zero if it is negligible according
    /// to `tolerance` (see [`Matrix::rank_tolerance`]). This is useful when only some of the
    /// columns are being eliminated, e.g. for `[A | I]`, where the tolerance should come from `A`
    /// alone. As this is REF the leading entries will not be normalised.
    pub(crate) fn tracked_row_echelon_with_tolerance(
        mut self,
        tolerance: RankTolerance<T::Real>,
    ) -> RowEchelon<T> {
        let mut sign = 1;
        let mut pivot = (0usize, 0usize);
        let mut pivots = Vec::with_capacity(self.rows);

        while pivot.0 < self.rows && pivot.1 < self.cols {
            // Find the largest usable pivot
            let (row, &value) =

                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe { self.slice_unchecked(pivot.0..self.rows, pivot.1..pivot.1 + 1) }
                    .iter()
                    .enumerate()
                    .max_by(|(_, &x), (_, &y)| x.abs().total_cmp(&y.abs()))
                    .unwrap();

            // If the entire column is 0 we skip to the next column.
            if tolerance.negligible(value.abs()) {
                pivot.1 += 1;
                continue;
            }

            // Swap the pivot row with the current row if necessary
            // Note the row is an offset to the current pivot row
            if row != 0 {
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe {
                    self.swap_rows_unchecked(pivot.0, pivot.0 + row);
                }
                sign *= -1;
            }

            pivots.push(pivot);

            // Eliminate rows below
            // We can do this as a rank 1 update with alpha = -1.

            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe {
                let vec1 = self
                    .slice_unchecked(pivot.0 + 1..self.rows, pivot.1..pivot.1 + 1)
                    .iter()
                    .map(|&x| x / value)
                    .collect::<Vec<_>>();
                let vec2 = self
                    .slice_unchecked(pivot.0..pivot.0 + 1, pivot.1..self.cols)
                    .iter()
                    .copied()
                    .collect::<Vec<_>>();

                self.slice_unchecked_mut(pivot.0 + 1..self.rows, pivot.1..self.cols)
                    .rank1_update_unchecked_mt(-T::one(), &vec1, &vec2, T::one());
            }

            pivot = (pivot.0 + 1, pivot.1 + 1);
        }

        RowEchelon {
            form: self,
            sign,
            pivots,
        }
    }

    /// Computes the row echelon form of a matrix.
    /// As this is REF the leading entries will not be normalised.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    /// assert!(matrix.row_echelon().is_row_echelon());
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![Complex64::ONE, Complex64::ZERO,
    ///     Complex64::ZERO, Complex64::ONE]).unwrap();
    /// assert!(matrix.row_echelon().is_row_echelon());
    /// ```
    pub fn row_echelon(self) -> Matrix<T> {
        self.tracked_row_echelon().form
    }

    /// Computes the reduced row echelon form of a matrix.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![1.0, 2.0, 2.0, 4.0]).unwrap();
    /// let reduced = matrix.reduced_row_echelon();
    /// assert!(reduced.is_reduced_row_echelon());
    /// assert_eq!(reduced[(1, 1)], 0.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let matrix = Matrix::new(2, 2, vec![
    ///     Complex64::ONE, Complex64::new(2.0, 0.0),
    ///     Complex64::new(2.0, 0.0), Complex64::new(4.0, 0.0),
    /// ]).unwrap();
    /// assert!(matrix.reduced_row_echelon().is_reduced_row_echelon());
    /// ```
    pub fn reduced_row_echelon(self) -> Matrix<T> {
        let tolerance = self.rank_tolerance();
        self.tracked_reduced_row_echelon_with_tolerance(tolerance)
            .form
    }

    /// Computes the reduced row echelon form of a matrix and the positions of its pivots,
    /// treating a pivot as zero if it is negligible according to `tolerance` (see
    /// [`Matrix::tracked_row_echelon_with_tolerance`]).
    pub(crate) fn tracked_reduced_row_echelon_with_tolerance(
        self,
        tolerance: RankTolerance<T::Real>,
    ) -> ReducedRowEchelon<T> {
        let RowEchelon {
            form: mut ref_form,
            pivots,
            ..
        } = self.tracked_row_echelon_with_tolerance(tolerance);
        let cols = ref_form.cols;

        // Go backwards through the pivots: normalise row and eliminate above
        for &pivot in pivots.iter().rev() {
            let val = ref_form[pivot];

            // Normalise row

            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe {
                ref_form
                    .slice_unchecked_mut(pivot.0..pivot.0 + 1, pivot.1..cols)
                    .iter_mut()
                    .for_each(|x| *x /= val);
            }

            // Eliminate above
            let row =
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe { ref_form.slice_unchecked(pivot.0..pivot.0 + 1, pivot.1..cols) }
                .iter()
                .copied()
                .collect::<Vec<_>>();
            let col =
                // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
                unsafe { ref_form.slice_unchecked(0..pivot.0, pivot.1..pivot.1 + 1) }
                .iter()
                .copied()
                .collect::<Vec<_>>();

            // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
            unsafe {
                ref_form
                    .slice_unchecked_mut(0..pivot.0, pivot.1..cols)
                    .rank1_update_unchecked_mt(-T::one(), &col, &row, T::one());
            }
        }

        ReducedRowEchelon {
            form: ref_form,
            pivots,
        }
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod row_echelon_tests {
    use num::complex::Complex64;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::matrix::Matrix;

    #[test]
    fn empty_matrix_tests() {
        let matrices = vec![
            Matrix::<f64>::new(0, 0, vec![]).unwrap(),
            Matrix::<f64>::new(0, 5, vec![]).unwrap(),
            Matrix::<f64>::new(5, 0, vec![]).unwrap(),
        ];

        for m in matrices {
            assert!(m.is_row_echelon());
            assert!(m.is_reduced_row_echelon());
            assert_eq!(m.clone().row_echelon(), m);
            assert_eq!(m.clone().reduced_row_echelon(), m);

            let mc = m.into_complex();
            assert!(mc.is_row_echelon());
            assert!(mc.is_reduced_row_echelon());
            assert_eq!(mc.clone().row_echelon(), mc);
            assert_eq!(mc.clone().reduced_row_echelon(), mc);
        }
    }

    #[test]
    fn f64_row_echelon_predicates_cover_skipped_columns_and_zero_rows() {
        let valid = Matrix::<f64>::new(
            4,
            5,
            vec![
                0.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 4.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        assert!(valid.is_row_echelon());

        let zero_row_before_nonzero =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        assert!(!zero_row_before_nonzero.is_row_echelon());

        let repeated_pivot_column =
            Matrix::<f64>::new(2, 3, vec![1.0, 2.0, 0.0, 3.0, 4.0, 5.0]).unwrap();
        assert!(!repeated_pivot_column.is_row_echelon());
    }

    #[test]
    fn c64_row_echelon_predicate_handles_valid_skipped_columns() {
        let complex = Matrix::<Complex64>::new(
            3,
            4,
            vec![
                Complex64::ZERO,
                Complex64::new(1.0, 2.0),
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::new(3.0, 1.0),
                Complex64::new(4.0, -2.0),
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(complex.is_row_echelon());
    }

    #[test]
    fn f64_reduced_row_echelon_predicate_checks_pivot_columns() {
        let valid = Matrix::<f64>::new(
            3,
            5,
            vec![
                0.0, 1.0, 2.0, 0.0, 3.0, //
                0.0, 0.0, 0.0, 1.0, 4.0, //
                0.0, 0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        assert!(valid.is_reduced_row_echelon());

        let nonzero_above_pivot = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 0.0, 1.0]).unwrap();
        assert!(!nonzero_above_pivot.is_reduced_row_echelon());

        let nonzero_left_of_pivot =
            Matrix::<f64>::new(2, 3, vec![0.0, 1.0, 0.0, 1.0, 0.0, 1.0]).unwrap();
        assert!(!nonzero_left_of_pivot.is_reduced_row_echelon());
    }

    #[test]
    fn f64_reduced_row_echelon_predicate_rejects_non_unit_pivots() {
        let non_unit_pivot = Matrix::<f64>::new(1, 1, vec![2.0]).unwrap();
        assert!(!non_unit_pivot.is_reduced_row_echelon());
    }

    #[test]
    fn c64_reduced_row_echelon_predicate_rejects_non_unit_pivots() {
        let complex_non_unit_pivot =
            Matrix::<Complex64>::new(1, 1, vec![Complex64::new(0.0, 2.0)]).unwrap();
        assert!(!complex_non_unit_pivot.is_reduced_row_echelon());
    }

    #[test]
    fn f64_reduced_row_echelon_normalizes_single_row_inputs() {
        let one_row = Matrix::<f64>::new(1, 3, vec![0.0, 2.0, 4.0]).unwrap();
        assert!(one_row.clone().row_echelon().is_row_echelon());
        assert_eq!(
            one_row.reduced_row_echelon(),
            Matrix::new(1, 3, vec![0.0, 1.0, 2.0]).unwrap()
        );
    }

    #[test]
    fn f64_echelon_predicates_cover_single_column_inputs() {
        let one_column = Matrix::<f64>::new(3, 1, vec![0.0, 2.0, 4.0]).unwrap();
        assert!(!one_column.is_row_echelon());
        assert!(!one_column.is_reduced_row_echelon());

        let echelon_column = Matrix::<f64>::new(3, 1, vec![1.0, 0.0, 0.0]).unwrap();
        assert!(echelon_column.is_row_echelon());
        assert!(echelon_column.is_reduced_row_echelon());
    }

    #[test]
    fn c64_echelon_predicates_cover_rank_deficient_inputs() {
        let rank_deficient = Matrix::<Complex64>::new(
            3,
            4,
            vec![
                Complex64::new(0.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(4.0, 0.0),
                Complex64::new(6.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, 0.0),
                Complex64::new(3.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap();
        assert!(!rank_deficient.is_row_echelon());
        assert!(!rank_deficient.is_reduced_row_echelon());
    }

    #[test]
    fn f64_ref_test() {
        let input = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let ref_form = input.clone().row_echelon();
        assert!(ref_form.is_row_echelon());
        assert!(ref_form
            .reduced_row_echelon()
            .approx_eq(&input.reduced_row_echelon(), Tol::default()));
    }

    #[test]
    fn c64_ref_test() {
        let input = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(2.0, -5.0),
                Complex64::new(0.1, -3.5),
                Complex64::new(0.0, 1.0),
            ],
        )
        .unwrap();
        let ref_form = input.clone().row_echelon();
        assert!(ref_form.is_row_echelon());
        assert!(ref_form
            .reduced_row_echelon()
            .approx_eq(&input.reduced_row_echelon(), Tol::absolute(1e-10)));
    }

    #[test]
    fn f64_is_ref_test() {
        let not_ref = Matrix::<f64>::new(
            3,
            5,
            vec![
                0.5, -5.0, 1.2, -3.4, 1.2, 0.2, -2.0, 0.0, 0.2, 1.7, 0.0, -1.0, 0.0, -3.6, 1.1,
            ],
        )
        .unwrap();
        assert!(!not_ref.is_row_echelon());

        let ref_form = Matrix::<f64>::new(
            3,
            4,
            vec![1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 1.0, 3.0, 0.0, 0.0, 0.0, 1.0],
        )
        .unwrap();
        assert!(ref_form.is_row_echelon());

        let zero_row_before_nonzero =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).unwrap();
        assert!(!zero_row_before_nonzero.is_row_echelon());
    }

    #[test]
    fn c64_is_ref_test() {
        let not_ref = Matrix::<Complex64>::new(
            4,
            3,
            vec![
                Complex64::new(1.0, -2.0),
                Complex64::ZERO,
                Complex64::new(1.8, -3.1),
                Complex64::new(0.0, -0.0),
                Complex64::ZERO,
                Complex64::new(1.9, -2.1),
                Complex64::new(4.2, 3.0),
                Complex64::ZERO,
                Complex64::new(9.0, -2.2),
                Complex64::new(-1.5, 2.5),
                Complex64::ZERO,
                Complex64::new(8.0, -8.6),
            ],
        )
        .unwrap();
        assert!(!not_ref.is_row_echelon());

        let ref_form = Matrix::<Complex64>::new(
            5,
            3,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::new(3.0, 1.0),
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(ref_form.is_row_echelon());

        let zero_row_before_nonzero = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
            ],
        )
        .unwrap();
        assert!(!zero_row_before_nonzero.is_row_echelon());
    }

    #[test]
    fn f64_is_rref_test() {
        let valid =
            Matrix::<f64>::new(3, 3, vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]).unwrap();
        assert!(valid.is_reduced_row_echelon());

        let nonzero_above_pivot = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 0.0, 1.0]).unwrap();
        assert!(!nonzero_above_pivot.is_reduced_row_echelon());

        let non_unit_pivot = Matrix::<f64>::new(1, 1, vec![2.0]).unwrap();
        assert!(!non_unit_pivot.is_reduced_row_echelon());

        let all_zero_bottom = Matrix::<f64>::new(
            4,
            5,
            vec![
                1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0,
            ],
        )
        .unwrap();
        assert!(all_zero_bottom.is_reduced_row_echelon());

        let left_not_zero = Matrix::<f64>::new(
            3,
            4,
            vec![1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )
        .unwrap();
        assert!(!left_not_zero.is_reduced_row_echelon());
    }

    #[test]
    fn c64_is_rref_test() {
        let valid = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(valid.is_reduced_row_echelon());

        let non_unit_pivot =
            Matrix::<Complex64>::new(1, 1, vec![Complex64::new(0.0, 2.0)]).unwrap();
        assert!(!non_unit_pivot.is_reduced_row_echelon());

        let all_zero_bottom = Matrix::<Complex64>::new(
            4,
            5,
            vec![
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(all_zero_bottom.is_reduced_row_echelon());

        let left_not_zero = Matrix::<Complex64>::new(
            3,
            4,
            vec![
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
                Complex64::ONE,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ONE,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(!left_not_zero.is_reduced_row_echelon());
    }

    #[test]
    fn f64_rref_test() {
        let input = Matrix::<f64>::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        assert!(input
            .reduced_row_echelon()
            .approx_eq(&Matrix::identity(2), Tol::absolute(1e-10)));

        let one_row = Matrix::<f64>::new(1, 3, vec![0.0, 2.0, 4.0]).unwrap();
        assert_eq!(
            one_row.reduced_row_echelon(),
            Matrix::new(1, 3, vec![0.0, 1.0, 2.0]).unwrap()
        );
    }

    #[test]
    fn c64_rref_test() {
        let input = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(1.0, 2.0),
                Complex64::new(-4.0, 0.0),
                Complex64::new(3.0, 1.0),
                Complex64::new(2.0, -5.0),
                Complex64::new(0.1, -3.5),
                Complex64::new(0.0, 1.0),
            ],
        )
        .unwrap();
        let expected = Matrix::<Complex64>::new(
            3,
            3,
            vec![
                Complex64::ONE,
                Complex64::ZERO,
                Complex64 {
                    re: 0.2678687248670384,
                    im: -0.01050719937735134,
                },
                Complex64::ZERO,
                Complex64::ONE,
                Complex64 {
                    re: -0.6777792190945647,
                    im: -0.1186924374108186,
                },
                Complex64::ZERO,
                Complex64::ZERO,
                Complex64::ZERO,
            ],
        )
        .unwrap();
        assert!(input
            .reduced_row_echelon()
            .approx_eq(&expected, Tol::absolute(1e-15)));
    }

    #[test]
    fn row_echelon_f32_and_complex32() {
        use num::complex::Complex32;

        let m = Matrix::<f32>::new(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])
            .unwrap();
        assert!(m.clone().row_echelon().is_row_echelon());
        let reduced = m.reduced_row_echelon();
        assert!(reduced.is_reduced_row_echelon());
        assert!(reduced.approx_eq(&Matrix::identity(3), Tol::absolute(1e-5)));

        let c = Complex32::new;
        let mc = Matrix::new(
            2,
            2,
            vec![c(1.0, 1.0), c(2.0, 0.0), c(0.0, 1.0), c(1.0, -1.0)],
        )
        .unwrap();
        assert!(mc.clone().row_echelon().is_row_echelon());
        let reduced = mc.reduced_row_echelon();
        assert!(reduced.is_reduced_row_echelon());
        assert!(reduced.approx_eq(&Matrix::identity(2), Tol::absolute(1e-5)));
    }

    #[test]
    fn row_echelon_does_not_depend_on_scale() {
        let m = Matrix::<f64>::new(3, 3, vec![2.0, 1.0, -1.0, -3.0, -1.0, 2.0, -2.0, 1.0, 2.0])
            .unwrap();
        for scale in [1e-30, 1e30] {
            let scaled = m.clone() * scale;
            assert!(scaled.clone().row_echelon().is_row_echelon());
            let reduced = scaled.reduced_row_echelon();
            assert!(reduced.is_reduced_row_echelon());
            assert!(reduced.approx_eq(&Matrix::identity(3), Tol::absolute(1e-12)));
        }

        // A tiny entry is only treated as zero relative to the rest of the matrix.
        let tiny = Matrix::<f64>::new(2, 2, vec![1e-30, 0.0, 0.0, 1e-30]).unwrap();
        assert!(tiny.is_row_echelon());
        assert!(!tiny.is_reduced_row_echelon());
        let not_echelon = Matrix::<f64>::new(2, 2, vec![1e-30, 0.0, 1e-30, 0.0]).unwrap();
        assert!(!not_echelon.is_row_echelon());
    }
}
