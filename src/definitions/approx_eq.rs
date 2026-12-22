//! Approximate equality for floating-point scalars, tensors and matrices: the [`ApproxEq`] trait
//! and the [`Tol`] tolerance it is checked against.
//!
//! Use [`Tol::eps`] for a tolerance relative to machine precision, or [`Tol::absolute`] for a
//! fixed one.

use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;
use crate::definitions::traits::{RealField, Scalar};
use num::complex::ComplexFloat;
use num::{Float, NumCast};

/// A tolerance for approximate comparisons, made of a relative and an absolute part.
///
/// A quantity `x` is considered negligible next to a reference magnitude `scale` if
/// `|x| <= max(abs, rel * scale)`. The relative part makes the tolerance grow with the size of
/// the numbers involved, while the absolute part makes sure that comparisons against zero
/// (where `rel * scale` would vanish) still behave sensibly.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::approx_eq::Tol;
///
/// let tol = Tol::<f64>::eps(4.0);
/// assert_eq!(tol.rel, 4.0 * f64::EPSILON);
/// assert_eq!(tol.abs, 4.0 * f64::MIN_POSITIVE);
///
/// // Works the same way for 32-bit floats.
/// let tol = Tol::<f32>::default();
/// assert_eq!(tol.rel, 16.0 * f32::EPSILON);
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tol<R> {
    /// The tolerance relative to the scale of the numbers being compared.
    pub rel: R,
    /// The tolerance that applies regardless of scale.
    pub abs: R,
    /// Whether two NaNs are considered equal by [`ApproxEq`]. For complex numbers a value is NaN
    /// if either part is NaN.
    pub equal_nan: bool,
}

/// Building tolerances and checking values against them.
impl<R: RealField> Tol<R> {
    /// Creates a tolerance of `n` machine epsilons relative, and `n` times the smallest normal
    /// number absolute.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::Tol;
    ///
    /// let tol = Tol::<f64>::eps(2.0);
    /// assert_eq!(tol.rel, 2.0 * f64::EPSILON);
    /// assert_eq!(tol.abs, 2.0 * f64::MIN_POSITIVE);
    /// ```
    pub fn eps(n: f64) -> Self {
        let n = <R as NumCast>::from(n).unwrap();
        Tol {
            rel: n * R::epsilon(),
            abs: n * R::min_positive_value(),
            equal_nan: false,
        }
    }

    /// Creates a purely absolute tolerance: only differences of at most `abs` are negligible,
    /// regardless of scale.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    ///
    /// let tol = Tol::absolute(1e-6);
    /// assert!(1e9_f64.approx_eq(&(1e9 + 1e-7), tol));
    /// assert!(!1e9_f64.approx_eq(&(1e9 + 1e-3), tol));
    /// ```
    pub fn absolute(abs: R) -> Self {
        Tol {
            rel: R::zero(),
            abs,
            equal_nan: false,
        }
    }

    /// Returns this tolerance with [`equal_nan`](Tol::equal_nan) set to the given value.
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    ///
    /// assert!(!f64::NAN.approx_eq(&f64::NAN, Tol::default()));
    /// assert!(f64::NAN.approx_eq(&f64::NAN, Tol::default().with_equal_nan(true)));
    ///
    /// // A NaN is still not equal to a number.
    /// assert!(!f64::NAN.approx_eq(&1.0, Tol::default().with_equal_nan(true)));
    /// ```
    pub fn with_equal_nan(mut self, equal_nan: bool) -> Self {
        self.equal_nan = equal_nan;
        self
    }

    /// Checks if `x` is negligible next to something of magnitude `scale`, i.e. if
    /// `|x| <= max(abs, rel * scale)`. This is a check relative to zero.
    ///
    /// To check whether two arbitrary numbers are close, check if their difference is negligible
    /// (this is what [`ApproxEq`] does).
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::Tol;
    ///
    /// let tol = Tol::<f64>::default();
    /// assert!(tol.negligible(1e-20, 1.0));
    /// assert!(!tol.negligible(1e-6, 1.0));
    ///
    /// // The same absolute value can be negligible next to a big scale, but not a small one.
    /// assert!(tol.negligible(1e-6, 1e12));
    /// assert!(!tol.negligible(1e-6, 1e-3));
    /// ```
    pub fn negligible(&self, x: R, scale: R) -> bool {
        Float::abs(x) <= self.abs.max(self.rel * scale)
    }
}

impl<R: RealField> Default for Tol<R> {
    /// 16 machine epsilons, see [`Tol::eps`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::Tol;
    ///
    /// let tol = Tol::<f64>::default();
    /// assert_eq!(tol, Tol::eps(16.0));
    /// assert!(!tol.equal_nan);
    /// ```
    fn default() -> Self {
        Self::eps(16.0)
    }
}

/// Approximate equality of two values within a [`Tol`].
///
/// It is implemented for every [`Scalar`] (real and complex floats of any width), and for
/// [`Tensor`]s and [`Matrix`]es of them (which must also have equal shapes). More precisely, the
/// scalar implementation covers every [`ComplexFloat`] whose real type is a [`RealField`], so in
/// code that is generic over `T: Scalar` it applies to both `T` and `T::Real`.
///
/// # Examples
///
/// ```
/// use num::complex::Complex32;
/// use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
/// use tensor_math::definitions::matrix::Matrix;
///
/// assert!(0.1_f64.approx_eq(&(0.3 - 0.2), Tol::default()));
/// assert!(!0.1_f64.approx_eq(&0.2, Tol::default()));
///
/// let z = Complex32::new(1.0, 2.0);
/// assert!(z.approx_eq(&Complex32::new(1.0, 2.0 + 1e-7), Tol::eps(16.0)));
///
/// let a = Matrix::new(1, 2, vec![1.0, 2.0]).unwrap();
/// let b = Matrix::new(1, 2, vec![1.0, 2.5]).unwrap();
/// assert!(a.approx_eq(&a.clone(), Tol::default()));
/// assert!(!a.approx_eq(&b, Tol::default()));
/// ```
pub trait ApproxEq<Rhs: ?Sized = Self> {
    /// The real type that the tolerance is expressed in.
    type Real: RealField;

    /// Checks if `self` and `other` are equal within the tolerance `tol`.
    ///
    /// For scalars this checks that `|self - other|` is negligible next to the larger of
    /// `|self|` and `|other|`, see [`Tol::negligible`].
    ///
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    /// use tensor_math::definitions::shape::Shape;
    /// use tensor_math::definitions::tensor::Tensor;
    ///
    /// // Scalars.
    /// assert!(1.0_f32.approx_eq(&(1.0 + 1e-7), Tol::default()));
    /// assert!(!1.0_f32.approx_eq(&1.1, Tol::default()));
    ///
    /// // Tensors must also have the same shape.
    /// let a = Tensor::new(Shape::new(vec![2]), vec![1.0, 2.0]).unwrap();
    /// let b = Tensor::new(Shape::new(vec![2]), vec![1.0, 2.0 + 1e-12]).unwrap();
    /// let c = Tensor::new(Shape::new(vec![1, 2]), vec![1.0, 2.0]).unwrap();
    /// assert!(!a.approx_eq(&b, Tol::default()));
    /// assert!(a.approx_eq(&b, Tol::absolute(1e-9)));
    /// assert!(!a.approx_eq(&c, Tol::default()));
    /// ```
    fn approx_eq(&self, other: &Rhs, tol: Tol<Self::Real>) -> bool;
}

// This is implemented for `ComplexFloat`s with a real `RealField` part rather than just for
// `Scalar`s, so that it also applies to `T::Real` in code that is generic over `T: Scalar`.
impl<T: ComplexFloat<Real: RealField>> ApproxEq for T {
    type Real = T::Real;

    fn approx_eq(&self, other: &T, tol: Tol<T::Real>) -> bool {
        if *self == *other {
            return true;
        }
        if tol.equal_nan && self.is_nan() && other.is_nan() {
            return true;
        }
        let diff = ComplexFloat::abs(*self - *other);
        let scale = ComplexFloat::abs(*self).max(ComplexFloat::abs(*other));
        tol.negligible(diff, scale)
    }
}

impl<T: Scalar> ApproxEq for Tensor<T> {
    type Real = T::Real;

    fn approx_eq(&self, other: &Self, tol: Tol<T::Real>) -> bool {
        self.shape == other.shape
            && self
                .elements
                .iter()
                .zip(other.elements.iter())
                .all(|(x, y)| x.approx_eq(y, tol))
    }
}

impl<T: Scalar> ApproxEq for Matrix<T> {
    type Real = T::Real;

    fn approx_eq(&self, other: &Self, tol: Tol<T::Real>) -> bool {
        self.rows == other.rows
            && self.cols == other.cols
            && self
                .elements
                .iter()
                .zip(other.elements.iter())
                .all(|(x, y)| x.approx_eq(y, tol))
    }
}

#[cfg(test)]
mod approx_eq_tests {
    use super::*;
    use crate::definitions::shape::Shape;
    use num::complex::{Complex32, Complex64};

    #[test]
    fn scalars_of_both_widths() {
        assert!(1.0_f32.approx_eq(&(1.0 + 1e-7), Tol::default()));
        assert!(!1.0_f32.approx_eq(&1.001, Tol::default()));
        assert!(1.0_f64.approx_eq(&(1.0 + 1e-15), Tol::default()));
        assert!(!1.0_f64.approx_eq(&1.001, Tol::default()));
        assert!(f64::INFINITY.approx_eq(&f64::INFINITY, Tol::default()));
        assert!(!f64::NAN.approx_eq(&f64::NAN, Tol::default()));
    }

    #[test]
    fn equal_nan_is_opt_in() {
        let tol = Tol::<f64>::default().with_equal_nan(true);
        assert!(f64::NAN.approx_eq(&f64::NAN, tol));
        assert!(!f64::NAN.approx_eq(&1.0, tol));
        assert!(!1.0_f64.approx_eq(&f64::NAN, tol));

        let z = Complex64::new(f64::NAN, 1.0);
        assert!(!z.approx_eq(&z, Tol::default()));
        assert!(z.approx_eq(&z, tol));

        let a = Matrix::new(1, 2, vec![1.0, f64::NAN]).unwrap();
        assert!(!a.approx_eq(&a.clone(), Tol::default()));
        assert!(a.approx_eq(&a.clone(), tol));
    }

    #[test]
    fn complex_scalars() {
        let z = Complex64::new(1.0, 2.0);
        assert!(z.approx_eq(&Complex64::new(1.0, 2.0 + 1e-15), Tol::default()));
        assert!(!z.approx_eq(&Complex64::new(1.0, 2.5), Tol::default()));
        let w = Complex32::new(1.0, 2.0);
        assert!(!w.approx_eq(&Complex32::new(1.5, 2.0), Tol::default()));
    }

    #[test]
    fn negligible_is_relative_to_scale() {
        let tol = Tol::<f64>::default();
        assert!(tol.negligible(0.0, 0.0));
        assert!(tol.negligible(1e-6, 1e12));
        assert!(!tol.negligible(1e-6, 1.0));
        assert!(Tol::absolute(1e-3).negligible(1e-4, 0.0));
    }

    #[test]
    fn tensors_and_matrices() {
        let a = Tensor::new(Shape::new(vec![2]), vec![1.0_f32, 2.0]).unwrap();
        let b = Tensor::new(Shape::new(vec![2]), vec![1.0_f32, 2.0 + 1e-6]).unwrap();
        let c = Tensor::new(Shape::new(vec![2]), vec![1.0_f32, 3.0]).unwrap();
        let d = Tensor::new(Shape::new(vec![1, 2]), vec![1.0_f32, 2.0]).unwrap();
        assert!(a.approx_eq(&b, Tol::default()));
        assert!(!a.approx_eq(&c, Tol::default()));
        assert!(!a.approx_eq(&d, Tol::default()));

        let m1 = Matrix::new(1, 1, vec![Complex32::new(1.0, 2.0)]).unwrap();
        let m2 = Matrix::new(1, 1, vec![Complex32::new(1.5, 2.0)]).unwrap();
        let m3 = Matrix::new(1, 2, vec![Complex32::new(1.0, 2.0); 2]).unwrap();
        assert!(m1.approx_eq(&m1.clone(), Tol::default()));
        assert!(!m1.approx_eq(&m2, Tol::default()));
        assert!(!m1.approx_eq(&m3, Tol::default()));
    }
}
