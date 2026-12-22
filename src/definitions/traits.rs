//! Traits that the rest of the crate is built on.
//!
//! - Conversions: [`IntoTensor`], [`TryIntoTensor`], [`IntoMatrix`] and [`TryIntoMatrix`].
//! - Numeric element types: [`RealField`] for real numbers (`f32` and `f64`), and [`Scalar`]
//!   for real or complex numbers (`f32`, `f64`, `Complex32` and `Complex64`). The numerical
//!   routines, such as the decompositions, are generic over these.

use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;
use num::complex::ComplexFloat;
use num::traits::float::TotalOrder;
use num::traits::{FloatConst, NumAssign};
use num::{Complex, Float, NumCast, ToPrimitive};
use std::iter::Sum;
use std::ops::{Div, DivAssign, Mul, MulAssign};

/*
--------------------------------------------
* Tensor Conversion Traits
--------------------------------------------
*/

/// This trait allows you to specify that something can be infallibly converted into a tensor.
/// This automatically derives an implementation for `TryIntoTensor`.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::shape::Shape;
/// use tensor_math::definitions::traits::IntoTensor;
///
/// let tensor = vec![1, 2, 3].into_tensor();
/// assert_eq!(tensor.shape(), Shape::new(vec![3]));
/// ```
pub trait IntoTensor<T> {
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::traits::IntoTensor;
    ///
    /// let tensor = vec![1, 2].into_tensor();
    /// assert_eq!(tensor.elements(), &[1, 2]);
    /// ```
    fn into_tensor(self) -> Tensor<T>;
}

/// This trait allows you to specify that something can be fallibly converted into a tensor.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::traits::TryIntoTensor;
///
/// let tensor = vec![1, 2, 3].try_into_tensor().unwrap();
/// assert_eq!(tensor.elements(), &[1, 2, 3]);
/// ```
pub trait TryIntoTensor<T> {
    type Error;

    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::traits::TryIntoTensor;
    ///
    /// let tensor = vec![1, 2].try_into_tensor().unwrap();
    /// assert_eq!(tensor.elements(), &[1, 2]);
    /// ```
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::traits::TryIntoTensor;
    ///
    /// let tensor = vec![1, 2].try_into_tensor().unwrap();
    /// assert_eq!(tensor.elements(), &[1, 2]);
    /// ```
    fn try_into_tensor(self) -> Result<Tensor<T>, Self::Error>;
}

impl<T, O: IntoTensor<T>> TryIntoTensor<T> for O {
    type Error = ();

    fn try_into_tensor(self) -> Result<Tensor<T>, Self::Error> {
        Ok(self.into_tensor())
    }
}

/*
--------------------------------------------
* Matrix Conversion Traits
--------------------------------------------
*/

/// This trait allows you to specify that something can be infallibly converted into a matrix.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::traits::IntoMatrix;
/// use tensor_math::definitions::shape::Shape;
///
/// let matrix = vec![1, 2, 3].into_matrix();
/// assert_eq!(matrix.shape(), Shape::new(vec![1, 3]));
/// ```
pub trait IntoMatrix<T> {
    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::traits::IntoMatrix;
    ///
    /// let matrix = vec![1, 2].into_matrix();
    /// assert_eq!(matrix.elements(), &[1, 2]);
    /// ```
    fn into_matrix(self) -> Matrix<T>;
}

/// This trait allows you to specify that something can be fallibly converted into a matrix.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::definitions::shape::Shape;
/// use tensor_math::definitions::tensor::Tensor;
/// use tensor_math::definitions::traits::TryIntoMatrix;
///
/// let tensor = Tensor::new(Shape::new(vec![2, 2]), vec![1, 2, 3, 4]).unwrap();
/// let matrix = tensor.try_into_matrix().unwrap();
/// assert_eq!(matrix.shape(), Shape::new(vec![2, 2]));
///
/// let vector = Tensor::new(Shape::new(vec![4]), vec![1, 2, 3, 4]).unwrap();
/// assert!(matches!(
///     vector.try_into_matrix(),
///     Err(TensorErrors::RanksDoNotMatch(1, 2))
/// ));
/// ```
pub trait TryIntoMatrix<T> {
    type Error;

    /// # Examples
    ///
    /// ```
    /// use tensor_math::definitions::{shape::Shape, tensor::Tensor, traits::TryIntoMatrix};
    ///
    /// let tensor = Tensor::new(Shape::new(vec![1, 2]), vec![1, 2]).unwrap();
    /// assert_eq!(tensor.try_into_matrix().unwrap().elements(), &[1, 2]);
    /// ```
    fn try_into_matrix(self) -> Result<Matrix<T>, Self::Error>;
}

/*
--------------------------------------------
* Real and Complex float traits
--------------------------------------------
*/

/// This trait allows you to specify something is a real number.
///
/// It is automatically implemented for any type that is a [`Float`] with [`FloatConst`],
/// [`NumAssign`], [`TotalOrder`] and [`Sum`] that is also `Send + Sync`, such as `f32` and `f64`.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::traits::RealField;
///
/// fn hypotenuse<R: RealField>(a: R, b: R) -> R {
///     (a * a + b * b).sqrt()
/// }
///
/// assert_eq!(hypotenuse(3.0_f32, 4.0_f32), 5.0);
/// assert_eq!(hypotenuse(3.0_f64, 4.0_f64), 5.0);
///
/// // `FloatConst` gives access to constants such as pi.
/// fn half_turn<R: RealField>() -> R {
///     R::PI()
/// }
///
/// assert_eq!(half_turn::<f32>(), std::f32::consts::PI);
/// assert_eq!(half_turn::<f64>(), std::f64::consts::PI);
///
/// // `TotalOrder` gives a total ordering, even with NaNs, and `Sum` allows summing iterators.
/// fn largest<R: RealField>(values: &[R]) -> R {
///     values.iter().copied().max_by(|a, b| a.total_cmp(b)).unwrap()
/// }
///
/// fn total<R: RealField>(values: &[R]) -> R {
///     values.iter().copied().sum()
/// }
///
/// assert_eq!(largest(&[1.0_f32, 3.0, 2.0]), 3.0);
/// assert_eq!(total(&[1.0_f64, 3.0, 2.0]), 6.0);
/// ```
pub trait RealField: Float + FloatConst + NumAssign + TotalOrder + Sum + Send + Sync {}

// This just auto-implements RealField for any type that implements the required traits.
impl<T: Float + FloatConst + NumAssign + TotalOrder + Sum + Send + Sync> RealField for T {}

/// Converts a primitive number (such as an `f64` constant or a `usize` length) into the real
/// type `R`. This is the same as an `as` cast for `f64`.
///
/// # Panics
///
/// Panics if the value cannot be represented in `R`, which never happens for the conversions
/// between `f32`, `f64` and the primitive integer types.
pub(crate) fn real<R: NumCast>(value: impl ToPrimitive) -> R {
    <R as NumCast>::from(value).unwrap()
}

/// This trait allows you to specify something is a real or complex number.
///
/// It is implemented for `f32`, `f64` and `Complex<R>` where `R` is a [`RealField`]
/// (so `Complex32` and `Complex64`). The associated type `Real` is the underlying real type.
///
/// As well as arithmetic with itself, a `Scalar` can be multiplied and divided by its real type
/// (`x * r`, `x / r`, `x *= r`, `x /= r`), and iterators of scalars can be summed.
///
/// # Examples
///
/// ```
/// use num::complex::{Complex32, Complex64, ComplexFloat};
/// use tensor_math::definitions::traits::Scalar;
///
/// // Works for both real and complex, 32-bit and 64-bit.
/// fn squared_magnitude<T: Scalar>(x: T) -> T::Real {
///     (x * x.conj()).re()
/// }
///
/// assert_eq!(squared_magnitude(-3.0_f32), 9.0);
/// assert_eq!(squared_magnitude(Complex32::new(3.0, 4.0)), 25.0);
/// assert_eq!(squared_magnitude(Complex64::new(3.0, 4.0)), 25.0);
///
/// // Scaling by a real number and summing.
/// fn scaled_sum<T: Scalar>(values: &[T], factor: T::Real) -> T {
///     values.iter().map(|&x| x * factor).sum()
/// }
///
/// assert_eq!(scaled_sum(&[1.0_f32, 2.0], 2.0), 6.0);
/// assert_eq!(
///     scaled_sum(&[Complex64::new(1.0, 1.0), Complex64::new(0.0, 2.0)], 0.5),
///     Complex64::new(0.5, 1.5)
/// );
/// ```
///
/// # `IS_REAL`
///
/// [`Scalar::IS_REAL`] must be `true` exactly when the type has no imaginary part, i.e. when
/// [`ComplexFloat::conj`] is the identity and [`ComplexFloat::im`] is always zero. Generic
/// algorithms use it to skip work that only matters for complex numbers (for example copying a
/// vector just to conjugate it). It is set once per type and cannot change.
///
/// If you implement `Scalar` for your own type you must set it correctly: a wrong value makes
/// those algorithms return incorrect results. It is never relied on for memory safety.
///
/// ```
/// use num::Complex;
/// use tensor_math::definitions::traits::Scalar;
///
/// assert!(f32::IS_REAL && f64::IS_REAL);
/// assert!(!Complex::<f32>::IS_REAL && !Complex::<f64>::IS_REAL);
/// ```
pub trait Scalar:
    ComplexFloat<Real: RealField>
    + NumAssign
    + Mul<<Self as ComplexFloat>::Real, Output = Self>
    + Div<<Self as ComplexFloat>::Real, Output = Self>
    + MulAssign<<Self as ComplexFloat>::Real>
    + DivAssign<<Self as ComplexFloat>::Real>
    + Sum
    + Send
    + Sync
{
    /// Whether this type has no imaginary part. See the [trait documentation](Scalar#is_real).
    const IS_REAL: bool;

    /// Returns the squared magnitude `|x|²` as a real number, without taking a square root.
    /// For real numbers this is `x * x`, and for complex numbers it is `re² + im²`.
    ///
    /// # Examples
    ///
    /// ```
    /// use num::Complex;
    /// use tensor_math::definitions::traits::Scalar;
    ///
    /// assert_eq!(Scalar::norm_sqr(-3.0_f32), 9.0);
    /// assert_eq!(Scalar::norm_sqr(Complex::new(3.0_f64, 4.0)), 25.0);
    /// ```
    fn norm_sqr(self) -> Self::Real;

    /// Converts from the real type to the type.
    ///
    /// # Examples
    ///
    /// ```
    /// use num::Complex;
    /// use tensor_math::definitions::traits::Scalar;
    ///
    /// assert_eq!(f32::from_real(2.5), 2.5);
    /// assert_eq!(Complex::<f64>::from_real(2.5), Complex::new(2.5, 0.0));
    ///
    /// // Useful in generic code to lift a real number into the scalar type.
    /// fn scale<T: Scalar>(x: T, factor: T::Real) -> T {
    ///     x * T::from_real(factor)
    /// }
    ///
    /// assert_eq!(scale(Complex::new(1.0_f32, 2.0), 2.0), Complex::new(2.0, 4.0));
    /// ```
    fn from_real(r: Self::Real) -> Self;
    /// Converts from the real type to the strictly complex type.
    ///
    /// # Examples
    ///
    /// ```
    /// use num::Complex;
    /// use tensor_math::definitions::traits::Scalar;
    ///
    /// // Real numbers get a zero imaginary part.
    /// assert_eq!(3.0_f64.to_complex(), Complex::new(3.0, 0.0));
    /// assert_eq!(3.0_f32.to_complex(), Complex::new(3.0_f32, 0.0));
    ///
    /// // Complex numbers are returned unchanged.
    /// let z = Complex::new(1.0_f64, -2.0);
    /// assert_eq!(z.to_complex(), z);
    /// ```
    fn to_complex(self) -> Complex<Self::Real>;
}

impl<R: RealField> Scalar for Complex<R> {
    const IS_REAL: bool = false;

    fn norm_sqr(self) -> Self::Real {
        Complex::norm_sqr(&self)
    }

    fn from_real(r: Self::Real) -> Self {
        Complex::new(r, Self::Real::zero())
    }

    fn to_complex(self) -> Complex<Self::Real> {
        self
    }
}

macro_rules! impl_scalar_real {
    ($($t:ty),*) => {$(
        impl Scalar for $t {
            const IS_REAL: bool = true;
            fn norm_sqr(self) -> $t { self * self }
            fn from_real(r: $t) -> Self { r }
            fn to_complex(self) -> Complex<$t> { Complex::new(self, 0.0) }
        }
    )*};
}

impl_scalar_real!(f32, f64);
