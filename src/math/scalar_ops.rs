//! Element-wise numeric functions for real and complex tensors and matrices.
//!
//! Most functions are provided for any [`Scalar`] element type (`f32`, `f64`, `Complex32` and
//! `Complex64`). A few only make sense for real values (such as `relu` and `softmax`) or for
//! complex values (`re` and `im`).
//!
//! ```
//! use tensor_math::definitions::tensor::Tensor;
//! use tensor_math::shape;
//!
//! let values = Tensor::new(shape![3], vec![0.0_f64, 1.0, 2.0]).unwrap();
//! assert_eq!(values.pow(2.0).elements(), &[0.0, 1.0, 4.0]);
//! ```
//!
//! ```
//! use num::complex::Complex64;
//! use tensor_math::definitions::tensor::Tensor;
//! use tensor_math::shape;
//!
//! let values = Tensor::new(shape![1], vec![Complex64::new(2.0, 3.0)]).unwrap();
//! assert_eq!(values.conj()[&[0]], Complex64::new(2.0, -3.0));
//! ```

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::tensor::Tensor;
use crate::definitions::traits::{real, RealField, Scalar};
use crate::definitions::transpose::Transpose;
use crate::utilities::internal_functions::sum_of_squares_mt;
use num::complex::ComplexFloat;
use num::traits::Pow;
use num::Complex;

/*
--------------------------------------------
* Helpers
--------------------------------------------
*/

/// `x` raised to the power 2 for real numbers, and `|x|` raised to the power 2 for complex
/// numbers, using `powf` in both cases.
fn squared_abs<T: Scalar>(x: T) -> T::Real {
    let two = real::<T::Real>(2.0);
    if T::IS_REAL {
        x.re().powf(two)
    } else {
        x.abs().powf(two)
    }
}

/*
--------------------------------------------
* Real tensor operations
--------------------------------------------
*/

/// Conversion to complex, and activation functions (real tensors only).
impl<R: RealField + Scalar> Tensor<R> {
    /// Converts this into a tensor of complex values, with zero imaginary parts.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.into_complex();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn into_complex(self) -> Tensor<Complex<R>> {
        self.par_map(Complex::from)
    }

    /// Computes the sigmoid function for each element.
    /// Sigmoid(x) = 1 / (1 + exp(-x))
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.sigmoid();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn sigmoid(self) -> Tensor<R> {
        ((-self).exp() + R::one()).recip()
    }

    /// Computes the ReLU function for each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.relu();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn relu(self) -> Tensor<R> {
        self.par_map(|x| if x > R::zero() { x } else { R::zero() })
    }

    /// Computes the leaky ReLU function for each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.leaky_relu(0.01);
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn leaky_relu(self, alpha: R) -> Tensor<R> {
        self.par_map(|x| if x > R::zero() { x } else { alpha * x })
    }

    /// Applies softmax to the tensor.
    /// May return `NaN` if the sum of exponents is zero or infinite.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let probabilities = Tensor::new(shape![2], vec![0.0_f64, 0.0])
    ///     .unwrap()
    ///     .softmax();
    /// assert_eq!(probabilities.elements(), &[0.5, 0.5]);
    /// ```
    pub fn softmax(self) -> Tensor<R> {
        let new = self.exp();
        let sum = new.sum();
        new / sum
    }
}

/*
--------------------------------------------
* Complex tensor operations
--------------------------------------------
*/

/// Real and imaginary parts (complex tensors only).
impl<R: RealField> Tensor<Complex<R>> {
    /// Gives the real parts of all the elements
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.re();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn re(self) -> Tensor<R> {
        self.par_map(|x| x.re)
    }

    /// Gives the imaginary parts of all the elements
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.im();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn im(self) -> Tensor<R> {
        self.par_map(|x| x.im)
    }
}

/*
--------------------------------------------
* Real and complex tensor operations
--------------------------------------------
*/

/// Element-wise maths functions, magnitudes and normalisation.
impl<T: Scalar> Tensor<T> {
    /// Exponentiates each element in the tensor
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.exp();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.exp();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn exp(self) -> Tensor<T> {
        self.par_map(|x| x.exp())
    }

    /// Computes the natural logarithm of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    /// For complex numbers, this uses the principal branch.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let logs = Tensor::new(shape![2], vec![1.0_f64, std::f64::consts::E])
    ///     .unwrap()
    ///     .ln();
    /// assert_eq!(logs[&[0]], 0.0);
    /// assert!((logs[&[1]] - 1.0).abs() < 1e-12);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.ln();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn ln(self) -> Tensor<T> {
        self.par_map(|x| x.ln())
    }

    /// Computes the log base n of each element in the tensor.
    /// This can return `NaN` for negative real inputs or invalid bases.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.log(10.0);
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log(10.0);
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn log(self, n: T::Real) -> Tensor<T> {
        self.par_map(|x| x.log(n))
    }

    /// Computes the log base 2 of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.log2();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log2();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn log2(self) -> Tensor<T> {
        self.par_map(|x| x.log2())
    }

    /// Computes the log base 10 of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.log10();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log10();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn log10(self) -> Tensor<T> {
        self.par_map(|x| x.log10())
    }

    /// Raises n to the power of each element.
    /// For real numbers this uses `powf` so beware of `NaN` values
    /// if you have a negative value raised to a non-integer power. For complex numbers this uses `powc`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.exp_base_n(2.0);
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.exp_base_n(Complex64::new(2.0, 0.0));
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn exp_base_n(self, n: T) -> Tensor<T>
    where
        T: Pow<T, Output = T>,
    {
        self.par_map(|x| n.pow(x))
    }

    /// Raises each element to the power of n.
    /// Like `exp_base_n` this can give `NaN` values if you aren't careful
    /// with what you are raising to which power (e.g. negative values to fractional powers).
    /// For real numbers this uses `powf`, and for complex numbers `powc`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.pow(2.0);
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.pow(Complex64::new(2.0, 0.0));
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn pow(self, n: T) -> Tensor<T>
    where
        T: Pow<T, Output = T>,
    {
        self.par_map(|x| x.pow(n))
    }

    /// Computes the sin of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.sin();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sin();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn sin(self) -> Tensor<T> {
        self.par_map(|x| x.sin())
    }

    /// Computes the cos of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.cos();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cos();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn cos(self) -> Tensor<T> {
        self.par_map(|x| x.cos())
    }

    /// Computes the tan of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.tan();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.tan();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn tan(self) -> Tensor<T> {
        self.par_map(|x| x.tan())
    }

    /// Computes the arcsin of each element.
    /// For real inputs, returns `NaN` if the input is outside the range [-1, 1].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.asin();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.asin();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn asin(self) -> Tensor<T> {
        self.par_map(|x| x.asin())
    }

    /// Computes the arccos of each element.
    /// For real inputs, returns `NaN` if the input is outside the range [-1, 1].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.acos();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.acos();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn acos(self) -> Tensor<T> {
        self.par_map(|x| x.acos())
    }

    /// Computes the atan of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.atan();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.atan();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn atan(self) -> Tensor<T> {
        self.par_map(|x| x.atan())
    }

    /// Computes the reciprocal of each element.
    /// Use in conjunction with trigonometric functions to get sec(x), coth(x) etc.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.recip();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.recip();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn recip(self) -> Tensor<T> {
        self.par_map(|x| x.recip())
    }

    /// Computes the sinh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.sinh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sinh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn sinh(self) -> Tensor<T> {
        self.par_map(|x| x.sinh())
    }

    /// Computes the cosh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.cosh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cosh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn cosh(self) -> Tensor<T> {
        self.par_map(|x| x.cosh())
    }

    /// Computes the tanh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.tanh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.tanh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn tanh(self) -> Tensor<T> {
        self.par_map(|x| x.tanh())
    }

    /// Computes the arsinh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.asinh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.asinh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn asinh(self) -> Tensor<T> {
        self.par_map(|x| x.asinh())
    }

    /// Computes the arcosh of each element.
    /// For real inputs, returns `NaN` if the input is less than 1.0.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.acosh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.acosh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn acosh(self) -> Tensor<T> {
        self.par_map(|x| x.acosh())
    }

    /// Computes the artanh of each element.
    /// For real inputs, returns `NaN` if the input is outside the range (-1, 1).
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.atanh();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.atanh();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn atanh(self) -> Tensor<T> {
        self.par_map(|x| x.atanh())
    }

    /// Computes the square root of every element.
    /// For real inputs, returns `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.sqrt();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sqrt();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn sqrt(self) -> Tensor<T> {
        self.par_map(|x| x.sqrt())
    }

    /// Computes the cube root of every element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.cbrt();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cbrt();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn cbrt(self) -> Tensor<T> {
        self.par_map(|x| x.cbrt())
    }

    /// Normalises the tensor so the sum of magnitudes is 1.
    /// May return `NaN` if the sum of magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.norm_l1();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.norm_l1();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn norm_l1(self) -> Tensor<T> {
        let mag = self.clone().par_map(|x| x.abs()).sum();
        self / T::from_real(mag)
    }

    /// Normalises the tensor so the sum of the squares of the magnitudes is 1.
    /// May return `NaN` if the sum of the squares of the magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.norm_l2();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.norm_l2();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn norm_l2(self) -> Tensor<T> {
        let mag = sum_of_squares_mt(&self.elements).norm();
        self / T::from_real(mag)
    }

    /// Conjugates every element. For real values this returns the input unchanged.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj();
    /// assert_eq!(result[&[0]], Complex64::new(1.0, -2.0));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![1], vec![Complex64::new(2.0, 3.0)]).unwrap();
    /// assert_eq!(values.conj()[&[0]], Complex64::new(2.0, -3.0));
    /// ```
    pub fn conj(self) -> Tensor<T> {
        if T::IS_REAL {
            self
        } else {
            self.par_map_refs(|x| x.conj())
        }
    }

    /// Returns the conjugate transpose. This uses the multithreaded
    /// implementation of `transpose`. For real values this is just the transpose.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::definitions::transpose::Transpose;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj_transpose_mt(&Transpose::identity(1)).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn conj_transpose_mt(self, transpose: &Transpose) -> Result<Tensor<T>, TensorErrors> {
        if T::IS_REAL {
            self.transpose_mt(transpose)
        } else {
            Ok(self.transpose_mt(transpose)?.par_map(|x| x.conj()))
        }
    }

    /// Returns the conjugate transpose. This uses the single-threaded
    /// implementation of `transpose`. For real values this is just the transpose.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::definitions::transpose::Transpose;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj_transpose(&Transpose::identity(1)).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn conj_transpose(self, transpose: &Transpose) -> Result<Tensor<T>, TensorErrors> {
        if T::IS_REAL {
            self.transpose(transpose)
        } else {
            Ok(self.transpose(transpose)?.par_map(|x| x.conj()))
        }
    }

    /// Computes the sum of the squares of the absolute values, then square roots the result
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.mag();
    /// assert!(result >= 0.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.mag();
    /// assert!(result >= 0.0);
    /// ```
    pub fn mag(self) -> T::Real {
        sum_of_squares_mt(&self.elements).norm()
    }

    /// Computes the sum of the squares of the absolute values
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.mag_2();
    /// assert!(result >= 0.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.mag_2();
    /// assert!(result >= 0.0);
    /// ```
    pub fn mag_2(self) -> T::Real {
        sum_of_squares_mt(&self.elements).norm_sqr()
    }

    /// Computes the absolute value of every element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![3], vec![1.0_f64, 4.0, 9.0]).unwrap();
    /// let result = values.abs();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.abs();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn abs(self) -> Tensor<T::Real> {
        self.par_map(|x| x.abs())
    }

    /// Computes the squared norms of each element, then divides by the sum of the squares of the magnitudes.
    /// May return `NaN` if the sum of the squares of the magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let probabilities = Tensor::new(shape![2], vec![3.0_f64, 4.0])
    ///     .unwrap()
    ///     .born_probabilities();
    /// assert_eq!(probabilities.elements(), &[0.36, 0.64]);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let values = Tensor::new(shape![2], vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.born_probabilities();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn born_probabilities(self) -> Tensor<T::Real> {
        let div_by = self.clone().mag_2();
        self.par_map(squared_abs) / div_by
    }
}

/*
--------------------------------------------
* Real matrix operations
--------------------------------------------
*/

/// Conversion to complex, and activation functions (real matrices only).
impl<R: RealField + Scalar> Matrix<R> {
    /// Converts this into a matrix of complex values, with zero imaginary parts.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.into_complex();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    pub fn into_complex(self) -> Matrix<Complex<R>> {
        self.par_map(Complex::from)
    }

    /// Computes the sigmoid function for each element.
    /// Sigmoid(x) = 1 / (1 + exp(-x))
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.sigmoid();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    pub fn sigmoid(self) -> Matrix<R> {
        ((-self).exp() + R::one()).recip()
    }

    /// Computes the ReLU function for each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.relu();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    pub fn relu(self) -> Matrix<R> {
        self.par_map(|x| if x > R::zero() { x } else { R::zero() })
    }

    /// Computes the leaky ReLU function for each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.leaky_relu(0.01);
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    pub fn leaky_relu(self, alpha: R) -> Matrix<R> {
        self.par_map(|x| if x > R::zero() { x } else { alpha * x })
    }

    /// Applies softmax to the tensor.
    /// May return `NaN` if the sum of exponents is zero or infinite.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.softmax();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    pub fn softmax(self) -> Matrix<R> {
        let new = self.exp();
        let sum = new.sum();
        new / sum
    }
}

/*
--------------------------------------------
* Complex matrix operations
--------------------------------------------
*/

/// Real and imaginary parts (complex matrices only).
impl<R: RealField> Matrix<Complex<R>> {
    /// Gives the real parts of all the elements
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.re();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn re(self) -> Matrix<R> {
        self.par_map(|x| x.re)
    }

    /// Gives the imaginary parts of all the elements
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.im();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn im(self) -> Matrix<R> {
        self.par_map(|x| x.im)
    }
}

/*
--------------------------------------------
* Real and complex matrix operations
--------------------------------------------
*/

/// Element-wise maths functions, magnitudes and normalisation.
impl<T: Scalar> Matrix<T> {
    /// Exponentiates each element in the tensor
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.exp();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.exp();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn exp(self) -> Matrix<T> {
        self.par_map(|x| x.exp())
    }

    /// Computes the natural logarithm of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    /// For complex numbers, this uses the principal branch.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.ln();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.ln();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn ln(self) -> Matrix<T> {
        self.par_map(|x| x.ln())
    }

    /// Computes the log base n of each element in the tensor.
    /// This can return `NaN` for negative real inputs or invalid bases.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.log(10.0);
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log(10.0);
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn log(self, n: T::Real) -> Matrix<T> {
        self.par_map(|x| x.log(n))
    }

    /// Computes the log base 2 of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.log2();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log2();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn log2(self) -> Matrix<T> {
        self.par_map(|x| x.log2())
    }

    /// Computes the log base 10 of each element in the tensor.
    /// For real inputs this can return `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.log10();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.log10();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn log10(self) -> Matrix<T> {
        self.par_map(|x| x.log10())
    }

    /// Raises n to the power of each element.
    /// For real numbers this uses `powf` so beware of `NaN` values
    /// if you have a negative value raised to a non-integer power. For complex numbers this uses `powc`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.exp_base_n(2.0);
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.exp_base_n(Complex64::new(2.0, 0.0));
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn exp_base_n(self, n: T) -> Matrix<T>
    where
        T: Pow<T, Output = T>,
    {
        self.par_map(|x| n.pow(x))
    }

    /// Raises each element to the power of n.
    /// Like `exp_base_n` this can give `NaN` values if you aren't careful
    /// with what you are raising to which power (e.g. negative values to fractional powers).
    /// For real numbers this uses `powf`, and for complex numbers `powc`.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.pow(2.0);
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.pow(Complex64::new(2.0, 0.0));
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn pow(self, n: T) -> Matrix<T>
    where
        T: Pow<T, Output = T>,
    {
        self.par_map(|x| x.pow(n))
    }

    /// Computes the sin of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.sin();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sin();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn sin(self) -> Matrix<T> {
        self.par_map(|x| x.sin())
    }

    /// Computes the cos of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.cos();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cos();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn cos(self) -> Matrix<T> {
        self.par_map(|x| x.cos())
    }

    /// Computes the tan of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.tan();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.tan();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn tan(self) -> Matrix<T> {
        self.par_map(|x| x.tan())
    }

    /// Computes the arcsin of each element.
    /// For real inputs, returns `NaN` if the input is outside the range [-1, 1].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.asin();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.asin();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn asin(self) -> Matrix<T> {
        self.par_map(|x| x.asin())
    }

    /// Computes the arccos of each element.
    /// For real inputs, returns `NaN` if the input is outside the range [-1, 1].
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.acos();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.acos();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn acos(self) -> Matrix<T> {
        self.par_map(|x| x.acos())
    }

    /// Computes the atan of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.atan();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.atan();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn atan(self) -> Matrix<T> {
        self.par_map(|x| x.atan())
    }

    /// Computes the reciprocal of each element.
    /// Use in conjunction with trigonometric functions to get sec(x), coth(x) etc.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.recip();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.recip();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn recip(self) -> Matrix<T> {
        self.par_map(|x| x.recip())
    }

    /// Computes the sinh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.sinh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sinh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn sinh(self) -> Matrix<T> {
        self.par_map(|x| x.sinh())
    }

    /// Computes the cosh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.cosh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cosh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn cosh(self) -> Matrix<T> {
        self.par_map(|x| x.cosh())
    }

    /// Computes the tanh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.tanh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.tanh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn tanh(self) -> Matrix<T> {
        self.par_map(|x| x.tanh())
    }

    /// Computes the arsinh of each element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.asinh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.asinh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn asinh(self) -> Matrix<T> {
        self.par_map(|x| x.asinh())
    }

    /// Computes the arcosh of each element.
    /// For real inputs, returns `NaN` if the input is less than 1.0.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.acosh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.acosh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn acosh(self) -> Matrix<T> {
        self.par_map(|x| x.acosh())
    }

    /// Computes the artanh of each element.
    /// For real inputs, returns `NaN` if the input is outside the range (-1, 1).
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.atanh();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.atanh();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn atanh(self) -> Matrix<T> {
        self.par_map(|x| x.atanh())
    }

    /// Computes the square root of every element.
    /// For real inputs, returns `NaN` for negative inputs.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.sqrt();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.sqrt();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn sqrt(self) -> Matrix<T> {
        self.par_map(|x| x.sqrt())
    }

    /// Computes the cube root of every element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.cbrt();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.cbrt();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn cbrt(self) -> Matrix<T> {
        self.par_map(|x| x.cbrt())
    }

    /// Normalises the tensor so the sum of magnitudes is 1.
    /// May return `NaN` if the sum of the magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.norm_l1();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.norm_l1();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn norm_l1(self) -> Matrix<T> {
        let mag = self.clone().par_map(|x| x.abs()).sum();
        self / T::from_real(mag)
    }

    /// Normalises the tensor so the sum of the squares of the magnitudes is 1.
    /// May return `NaN` if the sum of the squares of the magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.norm_l2();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.norm_l2();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn norm_l2(self) -> Matrix<T> {
        let mag = sum_of_squares_mt(&self.elements).norm();
        self / T::from_real(mag)
    }

    /// Conjugates every element. For real values this returns the input unchanged.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj();
    /// assert_eq!(result.rows(), 2);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(1, 1, vec![Complex64::new(2.0, 3.0)]).unwrap();
    /// assert_eq!(values.conj()[(0, 0)], Complex64::new(2.0, -3.0));
    /// ```
    pub fn conj(self) -> Matrix<T> {
        if T::IS_REAL {
            self
        } else {
            self.par_map_refs(|x| x.conj())
        }
    }

    /// Returns the conjugate transpose. This uses the multithreaded
    /// implementation of `transpose`. For real values this is just the transpose.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj_transpose_mt();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn conj_transpose_mt(self) -> Matrix<T> {
        if T::IS_REAL {
            self.into_transpose_mt()
        } else {
            self.into_transpose_mt().par_map(|x| x.conj())
        }
    }

    /// Returns the conjugate transpose. This uses the single-threaded
    /// implementation of `transpose`. For real values this is just the transpose.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.conj_transpose();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn conj_transpose(self) -> Matrix<T> {
        if T::IS_REAL {
            self.into_transpose()
        } else {
            self.into_transpose().par_map(|x| x.conj())
        }
    }

    /// Computes the sum of the squares of the absolute values, then square roots the result
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.mag();
    /// assert!(result >= 0.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.mag();
    /// assert!(result >= 0.0);
    /// ```
    pub fn mag(self) -> T::Real {
        sum_of_squares_mt(&self.elements).norm()
    }

    /// Computes the sum of the squares of the absolute values
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.mag_2();
    /// assert!(result >= 0.0);
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.mag_2();
    /// assert!(result >= 0.0);
    /// ```
    pub fn mag_2(self) -> T::Real {
        sum_of_squares_mt(&self.elements).norm_sqr()
    }

    /// Computes the absolute value of every element
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.abs();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.abs();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn abs(self) -> Matrix<T::Real> {
        self.par_map(|x| x.abs())
    }

    /// Computes the squared norms of each element, then divides by the square of the magnitude.
    /// May return `NaN` if the sum of the squares of the magnitudes is zero.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![1.0_f64, 2.0, 3.0, 4.0]).unwrap();
    /// let result = values.born_probabilities();
    /// assert_eq!((result.rows(), result.cols()), (2, 2));
    /// ```
    ///
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let values = Matrix::new(2, 2, vec![Complex64::new(1.0, 2.0), Complex64::ONE, Complex64::ZERO, Complex64::new(3.0, -1.0)]).unwrap();
    /// let result = values.born_probabilities();
    /// assert_eq!(result.rows(), 2);
    /// ```
    pub fn born_probabilities(self) -> Matrix<T::Real> {
        let div_by = self.clone().mag_2();
        self.par_map(squared_abs) / div_by
    }
}

#[cfg(test)]
mod f64_c64_ops_tests {
    use num::complex::{Complex64, ComplexFloat};
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::definitions::traits::{IntoMatrix, IntoTensor};
    use tensor_math::{shape, transpose};

    fn setup() -> (
        Tensor<f64>,
        Tensor<Complex64>,
        Matrix<f64>,
        Matrix<Complex64>,
    ) {
        let t1 = Tensor::new(shape![2, 3, 4], (0..24).map(f64::from).collect()).unwrap();
        let t2 = t1.map_refs(|&x| Complex64::new(x, x));

        let m1 = Matrix::new(6, 4, (0..24).map(f64::from).collect()).unwrap();
        let m2 = m1.map_refs(|&x| Complex64::new(x, -x));

        (t1, t2, m1, m2)
    }

    #[test]
    fn re() {
        let (_, t2, _, m2) = setup();

        let ans = (0..24)
            .map(f64::from)
            .collect::<Matrix<f64>>()
            .reshape(m2.rows(), m2.cols())
            .unwrap();

        assert_eq!(ans, m2.re());
        assert_eq!(ans.into_tensor().reshape(t2.shape()).unwrap(), t2.re());
    }

    #[test]
    fn im() {
        let (_, t2, _, m2) = setup();

        let ans = (0..24)
            .map(f64::from)
            .collect::<Matrix<f64>>()
            .reshape(m2.rows(), m2.cols())
            .unwrap();

        assert_eq!(ans, m2.im() * -1.0);
        assert_eq!(ans.into_tensor().reshape(t2.shape()).unwrap(), t2.im());
    }

    #[test]
    fn into_complex() {
        let (m1, _, t1, _) = setup();

        assert_eq!(m1.clone(), m1.into_complex().re());
        assert_eq!(t1.clone(), t1.into_complex().re());
    }

    #[test]
    fn test_trace() {
        let m1 = Matrix::<i32>::new(2, 2, (0..4).collect()).unwrap();
        assert_eq!(3, m1.trace().unwrap());
    }

    #[test]
    fn invalid_trace_non_square() {
        let m1 = Matrix::<i32>::new(2, 3, (0..6).collect()).unwrap();
        let err = m1.trace().unwrap_err();

        assert!(matches!(err, TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn normalised() {
        let t1 = Tensor::<f64>::new(
            shape![3, 3, 3],
            (0..27).map(|x| x as f64).collect::<Vec<f64>>(),
        )
        .unwrap();

        let t1_norm_l1 = t1.clone().norm_l1();
        let t1_norm_l2 = t1.norm_l2();

        let t1_norm_l1_ans = Tensor::<f64>::new(
            shape![3, 3, 3],
            (0..27).map(|x| (x as f64) / 351.0).collect::<Vec<f64>>(),
        )
        .unwrap();
        let t1_norm_l2_ans = Tensor::<f64>::new(
            shape![3, 3, 3],
            (0..27)
                .map(|x| (x as f64) / ComplexFloat::sqrt(6201.0))
                .collect::<Vec<f64>>(),
        )
        .unwrap();

        assert_eq!(t1_norm_l1, t1_norm_l1_ans);
        assert_eq!(t1_norm_l2, t1_norm_l2_ans);

        let t2 = Tensor::<Complex64>::new(
            shape![2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();

        let t2_norm_l1 = t2.clone().norm_l1();
        let t2_norm_l2 = t2.norm_l2();

        let t2_norm_l1_ans = Tensor::<Complex64>::new(
            shape![2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: (x as f64) / (15.0 * f64::sqrt(2.0)),
                    im: (x as f64) / (15.0 * f64::sqrt(2.0)),
                })
                .collect(),
        )
        .unwrap();
        let t2_norm_l2_ans = Tensor::<Complex64>::new(
            shape![2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: (x as f64) / ComplexFloat::sqrt(110.0),
                    im: (x as f64) / ComplexFloat::sqrt(110.0),
                })
                .collect(),
        )
        .unwrap();

        assert!(((t2_norm_l1_ans - t2_norm_l1).map(Complex64::abs).sum())
            .approx_eq(&0.0, Tol::absolute(1e-15)));
        assert!(((t2_norm_l2_ans - t2_norm_l2).map(Complex64::abs).sum())
            .approx_eq(&0.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn exp() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::exp(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::exp(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::exp(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::exp(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.exp().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.exp().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.exp().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.exp().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn ln() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::ln(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::ln(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::ln(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::ln(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.ln().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.ln().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.ln().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.ln().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn log() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::log(x, 5.0))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::log(x, 5.0))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::log(x, 5.0))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::log(x, 5.0))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.log(5.0).approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.log(5.0).approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.log(5.0).approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.log(5.0).approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn log2() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::log2(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::log2(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::log2(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::log2(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.log2().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.log2().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.log2().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.log2().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn log10() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::log10(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::log10(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::log10(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::log10(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.log10().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.log10().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.log10().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.log10().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn exp_base_n() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::powf(2.0, x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::powc(2.0.into(), x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::powf(2.0, x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::powc(2.0.into(), x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.exp_base_n(2.0).approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2
            .exp_base_n(2.0.into())
            .approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.exp_base_n(2.0).approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2
            .exp_base_n(2.0.into())
            .approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn pow() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::powf(x, 1.5))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::powf(x, 1.5))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::powf(x, 1.5))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::powf(x, 1.5))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.pow(1.5).approx_eq(&ans1, Tol::absolute(1e-10)));
        assert!(t2.pow(1.5.into()).approx_eq(&ans2, Tol::absolute(1e-10)));
        assert!(m1.pow(1.5).approx_eq(&ans3, Tol::absolute(1e-10)));
        assert!(m2.pow(1.5.into()).approx_eq(&ans4, Tol::absolute(1e-10)));
    }

    #[test]
    fn sin() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::sin(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::sin(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::sin(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::sin(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.sin().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.sin().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.sin().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.sin().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn cos() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::cos(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::cos(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::cos(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::cos(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.cos().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.cos().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.cos().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.cos().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn tan() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::tan(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::tan(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::tan(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::tan(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.tan().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.tan().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.tan().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.tan().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn asin() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| x.tanh().asin())
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| x.tanh().asin())
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| x.tanh().asin())
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| x.tanh().asin())
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.tanh().asin().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.tanh().asin().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.tanh().asin().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.tanh().asin().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn acos() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| x.tanh().acos())
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| x.tanh().acos())
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| x.tanh().acos())
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| x.tanh().acos())
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.tanh().acos().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.tanh().acos().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.tanh().acos().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.tanh().acos().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn atan() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::atan(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::atan(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::atan(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::atan(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.atan().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.atan().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.atan().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.atan().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn recip() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::recip(x + 1.0))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::recip(x + Complex64::ONE))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::recip(x + 1.0))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::recip(x + Complex64::ONE))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!((t1.clone().map(|x| x + 1.0).recip()).approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(
            (t2.clone().map(|x| x + Complex64::ONE).recip()).approx_eq(&ans2, Tol::absolute(1e-15))
        );
        assert!((m1.clone().map(|x| x + 1.0).recip()).approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(
            (m2.clone().map(|x| x + Complex64::ONE).recip()).approx_eq(&ans4, Tol::absolute(1e-15))
        );
    }

    #[test]
    fn sinh() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::sinh(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::sinh(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::sinh(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::sinh(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.sinh().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.sinh().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.sinh().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.sinh().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn cosh() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::cosh(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::cosh(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::cosh(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::cosh(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.cosh().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.cosh().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.cosh().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.cosh().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn tanh() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::tanh(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::tanh(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::tanh(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::tanh(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.tanh().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.tanh().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.tanh().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.tanh().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn asinh() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::asinh(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::asinh(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::asinh(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::asinh(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.asinh().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.asinh().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.asinh().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.asinh().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn acosh() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| (x + 1.0).acosh())
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| (x + 1.0).acosh())
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| (x + 1.0).acosh())
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| (x + 1.0).acosh())
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!((t1 + 1.0).acosh().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!((t2 + Complex64::ONE)
            .acosh()
            .approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!((m1 + 1.0).acosh().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!((m2 + Complex64::ONE)
            .acosh()
            .approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn atanh() {
        let (t1, t2, m1, m2) = setup();

        // Scale the inputs into the domain of the real `atanh` (outside of it the result is NaN,
        // which is never approximately equal to anything).
        let (t1, m1) = (t1 / 24.0, m1 / 24.0);
        let (t2, m2) = (
            t2 / Complex64::new(24.0, 0.0),
            m2 / Complex64::new(24.0, 0.0),
        );

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::atanh(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::atanh(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::atanh(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::atanh(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.atanh().approx_eq(&ans1, Tol::default()));
        assert!(t2.atanh().approx_eq(&ans2, Tol::default()));
        assert!(m1.atanh().approx_eq(&ans3, Tol::default()));
        assert!(m2.atanh().approx_eq(&ans4, Tol::default()));
    }

    #[test]
    fn sigmoid() {
        let (t1, _, m1, _) = setup();

        let ans = vec![
            6.14417460e-06,
            1.67014218e-05,
            4.53978687e-05,
            1.23394576e-04,
            3.35350130e-04,
            9.11051194e-04,
            2.47262316e-03,
            6.69285092e-03,
            1.79862100e-02,
            4.74258732e-02,
            1.19202922e-01,
            2.68941421e-01,
            5.00000000e-01,
            7.31058579e-01,
            8.80797078e-01,
            9.52574127e-01,
            9.82013790e-01,
            9.93307149e-01,
            9.97527377e-01,
            9.99088949e-01,
            9.99664650e-01,
            9.99876605e-01,
            9.99954602e-01,
            9.99983299e-01,
        ];

        assert!((t1.clone() - 12.0).sigmoid().approx_eq(
            &ans.clone().into_tensor().reshape(t1.shape()).unwrap(),
            Tol::absolute(1e-5)
        ));
        assert!((m1.clone() - 12.0).sigmoid().approx_eq(
            &(ans.into_matrix().reshape(m1.rows(), m1.cols()).unwrap()),
            Tol::absolute(1e-5)
        ));
    }

    #[test]
    fn relu() {
        let (t1, _, m1, _) = setup();

        let (ans1, ans2) = (
            t1.iter()
                .map(|&x| f64::max(f64::atanh(x), 0.0))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::max(f64::atanh(x), 0.0))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
        );

        assert!(t1.atanh().relu().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(m1.atanh().relu().approx_eq(&ans2, Tol::absolute(1e-15)));
    }

    #[test]
    fn leaky_relu() {
        let (t1, _, m1, _) = setup();

        let (ans1, ans2) = (
            t1.iter()
                .map(|&x| if x > 0.0 { x } else { 0.01 * x })
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| if x > 0.0 { x } else { 0.01 * x })
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
        );

        assert!(t1.leaky_relu(0.01).approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(m1.leaky_relu(0.01).approx_eq(&ans2, Tol::absolute(1e-15)));
    }

    #[test]
    fn softmax() {
        let (t1, _, m1, _) = setup();
        let t1_shape = t1.shape().clone();
        let (m1_rows, m1_cols) = (m1.rows(), m1.cols());

        let ans = vec![
            6.48674509e-11,
            1.76328013e-10,
            4.79309234e-10,
            1.30289758e-09,
            3.54164282e-09,
            9.62718331e-09,
            2.61693974e-08,
            7.11357975e-08,
            1.93367146e-07,
            5.25626399e-07,
            1.42880069e-06,
            3.88388295e-06,
            1.05574884e-05,
            2.86982290e-05,
            7.80098743e-05,
            2.12052824e-04,
            5.76419338e-04,
            1.56687021e-03,
            4.25919482e-03,
            1.15776919e-02,
            3.14714295e-02,
            8.55482149e-02,
            2.32544158e-01,
            6.32120559e-01,
        ];

        assert!(t1.softmax().approx_eq(
            &ans.clone().into_tensor().reshape(t1_shape.clone()).unwrap(),
            Tol::absolute(1e-5)
        ));
        assert!(m1.softmax().approx_eq(
            &(ans.clone().into_matrix().reshape(m1_rows, m1_cols).unwrap()),
            Tol::absolute(1e-5)
        ));
    }

    #[test]
    fn sqrt() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::sqrt(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::sqrt(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::sqrt(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::sqrt(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.sqrt().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.sqrt().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.sqrt().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.sqrt().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn cbrt() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| f64::cbrt(x))
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| Complex64::cbrt(x))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| f64::cbrt(x))
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| Complex64::cbrt(x))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.cbrt().approx_eq(&ans1, Tol::absolute(1e-15)));
        assert!(t2.cbrt().approx_eq(&ans2, Tol::absolute(1e-15)));
        assert!(m1.cbrt().approx_eq(&ans3, Tol::absolute(1e-15)));
        assert!(m2.cbrt().approx_eq(&ans4, Tol::absolute(1e-15)));
    }

    #[test]
    fn norm_l1() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| x / 276.0)
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| x / (276.0 * 2.0.sqrt()))
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| x / 276.0)
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| x / (276.0 * 2.0.sqrt()))
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.norm_l1().approx_eq(&ans1, Tol::absolute(1e-10)));
        assert!(t2.norm_l1().approx_eq(&ans2, Tol::absolute(1e-10)));
        assert!(m1.norm_l1().approx_eq(&ans3, Tol::absolute(1e-10)));
        assert!(m2.norm_l1().approx_eq(&ans4, Tol::absolute(1e-10)));
    }

    #[test]
    fn norm_l2() {
        let (t1, t2, m1, m2) = setup();

        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|&x| x / 4324.0.sqrt())
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|&x| x / 8648.0.sqrt())
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|&x| x / 4324.0.sqrt())
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|&x| x / 8648.0.sqrt())
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(t1.norm_l2().approx_eq(&ans1, Tol::absolute(1e-10)));
        assert!(t2.norm_l2().approx_eq(&ans2, Tol::absolute(1e-10)));
        assert!(m1.norm_l2().approx_eq(&ans3, Tol::absolute(1e-10)));
        assert!(m2.norm_l2().approx_eq(&ans4, Tol::absolute(1e-10)));
    }

    #[test]
    fn conj() {
        let (_, t2, _, m2) = setup();

        let ans1 = t2
            .iter()
            .map(Complex64::conj)
            .collect::<Tensor<_>>()
            .reshape(t2.shape())
            .unwrap();
        let ans2 = m2
            .iter()
            .map(Complex64::conj)
            .collect::<Matrix<_>>()
            .reshape(m2.rows(), m2.cols())
            .unwrap();

        assert_eq!(ans1, t2.conj());
        assert_eq!(ans2, m2.conj());
    }

    #[test]
    fn conj_transpose() {
        let (_, t2, _, m2) = setup();

        let transpose = transpose![1, 0, 2];

        let ans1 = t2
            .iter()
            .map(Complex64::conj)
            .collect::<Tensor<_>>()
            .reshape(t2.shape())
            .unwrap()
            .transpose(&transpose)
            .unwrap();
        let ans2 = m2
            .iter()
            .map(Complex64::conj)
            .collect::<Matrix<_>>()
            .reshape(m2.rows(), m2.cols())
            .unwrap()
            .transpose();

        assert_eq!(ans1, t2.clone().conj_transpose(&transpose).unwrap());
        assert_eq!(ans1, t2.clone().conj_transpose_mt(&transpose).unwrap());
        assert_eq!(ans2, m2.clone().conj_transpose());
        assert_eq!(ans2, m2.clone().conj_transpose_mt());
    }

    #[test]
    fn mag() {
        let (t1, t2, m1, m2) = setup();
        let (ans1, ans2, ans3, ans4) = (4324.0.sqrt(), 8648.0.sqrt(), 4324.0.sqrt(), 8648.0.sqrt());

        assert_eq!(ans1, t1.mag());
        assert_eq!(ans2, t2.mag());
        assert_eq!(ans3, m1.mag());
        assert_eq!(ans4, m2.mag());
    }

    #[test]
    fn mag_2() {
        let (t1, t2, m1, m2) = setup();
        let (ans1, ans2, ans3, ans4) = (4324.0, 8648.0, 4324.0, 8648.0);

        assert_eq!(ans1, t1.mag_2());
        assert_eq!(ans2, t2.mag_2());
        assert_eq!(ans3, m1.mag_2());
        assert_eq!(ans4, m2.mag_2());
    }

    #[test]
    fn abs() {
        let (t1, t2, m1, m2) = setup();

        assert_eq!(t1.clone().abs(), t1);
        assert_eq!(
            t2.clone().abs(),
            t2.iter()
                .map(|x| x.abs())
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap()
        );
        assert_eq!(m1.clone().abs(), m1);
        assert_eq!(
            m2.clone().abs(),
            m2.iter()
                .map(|x| x.abs())
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap()
        );
    }

    #[test]
    fn born_probabilities() {
        let (t1, t2, m1, m2) = setup();
        let (ans1, ans2, ans3, ans4) = (
            t1.iter()
                .map(|x| x * x / 4324.0)
                .collect::<Tensor<_>>()
                .reshape(t1.shape())
                .unwrap(),
            t2.iter()
                .map(|x| (x * x).abs() / 8648.0)
                .collect::<Tensor<_>>()
                .reshape(t2.shape())
                .unwrap(),
            m1.iter()
                .map(|x| x * x / 4324.0)
                .collect::<Matrix<_>>()
                .reshape(m1.rows(), m1.cols())
                .unwrap(),
            m2.iter()
                .map(|x| (x * x).abs() / 8648.0)
                .collect::<Matrix<_>>()
                .reshape(m2.rows(), m2.cols())
                .unwrap(),
        );

        assert!(ans1.approx_eq(&t1.born_probabilities(), Tol::default()));
        assert!(ans2.approx_eq(&t2.born_probabilities(), Tol::default()));
        assert!(ans3.approx_eq(&m1.born_probabilities(), Tol::default()));
        assert!(ans4.approx_eq(&m2.born_probabilities(), Tol::default()));
    }

    #[test]
    fn rank_0_tensor_ops() {
        let val = Complex64::new(3.0, 4.0);
        let t = Tensor::new(shape![], vec![val]).unwrap();

        // Real/Imag
        assert_eq!(t.clone().re().elements()[0], 3.0);
        assert_eq!(t.clone().im().elements()[0], 4.0);

        // Basic Math
        assert!(t.clone().exp().elements()[0]
            .re
            .approx_eq(&val.exp().re, Tol::absolute(1e-15)));
        assert!(t.clone().ln().elements()[0]
            .re
            .approx_eq(&val.ln().re, Tol::absolute(1e-15)));
        assert!(t.clone().sin().elements()[0]
            .re
            .approx_eq(&val.sin().re, Tol::absolute(1e-15)));
        assert!(t.clone().sqrt().elements()[0]
            .re
            .approx_eq(&val.sqrt().re, Tol::absolute(1e-15)));

        // Magnitude and Abs
        assert!(t.clone().mag().approx_eq(&5.0, Tol::absolute(1e-15)));
        assert!(t.clone().mag_2().approx_eq(&25.0, Tol::absolute(1e-15)));
        assert!(t.clone().abs().elements()[0].approx_eq(&5.0, Tol::absolute(1e-15)));

        // Born probabilities (rank 0 sum is just the value itself / mag_2)
        let prob = t.clone().born_probabilities();
        assert!(prob.elements()[0].approx_eq(&1.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn empty_tensor_matrix_ops() {
        let t_empty = Tensor::<f64>::new(shape![0], vec![]).unwrap();
        let m_empty = Matrix::<f64>::new(0, 0, vec![]).unwrap();

        // Mapping operations for f64
        assert_eq!(t_empty.clone().exp().elements().len(), 0);
        assert_eq!(t_empty.clone().ln().elements().len(), 0);
        assert_eq!(t_empty.clone().log(10.0).elements().len(), 0);
        assert_eq!(t_empty.clone().log2().elements().len(), 0);
        assert_eq!(t_empty.clone().log10().elements().len(), 0);
        assert_eq!(t_empty.clone().exp_base_n(2.0).elements().len(), 0);
        assert_eq!(t_empty.clone().pow(2.0).elements().len(), 0);
        assert_eq!(t_empty.clone().sin().elements().len(), 0);
        assert_eq!(t_empty.clone().cos().elements().len(), 0);
        assert_eq!(t_empty.clone().tan().elements().len(), 0);
        assert_eq!(t_empty.clone().asin().elements().len(), 0);
        assert_eq!(t_empty.clone().acos().elements().len(), 0);
        assert_eq!(t_empty.clone().atan().elements().len(), 0);
        assert_eq!(t_empty.clone().recip().elements().len(), 0);
        assert_eq!(t_empty.clone().sinh().elements().len(), 0);
        assert_eq!(t_empty.clone().cosh().elements().len(), 0);
        assert_eq!(t_empty.clone().tanh().elements().len(), 0);
        assert_eq!(t_empty.clone().asinh().elements().len(), 0);
        assert_eq!(t_empty.clone().acosh().elements().len(), 0);
        assert_eq!(t_empty.clone().atanh().elements().len(), 0);
        assert_eq!(t_empty.clone().sigmoid().elements().len(), 0);
        assert_eq!(t_empty.clone().relu().elements().len(), 0);
        assert_eq!(t_empty.clone().leaky_relu(0.1).elements().len(), 0);
        assert_eq!(t_empty.clone().sqrt().elements().len(), 0);
        assert_eq!(t_empty.clone().cbrt().elements().len(), 0);
        assert_eq!(t_empty.clone().abs().elements().len(), 0);
        assert_eq!(t_empty.clone().into_complex().elements().len(), 0);

        // Matrix f64 mapping
        assert_eq!(m_empty.clone().exp().elements().len(), 0);
        assert_eq!(m_empty.clone().sigmoid().elements().len(), 0);

        // Softmax on empty (nan sum usually, but check length)
        assert_eq!(t_empty.clone().softmax().elements().len(), 0);
        assert_eq!(m_empty.clone().softmax().elements().len(), 0);

        // Normalization on empty
        assert_eq!(t_empty.clone().norm_l1().elements().len(), 0);
        assert_eq!(t_empty.clone().norm_l2().elements().len(), 0);
        assert_eq!(t_empty.clone().born_probabilities().elements().len(), 0);

        // Reduction operations
        assert_eq!(t_empty.clone().mag(), 0.0);
        assert_eq!(t_empty.clone().mag_2(), 0.0);
        assert_eq!(m_empty.clone().mag(), 0.0);
        assert_eq!(m_empty.clone().mag_2(), 0.0);

        // Complex empty
        let t_c_empty = Tensor::<Complex64>::new(shape![0, 5], vec![]).unwrap();
        let m_c_empty = Matrix::<Complex64>::new(0, 0, vec![]).unwrap();

        assert_eq!(t_c_empty.clone().re().elements().len(), 0);
        assert_eq!(t_c_empty.clone().im().elements().len(), 0);
        assert_eq!(t_c_empty.clone().exp().elements().len(), 0);
        assert_eq!(t_c_empty.clone().conj().elements().len(), 0);
        assert_eq!(
            t_c_empty
                .clone()
                .conj_transpose(&transpose![1, 0])
                .unwrap()
                .len(),
            0
        );
        assert_eq!(m_c_empty.clone().conj_transpose().elements().len(), 0);
        assert_eq!(t_c_empty.clone().mag(), 0.0);
        assert_eq!(t_c_empty.clone().mag_2(), 0.0);
        assert_eq!(t_c_empty.clone().abs().elements().len(), 0);
        assert_eq!(t_c_empty.clone().born_probabilities().elements().len(), 0);
    }

    #[test]
    fn test_nan_returns() {
        // 1. ln on negative f64
        let t_neg = Tensor::new(shape![2], vec![-1.0, -2.0]).unwrap();
        assert!(t_neg.ln().elements().iter().all(|x| x.is_nan()));

        // 2. sqrt on negative f64
        let m_neg = Matrix::new(1, 2, vec![-4.0, -9.0]).unwrap();
        assert!(m_neg.sqrt().elements().iter().all(|x| x.is_nan()));

        // 3. inverse trig/hyperbolic out of range f64
        let t_range = Tensor::new(shape![1], vec![2.0]).unwrap();
        assert!(t_range.clone().asin().elements()[0].is_nan());
        assert!(t_range.acos().elements()[0].is_nan());

        let t_acosh = Tensor::new(shape![1], vec![0.5]).unwrap();
        assert!(t_acosh.acosh().elements()[0].is_nan());

        // 4. Born probabilities on zero tensors (f64 and Complex64)
        let t_zero_f = Tensor::new(shape![3], vec![0.0, 0.0, 0.0]).unwrap();
        assert!(t_zero_f.born_probabilities().iter().all(|x| x.is_nan()));

        let t_zero_c = Tensor::new(shape![2], vec![Complex64::ZERO, Complex64::ZERO]).unwrap();
        assert!(t_zero_c.born_probabilities().iter().all(|x| x.is_nan()));

        // 5. Normalization on zeros
        let m_zero_f = Matrix::new(2, 2, vec![0.0; 4]).unwrap();
        assert!(m_zero_f.clone().norm_l1().iter().all(|x| x.is_nan()));
        assert!(m_zero_f.norm_l2().elements().iter().all(|x| x.is_nan()));

        let m_zero_c = Matrix::new(2, 2, vec![Complex64::ZERO; 4]).unwrap();
        assert!(m_zero_c
            .norm_l1()
            .iter()
            .all(|x| x.re.is_nan() && x.im.is_nan()));
    }

    #[test]
    fn f32_elementwise_ops_use_the_unified_implementation() {
        use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
        use tensor_math::definitions::tensor::Tensor;
        use tensor_math::shape;

        let tol = Tol::absolute(1e-5);
        let values = Tensor::<f32>::new(shape![3], vec![-1.0, 0.5, 2.0]).unwrap();
        let expected = |f: fn(f32) -> f32| values.map_refs(|x| f(*x));

        assert!(values.clone().exp().approx_eq(&expected(f32::exp), tol));
        assert!(values.clone().sin().approx_eq(&expected(f32::sin), tol));
        assert!(values.clone().tanh().approx_eq(&expected(f32::tanh), tol));
        assert!(values.clone().cbrt().approx_eq(&expected(f32::cbrt), tol));
        assert!(values.clone().pow(2.0).approx_eq(&expected(|x| x * x), tol));
        assert!(values.clone().conj().approx_eq(&values, Tol::absolute(0.0)));
        assert!(values.clone().abs().approx_eq(&expected(f32::abs), tol));
        assert!(values.clone().mag_2().approx_eq(&5.25, tol));
        assert!(values.clone().mag().approx_eq(&5.25f32.sqrt(), tol));
        assert!(values
            .clone()
            .norm_l1()
            .approx_eq(&expected(|x| x / 3.5), tol));
        assert!(values
            .clone()
            .norm_l2()
            .approx_eq(&expected(|x| x / 5.25f32.sqrt()), tol));
        assert!(values
            .clone()
            .born_probabilities()
            .approx_eq(&expected(|x| x * x / 5.25), tol));
        assert!(values
            .clone()
            .sigmoid()
            .approx_eq(&expected(|x| 1.0 / (1.0 + (-x).exp())), tol));
        assert!(values
            .clone()
            .relu()
            .approx_eq(&expected(|x| x.max(0.0)), tol));
        let exp_sum = values.clone().exp().iter().sum::<f32>();
        assert!(values
            .clone()
            .softmax()
            .approx_eq(&values.map_refs(|x| x.exp() / exp_sum), tol));
    }

    #[test]
    fn complex32_elementwise_ops_use_the_unified_implementation() {
        use num::complex::Complex32;
        use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
        use tensor_math::definitions::tensor::Tensor;
        use tensor_math::shape;

        let tol = Tol::absolute(1e-5);
        let values = Tensor::new(
            shape![2],
            vec![Complex32::new(1.0, 2.0), Complex32::new(3.0, -1.0)],
        )
        .unwrap();
        let expected = |f: fn(Complex32) -> Complex32| values.map_refs(|x| f(*x));

        assert!(values
            .clone()
            .exp()
            .approx_eq(&expected(Complex32::exp), tol));
        assert!(values.clone().ln().approx_eq(&expected(Complex32::ln), tol));
        assert!(values
            .clone()
            .sqrt()
            .approx_eq(&expected(Complex32::sqrt), tol));
        assert!(values
            .clone()
            .conj()
            .approx_eq(&expected(|x| x.conj()), tol));
        assert!(values.clone().abs().approx_eq(
            &Tensor::new(shape![2], vec![5f32.sqrt(), 10f32.sqrt()]).unwrap(),
            tol
        ));
        assert!(values.clone().mag_2().approx_eq(&15.0, tol));
        assert!(values.clone().mag().approx_eq(&15f32.sqrt(), tol));
        assert!(values
            .clone()
            .norm_l2()
            .approx_eq(&expected(|x| x / 15f32.sqrt()), tol));
        assert!(values.clone().born_probabilities().approx_eq(
            &Tensor::new(shape![2], vec![5.0 / 15.0, 10.0 / 15.0]).unwrap(),
            tol
        ));
        assert!(values
            .clone()
            .re()
            .approx_eq(&Tensor::new(shape![2], vec![1.0, 3.0]).unwrap(), tol));
        assert!(values
            .im()
            .approx_eq(&Tensor::new(shape![2], vec![2.0, -1.0]).unwrap(), tol));
    }

    #[test]
    fn norms_do_not_overflow_or_underflow() {
        // The squares of these values overflow or underflow f32, but the norms do not.
        for scale in [1e25_f32, 1e-25] {
            let tensor = Tensor::new(shape![2], vec![3.0 * scale, 4.0 * scale]).unwrap();
            assert!(tensor
                .clone()
                .mag()
                .approx_eq(&(5.0 * scale), Tol::eps(4.0)));
            let normalised = tensor.norm_l2();
            assert!(normalised[&[0]].approx_eq(&0.6, Tol::eps(4.0)));
            assert!(normalised[&[1]].approx_eq(&0.8, Tol::eps(4.0)));

            let matrix = Matrix::new(1, 2, vec![3.0 * scale, 4.0 * scale]).unwrap();
            assert!(matrix
                .clone()
                .mag()
                .approx_eq(&(5.0 * scale), Tol::eps(4.0)));
            let normalised = matrix.norm_l2();
            assert!(normalised[(0, 0)].approx_eq(&0.6, Tol::eps(4.0)));
            assert!(normalised[(0, 1)].approx_eq(&0.8, Tol::eps(4.0)));
        }

        // The squared norm is only infinite when the result itself overflows.
        let tensor = Tensor::new(shape![2], vec![3e150, 4e150]).unwrap();
        assert!(tensor.mag_2().approx_eq(&2.5e301, Tol::eps(4.0)));
        let matrix = Matrix::new(1, 2, vec![3e150, 4e150]).unwrap();
        assert!(matrix.mag_2().approx_eq(&2.5e301, Tol::eps(4.0)));
        let matrix = Matrix::new(1, 2, vec![3e200, 4e200]).unwrap();
        assert_eq!(matrix.mag_2(), f64::INFINITY);
    }
}
