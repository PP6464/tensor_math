//! Fast Fourier transforms, and FFT-based convolutions and correlations, of complex tensors and
//! matrices with any real component type (so `Complex32` and `Complex64` elements).
//!
//! These are only defined for complex values. To transform real values, convert them with
//! `into_complex` first:
//!
//! ```
//! use tensor_math::definitions::tensor::Tensor;
//! use tensor_math::shape;
//!
//! let real = Tensor::new(shape![4], vec![1.0_f64, 0.0, 0.0, 0.0]).unwrap();
//! let spectrum = real.into_complex().fft().unwrap();
//! assert!(spectrum.iter().all(|z| (z.re - 1.0).abs() < 1e-12 && z.im.abs() < 1e-12));
//! ```

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::shape::Shape;
use crate::definitions::tensor::Tensor;
use crate::definitions::traits::RealField;
use crate::definitions::transpose::Transpose;
use crate::math::fft_internals::FFTPlan;
use num::{Complex, Zero};
use rayon::iter::ParallelIterator;
use rayon::prelude::ParallelSliceMut;
use std::collections::HashSet;

/// `INVERSE` value for `transform_lanes` and `transform_tensor_axis`: the forward FFT.
const FFT_FORWARD: bool = false;
/// `INVERSE` value for `transform_lanes` and `transform_tensor_axis`: the inverse FFT.
const FFT_INVERSE: bool = true;

fn transform_lanes<R: RealField, const INVERSE: bool>(data: &mut [Complex<R>], lane_len: usize) {
    if lane_len == 0 || data.is_empty() {
        return;
    }

    let plan = FFTPlan::new(lane_len);
    let scratch_len = plan.scratch_len();
    data.par_chunks_mut(lane_len).for_each_init(
        || vec![Complex::zero(); scratch_len],
        |scratch, lane| {
            if INVERSE {
                plan.inverse(lane, scratch);
            } else {
                plan.forward(lane, scratch);
            }
        },
    );
}

fn transform_tensor_axis<R: RealField, const INVERSE: bool>(
    mut tensor: Tensor<Complex<R>>,
    axis: usize,
    op: &'static str,
) -> Result<Tensor<Complex<R>>, TensorErrors> {
    if tensor.rank() == 0 {
        return Err(TensorErrors::RankZero { op });
    }
    if axis >= tensor.rank() {
        return Err(TensorErrors::AxisOutOfBounds {
            axis,
            rank: tensor.rank(),
        });
    }

    let lane_len = tensor.shape()[axis];
    if lane_len == 0 || tensor.elements().is_empty() {
        return Ok(tensor);
    }

    if axis + 1 == tensor.rank() {
        transform_lanes::<R, INVERSE>(tensor.elements_mut(), lane_len);
    } else {
        let transpose = Transpose::identity(tensor.rank());
        // SAFETY: The last axis and requested axis are both below the nonzero tensor rank.
        let transpose = unsafe { transpose.swap_axes_unchecked(tensor.rank() - 1, axis) };
        let mut transposed =
            // SAFETY: The preceding check matches the permutation rank to the tensor rank.
            unsafe { tensor.transpose_unchecked_mt(&transpose) };
        transform_lanes::<R, INVERSE>(transposed.elements_mut(), lane_len);
        tensor =
            // SAFETY: The preceding check matches the permutation rank to the tensor rank.
            unsafe { transposed.transpose_unchecked_mt(&transpose.inverse()) };
    }

    Ok(tensor)
}

/*
--------------------------------------------
* Tensor FFT transforms
--------------------------------------------
*/

/// FFT, inverse FFT, and FFT-based correlation and convolution (complex tensors only).
impl<R: RealField> Tensor<Complex<R>> {
    /// Computes an FFT along a single axis.
    /// Fails if the tensor is rank zero or the axis is out of bounds.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft_single_axis(0).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft_single_axis(0).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn fft_single_axis(self, axis: usize) -> Result<Tensor<Complex<R>>, TensorErrors> {
        transform_tensor_axis::<R, FFT_FORWARD>(self, axis, "fft_single_axis")
    }

    /// Computes an FFT along a list of axes
    /// Fails if the tensor is rank zero or if any of the axes are out of bounds.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft_axes(&HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft_axes(&HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn fft_axes(mut self, axes: &HashSet<usize>) -> Result<Tensor<Complex<R>>, TensorErrors> {
        if self.rank() == 0 {
            return Err(TensorErrors::RankZero {
                op: "fft_single_axis",
            });
        }

        for &axis in axes {
            self = self.fft_single_axis(axis)?;
        }

        Ok(self)
    }

    /// Computes an FFT along all the axes.
    /// Fails if the tensor is rank zero.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft().unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft().unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn fft(self) -> Result<Tensor<Complex<R>>, TensorErrors> {
        let rank = self.rank();
        self.fft_axes(&(0..rank).collect())
    }

    /// Computes an inverse FFT along a single axis.
    /// Fails if the tensor is rank zero or the axis is out of bounds.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft_single_axis(0).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft_single_axis(0).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn ifft_single_axis(self, axis: usize) -> Result<Tensor<Complex<R>>, TensorErrors> {
        transform_tensor_axis::<R, FFT_INVERSE>(self, axis, "fft_single_axis")
    }

    /// Computes an inverse FFT along a list of axes
    /// Fails if the tensor is rank zero or if any of the axes are out of bounds.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft_axes(&HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft_axes(&HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn ifft_axes(mut self, axes: &HashSet<usize>) -> Result<Tensor<Complex<R>>, TensorErrors> {
        if self.rank() == 0 {
            return Err(TensorErrors::RankZero { op: "ifft_axes" });
        }

        for &axis in axes {
            self = self.ifft_single_axis(axis)?;
        }

        Ok(self)
    }

    /// Computes an inverse FFT along all the axes.
    /// Fails if the tensor is rank zero.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft().unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft().unwrap();
    /// assert_eq!(result.len(), 2);
    /// ```
    pub fn ifft(self) -> Result<Tensor<Complex<R>>, TensorErrors> {
        let rank = self.rank();
        self.ifft_axes(&(0..rank).collect())
    }

    /// Computes the correlation of this and another tensor along a specified list of axes.
    /// Fails if the tensors have different ranks, if non-correlation shapes do not match, or if the tensor is rank zero.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_corr_axes(one.clone(), &HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_corr_axes(one, &HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn fft_corr_axes(
        self,
        other: Tensor<Complex<R>>,
        axes: &HashSet<usize>,
    ) -> Result<Tensor<Complex<R>>, TensorErrors> {
        self.fft_conv_axes(other.flip_axes(axes)?, axes)
    }

    /// Computes the convolution of this and another tensor along a specified list of axes.
    /// Fails if the tensors have different ranks, if non-convolution shapes do not match, or if the tensor is rank zero.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_conv_axes(one.clone(), &HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_conv_axes(one, &HashSet::from([0])).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn fft_conv_axes(
        self,
        other: Tensor<Complex<R>>,
        axes: &HashSet<usize>,
    ) -> Result<Tensor<Complex<R>>, TensorErrors> {
        if self.rank() == 0 {
            return Err(TensorErrors::RankZero {
                op: "fft_conv_axes",
            });
        }
        // Check that the shapes match on all non-convolution axes
        if self.rank() != other.rank() {
            return Err(TensorErrors::RanksDoNotMatch(self.rank(), other.rank()));
        }

        let rank = self.rank();
        let k = axes.len();

        let mut perm_vec = Vec::with_capacity(rank);

        for i in 0..rank {
            if !axes.contains(&i) {
                if self.shape[i] != other.shape[i] {
                    return Err(TensorErrors::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: other.shape(),
                        op: "fft_conv_axes",
                    });
                }
                perm_vec.push(i);
            }
        }

        perm_vec.extend(axes);
        let perm = Transpose::new(&perm_vec)?;
        let inv_perm = perm.clone().inverse();

        // Pad the tensors as required
        let mut new_shape = self.shape().0.clone();

        for axis in axes {
            new_shape[*axis] += other.shape[*axis] - 1;
        }

        let new_shape = Shape::new(new_shape);

        let mut self_padded = Self::zeros(new_shape.clone());
        let mut other_padded = Self::zeros(new_shape);

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            self_padded
                .slice_unchecked_mut(
                    self.shape
                        .0
                        .iter()
                        .map(|x| 0..*x)
                        .collect::<Vec<_>>()
                        .as_slice(),
                )
                .set_all(&self)?;
            other_padded
                .slice_unchecked_mut(
                    other
                        .shape
                        .0
                        .iter()
                        .map(|x| 0..*x)
                        .collect::<Vec<_>>()
                        .as_slice(),
                )
                .set_all(&other)?;

            let self_fft = self_padded
                .transpose_unchecked_mt(&perm)
                .fft_axes(&(1..=k).map(|i| rank - i).collect())?;

            let other_fft = other_padded
                .transpose_unchecked_mt(&perm)
                .fft_axes(&(1..=k).map(|i| rank - i).collect())?;

            let res = self_fft * other_fft;

            res.ifft_axes(&(1..=k).map(|i| rank - i).collect())?
                .transpose_mt(&inv_perm)
        }
    }

    /// Computes the correlation of this and another tensor.
    /// Fails if the tensor is rank zero or if ranks do not match.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_corr(one.clone()).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_corr(one).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn fft_corr(self, other: Tensor<Complex<R>>) -> Result<Tensor<Complex<R>>, TensorErrors> {
        if self.rank() == 0 {
            return Err(TensorErrors::RankZero { op: "fft_corr" });
        }
        self.fft_conv(other.flip_mt())
    }

    /// Computes the convolution of this and another tensor.
    /// Fails if the tensor is rank zero or if ranks do not match.
    ///
    /// This is only defined for complex values: convert a real tensor with
    /// [`Tensor::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use std::collections::HashSet;
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_conv(one.clone()).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    ///
    /// ```
    /// use std::collections::HashSet;
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let one = Tensor::new(shape![2], vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_conv(one).unwrap();
    /// assert_eq!(result.len(), 3);
    /// ```
    pub fn fft_conv(self, other: Tensor<Complex<R>>) -> Result<Tensor<Complex<R>>, TensorErrors> {
        if self.rank() == 0 {
            return Err(TensorErrors::RankZero { op: "fft_conv" });
        }
        if self.rank() != other.rank() {
            return Err(TensorErrors::RanksDoNotMatch(self.rank(), other.rank()));
        }

        let mut new_shape = self.shape().0.clone();

        for (axis, new_shape_elem) in new_shape.iter_mut().enumerate() {
            *new_shape_elem += other.shape[axis] - 1;
        }

        let new_shape = Shape::new(new_shape);

        let mut self_padded = Self::zeros(new_shape.clone());
        let mut other_padded = Self::zeros(new_shape);

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            self_padded
                .slice_unchecked_mut(
                    self.shape
                        .0
                        .iter()
                        .map(|x| 0..*x)
                        .collect::<Vec<_>>()
                        .as_slice(),
                )
                .set_all(&self)?;
            other_padded
                .slice_unchecked_mut(
                    other
                        .shape
                        .0
                        .iter()
                        .map(|x| 0..*x)
                        .collect::<Vec<_>>()
                        .as_slice(),
                )
                .set_all(&other)?;
        }

        let self_fft = self_padded.fft()?;

        let other_fft = other_padded.fft()?;

        (self_fft * other_fft).ifft()
    }
}

/*
--------------------------------------------
* Matrix FFT transforms
--------------------------------------------
*/

/// FFT, inverse FFT, and FFT-based correlation and convolution (complex matrices only).
impl<R: RealField> Matrix<Complex<R>> {
    /// Computes the FFT along the rows
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft_rows();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft_rows();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn fft_rows(mut self) -> Matrix<Complex<R>> {
        let cols = self.cols;
        transform_lanes::<R, FFT_FORWARD>(self.elements_mut(), cols);
        self
    }

    /// Computes the FFT along the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft_cols();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft_cols();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn fft_cols(self) -> Matrix<Complex<R>> {
        let (rows, cols) = (self.rows, self.cols);
        let mut transposed = self.into_transpose_mt();
        transform_lanes::<R, FFT_FORWARD>(transposed.elements_mut(), rows);
        debug_assert_eq!((transposed.rows, transposed.cols), (cols, rows));
        transposed.into_transpose_mt()
    }

    /// Computes an FFT along the rows and the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.fft();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.fft();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn fft(self) -> Matrix<Complex<R>> {
        self.fft_rows().fft_cols()
    }

    /// Computes an IFFT along the rows
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft_rows();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft_rows();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn ifft_rows(mut self) -> Matrix<Complex<R>> {
        let cols = self.cols;
        transform_lanes::<R, FFT_INVERSE>(self.elements_mut(), cols);
        self
    }

    /// Computes an IFFT along the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft_cols();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft_cols();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn ifft_cols(self) -> Matrix<Complex<R>> {
        let (rows, cols) = (self.rows, self.cols);

        let mut transposed = self.into_transpose_mt();
        transform_lanes::<R, FFT_INVERSE>(transposed.elements_mut(), rows);
        debug_assert_eq!((transposed.rows, transposed.cols), (cols, rows));
        transposed.into_transpose_mt()
    }

    /// Computes an IFFT along the rows and the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.ifft();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.ifft();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn ifft(self) -> Matrix<Complex<R>> {
        self.ifft_rows().ifft_cols()
    }

    /// Computes convolution along the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_conv_cols(one.clone()).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_conv_cols(one).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn fft_conv_cols(
        self,
        other: Matrix<Complex<R>>,
    ) -> Result<Matrix<Complex<R>>, TensorErrors> {
        if self.cols != other.cols {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "fft_conv_cols",
            });
        }

        let (self_rows, self_cols) = (self.rows, self.cols);
        let (other_rows, other_cols) = (other.rows, other.cols);

        let self_padded = self.concat_along_cols(Self::zeros(other_rows - 1, self_cols))?;
        let other_padded = other.concat_along_cols(Self::zeros(self_rows - 1, other_cols))?;

        Ok((self_padded.fft_cols() * other_padded.fft_cols()).ifft_cols())
    }

    /// Computes correlation along the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_corr_cols(one.clone()).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_corr_cols(one).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 2));
    /// ```
    pub fn fft_corr_cols(
        self,
        other: Matrix<Complex<R>>,
    ) -> Result<Matrix<Complex<R>>, TensorErrors> {
        self.fft_conv_cols(other.flip_cols_mt())
    }

    /// Computes convolution along the rows
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_conv_rows(one.clone()).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_conv_rows(one).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    pub fn fft_conv_rows(
        self,
        other: Matrix<Complex<R>>,
    ) -> Result<Matrix<Complex<R>>, TensorErrors> {
        if self.rows != other.rows {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "fft_conv_rows",
            });
        }

        let (self_rows, self_cols) = (self.rows, self.cols);
        let (other_rows, other_cols) = (other.rows, other.cols);

        let self_padded = self.concat_along_rows(Self::zeros(self_rows, other_cols - 1))?;
        let other_padded = other.concat_along_rows(Self::zeros(other_rows, self_cols - 1))?;

        Ok((self_padded.fft_rows() * other_padded.fft_rows()).ifft_rows())
    }

    /// Computes correlation along the columns
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_corr_rows(one.clone()).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_corr_rows(one).unwrap();
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    pub fn fft_corr_rows(
        self,
        other: Matrix<Complex<R>>,
    ) -> Result<Matrix<Complex<R>>, TensorErrors> {
        self.fft_conv_rows(other.flip_rows_mt())
    }

    /// Computes convolution of two matrices
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_conv(one.clone());
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_conv(one);
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    pub fn fft_conv(self, other: Matrix<Complex<R>>) -> Matrix<Complex<R>> {
        let mut self_padded = Self::zeros(self.rows + other.rows - 1, self.cols + other.cols - 1);
        let mut other_padded = Self::zeros(self.rows + other.rows - 1, self.cols + other.cols - 1);

        // SAFETY: The selected ranges are within the dimensions established by the surrounding checks and loop bounds.
        unsafe {
            self_padded
                .slice_unchecked_mut(0..self.rows, 0..self.cols)
                .set_all(&self)
                .unwrap();
            other_padded
                .slice_unchecked_mut(0..other.rows, 0..other.cols)
                .set_all(&other)
                .unwrap();
        }

        (self_padded.fft() * other_padded.fft()).ifft()
    }

    /// Computes correlation of two matrices
    ///
    /// This is only defined for complex values: convert a real matrix with
    /// [`Matrix::into_complex`] first.
    ///
    /// # Examples
    /// ```
    /// use num::complex::Complex64;
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![Complex64::ONE, Complex64::ZERO]).unwrap();
    /// let result = one.clone().fft_corr(one.clone());
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    ///
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let one = Matrix::new(1, 2, vec![1.0, 0.0]).unwrap().into_complex();
    /// let result = one.clone().fft_corr(one);
    /// assert_eq!((result.rows(), result.cols()), (1, 3));
    /// ```
    pub fn fft_corr(self, other: Matrix<Complex<R>>) -> Matrix<Complex<R>> {
        self.fft_conv(other.flip_mt())
    }
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod fft_ops_tests {
    use num::complex::{Complex32, Complex64};
    use num::{FromPrimitive, Zero};
    use std::collections::HashSet;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::shape;

    #[test]
    fn fft_ops_fail_on_rank_zero_tensors() {
        let t_empty = Tensor::<Complex64>::new(shape![], vec![Complex64::zero()]).unwrap();
        let other = Tensor::<Complex64>::new(shape![], vec![Complex64::zero()]).unwrap();
        let axes = HashSet::from([0]);

        assert!(matches!(
            t_empty.clone().fft_single_axis(0),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().fft_axes(&axes),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().fft(),
            Err(TensorErrors::RankZero { .. })
        ));

        assert!(matches!(
            t_empty.clone().ifft_single_axis(0),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().ifft_axes(&axes),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().ifft(),
            Err(TensorErrors::RankZero { .. })
        ));

        assert!(matches!(
            t_empty.clone().fft_conv(other.clone()),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().fft_conv_axes(other.clone(), &axes),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().fft_corr(other.clone()),
            Err(TensorErrors::RankZero { .. })
        ));
        assert!(matches!(
            t_empty.clone().fft_corr_axes(other.clone(), &axes),
            Err(TensorErrors::AxisOutOfBounds { .. })
        ));
    }

    #[test]
    fn mat_fft() {
        let m1 = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, -1.0),
                Complex64::new(3.0, 2.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(1.0, -1.0),
                Complex64::new(2.0, -3.0),
            ],
        )
        .unwrap();
        let ans_cols = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(3.0, -2.0),
                Complex64::new(5.0, -1.0),
                Complex64::new(1.0, -1.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 5.0),
            ],
        )
        .unwrap();
        let ans_rows = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(6.0, 1.0),
                Complex64::new(-4.09807621, 0.3660254),
                Complex64::new(1.09807621, -1.3660254),
                Complex64::new(3.0, -3.0),
                Complex64::new(0.23205081, 3.8660254),
                Complex64::new(-3.23205081, 2.1339746),
            ],
        )
        .unwrap();
        let ans_entire = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(9.0, -2.0),
                Complex64::new(-3.8660254, 4.23205081),
                Complex64::new(-2.1339746, 0.76794919),
                Complex64::new(3.0, 4.0),
                Complex64::new(-4.33012702, -3.5),
                Complex64::new(4.33012702, -3.5),
            ],
        )
        .unwrap();

        let res_rows = m1.clone().fft_rows();
        let res_cols = m1.clone().fft_cols();
        let res_entire = m1.clone().fft();

        for i in 0..2 {
            for j in 0..3 {
                assert!(
                    (res_rows[(i, j)].re).approx_eq(&(ans_rows[(i, j)].re), Tol::absolute(1e-5))
                );
                assert!(
                    (res_rows[(i, j)].im).approx_eq(&(ans_rows[(i, j)].im), Tol::absolute(1e-5))
                );
                assert!(
                    (res_cols[(i, j)].re).approx_eq(&(ans_cols[(i, j)].re), Tol::absolute(1e-5))
                );
                assert!(
                    (res_cols[(i, j)].im).approx_eq(&(ans_cols[(i, j)].im), Tol::absolute(1e-5))
                );
                assert!((res_entire[(i, j)].re)
                    .approx_eq(&(ans_entire[(i, j)].re), Tol::absolute(1e-5)));
                assert!((res_entire[(i, j)].im)
                    .approx_eq(&(ans_entire[(i, j)].im), Tol::absolute(1e-5)));
            }
        }
    }

    #[test]
    fn mat_ifft() {
        let m1 = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(9.0, -2.0),
                Complex64::new(-3.8660254, 4.23205081),
                Complex64::new(-2.1339746, 0.76794919),
                Complex64::new(3.0, 4.0),
                Complex64::new(-4.33012702, -3.5),
                Complex64::new(4.33012702, -3.5),
            ],
        )
        .unwrap();

        let ans_cols = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(6.0, 1.0),
                Complex64::new(-4.09807621, 0.3660254),
                Complex64::new(1.09807621, -1.3660254),
                Complex64::new(3.0, -3.0),
                Complex64::new(0.23205081, 3.8660254),
                Complex64::new(-3.23205081, 2.1339746),
            ],
        )
        .unwrap();
        let ans_rows = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(1.0, 1.0),
                Complex64::new(3.0, -2.0),
                Complex64::new(5.0, -1.0),
                Complex64::new(1.0, -1.0),
                Complex64::new(1.0, 0.0),
                Complex64::new(1.0, 5.0),
            ],
        )
        .unwrap();
        let ans_entire = Matrix::<Complex64>::new(
            2,
            3,
            vec![
                Complex64::new(1.0, 0.0),
                Complex64::new(2.0, -1.0),
                Complex64::new(3.0, 2.0),
                Complex64::new(0.0, 1.0),
                Complex64::new(1.0, -1.0),
                Complex64::new(2.0, -3.0),
            ],
        )
        .unwrap();

        let res_rows = m1.clone().ifft_rows();
        let res_cols = m1.clone().ifft_cols();
        let res_entire = m1.clone().ifft();

        for i in 0..2 {
            for j in 0..3 {
                assert!(
                    (res_rows[(i, j)].re).approx_eq(&(ans_rows[(i, j)].re), Tol::absolute(1e-5))
                );
                assert!(
                    (res_rows[(i, j)].im).approx_eq(&(ans_rows[(i, j)].im), Tol::absolute(1e-5))
                );
                assert!(
                    (res_cols[(i, j)].re).approx_eq(&(ans_cols[(i, j)].re), Tol::absolute(1e-5))
                );
                assert!(
                    (res_cols[(i, j)].im).approx_eq(&(ans_cols[(i, j)].im), Tol::absolute(1e-5))
                );
                assert!((res_entire[(i, j)].re)
                    .approx_eq(&(ans_entire[(i, j)].re), Tol::absolute(1e-5)));
                assert!((res_entire[(i, j)].im)
                    .approx_eq(&(ans_entire[(i, j)].im), Tol::absolute(1e-5)));
            }
        }
    }

    #[test]
    fn tensor_fft() {
        let t1 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            (0..24)
                .map(|i| Complex64::new(i as f64, i as f64 * if i % 2 == 0 { 1.0 } else { -1.0 }))
                .collect(),
        )
        .unwrap();

        let ans_axes_1_2 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(28.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 28.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(92.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 92.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(156.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 156.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap();
        let ans_axis_0 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(24.0, 24.0),
                Complex64::new(27.0, -27.0),
                Complex64::new(30.0, 30.0),
                Complex64::new(33.0, -33.0),
                Complex64::new(36.0, 36.0),
                Complex64::new(39.0, -39.0),
                Complex64::new(42.0, 42.0),
                Complex64::new(45.0, -45.0),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
            ],
        )
        .unwrap();
        let ans_entire = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(276.0, -12.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-12.0, 276.0),
                Complex64::new(-24.0, -24.0),
                Complex64::new(-48.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -48.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-96.0, 55.42562584),
                Complex64::new(0.0, 0.0),
                Complex64::new(-55.42562584, -96.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-96.0, -55.42562584),
                Complex64::new(0.0, 0.0),
                Complex64::new(55.42562584, -96.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap();

        let res_axes_1_2 = t1.clone().fft_axes(&HashSet::from([1, 2])).unwrap();
        let res_axis_0 = t1.clone().fft_single_axis(0).unwrap();
        let res_entire = t1.clone().fft().unwrap();

        for i in 0..3 {
            for j in 0..2 {
                for k in 0..4 {
                    assert!((res_axes_1_2[&[i, j, k]].re)
                        .approx_eq(&(ans_axes_1_2[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_axes_1_2[&[i, j, k]].im)
                        .approx_eq(&(ans_axes_1_2[&[i, j, k]].im), Tol::absolute(1e-5)));
                    assert!((res_axis_0[&[i, j, k]].re)
                        .approx_eq(&(ans_axis_0[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_axis_0[&[i, j, k]].im)
                        .approx_eq(&(ans_axis_0[&[i, j, k]].im), Tol::absolute(1e-5)));
                    assert!((res_entire[&[i, j, k]].re)
                        .approx_eq(&(ans_entire[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_entire[&[i, j, k]].im)
                        .approx_eq(&(ans_entire[&[i, j, k]].im), Tol::absolute(1e-5)));
                }
            }
        }
    }

    #[test]
    fn tensor_ifft() {
        let ans_entire = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            (0..24)
                .map(|i| Complex64::new(i as f64, i as f64 * if i % 2 == 0 { 1.0 } else { -1.0 }))
                .collect(),
        )
        .unwrap();
        let ans_axis_0 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(28.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 28.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(92.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 92.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(156.0, -4.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-4.0, 156.0),
                Complex64::new(-8.0, -8.0),
                Complex64::new(-16.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -16.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap();
        let ans_axes_1_2 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(24.0, 24.0),
                Complex64::new(27.0, -27.0),
                Complex64::new(30.0, 30.0),
                Complex64::new(33.0, -33.0),
                Complex64::new(36.0, 36.0),
                Complex64::new(39.0, -39.0),
                Complex64::new(42.0, 42.0),
                Complex64::new(45.0, -45.0),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-18.92820323, -5.07179677),
                Complex64::new(-5.07179677, 18.92820323),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
                Complex64::new(-5.07179677, -18.92820323),
                Complex64::new(-18.92820323, 5.07179677),
            ],
        )
        .unwrap();
        let t1 = Tensor::<Complex64>::new(
            shape![3, 2, 4],
            vec![
                Complex64::new(276.0, -12.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-12.0, 276.0),
                Complex64::new(-24.0, -24.0),
                Complex64::new(-48.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, -48.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-96.0, 55.42562584),
                Complex64::new(0.0, 0.0),
                Complex64::new(-55.42562584, -96.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(-96.0, -55.42562584),
                Complex64::new(0.0, 0.0),
                Complex64::new(55.42562584, -96.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
                Complex64::new(0.0, 0.0),
            ],
        )
        .unwrap();

        let res_axes_1_2 = t1.clone().ifft_axes(&HashSet::from([1, 2])).unwrap();
        let res_axis_0 = t1.clone().ifft_single_axis(0).unwrap();
        let res_entire = t1.clone().ifft().unwrap();

        for i in 0..3 {
            for j in 0..2 {
                for k in 0..4 {
                    assert!((res_axes_1_2[&[i, j, k]].re)
                        .approx_eq(&(ans_axes_1_2[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_axes_1_2[&[i, j, k]].im)
                        .approx_eq(&(ans_axes_1_2[&[i, j, k]].im), Tol::absolute(1e-5)));
                    assert!((res_axis_0[&[i, j, k]].re)
                        .approx_eq(&(ans_axis_0[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_axis_0[&[i, j, k]].im)
                        .approx_eq(&(ans_axis_0[&[i, j, k]].im), Tol::absolute(1e-5)));
                    assert!((res_entire[&[i, j, k]].re)
                        .approx_eq(&(ans_entire[&[i, j, k]].re), Tol::absolute(1e-5)));
                    assert!((res_entire[&[i, j, k]].im)
                        .approx_eq(&(ans_entire[&[i, j, k]].im), Tol::absolute(1e-5)));
                }
            }
        }
    }

    #[test]
    fn invalid_tensor_fft_corr_conv_axes_different_ranks() {
        let t1 = Tensor::<Complex64>::new(
            shape![1, 2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let t2 = Tensor::<Complex64>::new(
            shape![2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();

        let err = t1
            .clone()
            .fft_conv_axes(t2.clone(), &HashSet::new())
            .unwrap_err();
        assert!(matches!(err, TensorErrors::RanksDoNotMatch(_, _)));
        let err = t1.fft_corr_axes(t2.clone(), &HashSet::new()).unwrap_err();
        assert!(matches!(err, TensorErrors::RanksDoNotMatch(_, _)));
    }

    #[test]
    fn invalid_tensor_fft_ifft_axis_out_of_bound() {
        let t1 = Tensor::<f64>::rand(shape![4, 2, 3]);

        let err = t1
            .clone()
            .map(Complex64::from)
            .fft_single_axis(4)
            .unwrap_err();
        assert!(matches!(err, TensorErrors::AxisOutOfBounds { .. }));

        let err = t1
            .clone()
            .map(Complex64::from)
            .ifft_single_axis(4)
            .unwrap_err();
        assert!(matches!(err, TensorErrors::AxisOutOfBounds { .. }));
    }

    #[test]
    fn invalid_tensor_fft_corr_conv_axes_incompatible_shapes() {
        let t1 = Tensor::<Complex64>::new(
            shape![1, 2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let t2 = Tensor::<Complex64>::new(
            shape![1, 3, 2],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let mut axes = HashSet::new();
        axes.insert(0);

        let err = t1.clone().fft_conv_axes(t2.clone(), &axes).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
        let err = t1.fft_corr_axes(t2.clone(), &axes).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
    }

    #[test]
    fn tensor_fft_corr_conv_axes() {
        let t1 = Tensor::<Complex64>::new(
            shape![4, 2, 3],
            (0..24)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();
        let t2 = Tensor::<Complex64>::new(
            shape![1, 2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: -x as f64,
                })
                .collect(),
        )
        .unwrap();
        let mut axes = HashSet::new();
        axes.insert(0);
        axes.insert(2);

        let res = t1.clone().fft_conv_axes(t2.clone(), &axes).unwrap();
        let res_corr = t1
            .fft_corr_axes(t2.flip_axes(&axes).unwrap(), &axes)
            .unwrap();

        let ans = Tensor::<Complex64>::new(
            shape![4, 2, 5],
            vec![
                0, 0, 2, 8, 8, 18, 48, 92, 80, 50, 0, 12, 38, 44, 32, 54, 132, 236, 188, 110, 0,
                24, 74, 80, 56, 90, 216, 380, 296, 170, 0, 36, 110, 116, 80, 126, 300, 524, 404,
                230,
            ]
            .iter()
            .map(|x| Complex64::from_f64(*x as f64).unwrap())
            .collect(),
        )
        .unwrap();

        assert!(res.approx_eq(&ans.clone(), Tol::absolute(1e-10)));
        assert!(res_corr.approx_eq(&ans, Tol::absolute(1e-10)));
    }

    #[test]
    fn invalid_tensor_fft_corr_conv_diff_ranks() {
        let t1 = Tensor::<Complex64>::new(
            shape![1, 2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let t2 = Tensor::<Complex64>::new(
            shape![2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();

        let err = t1.clone().fft_conv(t2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::RanksDoNotMatch(_, _)));
        let err = t1.fft_corr(t2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::RanksDoNotMatch(_, _)));
    }

    #[test]
    fn tensor_fft_conv() {
        let t1 = Tensor::<Complex64>::new(
            shape![4, 2, 3],
            (0..24)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();
        let t2 = Tensor::<Complex64>::new(
            shape![1, 2, 3],
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: -x as f64,
                })
                .collect(),
        )
        .unwrap();

        let res = t1.fft_conv(t2.clone()).unwrap();

        let ans = Tensor::<Complex64>::new(
            shape![4, 3, 5],
            vec![
                0, 0, 2, 8, 8, 0, 12, 40, 52, 40, 18, 48, 92, 80, 50, 0, 12, 38, 44, 32, 36, 108,
                220, 196, 124, 54, 132, 236, 188, 110, 0, 24, 74, 80, 56, 72, 204, 400, 340, 208,
                90, 216, 380, 296, 170, 0, 36, 110, 116, 80, 108, 300, 580, 484, 292, 126, 300,
                524, 404, 230,
            ]
            .iter()
            .map(|x| Complex64::from_f64(*x as f64).unwrap())
            .collect(),
        )
        .unwrap();

        assert!(res.approx_eq(&ans, Tol::absolute(1e-10)));
    }

    #[test]
    fn invalid_fft_mat_corr_conv_cols_different_cols() {
        let m1 = Matrix::<Complex64>::zeros(5, 1);
        let m2 = Matrix::<Complex64>::zeros(3, 2);

        let err = m1.clone().fft_conv_cols(m2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
        let err = m1.fft_corr_cols(m2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
    }

    #[test]
    fn invalid_fft_mat_corr_conv_rows_different_rows() {
        let m1 = Matrix::<Complex64>::zeros(2, 2);
        let m2 = Matrix::<Complex64>::zeros(1, 1);

        let err = m1.clone().fft_conv_rows(m2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
        let err = m1.fft_corr_rows(m2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
    }

    #[test]
    fn fft_mat_corr_conv_rows() {
        let m1 = Matrix::<Complex64>::new(
            3,
            2,
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let m2 = Matrix::<Complex64>::new(
            3,
            5,
            (0..15)
                .map(|x| Complex64 {
                    re: 0.0,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();

        let res = m1.clone().fft_conv_rows(m2.clone()).unwrap();
        let res_corr = m1.fft_corr_rows(m2.flip_rows_mt()).unwrap();

        let ans = Matrix::<Complex64>::new(
            3,
            6,
            vec![
                0, 0, 1, 2, 3, 4, 10, 27, 32, 37, 42, 27, 40, 94, 103, 112, 121, 70,
            ]
            .iter()
            .map(|x| Complex64 {
                re: 0.0,
                im: *x as f64,
            })
            .collect(),
        )
        .unwrap();

        assert!(ans.clone().approx_eq(&res, Tol::absolute(1e-10)));
        assert!(ans.approx_eq(&res_corr, Tol::absolute(1e-10)));
    }

    #[test]
    fn fft_mat_corr_conv_cols() {
        let m1 = Matrix::<Complex64>::new(
            2,
            3,
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let m2 = Matrix::<Complex64>::new(
            5,
            3,
            (0..15)
                .map(|x| Complex64 {
                    re: 0.0,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();

        let res = m1.clone().fft_conv_cols(m2.clone()).unwrap();
        let res_corr = m1.fft_corr_cols(m2.flip_cols().clone()).unwrap();

        let ans = Matrix::<Complex64>::new(
            6,
            3,
            vec![
                0, 1, 4, 0, 8, 20, 9, 23, 41, 18, 38, 62, 27, 53, 83, 36, 52, 70,
            ]
            .iter()
            .map(|x| Complex64 {
                re: 0.0,
                im: *x as f64,
            })
            .collect(),
        )
        .unwrap();

        assert!(ans.clone().approx_eq(&res, Tol::absolute(1e-10)));
        assert!(ans.approx_eq(&res_corr, Tol::absolute(1e-10)));
    }

    #[test]
    fn fft_mat_corr_conv() {
        let m1 = Matrix::<Complex64>::new(
            2,
            3,
            (0..6)
                .map(|x| Complex64 {
                    re: x as f64,
                    im: 0.0,
                })
                .collect(),
        )
        .unwrap();
        let m2 = Matrix::<Complex64>::new(
            5,
            3,
            (0..15)
                .map(|x| Complex64 {
                    re: 0.0,
                    im: x as f64,
                })
                .collect(),
        )
        .unwrap();

        let res = m1.clone().fft_conv(m2.clone());
        let res_corr = m1.fft_corr(m2.flip().clone());

        let ans = Matrix::<Complex64>::new(
            6,
            5,
            vec![
                0, 0, 1, 4, 4, 0, 6, 20, 26, 20, 9, 30, 65, 62, 41, 18, 54, 110, 98, 62, 27, 78,
                155, 134, 83, 36, 87, 154, 121, 70,
            ]
            .iter()
            .map(|x| Complex64 {
                re: 0.0,
                im: *x as f64,
            })
            .collect(),
        )
        .unwrap();

        assert!(ans.clone().approx_eq(&res_corr, Tol::absolute(1e-10)));
        assert!(ans.approx_eq(&res, Tol::absolute(1e-10)));
    }

    fn as_complex_tensor(values: &Tensor<f64>) -> Tensor<Complex64> {
        values.map_refs(|value| Complex64::new(*value, 0.0))
    }

    fn as_complex_matrix(values: &Matrix<f64>) -> Matrix<Complex64> {
        values.map_refs(|value| Complex64::new(*value, 0.0))
    }

    #[test]
    fn real_tensor_fft_and_ifft_variants_via_into_complex() {
        let values = Tensor::new(shape![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let complex_values = as_complex_tensor(&values);
        let axes = HashSet::from([1]);
        let no_axes = HashSet::new();

        assert!(values
            .clone()
            .into_complex()
            .fft_single_axis(0)
            .unwrap()
            .approx_eq(
                &complex_values.clone().fft_single_axis(0).unwrap(),
                Tol::absolute(1e-10)
            ));
        assert!(values
            .clone()
            .into_complex()
            .fft_axes(&axes)
            .unwrap()
            .approx_eq(
                &complex_values.clone().fft_axes(&axes).unwrap(),
                Tol::absolute(1e-10)
            ));
        assert!(values
            .clone()
            .into_complex()
            .fft()
            .unwrap()
            .approx_eq(&complex_values.clone().fft().unwrap(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .ifft_single_axis(1)
            .unwrap()
            .approx_eq(
                &complex_values.clone().ifft_single_axis(1).unwrap(),
                Tol::absolute(1e-10)
            ));
        assert!(values
            .clone()
            .into_complex()
            .ifft_axes(&axes)
            .unwrap()
            .approx_eq(
                &complex_values.clone().ifft_axes(&axes).unwrap(),
                Tol::absolute(1e-10)
            ));
        assert!(values.clone().into_complex().ifft().unwrap().approx_eq(
            &complex_values.clone().ifft().unwrap(),
            Tol::absolute(1e-10)
        ));
        assert!(values
            .clone()
            .into_complex()
            .fft_axes(&no_axes)
            .unwrap()
            .approx_eq(&complex_values.clone(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .ifft_axes(&no_axes)
            .unwrap()
            .approx_eq(&complex_values, Tol::absolute(1e-10)));
    }

    #[test]
    fn real_tensor_fft_convolution_and_correlation_variants_via_into_complex() {
        let lhs = Tensor::new(shape![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let rhs = Tensor::new(shape![2, 2], vec![2.0, 1.0, 0.0, 3.0]).unwrap();
        let lhs_complex = as_complex_tensor(&lhs);
        let rhs_complex = as_complex_tensor(&rhs);
        let axes = HashSet::from([1]);

        assert!((lhs
            .clone()
            .into_complex()
            .fft_conv_axes(rhs.clone().into_complex(), &axes)
            .unwrap())
        .approx_eq(
            &(lhs_complex
                .clone()
                .fft_conv_axes(rhs_complex.clone(), &axes)
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!((lhs
            .clone()
            .into_complex()
            .fft_corr_axes(rhs.clone().into_complex(), &axes)
            .unwrap())
        .approx_eq(
            &(lhs_complex
                .clone()
                .fft_corr_axes(rhs_complex.clone(), &axes)
                .unwrap()),
            Tol::absolute(1e-10)
        ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_conv(rhs.clone().into_complex())
            .unwrap()
            .approx_eq(
                &lhs_complex.clone().fft_conv(rhs_complex.clone()).unwrap(),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_corr(rhs.clone().into_complex())
            .unwrap()
            .approx_eq(
                &lhs_complex.fft_corr(rhs_complex).unwrap(),
                Tol::absolute(1e-10)
            ));
    }

    #[test]
    fn real_tensor_fft_variants_via_into_complex_preserve_errors() {
        let scalar = Tensor::new(shape![], vec![2.0]).unwrap();
        let scalar_other = Tensor::new(shape![], vec![1.0]).unwrap();
        let no_axes = HashSet::new();

        assert!(scalar.clone().into_complex().fft_single_axis(0).is_err());
        assert!(scalar.clone().into_complex().fft_axes(&no_axes).is_err());
        assert!(scalar.clone().into_complex().fft().is_err());
        assert!(scalar.clone().into_complex().ifft_single_axis(0).is_err());
        assert!(scalar.clone().into_complex().ifft_axes(&no_axes).is_err());
        assert!(scalar.clone().into_complex().ifft().is_err());
        assert!(scalar
            .clone()
            .into_complex()
            .fft_conv_axes(scalar_other.clone().into_complex(), &no_axes)
            .is_err());
        assert!(scalar
            .clone()
            .into_complex()
            .fft_corr_axes(scalar_other.clone().into_complex(), &no_axes)
            .is_err());
        assert!(scalar
            .clone()
            .into_complex()
            .fft_conv(scalar_other.clone().into_complex())
            .is_err());
        assert!(scalar
            .clone()
            .into_complex()
            .fft_corr(scalar_other.clone().into_complex())
            .is_err());

        let values = Tensor::new(shape![2, 3], vec![1.0; 6]).unwrap();
        assert!(matches!(
            values.clone().into_complex().fft_single_axis(2),
            Err(TensorErrors::AxisOutOfBounds { .. })
        ));
        assert!(matches!(
            values.clone().into_complex().ifft_single_axis(2),
            Err(TensorErrors::AxisOutOfBounds { .. })
        ));
        let mismatched_non_convolution_axis = Tensor::new(shape![3, 2], vec![1.0; 6]).unwrap();
        assert!(values
            .clone()
            .into_complex()
            .fft_conv_axes(
                mismatched_non_convolution_axis.clone().into_complex(),
                &HashSet::from([1])
            )
            .is_err());
        assert!(values
            .clone()
            .into_complex()
            .fft_corr_axes(
                mismatched_non_convolution_axis.clone().into_complex(),
                &HashSet::from([1])
            )
            .is_err());
    }

    #[test]
    fn real_matrix_fft_and_ifft_variants_via_into_complex() {
        let values = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let complex_values = as_complex_matrix(&values);

        assert!(values
            .clone()
            .into_complex()
            .fft_rows()
            .approx_eq(&complex_values.clone().fft_rows(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .fft_cols()
            .approx_eq(&complex_values.clone().fft_cols(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .fft()
            .approx_eq(&complex_values.clone().fft(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .ifft_rows()
            .approx_eq(&complex_values.clone().ifft_rows(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .ifft_cols()
            .approx_eq(&complex_values.clone().ifft_cols(), Tol::absolute(1e-10)));
        assert!(values
            .clone()
            .into_complex()
            .ifft()
            .approx_eq(&complex_values.ifft(), Tol::absolute(1e-10)));
    }

    #[test]
    fn real_matrix_fft_convolution_and_correlation_variants_via_into_complex() {
        let lhs = Matrix::new(2, 3, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let rhs_rows = Matrix::new(2, 2, vec![2.0, 1.0, 0.0, 3.0]).unwrap();
        let rhs_cols = Matrix::new(1, 3, vec![3.0, 1.0, 2.0]).unwrap();
        let rhs_all = Matrix::new(1, 2, vec![2.0, 1.0]).unwrap();
        let lhs_complex = as_complex_matrix(&lhs);

        assert!(lhs
            .clone()
            .into_complex()
            .fft_conv_cols(rhs_cols.clone().into_complex())
            .unwrap()
            .approx_eq(
                &(lhs_complex
                    .clone()
                    .fft_conv_cols(as_complex_matrix(&rhs_cols))
                    .unwrap()),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_corr_cols(rhs_cols.clone().into_complex())
            .unwrap()
            .approx_eq(
                &(lhs_complex
                    .clone()
                    .fft_corr_cols(as_complex_matrix(&rhs_cols))
                    .unwrap()),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_conv_rows(rhs_rows.clone().into_complex())
            .unwrap()
            .approx_eq(
                &(lhs_complex
                    .clone()
                    .fft_conv_rows(as_complex_matrix(&rhs_rows))
                    .unwrap()),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_corr_rows(rhs_rows.clone().into_complex())
            .unwrap()
            .approx_eq(
                &(lhs_complex
                    .clone()
                    .fft_corr_rows(as_complex_matrix(&rhs_rows))
                    .unwrap()),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_conv(rhs_all.clone().into_complex())
            .approx_eq(
                &lhs_complex.clone().fft_conv(as_complex_matrix(&rhs_all)),
                Tol::absolute(1e-10)
            ));
        assert!(lhs
            .clone()
            .into_complex()
            .fft_corr(rhs_all.clone().into_complex())
            .approx_eq(
                &lhs_complex.fft_corr(as_complex_matrix(&rhs_all)),
                Tol::absolute(1e-10)
            ));
    }

    #[test]
    fn real_matrix_fft_convolution_variants_via_into_complex_reject_incompatible_shapes() {
        let values = Matrix::new(2, 3, vec![1.0; 6]).unwrap();

        assert!(values
            .clone()
            .into_complex()
            .fft_conv_cols(Matrix::new(2, 2, vec![1.0; 4]).unwrap().into_complex())
            .is_err());
        assert!(values
            .clone()
            .into_complex()
            .fft_corr_cols(Matrix::new(2, 2, vec![1.0; 4]).unwrap().into_complex())
            .is_err());
        assert!(values
            .clone()
            .into_complex()
            .fft_conv_rows(Matrix::new(1, 3, vec![1.0; 3]).unwrap().into_complex())
            .is_err());
        assert!(values
            .clone()
            .into_complex()
            .fft_corr_rows(Matrix::new(1, 3, vec![1.0; 3]).unwrap().into_complex())
            .is_err());
    }

    #[test]
    fn complex32_fft_matches_complex64() {
        // Lengths 6 and 5 exercise both the radix-2 and the Bluestein paths.
        let values64 = Tensor::new(
            shape![6, 5],
            (0..30)
                .map(|i| Complex64::new((i as f64 * 0.7).sin(), (i as f64 * 0.3).cos()))
                .collect(),
        )
        .unwrap();
        let values32 = values64.map_refs(|x| Complex32::new(x.re as f32, x.im as f32));
        let to_64 = |t: Tensor<Complex32>| t.map_refs(|x| Complex64::new(x.re as f64, x.im as f64));

        assert!(to_64(values32.clone().fft().unwrap())
            .approx_eq(&values64.clone().fft().unwrap(), Tol::absolute(1e-4)));
        assert!(to_64(values32.clone().ifft().unwrap())
            .approx_eq(&values64.clone().ifft().unwrap(), Tol::absolute(1e-4)));
        assert!(values32
            .clone()
            .fft()
            .unwrap()
            .ifft()
            .unwrap()
            .approx_eq(&values32, Tol::absolute(1e-5)));

        let kernel64 = Tensor::new(
            shape![2, 3],
            vec![
                Complex64::new(1.0, 0.5),
                Complex64::new(-2.0, 0.0),
                Complex64::new(0.25, -1.0),
                Complex64::new(0.0, 3.0),
                Complex64::new(1.5, 1.5),
                Complex64::new(-0.5, 0.0),
            ],
        )
        .unwrap();
        let kernel32 = kernel64.map_refs(|x| Complex32::new(x.re as f32, x.im as f32));
        assert!(
            to_64(values32.clone().fft_conv(kernel32.clone()).unwrap()).approx_eq(
                &values64.clone().fft_conv(kernel64.clone()).unwrap(),
                Tol::absolute(1e-4)
            )
        );
        assert!(to_64(values32.fft_corr(kernel32).unwrap())
            .approx_eq(&values64.fft_corr(kernel64).unwrap(), Tol::absolute(1e-4)));
    }

    #[test]
    fn f32_matrix_fft_via_into_complex_matches_f64() {
        let values64 =
            Matrix::new(3, 4, (0..12).map(|i| (i as f64 * 1.3).sin()).collect()).unwrap();
        let values32 = values64.map_refs(|x| *x as f32);
        let to_64 = |m: Matrix<Complex32>| m.map_refs(|x| Complex64::new(x.re as f64, x.im as f64));

        assert!(to_64(values32.clone().into_complex().fft())
            .approx_eq(&values64.clone().into_complex().fft(), Tol::absolute(1e-4)));
        assert!(to_64(values32.into_complex().ifft_rows())
            .approx_eq(&values64.into_complex().ifft_rows(), Tol::absolute(1e-4)));
    }
}
