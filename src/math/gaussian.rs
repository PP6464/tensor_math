//! Gaussian (normal) distributions sampled onto a grid, and random sampling.
//!
//! - [`gaussian_pdf_single_sigma`], [`gaussian_pdf_multi_sigma`] and [`gaussian_pdf_cov_mat`]
//!   return a tensor of probability density values centred on the grid, using one standard
//!   deviation, one per axis, or a covariance matrix.
//! - [`gaussian_sample`] returns a tensor of random values with a Gaussian distribution,
//!   limited to a range `[min, max]` that is divided into 1001 evenly spaced values.

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::shape::Shape;
use crate::definitions::tensor::Tensor;
use crate::definitions::traits::{real, RealField, Scalar};
use num::Float;
use rand::distr::uniform::SampleUniform;
use rand::distr::weighted::{Weight, WeightedIndex};
use rand::distr::Distribution;

const GAUSSIAN_SAMPLE_INTERVALS: usize = 1000;

/*
--------------------------------------------
* Gaussian PDFs and sampling
--------------------------------------------
*/

/// Creates a tensor of values of the Gaussian pdf with a specified standard deviation.
/// The shape of the result is also specified by the user. The mean is the centre value,
/// but when tensors have an even number of elements in a certain axis, then the centre
/// is treated as being in between the two.
/// This fails if the standard deviation is not positive.
///
/// # Examples
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::math::gaussian::gaussian_pdf_single_sigma;
/// use tensor_math::shape;
///
/// let pdf = gaussian_pdf_single_sigma(1.0, shape![3]).unwrap();
/// assert!(pdf[&[1]] > pdf[&[0]]);
/// assert!(matches!(
///     gaussian_pdf_single_sigma(0.0, shape![3]),
///     Err(TensorErrors::NonPositiveSigma(_))
/// ));
/// ```
pub fn gaussian_pdf_single_sigma<R: RealField>(
    sigma: R,
    shape: Shape,
) -> Result<Tensor<R>, TensorErrors<R>> {
    if sigma <= R::zero() {
        return Err(TensorErrors::NonPositiveSigma(sigma));
    }

    let mut res = Tensor::<R>::zeros(shape.clone());

    if shape.element_count() == 0 {
        return Ok(res);
    }

    let two = real::<R>(2.0);

    let centre = shape
        .0
        .iter()
        .map(|x| real::<R>(x - 1) / two)
        .collect::<Vec<R>>();

    for (pos, val) in res.enumerated_iter_mut() {
        let exponent = -centre
            .iter()
            .zip(pos.iter())
            .map(|(x, y)| (*x - real::<R>(*y)).powi(2))
            .fold(R::zero(), R::add)
            / (two * sigma.powi(2));

        *val = R::exp(exponent) / (sigma * R::sqrt(two * R::PI())).powi(shape.rank() as i32)
    }

    Ok(res)
}

/// Creates a tensor of values of the Gaussian pdf with a specified list
/// of standard deviations, one for each axis of the tensor.
/// The shape of the result is also specified by the user. The mean is the centre value,
/// but when tensors have an even number of elements in a certain axis, then the centre
/// is treated as being in between the two.
/// This fails if any of the standard deviations are not positive.
///
/// # Examples
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::math::gaussian::gaussian_pdf_multi_sigma;
/// use tensor_math::shape;
///
/// let pdf = gaussian_pdf_multi_sigma(vec![1.0, 2.0], shape![3, 3]).unwrap();
/// assert_eq!(pdf.shape(), shape![3, 3]);
/// assert!(matches!(
///     gaussian_pdf_multi_sigma(vec![1.0], shape![3, 3]),
///     Err(TensorErrors::SigmaListLengthIncompatible(_, _))
/// ));
/// ```
pub fn gaussian_pdf_multi_sigma<R: RealField>(
    sigma: Vec<R>,
    shape: Shape,
) -> Result<Tensor<R>, TensorErrors<R>> {
    if sigma.len() != shape.rank() {
        return Err(TensorErrors::SigmaListLengthIncompatible(
            sigma.len(),
            shape.rank(),
        ));
    }

    if !sigma.iter().all(|x| x > &R::zero()) {
        return Err(TensorErrors::SigmaListNotAllPositive);
    }

    let mut res = Tensor::<R>::zeros(shape.clone());

    if shape.element_count() == 0 {
        return Ok(res);
    }

    let two = real::<R>(2.0);

    let centre = shape
        .0
        .iter()
        .map(|x| real::<R>(x - 1) / two)
        .collect::<Vec<R>>();

    for (pos, val) in res.enumerated_iter_mut() {
        let mut exponent = R::zero();

        for (i, s) in sigma.iter().enumerate() {
            exponent -= (real::<R>(pos[i]) - centre[i]).powi(2) / (two * *s * *s)
        }

        let mut denominator = R::one();

        for s in sigma.iter() {
            denominator *= *s * R::sqrt(two * R::PI());
        }

        *val = R::exp(exponent) / denominator;
    }

    Ok(res)
}

/// Creates a tensor of values with the specified shape where the values are sampled from a
/// Gaussian distribution. The min and max values allow you to specify the range of the outputs.
/// The possible outputs will be 1001 different outputs spaced evenly across the interval [min, max\].
/// This fails if the standard deviation is not positive or if `max <= min`.
///
/// # Examples
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::math::gaussian::gaussian_sample;
/// use tensor_math::shape;
///
/// let samples = gaussian_sample(1.0, shape![8], -2.0, 2.0).unwrap();
/// assert!(samples.iter().all(|x| (-2.0..=2.0).contains(x)));
/// assert!(matches!(
///     gaussian_sample(1.0, shape![1], 2.0, 2.0),
///     Err(TensorErrors::InvalidInterval { .. })
/// ));
/// ```
pub fn gaussian_sample<R: RealField + SampleUniform + Weight>(
    sigma: R,
    shape: Shape,
    min: R,
    max: R,
) -> Result<Tensor<R>, TensorErrors<R>> {
    if max <= min {
        return Err(TensorErrors::InvalidInterval { min, max });
    }

    if sigma <= R::zero() {
        return Err(TensorErrors::NonPositiveSigma(sigma));
    }

    let step_size = (max - min) / real::<R>(GAUSSIAN_SAMPLE_INTERVALS);

    let mut res = Tensor::<R>::zeros(shape.clone());

    if shape.element_count() == 0 {
        return Ok(res);
    }

    let two = real::<R>(2.0);

    let dist = WeightedIndex::new(
        (0..=GAUSSIAN_SAMPLE_INTERVALS)
            .map(|x| {
                R::exp(
                    -(real::<R>(x) - real::<R>(GAUSSIAN_SAMPLE_INTERVALS) / two).powi(2)
                        / (two * sigma.powi(2)),
                )
            })
            .collect::<Vec<R>>(),
    )
    .unwrap();
    let mut rng = rand::rng();

    for val in res.iter_mut() {
        let index = real::<R>(dist.sample(&mut rng));
        *val = min + index * step_size;
    }

    Ok(res)
}

/*
--------------------------------------------
* Covariance Gaussian PDF
--------------------------------------------
*/

/// Creates a tensor of values of the Gaussian pdf with a specified covariance matrix.
/// The shape of the result is also specified by the user. The mean is the centre value,
/// but when tensors have an even number of elements in a certain axis, then the centre
/// is treated as being in between the two.
/// This fails if the standard deviation matrix is not positive definite.
///
/// # Examples
/// ```
/// use tensor_math::definitions::matrix::Matrix;
/// use tensor_math::math::gaussian::gaussian_pdf_cov_mat;
/// use tensor_math::shape;
///
/// let covariance = Matrix::new(2, 2, vec![1.0, 0.0, 0.0, 1.0]).unwrap();
/// let pdf = gaussian_pdf_cov_mat(covariance, shape![3, 3]).unwrap();
/// assert_eq!(pdf.shape(), shape![3, 3]);
/// ```
pub fn gaussian_pdf_cov_mat<R: RealField + Scalar>(
    sigma: Matrix<R>,
    shape: Shape,
) -> Result<Tensor<R>, TensorErrors> {
    let ord = sigma.square_order()?;

    if ord != shape.rank() {
        return Err(TensorErrors::RanksDoNotMatch(ord, shape.rank()));
    }

    if let Err(TensorErrors::NonPositiveDefiniteMatrix) = sigma.clone().cholesky() {
        return Err(TensorErrors::CovMatNotPositiveDefinite);
    }

    let mut res = Tensor::<R>::zeros(shape.clone());

    if shape.element_count() == 0 {
        return Ok(res);
    }

    let sigma_inv = sigma.clone().inv()?;

    let (half, two) = (real::<R>(0.5), real::<R>(2.0));

    let centre = shape
        .0
        .iter()
        .map(|x| real::<R>(x - 1) / two)
        .collect::<Vec<R>>();

    let denom = Float::powf(two * R::PI(), half * real::<R>(ord)) * Float::sqrt(sigma.det()?);

    for (pos, val) in res.enumerated_iter_mut() {
        let offset = pos
            .iter()
            .zip(centre.iter())
            .map(|(i, j)| real::<R>(*i) - *j)
            .collect::<Matrix<R>>();

        let offset_t = offset.transpose_mt();

        let exponent = -half * offset.mat_mul_mt(&sigma_inv.mat_mul_mt(&offset_t)?)?[(0, 0)];

        *val = Float::exp(exponent) / denom;
    }

    Ok(res)
}

/*
--------------------------------------------
* Tests
--------------------------------------------
*/

#[cfg(test)]
mod gaussian_distribution_tests {
    use std::f64::consts::PI;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::math::gaussian::{
        gaussian_pdf_cov_mat, gaussian_pdf_multi_sigma, gaussian_pdf_single_sigma, gaussian_sample,
    };
    use tensor_math::shape;

    #[test]
    fn rand_gaussian_sample() {
        let t1 = gaussian_sample(1.0, shape![3, 3, 3], -10.0, 10.0).unwrap();

        assert!(t1.iter().all(|x| -10.0 <= *x));
        assert!(t1.iter().all(|x| 10.0 >= *x));

        println!("{:?}", t1);
    }

    #[test]
    fn rand_gaussian_sample_invalid_min_more_than_max() {
        let err = gaussian_sample(1.0, shape![3, 3, 3], 10.0, -10.0).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::InvalidInterval { min: _, max: _ }
        ));
    }

    #[test]
    fn rand_gaussian_sample_invalid_min_eq_max() {
        let err = gaussian_sample(1.0, shape![3, 3, 3], 10.0, 10.0).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::InvalidInterval { min: _, max: _ }
        ));
    }

    #[test]
    fn rand_gaussian_sample_invalid_neg_sigma() {
        let err = gaussian_sample(-1.0, shape![3, 3, 3], -100.0, -10.0).unwrap_err();
        assert!(matches!(err, TensorErrors::NonPositiveSigma(_)));
    }

    #[test]
    fn rand_gaussian_sample_invalid_zero_sigma() {
        let err = gaussian_sample(0.0, shape![2], -1.0, 1.0).unwrap_err();
        assert_eq!(err, TensorErrors::NonPositiveSigma(0.0));
    }

    #[test]
    fn single_sigma_gaussian_pdf() {
        let t1 = gaussian_pdf_single_sigma(0.5, shape![5, 3]).unwrap();
        let ans = (Tensor::<f64>::new(
            shape![5, 3],
            vec![
                5.0, 4.0, 5.0, 2.0, 1.0, 2.0, 1.0, 0.0, 1.0, 2.0, 1.0, 2.0, 5.0, 4.0, 5.0,
            ],
        )
        .unwrap()
            * -2.0)
            .exp()
            * 2.0
            / PI;
        assert!(((t1 - ans).map(f64::abs).sum()).approx_eq(&0.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn invalid_gaussian_single_sigma_negative() {
        let err = gaussian_pdf_single_sigma(-1.0, shape![1, 2, 3]).unwrap_err();
        assert!(matches!(err, TensorErrors::NonPositiveSigma(..)));
    }

    #[test]
    fn invalid_gaussian_single_sigma_zero() {
        let err = gaussian_pdf_single_sigma(0.0, shape![3]).unwrap_err();
        assert_eq!(err, TensorErrors::NonPositiveSigma(0.0));
    }

    #[test]
    fn gaussian_pdf_even_axis_is_centered_between_elements() {
        let t = gaussian_pdf_single_sigma(1.0, shape![2]).unwrap();
        let expected = (-0.125_f64).exp() / (2.0 * PI).sqrt();

        assert!(t[&[0]].approx_eq(&expected, Tol::absolute(1e-15)));
        assert!(t[&[1]].approx_eq(&expected, Tol::absolute(1e-15)));
    }

    #[test]
    fn multi_sigma_gaussian_pdf() {
        let t1 = gaussian_pdf_multi_sigma(vec![0.25, 0.4], shape![5, 3]).unwrap();
        let ans = (Tensor::<f64>::new(
            shape![5, 3],
            vec![
                35.125, 32.0, 35.125, 11.125, 8.0, 11.125, 3.125, 0.0, 3.125, 11.125, 8.0, 11.125,
                35.125, 32.0, 35.125,
            ],
        )
        .unwrap()
            * -1.0)
            .exp()
            * 5.0
            / PI;
        assert!(((t1 - ans).map(f64::abs).sum()).approx_eq(&0.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn invalid_multi_sigma_gaussian_pdf_zero_sigma() {
        let err = gaussian_pdf_multi_sigma(vec![0.0, 0.5], shape![1, 1]).unwrap_err();
        assert!(matches!(err, TensorErrors::SigmaListNotAllPositive));
    }

    #[test]
    fn invalid_multi_sigma_gaussian_pdf_negative_sigma() {
        let err = gaussian_pdf_multi_sigma(vec![0.5, -0.5], shape![1, 1]).unwrap_err();
        assert!(matches!(err, TensorErrors::SigmaListNotAllPositive));
    }

    #[test]
    fn invalid_multi_sigma_gaussian_pdf_sigma_len_invalid() {
        let err = gaussian_pdf_multi_sigma(vec![0.1, 0.5], shape![1, 1, 3]).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::SigmaListLengthIncompatible(_, _)
        ));
    }

    #[test]
    fn gaussian_covariance_matrix_tensor() {
        let cov = Matrix::<f64>::new(2, 2, vec![1.0, 0.5, 0.5, 1.0]).unwrap();

        let ans = Tensor::<f64>::new(
            shape![3, 4],
            vec![
                0.057228531823873385,
                0.11146595955293902,
                0.057228531823873385,
                0.007745039563599408,
                0.041006034909973794,
                0.1555632781262252,
                0.1555632781262252,
                0.041006034909973794,
                0.007745039563599408,
                0.057228531823873385,
                0.11146595955293902,
                0.057228531823873385,
            ],
        )
        .unwrap();
        assert!((gaussian_pdf_cov_mat(cov, shape![3, 4]).unwrap())
            .approx_eq(&ans, Tol::absolute(1e-10)));
    }

    #[test]
    fn invalid_cov_mat_non_square() {
        let err = gaussian_pdf_cov_mat(
            Matrix::<f64>::new(2, 1, vec![0.0, 1.0]).unwrap(),
            shape![1, 1],
        )
        .unwrap_err();
        assert!(matches!(err, TensorErrors::NonSquareMatrix));
    }

    #[test]
    fn invalid_cov_mat_shape_not_right_dim() {
        let err = gaussian_pdf_cov_mat(Matrix::<f64>::eye(2), shape![1]).unwrap_err();
        assert!(matches!(err, TensorErrors::RanksDoNotMatch(_, _)));
    }

    #[test]
    fn invalid_cov_mat_not_positive_definite() {
        let err = gaussian_pdf_cov_mat(
            Matrix::<f64>::new(2, 2, vec![0.0, 1.0, 1.0, 0.0]).unwrap(),
            shape![1, 1],
        )
        .unwrap_err();
        assert!(matches!(err, TensorErrors::CovMatNotPositiveDefinite));
    }

    #[test]
    fn gaussian_pdf_single_sigma_rank_zero() {
        let t = gaussian_pdf_single_sigma(1.0, shape![]).unwrap();
        assert_eq!(t.shape().rank(), 0);
        assert!(t[&[]].approx_eq(&1.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn gaussian_pdf_multi_sigma_rank_zero() {
        let t = gaussian_pdf_multi_sigma::<f64>(vec![], shape![]).unwrap();
        assert_eq!(t.shape().rank(), 0);
        // Exponent 0, Denominator 1
        assert!(t[&[]].approx_eq(&1.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn gaussian_sample_rank_zero() {
        let t = gaussian_sample(1.0, shape![], -10.0, 10.0).unwrap();
        assert_eq!(t.shape().rank(), 0);
        assert!(t[&[]] >= -10.0 && t[&[]] <= 10.0);
    }

    #[test]
    fn gaussian_pdf_cov_mat_rank_zero() {
        let cov = Matrix::<f64>::new(0, 0, vec![]).unwrap();
        let t = gaussian_pdf_cov_mat(cov, shape![]).unwrap();
        assert_eq!(t.shape().rank(), 0);
        assert!(t[&[]].approx_eq(&1.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn gaussian_pdf_single_sigma_empty_tensor() {
        let t = gaussian_pdf_single_sigma(1.0, shape![0, 5]).unwrap();
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn gaussian_pdf_multi_sigma_empty_tensor() {
        let t = gaussian_pdf_multi_sigma(vec![1.0, 1.0], shape![2, 0]).unwrap();
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn gaussian_sample_empty_tensor() {
        let t = gaussian_sample(1.0, shape![0], -1.0, 1.0).unwrap();
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn gaussian_pdf_cov_mat_empty_tensor() {
        let cov = Matrix::<f64>::eye(2);
        let t = gaussian_pdf_cov_mat(cov, shape![2, 0]).unwrap();
        assert_eq!(t.len(), 0);
    }

    #[test]
    fn gaussian_f32() {
        let tol = Tol::absolute(1e-4);

        let single = gaussian_pdf_single_sigma(1.0f32, shape![1]).unwrap();
        assert!(single[&[0]].approx_eq(&(1.0 / (2.0 * std::f32::consts::PI).sqrt()), tol));

        let multi = gaussian_pdf_multi_sigma(vec![1.0f32, 2.0], shape![1, 1]).unwrap();
        assert!(multi[&[0, 0]].approx_eq(&(1.0 / (4.0 * std::f32::consts::PI)), tol));

        let cov = gaussian_pdf_cov_mat(Matrix::<f32>::eye(2), shape![1, 1]).unwrap();
        assert!(cov[&[0, 0]].approx_eq(&(1.0 / (2.0 * std::f32::consts::PI)), tol));

        let samples = gaussian_sample(1.0f32, shape![50], -2.0, 3.0).unwrap();
        assert!(samples.iter().all(|x| (-2.0..=3.0).contains(x)));

        assert_eq!(
            gaussian_pdf_single_sigma(-1.0f32, shape![1]).unwrap_err(),
            TensorErrors::<f32>::NonPositiveSigma(-1.0)
        );
        assert_eq!(
            gaussian_sample(1.0f32, shape![1], 1.0, 0.5).unwrap_err(),
            TensorErrors::<f32>::InvalidInterval { min: 1.0, max: 0.5 }
        );
    }
}
