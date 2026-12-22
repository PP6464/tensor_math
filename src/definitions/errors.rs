//! [`TensorErrors`], the error type returned by fallible operations throughout the crate.
//!
//! It implements [`std::error::Error`], so it works with `?` and with boxed errors.

use crate::definitions::shape::Shape;
use crate::definitions::traits::RealField;
use thiserror::Error;

/// Errors returned by tensor and matrix operations.
///
/// # Examples
///
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::definitions::shape::Shape;
/// use tensor_math::definitions::tensor::Tensor;
///
/// let result = Tensor::<i32>::new(Shape::new(vec![2]), vec![1]);
/// assert!(matches!(result, Err(TensorErrors::ShapeSizeDoesNotMatch)));
/// ```
#[derive(Debug, Error, PartialEq)]
/// # Examples
///
/// ```
/// use tensor_math::definitions::errors::TensorErrors;
/// // The float type only matters for variants that store one, and defaults to `f64`.
/// let error = TensorErrors::<f32>::ShapeContainsZero;
/// assert!(error.to_string().contains("Shape contains zero"));
/// ```
pub enum TensorErrors<R: RealField = f64> {
    #[error("Shape vector indicates a size different to that of the elements provided")]
    ShapeSizeDoesNotMatch,
    #[error("Shape vector is not 1 on axis {0} so cannot flatten on this axis")]
    AxisIsNotOne(usize),
    #[error("Dimension {axis} greater than rank of shape: {rank}")]
    AxisOutOfBounds { axis: usize, rank: usize },
    #[error("Index {index} out of bounds for axis {axis} of length {length}")]
    IndexOutOfBounds {
        index: usize,
        axis: usize,
        length: usize,
    },
    #[error("{0} indices not valid for tensor of rank {1}")]
    IndicesInvalidForRank(usize, usize),
    #[error("Transposition permutation invalid")]
    TransposePermutationInvalid,
    #[error("Determinant is zero")]
    DeterminantZero,
    #[error("Ranks do not match: {0} and {1}")]
    RanksDoNotMatch(usize, usize),
    #[error("Matrix is not square")]
    NonSquareMatrix,
    #[error("Slice indices out of bounds at axis {axis} length: {length}, range: {start}..{end}")]
    SliceIndicesOutOfBounds {
        axis: usize,
        length: usize,
        start: usize,
        end: usize,
    },
    #[error("Shape {shape_1} incompatible with shape {shape_2} for operation {op}")]
    IncompatibleShapes {
        shape_1: Shape,
        shape_2: Shape,
        op: &'static str,
    },
    #[error("Standard deviation ({0}) is not positive")]
    NonPositiveSigma(R),
    #[error("Covariance matrix is not positive definite")]
    CovMatNotPositiveDefinite,
    #[error("Standard deviations are not all positive")]
    SigmaListNotAllPositive,
    #[error("The number of standard deviations ({0}) does not match the rank of the result ({1})")]
    SigmaListLengthIncompatible(usize, usize),
    #[error("Range has max ({max}) <= min ({min})")]
    InvalidInterval { min: R, max: R },
    #[error("Polynomial has a leading coefficient that is 0")]
    PolynomialLeadingCoefficientZero,
    #[error("Transpose for tensor of rank {trank} is incompatible for tensor of rank {rank}")]
    TransposeIncompatibleRank { rank: usize, trank: usize },
    #[error("Address {0} out of bounds")]
    AddressOutOfBounds(usize),
    #[error("Shape contains zero where it cannot for this specific operation")]
    ShapeContainsZero,
    #[error("Tensor has rank zero which is not allowed for the operation {op}")]
    RankZero { op: &'static str },
    #[error("Tensor is empty which is not allowed for the operation {op}")]
    TensorEmpty { op: &'static str },
    #[error("Eigendecomposition did not converge")]
    EigenDecompositionDidNotConverge,
    #[error("Schur decomposition did not converge")]
    SchurDecompositionDidNotConverge,
    #[error("Row {row} out of bounds for operation {op}")]
    RowOutOfBounds { row: usize, op: &'static str },
    #[error("Negative value in reslicing new {0:?}: {1:?}")]
    ReslicingNegativePosition(&'static str, Vec<isize>),
    #[error("Non positive-definite matrix")]
    NonPositiveDefiniteMatrix,
    #[error("SVD did not converge")]
    SVDDidNotConverge,
}
