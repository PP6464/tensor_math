//! Matrix multiplication and its generalisation to tensors.
//!
//! - [`Matrix::mat_mul`] multiplies two matrices.
//! - [`Tensor::contract_mul`] sums over the last axis of the left tensor and the first axis of
//!   the right one, so shapes `(a, b, c)` and `(c, d)` give `(a, b, d)`.
//!
//! Both have multi-threaded `_mt` forms. For `C ← α·A·B + β·C` without allocating a new
//! matrix, see [`gemm`](crate::math::gemm).

use crate::definitions::errors::TensorErrors;
use crate::definitions::matrix::Matrix;
use crate::definitions::shape::Shape;
use crate::definitions::tensor::Tensor;
use crate::definitions::traits::IntoTensor;
use crate::shape;
use crate::utilities::internal_functions::dot_vectors;
use num::Zero;
use rayon::iter::ParallelIterator;
use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator};
use rayon::slice::ParallelSliceMut;
use std::ops::{AddAssign, Mul};

/*
--------------------------------------------
* Tensor contract multiplication
--------------------------------------------
*/

/// Tensor contraction.
impl<T> Tensor<T> {
    /// Perform tensor-contraction multiplication,
    /// which is a more general form of matrix multiplication.
    /// E.g: A tensor of shape (a,b,c) multiplied in this way by a tensor of shape (c, d, e, f)
    /// will produce a tensor of shape (a, b, d, e, f) by the following formula:
    /// result[&[i, j, k, l, m\]\] = sum(x=0, x=c) { first[&[i, j, x\]\] * second[&[x, k, l, m\]\] }.
    /// This fails if the tensors have shapes that are not compatible.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let left = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
    /// let right = Tensor::new(shape![2, 1], vec![5, 6]).unwrap();
    /// let product = left.contract_mul(right).unwrap();
    /// assert_eq!(product.shape(), shape![2, 1]);
    /// assert_eq!(product.elements(), &[17, 39]);
    /// ```
    pub fn contract_mul(self, other: Tensor<T>) -> Result<Tensor<T>, TensorErrors>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero,
    {
        let self_shape = self.shape().0;
        let self_rank = self.rank();
        let other_shape = other.shape().0;
        let other_rank = other.rank();

        if self_rank > 0 && other_rank > 0 {
            let self_matrix_shape = shape![
                self_shape[..self_rank - 1].iter().product(),
                self_shape[self_rank - 1]
            ];
            let other_matrix_shape = shape![other_shape[0], other_shape[1..].iter().product()];

            if self_matrix_shape[1] != other_matrix_shape[0] {
                return Err(TensorErrors::IncompatibleShapes {
                    shape_1: self_matrix_shape,
                    shape_2: other_matrix_shape,
                    op: "mat_mul",
                });
            }
        }

        Ok(
            // SAFETY: The index is valid by the surrounding bounds checks or bounded iteration.
            unsafe { self.contract_mul_unchecked(other) },
        )
    }

    /// Perform tensor-contraction multiplication,
    /// which is a more general form of matrix multiplication.
    /// E.g: A tensor of shape (a,b,c) multiplied in this way by a tensor of shape (c, d, e, f)
    /// will produce a tensor of shape (a, b, d, e, f) by the following formula:
    /// result[&[i, j, k, l, m\]\] = sum(x=0, x=c) { first[&[i, j, x\]\] * second[&[x, k, l, m\]\] }.
    /// This does not check for validity.
    pub(crate) unsafe fn contract_mul_unchecked(mut self, mut other: Tensor<T>) -> Tensor<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero,
    {
        debug_assert!(
            self.rank() == 0
                || other.rank() == 0
                || self.shape()[self.rank() - 1] == other.shape()[0],
            "contract_mul_unchecked: contracted axes of {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        let self_shape = self.shape().0;
        let self_rank = self.rank();
        let other_shape = other.shape().0;
        let other_rank = other.rank();

        if self_rank == 0 {
            let e = self.elements.get_unchecked(0);
            return other.map(|x| e.clone() * x);
        }

        if other_rank == 0 {
            let e = other.elements.get_unchecked(0);
            return self * e;
        }

        self = self.reshape_unchecked(shape![
            self_shape[..self_rank - 1].iter().product(),
            self_shape[self_rank - 1]
        ]);
        let self_mat = Matrix {
            rows: self.shape[0],
            cols: self.shape[1],
            elements: self.elements,
        };
        other = other.reshape_unchecked(shape![other_shape[0], other_shape[1..].iter().product()]);
        let other_mat = Matrix {
            rows: other.shape[0],
            cols: other.shape[1],
            elements: other.elements,
        };

        // `other_mat` is owned, so its elements are moved into the transpose rather than cloned.
        let result_mat = self_mat.mat_mul_transposed_unchecked(&other_mat.into_transpose());
        let result_shape = [
            self_shape[..self_rank - 1].to_vec(),
            other_shape[1..].to_vec(),
        ]
        .concat();

        result_mat
            .into_tensor()
            .reshape_unchecked(Shape::new(result_shape))
    }

    /// Perform tensor-contraction multiplication (using multiple threads),
    /// which is a more general form of matrix multiplication.
    /// E.g: A tensor of shape (a,b,c) multiplied in this way by a tensor of shape (c, d, e, f)
    /// will produce a tensor of shape (a, b, d, e, f) by the following formula:
    /// result[&[i, j, k, l, m\]\] = sum(x=0, x=c) { first[&[i, j, x\]\] * second[&[x, k, l, m\]\] }.
    /// This fails if the tensors have shapes that are not compatible.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::tensor::Tensor;
    /// use tensor_math::shape;
    ///
    /// let left = Tensor::new(shape![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let right = Tensor::new(shape![2, 1], vec![5.0, 6.0]).unwrap();
    /// assert_eq!(left.contract_mul_mt(right).unwrap().elements(), &[17.0, 39.0]);
    /// ```
    pub fn contract_mul_mt(self, other: Tensor<T>) -> Result<Tensor<T>, TensorErrors>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero + Send + Sync,
    {
        let self_shape = self.shape().0;
        let self_rank = self.rank();
        let other_shape = other.shape().0;
        let other_rank = other.rank();

        if self_rank > 0 && other_rank > 0 {
            let self_matrix_shape = shape![
                self_shape[..self_rank - 1].iter().product(),
                self_shape[self_rank - 1]
            ];
            let other_matrix_shape = shape![other_shape[0], other_shape[1..].iter().product()];

            if self_matrix_shape[1] != other_matrix_shape[0] {
                return Err(TensorErrors::IncompatibleShapes {
                    shape_1: self_matrix_shape,
                    shape_2: other_matrix_shape,
                    op: "mat_mul",
                });
            }
        }

        Ok(
            // SAFETY: The preceding checks require equal dimensions on the contracted axes.
            unsafe { self.contract_mul_unchecked_mt(other) },
        )
    }

    /// Perform tensor-contraction multiplication,
    /// which is a more general form of matrix multiplication.
    /// E.g: A tensor of shape (a,b,c) multiplied in this way by a tensor of shape (c, d, e, f)
    /// will produce a tensor of shape (a, b, d, e, f) by the following formula:
    /// result[&[i, j, k, l, m\]\] = sum(x=0, x=c) { first[&[i, j, x\]\] * second[&[x, k, l, m\]\] }.
    /// This does not check for validity.
    pub(crate) unsafe fn contract_mul_unchecked_mt(mut self, mut other: Tensor<T>) -> Tensor<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero + Send + Sync,
    {
        debug_assert!(
            self.rank() == 0
                || other.rank() == 0
                || self.shape()[self.rank() - 1] == other.shape()[0],
            "contract_mul_unchecked_mt: contracted axes of {:?} and {:?} differ",
            self.shape(),
            other.shape()
        );
        let self_shape = self.shape().0;
        let self_rank = self.rank();
        let other_shape = other.shape().0;
        let other_rank = other.rank();

        if self_rank == 0 {
            let e = self.elements.get_unchecked(0);
            return other.map(|x| e.clone() * x);
        }

        if other_rank == 0 {
            let e = other.elements.get_unchecked(0);
            return self * e;
        }

        self = self.reshape_unchecked(shape![
            self_shape[..self_rank - 1].iter().product(),
            self_shape[self_rank - 1]
        ]);
        let self_mat = Matrix {
            rows: self.shape[0],
            cols: self.shape[1],
            elements: self.elements,
        };
        other = other.reshape_unchecked(shape![other_shape[0], other_shape[1..].iter().product()]);
        let other_mat = Matrix {
            rows: other.shape[0],
            cols: other.shape[1],
            elements: other.elements,
        };

        // `other_mat` is owned, so its elements are moved into the transpose rather than cloned.
        let result_mat = self_mat.mat_mul_transposed_unchecked_mt(&other_mat.into_transpose_mt());
        let result_shape = [
            self_shape[..self_rank - 1].to_vec(),
            other_shape[1..].to_vec(),
        ]
        .concat();

        result_mat
            .into_tensor()
            .reshape_unchecked(Shape::new(result_shape))
    }
}

/*
--------------------------------------------
* Matrix multiplication
--------------------------------------------
*/

/// Matrix multiplication.
impl<T> Matrix<T> {
    /// Does matrix multiplication with another matrix.
    /// This fails if the matrices are not multiplicatively compatible.
    ///
    /// Both matrices are borrowed and left unchanged, so they can be used again afterwards.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let a = Matrix::new(2, 2, vec![1, 2, 3, 4]).unwrap();
    /// let b = Matrix::new(2, 1, vec![5, 6]).unwrap();
    /// assert_eq!(a.mat_mul(&b).unwrap(), Matrix::new(2, 1, vec![17, 39]).unwrap());
    ///
    /// // `a` and `b` are still available.
    /// assert_eq!(a.mat_mul(&a).unwrap(), Matrix::new(2, 2, vec![7, 10, 15, 22]).unwrap());
    /// assert_eq!(b.elements(), &[5, 6]);
    /// ```
    pub fn mat_mul(&self, other: &Matrix<T>) -> Result<Matrix<T>, TensorErrors>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero,
    {
        if self.cols != other.rows {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "mat_mul",
            });
        }

        Ok(
            // SAFETY: The checked wrapper established that the contracted dimensions match.
            unsafe { self.mat_mul_unchecked(other) },
        )
    }

    /// Does matrix multiplication with another matrix without validity checking.
    pub(crate) unsafe fn mat_mul_unchecked(&self, other: &Matrix<T>) -> Matrix<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero,
    {
        debug_assert!(
            self.cols() == other.rows(),
            "mat_mul_unchecked: incompatible shapes {:?} and {:?}",
            self.shape(),
            other.shape()
        );
        self.mat_mul_transposed_unchecked(&other.transpose())
    }

    /// Multiplies this matrix by the matrix whose transpose is `other_transpose`, without validity
    /// checking.
    ///
    /// This lets a caller that owns the right-hand matrix transpose it with
    /// [`Matrix::into_transpose`], moving its elements rather than cloning them.
    ///
    /// # Safety
    /// `self.cols` must equal `other_transpose.cols`.
    pub(crate) unsafe fn mat_mul_transposed_unchecked(
        &self,
        other_transpose: &Matrix<T>,
    ) -> Matrix<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero,
    {
        debug_assert!(
            self.cols() == other_transpose.cols(),
            "mat_mul_transposed_unchecked: incompatible shapes {:?} and the transpose of {:?}",
            self.shape(),
            other_transpose.shape()
        );
        let mut elements = Vec::with_capacity(self.rows * other_transpose.rows);

        self.iter_rows().for_each(|row| {
            other_transpose.iter_rows().for_each(|col| {
                elements.push(dot_vectors(row, col));
            });
        });

        Matrix {
            rows: self.rows,
            cols: other_transpose.rows,
            elements,
        }
    }

    /// Does matrix multiplication on multiple threads.
    /// This fails if the matrices are not multiplicatively compatible.
    ///
    /// Both matrices are borrowed and left unchanged, so they can be used again afterwards.
    ///
    /// # Examples
    /// ```
    /// use tensor_math::definitions::matrix::Matrix;
    ///
    /// let a = Matrix::new(2, 2, vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    /// let b = Matrix::new(2, 1, vec![5.0, 6.0]).unwrap();
    /// assert_eq!(a.mat_mul_mt(&b).unwrap(), Matrix::new(2, 1, vec![17.0, 39.0]).unwrap());
    /// ```
    pub fn mat_mul_mt(&self, other: &Matrix<T>) -> Result<Matrix<T>, TensorErrors>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero + Send + Sync,
    {
        if self.cols != other.rows {
            return Err(TensorErrors::IncompatibleShapes {
                shape_1: self.shape(),
                shape_2: other.shape(),
                op: "mat_mul",
            });
        }

        Ok(
            // SAFETY: The checked wrapper established that the contracted dimensions match.
            unsafe { self.mat_mul_unchecked_mt(other) },
        )
    }

    /// Does matrix multiplication on multiple threads without validity checking.
    pub(crate) unsafe fn mat_mul_unchecked_mt(&self, other: &Matrix<T>) -> Matrix<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero + Send + Sync,
    {
        debug_assert!(
            self.cols() == other.rows(),
            "mat_mul_unchecked_mt: incompatible shapes {:?} and {:?}",
            self.shape(),
            other.shape()
        );
        self.mat_mul_transposed_unchecked_mt(&other.transpose_mt())
    }

    /// Multiplies this matrix by the matrix whose transpose is `other_transpose` on multiple
    /// threads, without validity checking.
    ///
    /// This lets a caller that owns the right-hand matrix transpose it with
    /// [`Matrix::into_transpose_mt`], moving its elements rather than cloning them.
    ///
    /// # Safety
    /// `self.cols` must equal `other_transpose.cols`.
    pub(crate) unsafe fn mat_mul_transposed_unchecked_mt(
        &self,
        other_transpose: &Matrix<T>,
    ) -> Matrix<T>
    where
        T: AddAssign + Mul<Output = T> + Clone + Zero + Send + Sync,
    {
        debug_assert!(
            self.cols() == other_transpose.cols(),
            "mat_mul_transposed_unchecked_mt: incompatible shapes {:?} and the transpose of {:?}",
            self.shape(),
            other_transpose.shape()
        );
        if other_transpose.rows == 0 {
            // An m x 0 product has no entries. The output cannot be split into rows below: a
            // chunk size of zero is not allowed, even for an empty buffer.
            return Matrix {
                rows: self.rows,
                cols: 0,
                elements: Vec::new(),
            };
        }
        let mut elements = Vec::with_capacity(self.rows * other_transpose.rows);
        let buf = elements.spare_capacity_mut();

        self.par_iter_rows()
            .zip(buf.par_chunks_mut(other_transpose.rows))
            .for_each(|(row, outs)| {
                other_transpose
                    .par_iter_rows()
                    .zip(outs.par_iter_mut())
                    .for_each(|(col, out)| {
                        out.write(dot_vectors(row, col));
                    });
            });

        // SAFETY: Every element below the new length is initialized before the vector is exposed.
        unsafe {
            elements.set_len(self.rows * other_transpose.rows);
        }

        Matrix {
            rows: self.rows,
            cols: other_transpose.rows,
            elements,
        }
    }
}

#[cfg(test)]
mod contract_mul_tests {
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::shape;

    #[test]
    fn contract_mul_with_scalar_tensors() {
        let scalar = Tensor::new(shape![], vec![5]).unwrap();
        let t1 = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();

        // Scalar * Tensor
        let res1 = scalar.clone().contract_mul(t1.clone()).unwrap();
        let ans1 = Tensor::new(shape![2, 2], vec![5, 10, 15, 20]).unwrap();
        assert_eq!(res1, ans1);

        // Tensor * Scalar
        let res2 = t1.clone().contract_mul(scalar.clone()).unwrap();
        assert_eq!(res2, ans1);
    }

    #[test]
    fn contract_mul_mt_with_scalar_tensors() {
        let scalar = Tensor::new(shape![], vec![5]).unwrap();
        let t1 = Tensor::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();

        // Scalar * Tensor
        let res1 = scalar.clone().contract_mul_mt(t1.clone()).unwrap();
        let ans1 = Tensor::new(shape![2, 2], vec![5, 10, 15, 20]).unwrap();
        assert_eq!(res1, ans1);

        // Tensor * Scalar
        let res2 = t1.clone().contract_mul_mt(scalar.clone()).unwrap();
        assert_eq!(res2, ans1);
    }

    #[test]
    fn contract_mul_with_empty_tensor() {
        let t1 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();
        let t2 = Tensor::<i32>::new(shape![0, 3], vec![]).unwrap();

        let res = t1.clone().contract_mul(t2.clone()).unwrap();
        let ans = Tensor::<i32>::new(shape![2, 3], vec![0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(res, ans);

        let t3 = Tensor::<i32>::new(shape![0, 2], vec![]).unwrap();
        let t4 = Tensor::<i32>::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
        let res2 = t3.clone().contract_mul(t4.clone()).unwrap();
        assert_eq!(res2.shape(), shape![0, 2]);
        assert_eq!(res2.len(), 0);
    }

    #[test]
    fn contract_mul_mt_with_empty_tensor() {
        let t1 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();
        let t2 = Tensor::<i32>::new(shape![0, 3], vec![]).unwrap();

        let res = t1.clone().contract_mul_mt(t2.clone()).unwrap();
        let ans = Tensor::<i32>::new(shape![2, 3], vec![0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(res, ans);

        let t3 = Tensor::<i32>::new(shape![0, 2], vec![]).unwrap();
        let t4 = Tensor::<i32>::new(shape![2, 2], vec![1, 2, 3, 4]).unwrap();
        let res2 = t3.clone().contract_mul_mt(t4.clone()).unwrap();
        assert_eq!(res2.shape(), shape![0, 2]);
        assert_eq!(res2.len(), 0);
    }

    #[test]
    fn mat_mul_with_empty_matrix() {
        let m1 = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let m2 = Matrix::<i32>::new(0, 3, vec![]).unwrap();

        let res = m1.mat_mul(&m2).unwrap();
        let ans = Matrix::<i32>::new(2, 3, vec![0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(res, ans);

        let m3 = Matrix::<i32>::new(0, 2, vec![]).unwrap();
        let m4 = Matrix::<i32>::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let res2 = m3.mat_mul(&m4).unwrap();
        assert_eq!(res2.rows(), 0);
        assert_eq!(res2.cols(), 2);
        assert_eq!(res2.len(), 0);
    }

    #[test]
    fn mat_mul_mt_with_empty_matrix() {
        let m1 = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let m2 = Matrix::<i32>::new(0, 3, vec![]).unwrap();

        let res = m1.mat_mul_mt(&m2).unwrap();
        let ans = Matrix::<i32>::new(2, 3, vec![0, 0, 0, 0, 0, 0]).unwrap();
        assert_eq!(res, ans);

        let m3 = Matrix::<i32>::new(0, 2, vec![]).unwrap();
        let m4 = Matrix::<i32>::new(2, 2, vec![1, 2, 3, 4]).unwrap();
        let res2 = m3.mat_mul_mt(&m4).unwrap();
        assert_eq!(res2.rows(), 0);
        assert_eq!(res2.cols(), 2);
        assert_eq!(res2.len(), 0);
    }

    /// The product of `a` and `b` by the textbook triple loop, as the reference for the shapes
    /// below.
    fn naive_product(a: &Matrix<i64>, b: &Matrix<i64>) -> Matrix<i64> {
        let (m, p, n) = (a.rows(), a.cols(), b.cols());
        assert_eq!(p, b.rows());
        let elements = (0..m)
            .flat_map(|i| (0..n).map(move |j| (i, j)))
            .map(|(i, j)| (0..p).map(|k| a[(i, k)] * b[(k, j)]).sum())
            .collect();
        Matrix::new(m, n, elements).unwrap()
    }

    /// A matrix of distinct small integers, so a misplaced entry changes the product.
    fn numbered(rows: usize, cols: usize, offset: i64) -> Matrix<i64> {
        let elements = (0..(rows * cols) as i64)
            .map(|x| (x * 7 + offset) % 23 - 11)
            .collect();
        Matrix::new(rows, cols, elements).unwrap()
    }

    /// Checks that `mat_mul` and `mat_mul_mt` both give the reference product of an m x p and a
    /// p x n matrix.
    fn assert_both_mat_muls(m: usize, p: usize, n: usize) {
        let a = numbered(m, p, 1);
        let b = numbered(p, n, 5);
        let expected = naive_product(&a, &b);
        let serial = a.mat_mul(&b).unwrap();
        let mt = a.mat_mul_mt(&b).unwrap();
        assert_eq!(
            (serial.rows(), serial.cols()),
            (m, n),
            "mat_mul {m}x{p} * {p}x{n}"
        );
        assert_eq!(serial, expected, "mat_mul {m}x{p} * {p}x{n}");
        assert_eq!(mt, expected, "mat_mul_mt {m}x{p} * {p}x{n}");
    }

    #[test]
    fn mat_mul_handles_every_combination_of_zero_dimensions() {
        // Every m x p by p x n product with each dimension 0, 1 or 3: an empty inner dimension
        // gives zeros, and an empty outer one gives an empty matrix of the right shape.
        for m in [0, 1, 3] {
            for p in [0, 1, 3] {
                for n in [0, 1, 3] {
                    assert_both_mat_muls(m, p, n);
                }
            }
        }
    }

    #[test]
    fn mat_mul_of_vector_shapes() {
        // Inner product (1 x n by n x 1), outer product (n x 1 by 1 x n), and their row and
        // column vector relatives.
        for (m, p, n) in [(1, 7, 1), (7, 1, 7), (1, 7, 4), (4, 7, 1), (1, 1, 1)] {
            assert_both_mat_muls(m, p, n);
        }
        let row = Matrix::<i64>::new(1, 3, vec![1, 2, 3]).unwrap();
        let col = Matrix::<i64>::new(3, 1, vec![4, 5, 6]).unwrap();
        assert_eq!(row.mat_mul_mt(&col).unwrap().elements(), &[32]);
        assert_eq!(
            col.mat_mul_mt(&row).unwrap().elements(),
            &[4, 8, 12, 5, 10, 15, 6, 12, 18]
        );
    }

    #[test]
    fn mat_mul_mt_matches_mat_mul_on_non_square_and_large_shapes() {
        // Large enough for rayon to split both the rows and the columns of the output, and
        // non-square so that a mixed-up rows/cols stride would show.
        for (m, p, n) in [
            (2, 3, 5),
            (5, 3, 2),
            (65, 129, 33),
            (1, 500, 300),
            (300, 1, 200),
        ] {
            assert_both_mat_muls(m, p, n);
        }
        let a = Matrix::<f64>::rand(37, 91);
        let b = Matrix::<f64>::rand(91, 53);
        // Both sum each dot product in the same order, so even floats agree exactly.
        assert_eq!(a.mat_mul(&b).unwrap(), a.mat_mul_mt(&b).unwrap());
    }

    #[test]
    fn mat_mul_leaves_both_operands_unchanged() {
        let a = numbered(3, 4, 1);
        let b = numbered(4, 2, 7);
        let (a_before, b_before) = (a.clone(), b.clone());

        let serial = a.mat_mul(&b).unwrap();
        let mt = a.mat_mul_mt(&b).unwrap();
        assert_eq!(a, a_before);
        assert_eq!(b, b_before);

        // The same borrowed operands give the same product again.
        assert_eq!(a.mat_mul(&b).unwrap(), serial);
        assert_eq!(a.mat_mul_mt(&b).unwrap(), mt);
        assert_eq!(serial, naive_product(&a, &b));

        // A matrix can be multiplied by itself through two shared borrows.
        let square = numbered(3, 3, 2);
        assert_eq!(
            square.mat_mul(&square).unwrap(),
            naive_product(&square, &square)
        );
        assert_eq!(
            square.mat_mul_mt(&square).unwrap(),
            naive_product(&square, &square)
        );
    }

    #[test]
    fn mat_mul_by_the_identity_is_unchanged() {
        let a = numbered(4, 6, 3);
        for (left, right) in [
            (Matrix::identity(4), a.clone()),
            (a.clone(), Matrix::identity(6)),
        ] {
            assert_eq!(left.mat_mul(&right).unwrap(), a);
            assert_eq!(left.mat_mul_mt(&right).unwrap(), a);
        }
    }

    #[test]
    fn mat_mul_of_complex_matrices_does_not_conjugate() {
        use num::complex::Complex64;
        let i = Complex64::I;
        let one = Complex64::ONE;
        // [[i, 1]] * [[i], [1]] = i·i + 1·1 = 0, while a conjugated product would give 2.
        let a = Matrix::new(1, 2, vec![i, one]).unwrap();
        let b = Matrix::new(2, 1, vec![i, one]).unwrap();
        assert_eq!(a.mat_mul(&b).unwrap().elements(), &[Complex64::ZERO]);
        assert_eq!(a.mat_mul_mt(&b).unwrap().elements(), &[Complex64::ZERO]);
    }

    #[test]
    fn mat_mul_errors_report_both_shapes() {
        // Mismatches, including ones where a dimension is zero: 0 columns against 3 rows and
        // 2 columns against 0 rows are still incompatible.
        for ((m, p), (q, n)) in [
            ((3, 3), (2, 3)),
            ((2, 0), (3, 4)),
            ((0, 2), (0, 2)),
            ((1, 1), (0, 0)),
        ] {
            let a = Matrix::<i64>::zeros(m, p);
            let b = Matrix::<i64>::zeros(q, n);
            for err in [a.mat_mul(&b).unwrap_err(), a.mat_mul_mt(&b).unwrap_err()] {
                assert_eq!(
                    err,
                    TensorErrors::IncompatibleShapes {
                        shape_1: shape![m, p],
                        shape_2: shape![q, n],
                        op: "mat_mul",
                    }
                );
            }
        }
    }

    #[test]
    fn contract_mul_with_empty_trailing_dimensions() {
        // The product's trailing dimensions come from `other`, so a zero there gives an empty
        // product of the right shape, whatever else is in the shapes.
        let cases = [
            (shape![2, 3], shape![3, 0], shape![2, 0]),
            (shape![2, 3], shape![3, 2, 0], shape![2, 2, 0]),
            (shape![2, 0, 3], shape![3, 4], shape![2, 0, 4]),
            (shape![0, 3], shape![3, 0], shape![0, 0]),
        ];
        for (left, right, expected) in cases {
            let a = Tensor::<i64>::new(left.clone(), vec![1; left.0.iter().product()]).unwrap();
            let b = Tensor::<i64>::new(right.clone(), vec![1; right.0.iter().product()]).unwrap();
            let serial = a.clone().contract_mul(b.clone()).unwrap();
            let mt = a.contract_mul_mt(b).unwrap();
            assert_eq!(serial.shape(), expected);
            assert_eq!(serial.len(), 0);
            assert_eq!(mt, serial);
        }
    }

    #[test]
    fn contract_mul_of_rank_one_tensors() {
        let v = Tensor::<i64>::new(shape![3], vec![1, 2, 3]).unwrap();
        let w = Tensor::<i64>::new(shape![3], vec![4, 5, 6]).unwrap();
        let m = Tensor::<i64>::new(shape![3, 2], vec![1, 2, 3, 4, 5, 6]).unwrap();
        let mt = Tensor::<i64>::new(shape![2, 3], vec![1, 3, 5, 2, 4, 6]).unwrap();
        let cases = [
            // Vector by vector contracts to a rank-0 tensor: the inner product.
            (
                v.clone(),
                w.clone(),
                Tensor::new(shape![], vec![32]).unwrap(),
            ),
            // Vector by matrix and matrix by vector.
            (v.clone(), m, Tensor::new(shape![2], vec![22, 28]).unwrap()),
            (mt, v.clone(), Tensor::new(shape![2], vec![22, 28]).unwrap()),
            // Empty vectors contract to zero.
            (
                Tensor::new(shape![0], vec![]).unwrap(),
                Tensor::new(shape![0], vec![]).unwrap(),
                Tensor::new(shape![], vec![0]).unwrap(),
            ),
        ];
        for (a, b, expected) in cases {
            assert_eq!(a.clone().contract_mul(b.clone()).unwrap(), expected);
            assert_eq!(a.contract_mul_mt(b).unwrap(), expected);
        }
    }

    #[test]
    fn dot_scalar_tensors() {
        let t1 = Tensor::new(shape![], vec![5]).unwrap();
        let t2 = Tensor::new(shape![], vec![10]).unwrap();

        assert_eq!(t1.dot(&t2).unwrap(), 50);
    }

    #[test]
    fn dot_empty_tensors() {
        let t1 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();
        let t2 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();

        assert_eq!(t1.dot(&t2).unwrap(), 0);
    }

    #[test]
    fn dot_empty_matrices() {
        let m1 = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let m2 = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let m3 = Matrix::<i32>::new(0, 1, vec![]).unwrap();
        let m4 = Matrix::<i32>::new(0, 1, vec![]).unwrap();

        assert_eq!(m1.dot(&m2).unwrap(), 0);
        assert_eq!(m3.dot(&m4).unwrap(), 0);
    }

    #[test]
    fn tensor_contraction_multiplication() {
        let t1 = Tensor::<i32>::new(shape![2, 3], (0..6).collect()).unwrap();
        let t2 = Tensor::<i32>::new(shape![3, 3], (0..9).collect()).unwrap();
        let ans = Tensor::<i32>::new(shape![2, 3], vec![15, 18, 21, 42, 54, 66]).unwrap();
        assert_eq!(ans, t1.clone().contract_mul(t2.clone()).unwrap());

        let t3 = Tensor::<i32>::new(shape![2, 3], vec![5, 10, 2, 3, -2, 1]).unwrap();
        let t4 = Tensor::<i32>::new(shape![3, 2, 2], (0..12).collect()).unwrap();
        let ans = Tensor::<i32>::new(shape![2, 2, 2], vec![56, 73, 90, 107, 0, 2, 4, 6]).unwrap();
        assert_eq!(ans, t3.clone().contract_mul(t4.clone()).unwrap());
    }

    #[test]
    fn matrix_mul() {
        let m1 = Matrix::<i32>::new(3, 3, (0..9).collect()).unwrap();
        let m2 = Matrix::<i32>::new(3, 2, (0..6).collect()).unwrap();

        let res = m1.mat_mul(&m2).unwrap();
        let ans = Matrix::new(3, 2, vec![10, 13, 28, 40, 46, 67]).unwrap();

        assert_eq!(ans, res);
    }

    #[test]
    fn tensor_contraction_multiplication_shape_invalid() {
        let t1 = Tensor::<i32>::new(shape![2, 3], (0..6).collect()).unwrap();
        let t2 = Tensor::<i32>::new(shape![2, 2], (0..4).collect()).unwrap();
        let err = t1.clone().contract_mul(t2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
        let err = t1.clone().contract_mul_mt(t2.clone()).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
    }

    #[test]
    fn invalid_shapes_for_mat_mul() {
        let m1 = Matrix::<i32>::rand(3, 3);
        let m2 = Matrix::<i32>::rand(2, 3);
        let err = m1.mat_mul(&m2).unwrap_err();
        let err_mt = m1.mat_mul_mt(&m2).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
        assert!(matches!(err_mt, TensorErrors::IncompatibleShapes { .. }));
    }

    #[test]
    fn contract_mul_mt() {
        let t1 = Tensor::<f64>::rand(shape![10, 3, 20]);
        let t2 = Tensor::<f64>::rand(shape![20, 10]);

        let ans = t1.clone().contract_mul(t2.clone()).unwrap();
        let mt_ans = t1.clone().contract_mul_mt(t2.clone()).unwrap();

        assert!(ans.approx_eq(&mt_ans, Tol::absolute(1e-10)));
    }

    #[test]
    fn mat_mul_mt() {
        let m1 = Matrix::<f64>::rand(10, 10);
        let m2 = Matrix::<f64>::rand(10, 10);

        let ans = m1.mat_mul(&m2).unwrap();
        let mt_ans = m1.mat_mul_mt(&m2).unwrap();

        assert_eq!(ans, mt_ans);
    }

    #[test]
    fn dot_matrices() {
        let m1 = Matrix::new(10, 10, (0..100).collect()).unwrap();
        let m2 = Matrix::new(10, 10, (0..100).collect()).unwrap();

        assert_eq!(m1.dot(&m2).unwrap(), (99 * 100 * 199) / 6)
    }

    #[test]
    fn dot_mt_scalar_tensors() {
        let t1 = Tensor::new(shape![], vec![5]).unwrap();
        let t2 = Tensor::new(shape![], vec![10]).unwrap();

        assert_eq!(t1.dot_mt(&t2).unwrap(), 50);
    }

    #[test]
    fn dot_mt_empty_tensors() {
        let t1 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();
        let t2 = Tensor::<i32>::new(shape![2, 0], vec![]).unwrap();

        assert_eq!(t1.dot_mt(&t2).unwrap(), 0);
    }

    #[test]
    fn dot_mt_empty_matrices() {
        let m1 = Matrix::<i32>::new(2, 0, vec![]).unwrap();
        let m2 = Matrix::<i32>::new(2, 0, vec![]).unwrap();

        assert_eq!(m1.dot_mt(&m2).unwrap(), 0);
    }

    #[test]
    fn dot_mt_correctness() {
        let t1 = Tensor::<f64>::rand(shape![100, 100]);
        let t2 = Tensor::<f64>::rand(shape![100, 100]);

        let ans = t1.dot(&t2).unwrap();
        let mt_ans = t1.dot_mt(&t2).unwrap();

        assert!(ans.approx_eq(&mt_ans, Tol::absolute(1e-10)));

        let m1 = Matrix::new(10, 10, (0..100).collect::<Vec<i32>>()).unwrap();
        let m2 = Matrix::new(10, 10, (0..100).collect::<Vec<i32>>()).unwrap();

        assert_eq!(m1.dot_mt(&m2).unwrap(), (99 * 100 * 199) / 6);
    }

    #[test]
    fn invalid_dot_mt() {
        let t1 = Tensor::new(shape![1, 2], vec![1, 2]).unwrap();
        let t2 = Tensor::new(shape![1, 3], vec![1, 2, 3]).unwrap();

        assert!(matches!(
            t1.dot_mt(&t2).unwrap_err(),
            TensorErrors::IncompatibleShapes { .. }
        ));

        let m1 = Matrix::<i32>::zeros(2, 2);
        let m2 = Matrix::<i32>::zeros(3, 3);

        assert!(matches!(
            m1.dot_mt(&m2).unwrap_err(),
            TensorErrors::IncompatibleShapes { .. }
        ));
    }

    #[test]
    fn invalid_dot() {
        let t1 = Tensor::new(shape![1, 2, 3], (0..6).collect()).unwrap();

        let t2 = Tensor::new(shape![2, 1, 3], (0..6).collect()).unwrap();

        let err = t1.dot(&t2).unwrap_err();
        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));

        let m1 = Matrix::new(3, 2, (0..6).collect()).unwrap();
        let m2 = Matrix::new(2, 3, (0..6).collect()).unwrap();

        let err = m1.dot(&m2).unwrap_err();

        assert!(matches!(err, TensorErrors::IncompatibleShapes { .. }));
    }
}

// Tests for multiplication-based operations against a non-commutative element type.
//
// The single-threaded and multi-threaded implementations of the multiplication
// ops are otherwise tested with primitive numeric types where `a * b == b * a`,
// so they cannot catch order-of-operations bugs. The `NC` type below makes
// multiplication depend on the operand order (`x * y != y * x` in general),
// so the tests can verify that each implementation actually multiplies the
// operands in the documented order.

#[cfg(test)]
mod noncommutative_mul_tests {
    use std::ops::{Add, AddAssign, Mul};

    use num::Zero;

    use tensor_math::definitions::matrix::Matrix;
    use tensor_math::definitions::tensor::Tensor;
    use tensor_math::shape;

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

    // ---- Contract mul — Tensor ----------------------------------------------

    #[test]
    fn contract_mul_tensor_noncommutative() {
        // 2x3 * 3x2 -> 2x2 (matrix-style contraction)
        // A is row-major, B is row-major.
        let a = Tensor::<NC>::new(shape![2, 3], vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)])
            .unwrap();
        let b = Tensor::<NC>::new(
            shape![3, 2],
            vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)],
        )
        .unwrap();

        // Hand-computed via NC(a,1) * NC(c,1) = NC(a*c, a*c + 1):
        //   A*B[0,0] = A[0,0]*B[0,0] + A[0,1]*B[1,0] + A[0,2]*B[2,0]
        //            = NC(7, 8) + NC(18, 10) + NC(33, 12) = NC(58, 30)
        //   A*B[0,1] = NC(8, 9) + NC(20, 11) + NC(36, 13) = NC(64, 33)
        //   A*B[1,0] = NC(28, 8) + NC(45, 10) + NC(66, 12) = NC(139, 30)
        //   A*B[1,1] = NC(32, 9) + NC(50, 11) + NC(72, 13) = NC(154, 33)
        let expected = Tensor::<NC>::new(
            shape![2, 2],
            vec![NC(58, 30), NC(64, 33), NC(139, 30), NC(154, 33)],
        )
        .unwrap();

        let got = a.clone().contract_mul(b.clone()).unwrap();
        assert_eq!(got, expected);

        // Sanity: A.contract_mul(B.clone()) and B.contract_mul(A.clone()) must differ.
        let a_b = a.clone().contract_mul(b.clone()).unwrap();
        let b_a = b.clone().contract_mul(a.clone()).unwrap();
        assert_ne!(a_b, b_a);
    }

    #[test]
    fn contract_mul_tensor_noncommutative_mt() {
        let a = Tensor::<NC>::new(shape![2, 3], vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)])
            .unwrap();
        let b = Tensor::<NC>::new(
            shape![3, 2],
            vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)],
        )
        .unwrap();

        let a_b_single = a.clone().contract_mul(b.clone()).unwrap();
        let b_a_single = b.clone().contract_mul(a.clone()).unwrap();

        let a_b_mt = a.clone().contract_mul_mt(b.clone()).unwrap();
        let b_a_mt = b.clone().contract_mul_mt(a.clone()).unwrap();

        assert_eq!(a_b_mt, a_b_single);
        assert_eq!(b_a_mt, b_a_single);
        assert_ne!(a_b_mt, b_a_mt);
    }

    // ---- Contract mul / mat mul — Matrix ------------------------------------

    #[test]
    fn contract_mul_matrix_noncommutative() {
        let a = Matrix::<NC>::new(2, 3, vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)]).unwrap();
        let b = Matrix::<NC>::new(3, 2, vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)]).unwrap();

        let expected =
            Matrix::<NC>::new(2, 2, vec![NC(58, 30), NC(64, 33), NC(139, 30), NC(154, 33)])
                .unwrap();

        let got = a.mat_mul(&b).unwrap();
        assert_eq!(got, expected);

        let a_b = a.mat_mul(&b).unwrap();
        let b_a = b.mat_mul(&a).unwrap();
        assert_ne!(a_b, b_a);
    }

    #[test]
    fn contract_mul_matrix_noncommutative_mt() {
        let a = Matrix::<NC>::new(2, 3, vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)]).unwrap();
        let b = Matrix::<NC>::new(3, 2, vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)]).unwrap();

        let a_b_single = a.mat_mul(&b).unwrap();
        let b_a_single = b.mat_mul(&a).unwrap();

        let a_b_mt = a.mat_mul_mt(&b).unwrap();
        let b_a_mt = b.mat_mul_mt(&a).unwrap();

        assert_eq!(a_b_mt, a_b_single);
        assert_eq!(b_a_mt, b_a_single);
        assert_ne!(a_b_mt, b_a_mt);
    }

    #[test]
    fn contract_mul_of_rank_two_tensors_matches_mat_mul() {
        // `contract_mul` reshapes its operands into matrices and multiplies those, so on rank-2
        // tensors it must agree with `mat_mul`, operand order included.
        let a = Matrix::<NC>::new(2, 3, vec![nc(1), nc(2), nc(3), nc(4), nc(5), nc(6)]).unwrap();
        let b = Matrix::<NC>::new(3, 2, vec![nc(7), nc(8), nc(9), nc(10), nc(11), nc(12)]).unwrap();
        let ta = Tensor::new(shape![2, 3], a.elements().to_vec()).unwrap();
        let tb = Tensor::new(shape![3, 2], b.elements().to_vec()).unwrap();

        let product = a.mat_mul(&b).unwrap();
        let contracted = ta.clone().contract_mul(tb.clone()).unwrap();
        assert_eq!(contracted.elements(), product.elements());
        let contracted_mt = ta.contract_mul_mt(tb).unwrap();
        assert_eq!(
            contracted_mt.elements(),
            a.mat_mul_mt(&b).unwrap().elements()
        );
    }

    // ---- Elementwise * (single-threaded) ------------------------------------

    #[test]
    fn elementwise_mul_tensor_noncommutative() {
        let t1 = Tensor::<NC>::new(shape![2], vec![nc(1), nc(2)]).unwrap();
        let t2 = Tensor::<NC>::new(shape![2], vec![nc(3), nc(4)]).unwrap();

        // NC(1,1)*NC(3,1)=NC(3, 1*3+1)=NC(3,4); NC(2,1)*NC(4,1)=NC(8, 1*4+1)=NC(8,5)
        let expected = Tensor::<NC>::new(shape![2], vec![NC(3, 4), NC(8, 5)]).unwrap();

        assert_eq!((&t1 * &t2), expected);
        assert_ne!((&t1 * &t2), (&t2 * &t1));
    }

    #[test]
    fn elementwise_mul_matrix_noncommutative() {
        let m1 = Matrix::<NC>::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();
        let m2 = Matrix::<NC>::new(2, 2, vec![nc(5), nc(6), nc(7), nc(8)]).unwrap();

        // Row-major products: NC(1,1)*NC(5,1)=NC(5,6), NC(2,1)*NC(6,1)=NC(12,7),
        //                     NC(3,1)*NC(7,1)=NC(21,8), NC(4,1)*NC(8,1)=NC(32,9)
        let expected =
            Matrix::<NC>::new(2, 2, vec![NC(5, 6), NC(12, 7), NC(21, 8), NC(32, 9)]).unwrap();

        assert_eq!((&m1 * &m2), expected);
        assert_ne!((&m1 * &m2), (&m2 * &m1));
    }

    // ---- Dot product (single-threaded) --------------------------------------

    #[test]
    fn dot_tensor_noncommutative() {
        // a.dot(b) = sum_k a[k] * b[k]  (uses elementwise Mul + sum)
        let a = Tensor::<NC>::new(shape![2], vec![nc(1), nc(2)]).unwrap();
        let b = Tensor::<NC>::new(shape![2], vec![nc(3), nc(4)]).unwrap();

        // NC(1,1)*NC(3,1) = NC(3, 4); NC(2,1)*NC(4,1) = NC(8, 5); sum = NC(11, 9)
        let got = a.dot(&b).unwrap();
        assert_eq!(got, NC(11, 9));

        // b.dot(a) = (b * a).sum():
        //   b * a (elementwise, b on the left):
        //     NC(3,1) * NC(1,1) = NC(3, 2);  NC(4,1) * NC(2,1) = NC(8, 3)
        //   sum = NC(11, 5)
        let got_swapped = b.dot(&a).unwrap();
        assert_eq!(got_swapped, NC(11, 5));

        assert_ne!(got, got_swapped);
    }

    #[test]
    fn dot_matrix_noncommutative() {
        let m1 = Matrix::<NC>::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();
        let m2 = Matrix::<NC>::new(2, 2, vec![nc(5), nc(6), nc(7), nc(8)]).unwrap();

        // m1.dot(m2) = sum_k m1[k] * m2[k] over the row-major element list:
        //   NC(1,1)*NC(5,1) = NC(5, 6)
        //   NC(2,1)*NC(6,1) = NC(12, 7)
        //   NC(3,1)*NC(7,1) = NC(21, 8)
        //   NC(4,1)*NC(8,1) = NC(32, 9)
        // sum = NC(70, 30)
        let got = m1.dot(&m2).unwrap();
        assert_eq!(got, NC(70, 30));

        // m2.dot(m1) = NC(5, 2) + NC(12, 3) + NC(21, 4) + NC(32, 5) = NC(70, 14)
        let got_swapped = m2.dot(&m1).unwrap();
        assert_eq!(got_swapped, NC(70, 14));

        assert_ne!(got, got_swapped);
    }

    // ---- Dot product (multi-threaded) --------------------------------------
    #[test]
    fn dot_tensor_noncommutative_mt() {
        // a.dot(b) = sum_k a[k] * b[k]  (uses elementwise Mul + sum)
        let a = Tensor::<NC>::new(shape![2], vec![nc(1), nc(2)]).unwrap();
        let b = Tensor::<NC>::new(shape![2], vec![nc(3), nc(4)]).unwrap();

        // NC(1,1)*NC(3,1) = NC(3, 4); NC(2,1)*NC(4,1) = NC(8, 5); sum = NC(11, 9)
        let got = a.dot_mt(&b).unwrap();
        assert_eq!(got, NC(11, 9));

        // b.dot(a) = (b * a).sum():
        //   b * a (elementwise, b on the left):
        //     NC(3,1) * NC(1,1) = NC(3, 2);  NC(4,1) * NC(2,1) = NC(8, 3)
        //   sum = NC(11, 5)
        let got_swapped = b.dot_mt(&a).unwrap();
        assert_eq!(got_swapped, NC(11, 5));

        assert_ne!(got, got_swapped);
    }

    #[test]
    fn dot_matrix_noncommutative_mt() {
        let m1 = Matrix::<NC>::new(2, 2, vec![nc(1), nc(2), nc(3), nc(4)]).unwrap();
        let m2 = Matrix::<NC>::new(2, 2, vec![nc(5), nc(6), nc(7), nc(8)]).unwrap();

        // m1.dot(m2) = sum_k m1[k] * m2[k] over the row-major element list:
        //   NC(1,1)*NC(5,1) = NC(5, 6)
        //   NC(2,1)*NC(6,1) = NC(12, 7)
        //   NC(3,1)*NC(7,1) = NC(21, 8)
        //   NC(4,1)*NC(8,1) = NC(32, 9)
        // sum = NC(70, 30)
        let got = m1.dot_mt(&m2).unwrap();
        assert_eq!(got, NC(70, 30));

        // m2.dot(m1) = NC(5, 2) + NC(12, 3) + NC(21, 4) + NC(32, 5) = NC(70, 14)
        let got_swapped = m2.dot_mt(&m1).unwrap();
        assert_eq!(got_swapped, NC(70, 14));

        assert_ne!(got, got_swapped);
    }
}
