//! The [`shape!`](crate::shape!) and [`transpose!`](crate::transpose!) macros.
//!
//! Like all exported macros, these live at the crate root, so import them as
//! `tensor_math::shape` and `tensor_math::transpose`.

#[macro_export]
/// Creates a shape from varargs of type usize.
///
/// # Examples
///
/// ```
/// use tensor_math::shape;
///
/// let matrix_shape = shape![2, 3];
/// assert_eq!(matrix_shape.rank(), 2);
/// assert_eq!(matrix_shape.element_count(), 6);
/// ```
macro_rules! shape {
    ($($shape_dimensions:expr),*$(,)?) => {
        tensor_math::definitions::shape::Shape::new(vec![$($shape_dimensions),*])
    };
}

#[macro_export]
/// Constructs a transpose using the specified permutation.
/// Assumes the permutation is valid so will panic if it is not.
///
/// # Examples
///
/// ```
/// use tensor_math::transpose;
///
/// let swap_rows_and_columns = transpose![1, 0];
/// assert_eq!(swap_rows_and_columns.permutation(), &[1, 0]);
/// ```
macro_rules! transpose {
    ($($x:expr),*$(,)?) => {
        tensor_math::definitions::transpose::Transpose::new(&[$($x),*]).unwrap()
    };
}

#[macro_export]
#[doc(hidden)]
/// Implement an operation element-wise for tensors and matrices.
/// Also allows you to implement operations with a tensor/matrix and a single value
/// By applying the operation between it and each element of the tensor/matrix in turn.
/// # Examples
///
/// ```
/// use std::ops::Add;
/// // The item-context invocation is `impl_bin_op!(Add, add);`.
/// let add: fn(i32, i32) -> i32 = <i32 as Add>::add;
/// assert_eq!(add(2, 3), 5);
/// ```
macro_rules! impl_bin_op {
    ($op:ident, $op_fn:ident) => {
        impl<T: $op<Output = T>> $op<Tensor<T>> for Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: Tensor<T>) -> Tensor<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let strides = self.strides.clone();
                let shape = self.shape.clone();

                let elements = self
                    .elements
                    .into_iter()
                    .zip(rhs.elements.into_iter())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Tensor {
                    strides,
                    shape,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<Tensor<T>> for &Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: Tensor<T>) -> Tensor<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let strides = self.strides.clone();
                let shape = self.shape.clone();

                let elements = self
                    .elements
                    .iter()
                    .cloned()
                    .zip(rhs.elements.into_iter())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Tensor {
                    strides,
                    shape,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&Tensor<T>> for &Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: &Tensor<T>) -> Tensor<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let elements = self
                    .elements
                    .iter()
                    .cloned()
                    .zip(rhs.elements.iter().cloned())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Tensor {
                    strides: self.strides.clone(),
                    shape: self.shape.clone(),
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&Tensor<T>> for Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: &Tensor<T>) -> Tensor<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let strides = self.strides.clone();
                let shape = self.shape.clone();

                let elements = self
                    .elements
                    .into_iter()
                    .zip(rhs.elements.iter().cloned())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Tensor {
                    strides,
                    shape,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<T> for &Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: T) -> Tensor<T> {
                self.map_refs(|x| x.clone().$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<T> for Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: T) -> Tensor<T> {
                self.map(|x| x.$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&T> for Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: &T) -> Tensor<T> {
                self.map(|x| x.$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&T> for &Tensor<T> {
            type Output = Tensor<T>;

            fn $op_fn(self, rhs: &T) -> Tensor<T> {
                self.map_refs(|x| x.clone().$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<Matrix<T>> for Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: Matrix<T>) -> Matrix<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let (rows, cols) = (self.rows, self.cols);

                let elements = self
                    .elements
                    .into_iter()
                    .zip(rhs.elements.into_iter())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Matrix {
                    rows,
                    cols,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<Matrix<T>> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: Matrix<T>) -> Matrix<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let elements = self
                    .elements
                    .iter()
                    .cloned()
                    .zip(rhs.elements.into_iter())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Matrix {
                    rows: self.rows,
                    cols: self.cols,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&Matrix<T>> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: &Matrix<T>) -> Matrix<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let elements = self
                    .elements
                    .iter()
                    .cloned()
                    .zip(rhs.elements.iter().cloned())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Matrix {
                    rows: self.rows,
                    cols: self.cols,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&Matrix<T>> for Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: &Matrix<T>) -> Matrix<T> {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                let elements = self
                    .elements
                    .into_iter()
                    .zip(rhs.elements.iter().cloned())
                    .map(|(a, b)| a.$op_fn(b))
                    .collect();

                Matrix {
                    rows: rhs.rows,
                    cols: rhs.cols,
                    elements,
                }
            }
        }
        impl<T: $op<Output = T> + Clone> $op<T> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: T) -> Matrix<T> {
                self.map_refs(|x| x.clone().$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<T> for Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: T) -> Matrix<T> {
                self.map(|x| x.$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&T> for Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: &T) -> Matrix<T> {
                self.map(|x| x.$op_fn(rhs.clone()))
            }
        }
        impl<T: $op<Output = T> + Clone> $op<&T> for &Matrix<T> {
            type Output = Matrix<T>;

            fn $op_fn(self, rhs: &T) -> Matrix<T> {
                self.map_refs(|x| x.clone().$op_fn(rhs.clone()))
            }
        }
    };
}
#[macro_export]
#[doc(hidden)]
/// Implement an assignment operation element-wise for tensors and matrices.
/// # Examples
///
/// ```
/// use std::ops::AddAssign;
/// // The item-context invocation is `impl_assign_op!(AddAssign, add_assign);`.
/// let mut value = 2;
/// value.add_assign(3);
/// assert_eq!(value, 5);
/// ```
macro_rules! impl_assign_op {
    ($op:ident, $op_fn:ident) => {
        impl<T: $op> $op<Tensor<T>> for Tensor<T> {
            fn $op_fn(&mut self, rhs: Tensor<T>) {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                for (a, b) in self.elements.iter_mut().zip(rhs.elements.into_iter()) {
                    a.$op_fn(b);
                }
            }
        }
        impl<T: $op> $op<Matrix<T>> for Matrix<T> {
            fn $op_fn(&mut self, rhs: Matrix<T>) {
                assert_eq!(
                    self.shape(),
                    rhs.shape(),
                    "{}",
                    TensorErrors::<f64>::IncompatibleShapes {
                        shape_1: self.shape(),
                        shape_2: rhs.shape(),
                        op: "elementwise_op",
                    }
                );

                for (a, b) in self.elements.iter_mut().zip(rhs.elements.into_iter()) {
                    a.$op_fn(b);
                }
            }
        }
    };
}

pub(crate) mod internal_macros {
    #[macro_export]
    /// # Examples
    ///
    /// ```
    /// assert_eq!(tensor_math::mat_addr!((1, 2), 4), 6);
    /// ```
    macro_rules! mat_addr {
        ($indices:expr, $cols:expr) => {
            $indices.0 * $cols + $indices.1
        };
    }
}
