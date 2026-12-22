//! Borrowed views into matrices and tensors: read-only slices, mutable
//! slices, re-slicing, and the operations that work on them directly.
//!
//! A slice borrows its parent, so no elements are copied until you call
//! `clone_into_matrix` / `clone_into_tensor`.
//!
//! Run with: `cargo run --example slicing`

use tensor_math::definitions::errors::TensorErrors;
use tensor_math::definitions::matrix::Matrix;
use tensor_math::definitions::tensor::Tensor;
use tensor_math::shape;

fn main() -> Result<(), TensorErrors> {
    // A 4 x 5 matrix holding 0..20.
    let mut m = Matrix::new(4, 5, (0..20).collect::<Vec<i64>>())?;
    println!("m =\n{m}\n");

    // ---------------------------------------------------------------
    // Read-only slices
    // ---------------------------------------------------------------

    // Rows 1..3 and columns 2..5. Ranges are half-open, as in Rust.
    let block = m.slice(1..3, 2..5)?;
    println!("block = m[1..3, 2..5], shape {}", block.shape());
    println!("block[(0, 0)] = {} (that's m[(1, 2)])", block[(0, 0)]);
    println!("block elements: {:?}", block.iter().collect::<Vec<_>>());
    for (i, row) in block.iter_rows().enumerate() {
        println!("  block row {i}: {row:?}");
    }

    // `reslice` moves the edges of a slice by signed (row, col) offsets:
    // the first pair shifts the start corner, the second the end corner.
    // Shrinking is like taking a sub-slice...
    let corner = block.reslice((0, 1), (-1, 0))?; // m[1..2, 3..5]
    println!(
        "block shrunk to m[1..2, 3..5] = {:?}",
        corner.iter().collect::<Vec<_>>()
    );
    // ...but a slice can also grow back out over its parent.
    let grown = block.reslice((-1, -1), (0, 0))?; // m[0..3, 1..5]
    println!("block grown to m[0..3, 1..5], shape {}", grown.shape());

    // Some operations accept slices directly, e.g. matrix-vector products.
    let v = vec![1, 1, 1];
    println!("block · [1, 1, 1] = {:?}", block.mat_vec_mul(&v)?);

    // `clone_into_matrix` copies the view into an owned matrix.
    let owned: Matrix<i64> = block.clone_into_matrix();
    println!("owned copy of block =\n{owned}\n");

    // Out-of-range slices are an error, not a panic.
    println!("m.slice(0..5, 0..1) -> {:?}\n", m.slice(0..5, 0..1).err());

    // ---------------------------------------------------------------
    // Mutable slices
    // ---------------------------------------------------------------

    // Zero out the top-left 2 x 2 block.
    {
        let mut top_left = m.slice_mut(0..2, 0..2)?;
        top_left.iter_mut().for_each(|x| *x = 0);
    }

    // Overwrite a block with the contents of another matrix.
    let patch = Matrix::from_value(2, 2, -1);
    m.slice_mut(2..4, 3..5)?.set_all(&patch)?;

    // Enumerated iteration gives (row, col) relative to the slice.
    for ((r, c), x) in m.slice_mut(0..4, 2..3)?.enumerated_iter_mut() {
        *x = 1000 + 10 * r as i64 + c as i64;
    }
    println!("m after mutable-slice edits =\n{m}\n");

    // ---------------------------------------------------------------
    // Rows, flips and concatenation
    // ---------------------------------------------------------------

    // Rows are plain `&mut [T]`, so the standard slice methods work.
    for row in m.iter_rows_mut() {
        row.sort_unstable();
    }
    println!("each row sorted in place =\n{m}");

    // Naming convention: the method name says what is being changed.
    // `flip_rows` reverses the elements *within* each row (left-right);
    // `flip_cols` reverses each column, i.e. the order of the rows (up-down).
    let small = Matrix::new(2, 3, vec![1, 2, 3, 4, 5, 6])?;
    println!("small =\n{small}");
    println!(
        "small.flip_rows() (left-right) =\n{}",
        small.clone().flip_rows()
    );
    println!(
        "small.flip_cols() (up-down) =\n{}",
        small.clone().flip_cols()
    );

    // The same goes for concatenation: `concat_along_rows` makes each row
    // longer (side by side), `concat_along_cols` makes each column longer
    // (stacked).
    let left = Matrix::new(2, 1, vec![0, 0])?;
    let below = Matrix::new(1, 3, vec![7, 8, 9])?;
    let side_by_side = left.concat_along_rows(small.clone())?;
    let stacked = small.concat_along_cols(below)?;
    println!("[left | small] =\n{side_by_side}");
    println!("[small ; below] =\n{stacked}\n");

    // ---------------------------------------------------------------
    // Tensor slices work the same way, with one range per axis.
    // ---------------------------------------------------------------

    let t = Tensor::new(shape![2, 3, 4], (0..24).collect::<Vec<i64>>())?;
    let middle = t.slice(&[0..2, 1..2, 1..3])?;
    println!("t[0..2, 1..2, 1..3] has shape {}", middle.shape());
    println!("elements: {:?}", middle.iter().collect::<Vec<_>>());

    let mut t = t;
    t.slice_mut(&[1..2, 0..3, 0..4])?
        .iter_mut()
        .for_each(|x| *x = -*x);
    println!("t with its second 3x4 sheet negated =\n{t}");

    Ok(())
}
