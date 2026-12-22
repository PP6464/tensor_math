//! Roots of polynomials of degree 2, 3 and 4, in closed form: [`solve_quadratic`],
//! [`solve_cubic`] and [`solve_quartic`]. Coefficients are complex and given lowest degree first.

use crate::definitions::errors::TensorErrors;
use crate::definitions::traits::{real, RealField};
use num::complex::ComplexFloat;
use num::{Complex, One, Zero};

/// Solves a quadratic. The coefficients are entered as a `&[Complex<R>; 3]` (for example
/// `&[Complex64; 3]`) where the index of the coefficient corresponds to the power of x,
/// e.g. [1, 2, 3\] would be 1 + 2x + 3x². Real coefficients must be converted to complex numbers
/// first, for example with `Complex::from`.
///
/// This fails if the leading coefficient is exactly 0. A leading coefficient that is small but
/// nonzero is valid, and gives correspondingly large roots.
///
/// # Examples
/// ```
/// use num::complex::Complex64;
/// use tensor_math::definitions::errors::TensorErrors;
/// use tensor_math::math::polynomials::solve_quadratic;
///
/// let roots = solve_quadratic(&[
///     Complex64::new(-1.0, 0.0),
///     Complex64::new(0.0, 0.0),
///     Complex64::new(1.0, 0.0),
/// ]).unwrap();
/// assert!(roots.iter().any(|root| *root == Complex64::new(1.0, 0.0)));
/// assert!(matches!(
///     solve_quadratic(&[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::ZERO]),
///     Err(TensorErrors::PolynomialLeadingCoefficientZero)
/// ));
/// ```
pub fn solve_quadratic<R: RealField>(
    coefficients: &[Complex<R>; 3],
) -> Result<[Complex<R>; 2], TensorErrors> {
    if coefficients[2] == Complex::zero() {
        return Err(TensorErrors::PolynomialLeadingCoefficientZero);
    }

    let a = coefficients[2];
    let b = coefficients[1];
    let c = coefficients[0];

    let (two, four) = (real::<R>(2.0), real::<R>(4.0));

    let d = b.powi(2) - a * four * c;

    // Computing -b ± sqrt(d) directly cancels catastrophically for whichever root has -b and
    // sqrt(d) nearly equal. Instead, take the sign of sqrt(d) that adds to the magnitude of b, so
    // that q = -(b ± sqrt(d)) / 2 involves no cancellation, then use that the roots are q / a and
    // c / q (as their product is c / a). This is the standard stable form, see e.g. Numerical
    // Recipes §5.6. The sign adds to the magnitude of b exactly when Re(conj(b) * sqrt(d)) >= 0.
    let sqrt_d = d.sqrt();
    let flipped = (b.conj() * sqrt_d).re < R::zero();
    let q = if flipped {
        -(b - sqrt_d) / two
    } else {
        -(b + sqrt_d) / two
    };

    // q is only 0 if b = d = 0, and so c = 0: then 0 is a double root.
    if q == Complex::zero() {
        return Ok([Complex::zero(), Complex::zero()]);
    }

    // The roots are returned in the order (-b + sqrt(d)) / 2a, (-b - sqrt(d)) / 2a, using the
    // principal square root.
    if flipped {
        Ok([q / a, c / q])
    } else {
        Ok([c / q, q / a])
    }
}

/// Solves a cubic. The coefficients are entered as a `&[Complex<R>; 4]` (for example
/// `&[Complex64; 4]`) where the index of the coefficient corresponds to the power of x,
/// e.g. [1, 2, 3, 4\] would be 1 + 2x + 3x² + 4x³. Real coefficients must be converted to complex
/// numbers first, for example with `Complex::from`.
///
/// This fails if the leading coefficient is exactly 0. A leading coefficient that is small but
/// nonzero is valid, and gives correspondingly large roots.
///
/// # Examples
/// ```
/// use num::complex::Complex64;
/// use tensor_math::math::polynomials::solve_cubic;
///
/// // x³ - 1 = 0
/// let roots = solve_cubic(&[
///     Complex64::new(-1.0, 0.0),
///     Complex64::ZERO,
///     Complex64::ZERO,
///     Complex64::new(1.0, 0.0),
/// ]).unwrap();
/// assert_eq!(roots.len(), 3);
/// ```
pub fn solve_cubic<R: RealField>(
    coefficients: &[Complex<R>; 4],
) -> Result<[Complex<R>; 3], TensorErrors> {
    if coefficients[3] == Complex::zero() {
        return Err(TensorErrors::PolynomialLeadingCoefficientZero);
    }

    let a = coefficients[3];
    let b = coefficients[2];
    let c = coefficients[1];
    let d = coefficients[0];

    let (two, three, nine) = (real::<R>(2.0), real::<R>(3.0), real::<R>(9.0));
    let (twenty_seven, fifty_four) = (real::<R>(27.0), real::<R>(54.0));

    // With x = z - b/(3a), the depressed cubic is z^3 + 3qz - 2r = 0.
    let q = (a * three * c - b.powi(2)) / (a.powi(2) * nine);
    let r = (a * nine * b * c - a.powi(2) * twenty_seven * d - b.powi(3) * two)
        / (a.powi(3) * fifty_four);

    // Cardano's discriminant gives s^3; t = -q/s enforces st = -q.
    let d = r.powi(2) + q.powi(3);

    // s^3 = r ± sqrt(d), and either sign works as the other one is t^3, so swapping them just
    // swaps s and t. Take the sign that adds to the magnitude of r (exactly when
    // Re(conj(r) * sqrt(d)) >= 0), as the other can cancel to (nearly) 0, which loses accuracy
    // and makes t = -q/s divide by 0 (e.g. for x^3 + 1).
    let sqrt_d = d.sqrt();
    let s_cubed = if (r.conj() * sqrt_d).re < R::zero() {
        r - sqrt_d
    } else {
        r + sqrt_d
    };

    // The non-real cube roots of unity provide the other two roots.
    let omega = Complex {
        re: -real::<R>(0.5),
        im: three.sqrt() / two,
    };

    let s = s_cubed.cbrt();
    // s is only 0 if r = d = 0, and so q = 0: then t = 0 too, and z = 0 is a triple root.
    let t = if s == Complex::zero() {
        Complex::zero()
    } else {
        (-q) / s
    };

    let offset = b / (a * three);

    Ok([
        s + t - offset,
        s * omega + t * omega.powi(2) - offset,
        s * omega.powi(2) + t * omega - offset,
    ])
}

/// Solves a quartic. The coefficients are entered as a `&[Complex<R>; 5]` (for example
/// `&[Complex64; 5]`) where the index of the coefficient corresponds to the power of x,
/// e.g. [1, 2, 3, 4, 5\] would be 1 + 2x + 3x² + 4x³ + 5x⁴. Real coefficients must be converted to
/// complex numbers first, for example with `Complex::from`.
///
/// This fails if the leading coefficient is exactly 0. A leading coefficient that is small but
/// nonzero is valid, and gives correspondingly large roots.
///
/// # Examples
/// ```
/// use num::complex::Complex64;
/// use tensor_math::math::polynomials::solve_quartic;
///
/// // x⁴ - 1 = 0
/// let roots = solve_quartic(&[
///     Complex64::new(-1.0, 0.0),
///     Complex64::ZERO,
///     Complex64::ZERO,
///     Complex64::ZERO,
///     Complex64::new(1.0, 0.0),
/// ]).unwrap();
/// assert_eq!(roots.len(), 4);
/// ```
pub fn solve_quartic<R: RealField>(
    coefficients: &[Complex<R>; 5],
) -> Result<[Complex<R>; 4], TensorErrors> {
    if coefficients[4] == Complex::zero() {
        return Err(TensorErrors::PolynomialLeadingCoefficientZero);
    }

    let a = coefficients[4];
    let b = coefficients[3];
    let c = coefficients[2];
    let d = coefficients[1];
    let e = coefficients[0];

    let (three, four, eight) = (real::<R>(3.0), real::<R>(4.0), real::<R>(8.0));
    let (sixteen, sixty_four) = (real::<R>(16.0), real::<R>(64.0));

    // Ferrari's resolvent cubic gives the squares of the terms in the quartic factorization.
    let yi_squared = solve_cubic(&[
        -(-b.powi(3) + a * four * b * c - a.powi(2) * eight * d).powi(2),
        b.powi(4) * three + a.powi(2) * sixteen * c.powi(2) + a.powi(2) * sixteen * b * d
            - a * sixteen * b.powi(2) * c
            - a.powi(3) * sixty_four * e,
        -(b.powi(2) * three - a * eight * c),
        Complex::one(),
    ])?;

    // The factorization needs square roots of the resolvent roots whose product is `target`.
    // Flipping the sign of one square root flips the sign of the product, so exactly one of the
    // two possible products is `target` (in exact arithmetic). Rather than testing against a
    // tolerance, pick the sign whose product is closest to `target`.
    let target = -b.powi(3) + a * four * b * c - a.powi(2) * eight * d;
    let y0 = yi_squared[0].sqrt();
    let y1 = yi_squared[1].sqrt();
    let mut y2 = yi_squared[2].sqrt();

    if (y0 * y1 * y2 - target).abs() > (y0 * y1 * y2 + target).abs() {
        y2 = -y2;
    }

    Ok([
        (-b + y0 + y1 + y2) / (a * four),
        (-b + y0 - y1 - y2) / (a * four),
        (-b - y0 + y1 - y2) / (a * four),
        (-b - y0 - y1 + y2) / (a * four),
    ])
}

#[cfg(test)]
mod polynomials_tests {
    use num::complex::{Complex32, Complex64, ComplexFloat};
    use std::ops::Add;
    use tensor_math::definitions::approx_eq::{ApproxEq, Tol};
    use tensor_math::definitions::errors::TensorErrors;
    use tensor_math::math::polynomials::{solve_cubic, solve_quadratic, solve_quartic};

    #[test]
    fn leading_coefficient_is_zero() {
        let c1 = [
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let c2 = [
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];
        let c3 = [
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(1.0, 0.0),
            Complex64::new(0.0, 0.0),
        ];

        let err = solve_quadratic(&c1).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::PolynomialLeadingCoefficientZero
        ));

        let err = solve_cubic(&c2).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::PolynomialLeadingCoefficientZero
        ));

        let err = solve_quartic(&c3).unwrap_err();
        assert!(matches!(
            err,
            TensorErrors::PolynomialLeadingCoefficientZero
        ));
    }

    #[test]
    fn solve_quadratic_poly() {
        let coefficients = [
            Complex64 { re: 1.0, im: 2.0 },
            Complex64 { re: 0.0, im: -2.0 },
            Complex64 { re: 5.0, im: 0.0 },
        ];
        let roots = solve_quadratic(&coefficients).unwrap();

        assert_eq!(roots.len(), 2);
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[0].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(1e-15)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[1].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(1e-15)));
    }

    #[test]
    fn solve_cubic_poly() {
        let coefficients = [
            Complex64 { re: 4.0, im: 0.0 },
            Complex64 { re: 3.0, im: 0.0 },
            Complex64 { re: 2.0, im: 0.0 },
            Complex64 { re: 1.0, im: 0.0 },
        ];
        let roots = solve_cubic(&coefficients).unwrap();

        assert_eq!(roots.len(), 3);
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[0].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-15)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[1].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-15)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[2].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-15)));

        let coefficients2 = [
            Complex64 { re: 45.0, im: -2.0 },
            Complex64 { re: -3.0, im: 4.0 },
            Complex64 { re: 2.0, im: 3.0 },
            Complex64 { re: 1.0, im: 10.0 },
        ];
        let roots2 = solve_cubic(&coefficients2).unwrap();

        assert_eq!(roots2.len(), 3);
        assert!((coefficients2
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots2[0].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-11)));
        assert!((coefficients2
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots2[1].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-11)));
        assert!((coefficients2
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots2[2].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-11)));
    }

    #[test]
    fn solve_quartic_poly() {
        let coefficients = [
            Complex64 { re: 4.5, im: -2.0 },
            Complex64 { re: 3.4, im: 5.0 },
            Complex64 { re: 2.1, im: 3.0 },
            Complex64 { re: 1.2, im: 2.0 },
            Complex64 { re: 1.1, im: -10.0 },
        ];

        let roots = solve_quartic(&coefficients).unwrap();
        assert_eq!(roots.len(), 4);

        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[0].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-10)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[1].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-10)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[2].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-10)));
        assert!((coefficients
            .iter()
            .enumerate()
            .map(|(i, c)| c * roots[3].powi(i as i32))
            .reduce(Complex64::add)
            .unwrap()
            .abs())
        .approx_eq(&0.0, Tol::absolute(2e-10)));
    }

    #[test]
    fn complex32_polynomial_roots() {
        use num::complex::Complex32;

        let tol = Tol::absolute(1e-4);
        let c = |re: f32| Complex32::new(re, 0.0);
        let contains =
            |roots: &[Complex32], root: Complex32| roots.iter().any(|x| x.approx_eq(&root, tol));

        // x^2 - 3x + 2 = (x - 1)(x - 2)
        let roots = solve_quadratic(&[c(2.0), c(-3.0), c(1.0)]).unwrap();
        assert!(contains(&roots, c(1.0)) && contains(&roots, c(2.0)));

        // x^2 + 1
        let roots = solve_quadratic(&[c(1.0), c(0.0), c(1.0)]).unwrap();
        assert!(contains(&roots, Complex32::I) && contains(&roots, -Complex32::I));

        // (x - 1)(x - 2)(x - 3) = x^3 - 6x^2 + 11x - 6
        let roots = solve_cubic(&[c(-6.0), c(11.0), c(-6.0), c(1.0)]).unwrap();
        assert!(contains(&roots, c(1.0)) && contains(&roots, c(2.0)) && contains(&roots, c(3.0)));

        // (x - 1)(x + 1)(x - 2)(x + 2) = x^4 - 5x^2 + 4. Ferrari's method loses about half of
        // the digits to cancellation, hence the looser tolerance.
        let roots = solve_quartic(&[c(4.0), c(0.0), c(-5.0), c(0.0), c(1.0)]).unwrap();
        for root in [1.0, -1.0, 2.0, -2.0] {
            assert!(roots
                .iter()
                .any(|x| x.approx_eq(&c(root), Tol::absolute(1e-3))));
        }
    }

    #[test]
    fn polynomial_roots_do_not_depend_on_scale() {
        let tol = Tol::absolute(1e-6);
        let c = |re: f64| Complex64::new(re, 0.0);
        let contains =
            |roots: &[Complex64], root: f64| roots.iter().any(|x| x.approx_eq(&c(root), tol));

        // 1e-20 * (x - 1)(x - 2): only an exactly zero leading coefficient is an error.
        let roots = solve_quadratic(&[c(2e-20), c(-3e-20), c(1e-20)]).unwrap();
        assert!(contains(&roots, 1.0) && contains(&roots, 2.0));

        // (x - 1000)(x + 1000)(x - 2000)(x + 2000) = x^4 - 5e6 x^2 + 4e12
        let roots = solve_quartic(&[c(4e12), c(0.0), c(-5e6), c(0.0), c(1.0)]).unwrap();
        for root in [1000.0, -1000.0, 2000.0, -2000.0] {
            assert!(roots
                .iter()
                .any(|x| x.approx_eq(&c(root), Tol::absolute(1e-3))));
        }
    }

    #[test]
    fn quadratic_roots_avoid_cancellation() {
        let c = |re: f64| Complex64::new(re, 0.0);

        // x^2 + 1e8 x + 1: the small root is -1e-8 (to about 16 digits), which the textbook
        // formula gets wrong by 25% as -b + sqrt(d) cancels.
        let roots = solve_quadratic(&[c(1.0), c(1e8), c(1.0)]).unwrap();
        assert!(roots[0].approx_eq(&c(-1e-8), Tol::eps(4.0)));
        assert!(roots[1].approx_eq(&c(-1e8), Tol::eps(4.0)));

        // The same in the other direction, and for a purely imaginary b.
        let roots = solve_quadratic(&[c(1.0), c(-1e8), c(1.0)]).unwrap();
        assert!(roots[0].approx_eq(&c(1e8), Tol::eps(4.0)));
        assert!(roots[1].approx_eq(&c(1e-8), Tol::eps(4.0)));
        let i = Complex64::I;
        let roots = solve_quadratic(&[c(1.0), i * 1e8, c(1.0)]).unwrap();
        // x^2 + 1e8 i x + 1 has roots i(-1e8 ± sqrt(1e16 + 4)) / 2.
        assert!(roots
            .iter()
            .any(|x| x.approx_eq(&(i * 1e-8), Tol::eps(4.0))));
        assert!(roots
            .iter()
            .any(|x| x.approx_eq(&(-i * 1e8), Tol::eps(4.0))));

        // f32 has far fewer digits, so the cancellation was even worse there.
        let roots =
            solve_quadratic(&[Complex32::ONE, Complex32::new(1e4, 0.0), Complex32::ONE]).unwrap();
        assert!(roots[0].approx_eq(&Complex32::new(-1e-4, 0.0), Tol::eps(4.0)));

        // x^2 = 0 and x^2 - 1 = 0, the latter in the order (-b + sqrt(d)) / 2a, (-b - sqrt(d)) / 2a.
        assert_eq!(
            solve_quadratic(&[c(0.0), c(0.0), c(1.0)]).unwrap(),
            [c(0.0), c(0.0)]
        );
        assert_eq!(
            solve_quadratic(&[c(-1.0), c(0.0), c(1.0)]).unwrap(),
            [c(1.0), c(-1.0)]
        );
    }

    #[test]
    fn cubic_roots_avoid_cancellation() {
        let tol = Tol::absolute(1e-12);
        let c = |re: f64| Complex64::new(re, 0.0);
        let contains =
            |roots: &[Complex64], root: Complex64| roots.iter().any(|x| x.approx_eq(&root, tol));
        let half_sqrt_3 = 3f64.sqrt() / 2.0;

        // x^3 + 1: r + sqrt(d) cancels to exactly 0 with the other sign.
        let roots = solve_cubic(&[c(1.0), c(0.0), c(0.0), c(1.0)]).unwrap();
        assert!(contains(&roots, c(-1.0)));
        assert!(contains(&roots, Complex64::new(0.5, half_sqrt_3)));
        assert!(contains(&roots, Complex64::new(0.5, -half_sqrt_3)));

        // x^3 and (x + 2)^3 = x^3 + 6x^2 + 12x + 8 are triple roots, where s = t = 0.
        assert_eq!(
            solve_cubic(&[c(0.0), c(0.0), c(0.0), c(1.0)]).unwrap(),
            [c(0.0); 3]
        );
        let roots = solve_cubic(&[c(8.0), c(12.0), c(6.0), c(1.0)]).unwrap();
        assert!(roots.iter().all(|x| x.approx_eq(&c(-2.0), tol)));

        // The same in f32.
        let roots = solve_cubic(&[
            Complex32::ONE,
            Complex32::ZERO,
            Complex32::ZERO,
            Complex32::ONE,
        ])
        .unwrap();
        assert!(roots
            .iter()
            .any(|x| x.approx_eq(&Complex32::new(-1.0, 0.0), Tol::absolute(1e-6))));
        assert!(roots.iter().all(|x| x.is_finite()));
    }
}
