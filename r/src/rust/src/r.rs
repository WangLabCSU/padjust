use core::str::FromStr;

use extendr_api::scalar::{Rint, Scalar};
use extendr_api::{
    CanBeNA, Length, Rinternals, Robj, Rtype, Types, extendr, extendr_module, rtype_to_sxp,
};
use padjust_core::{Method, Pi0};

use crate::error::Error;

fn parse_f64(robj: &Robj) -> Option<f64> {
    if robj.len() != 1 {
        return None;
    }
    match robj.rtype() {
        Rtype::Doubles => robj.as_real_slice().map(|slice| slice[0]),
        Rtype::Integers => robj.as_integer_slice().map(|slice| {
            let v = Rint::from(slice[0]);
            if v.is_na() {
                f64::NAN
            } else {
                f64::from(v.inner())
            }
        }),
        _ => None,
    }
}

fn parse_optional_usize(robj: &Robj, arg: &'static str) -> Result<Option<usize>, Error> {
    if robj.is_null() {
        return Ok(None);
    }
    if robj.len() != 1 {
        return Err(Error::InvalidUsize { arg });
    }

    match robj.rtype() {
        Rtype::Integers => {
            let raw = robj.as_integer_slice().ok_or(Error::InvalidUsize { arg })?[0];
            let v = Rint::from(raw);
            if v.is_na() {
                return Err(Error::InvalidUsize { arg });
            }
            usize::try_from(v.inner())
                .map(Some)
                .map_err(|_| Error::InvalidUsize { arg })
        }
        Rtype::Doubles => {
            let dv = robj.as_real_slice().ok_or(Error::InvalidUsize { arg })?[0];
            parse_usize_from_f64(dv, arg).map(Some)
        }
        _ => Err(Error::InvalidUsize { arg }),
    }
}

fn parse_usize_from_f64(dv: f64, arg: &'static str) -> Result<usize, Error> {
    #[expect(
        clippy::cast_precision_loss,
        reason = "u64::MAX as f64 rounds up to exact 2^64, the exclusive upper bound of u64"
    )]
    let upper_bound = u64::MAX as f64;
    if !dv.is_finite() || dv < 0.0 || dv.fract() != 0.0 || dv >= upper_bound {
        return Err(Error::InvalidUsize { arg });
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "dv is verified finite, non-negative, integral, and strictly below 2^64"
    )]
    let as_u64 = dv as u64;
    usize::try_from(as_u64).map_err(|_| Error::InvalidUsize { arg })
}

fn parse_pi0_override(pi0: &Robj, lambda: &Robj) -> Result<Option<Pi0>, Error> {
    if !pi0.is_null() && !lambda.is_null() {
        return Err(Error::ConflictingPi0AndLambda);
    }

    if !lambda.is_null() {
        let val = parse_f64(lambda).ok_or(Error::InvalidLambdaType)?;
        return Ok(Some(Pi0::lambda(val)?));
    }

    if !pi0.is_null() {
        if pi0.rtype() == Rtype::Strings && pi0.len() == 1 {
            if let Some(mode) = pi0.as_str() {
                return parse_pi0_mode_str(mode).map(Some);
            }
        }
        if let Some(val) = parse_f64(pi0) {
            return Ok(Some(Pi0::fixed(val)?));
        }
        return Err(Error::InvalidPi0Type);
    }

    Ok(None)
}

fn parse_pi0_mode_str(mode: &str) -> Result<Pi0, Error> {
    match mode {
        "bootstrap" => Ok(Pi0::bootstrap()),
        "smoother" => Ok(Pi0::smoother()),
        _ => Err(Error::UnknownPi0Method {
            mode: mode.to_owned(),
        }),
    }
}

fn resolve_method(method_name: &str, pi0_override: Option<Pi0>) -> Result<Method, Error> {
    let base = Method::from_str(method_name)?;
    match (base, pi0_override) {
        (Method::QValue(_), Some(mode)) => Ok(Method::QValue(mode)),
        (_, Some(_)) => Err(Error::UnexpectedPi0Option),
        (_, None) => Ok(base),
    }
}

#[extendr]
#[expect(
    clippy::needless_pass_by_value,
    reason = "extendr requires owned Robj parameters"
)]
fn padjust(p: &[f64], method: &str, n: Robj, pi0: Robj, lambda: Robj) -> Result<Robj, Error> {
    let pi0_override = parse_pi0_override(&pi0, &lambda)?;
    let resolved = resolve_method(method, pi0_override)?;
    let n_val = parse_optional_usize(&n, "n")?;

    let mut out = Robj::alloc_vector(rtype_to_sxp(Rtype::Doubles), p.len());
    let values = out
        .as_real_slice_mut()
        .expect("allocated REALSXP always yields a mutable real slice");
    values.copy_from_slice(p);
    adjust_slice(values, resolved, n_val)?;

    Ok(out)
}

fn adjust_slice(values: &mut [f64], method: Method, n: Option<usize>) -> Result<(), Error> {
    match n {
        Some(total) => method.adjust_with_n(values, total)?,
        None => method.adjust(values)?,
    }
    Ok(())
}

extendr_module! {
    mod r;
    fn padjust;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjusts_bh_and_preserves_r_na_real_payload() {
        // R's NA_REAL IEEE 754 bit payload on little-endian platforms (1954 in low word).
        let na_real = f64::from_bits(0x7ff0_0000_0000_07a2);
        let nan = f64::NAN;
        let mut values = [0.01, na_real, 0.04, nan];

        let method = resolve_method("bonferroni", None).expect("valid method");
        adjust_slice(&mut values, method, None).expect("valid adjustment");
        assert_eq!(values[0].to_bits(), 0.02_f64.to_bits());
        assert_eq!(values[1].to_bits(), na_real.to_bits());
        assert_eq!(values[2].to_bits(), 0.08_f64.to_bits());
        assert_eq!(values[3].to_bits(), nan.to_bits());
    }

    #[test]
    fn handles_empty_slice() {
        let mut empty: [f64; 0] = [];
        let method = resolve_method("BH", None).expect("valid method");
        adjust_slice(&mut empty, method, None).expect("empty slice");
    }

    #[test]
    fn reports_error_without_mutating_slice() {
        let mut values = [0.01, 1.5, 0.04];
        let method = resolve_method("holm", None).expect("valid method");
        let err = adjust_slice(&mut values, method, None).unwrap_err();
        assert!(
            matches!(
                err,
                Error::Core(padjust_core::Error::InvalidPValue { index: 1, .. })
            ),
            "unexpected error: {err}"
        );
        assert_eq!(
            values.map(f64::to_bits),
            [0.01_f64, 1.5, 0.04].map(f64::to_bits)
        );
    }

    #[test]
    fn rejects_pi0_override_for_non_qvalue_method() {
        let fixed = Pi0::fixed(0.5).expect("valid pi0");
        let err = resolve_method("BH", Some(fixed)).unwrap_err();
        assert!(
            matches!(err, Error::UnexpectedPi0Option),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn validates_usize_from_f64() {
        assert_eq!(parse_usize_from_f64(0.0, "n").expect("zero"), 0);
        assert_eq!(parse_usize_from_f64(42.0, "n").expect("integer"), 42);
        assert!(matches!(
            parse_usize_from_f64(-1.0, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
        assert!(matches!(
            parse_usize_from_f64(1.5, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
        assert!(matches!(
            parse_usize_from_f64(f64::NAN, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
        assert!(matches!(
            parse_usize_from_f64(f64::INFINITY, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
        assert!(matches!(
            parse_usize_from_f64(18_446_744_073_709_551_616.0, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
        assert!(matches!(
            parse_usize_from_f64(1e30, "n"),
            Err(Error::InvalidUsize { arg: "n" })
        ));
    }

    #[test]
    fn parses_full_lowercase_pi0_names() {
        assert_eq!(parse_pi0_mode_str("bootstrap").unwrap(), Pi0::bootstrap());
        assert_eq!(parse_pi0_mode_str("smoother").unwrap(), Pi0::smoother());
    }

    #[test]
    fn reports_unknown_pi0_names_verbatim() {
        for input in ["boot", "smooth", "Bootstrap", "SMOOTHER", "other"] {
            assert!(matches!(
                parse_pi0_mode_str(input),
                Err(Error::UnknownPi0Method { mode }) if mode == input
            ));
        }
    }
}
