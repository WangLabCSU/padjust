use crate::utils::{resolve_n, validate_iter, validate_slice};
use crate::{Error, Float};

pub(crate) fn none<T: Float>(p: &[T], explicit_n: Option<usize>) -> Result<(), Error> {
    let n_non_nan = validate_slice(p)?;
    resolve_n(explicit_n, n_non_nan)?;
    Ok(())
}

pub(crate) fn none_iter<'a, T, I>(iter: I, explicit_n: Option<usize>) -> Result<(), Error>
where
    T: Float + 'a,
    I: Iterator<Item = &'a mut T>,
{
    let n_non_nan = validate_iter(iter.map(|s| *s))?;
    resolve_n(explicit_n, n_non_nan)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn none_counts_only_non_nan_values_toward_the_minimum_count() {
        assert_eq!(none(&[0.25, f64::NAN, 0.5], Some(2)), Ok(()));
    }

    #[test]
    fn none_iter_preserves_signed_zero_and_nan_payloads() {
        let mut p = [
            0.0_f64,
            -0.0,
            f64::from_bits(0x7ff8_0000_0000_1234),
            0.25,
            1.0,
        ];
        let orig = p.map(f64::to_bits);

        none_iter(p.iter_mut(), None).expect("valid iter");
        assert_eq!(p.map(f64::to_bits), orig);
    }
}
