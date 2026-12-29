//! Zero-TLS C ABI bridge exposing the `padjust` crate to the R package.

mod error;

use core::ffi::{CStr, c_char, c_int};
use core::mem::MaybeUninit;
use core::slice;
use core::str::FromStr;

use padjust::{Method, Pi0};

use crate::error::Error;

const PI0_DEFAULT: u8 = 0;
const PI0_BOOTSTRAP: u8 = 1;
const PI0_SMOOTHER: u8 = 2;
const PI0_LAMBDA: u8 = 3;
const PI0_FIXED: u8 = 4;

fn write_error(msg: &str, err_buf: *mut c_char, err_buf_len: usize) {
    if err_buf.is_null() || err_buf_len == 0 {
        return;
    }
    let max_copy = err_buf_len - 1;
    let bytes = msg.as_bytes();
    let count = bytes.len().min(max_copy);
    // SAFETY: Caller guarantees `err_buf` is valid for writes of `err_buf_len` bytes.
    // Using `MaybeUninit<u8>` avoids UB when `err_buf` is uninitialized C memory.
    let dst = unsafe { slice::from_raw_parts_mut(err_buf.cast::<MaybeUninit<u8>>(), err_buf_len) };
    for (out, &byte) in dst[..count].iter_mut().zip(&bytes[..count]) {
        out.write(if byte == 0 { b' ' } else { byte });
    }
    dst[count].write(0);
}

fn resolve_method(method_name: &str, pi0_kind: u8, pi0_arg: f64) -> Result<Method, Error> {
    let base = Method::from_str(method_name)?;
    let pi0_override = match pi0_kind {
        PI0_DEFAULT => None,
        PI0_BOOTSTRAP => Some(Pi0::bootstrap()),
        PI0_SMOOTHER => Some(Pi0::smoother()),
        PI0_LAMBDA => Some(Pi0::lambda(pi0_arg)?),
        PI0_FIXED => Some(Pi0::fixed(pi0_arg)?),
        kind => return Err(Error::InvalidPi0Kind { kind }),
    };

    match (base, pi0_override) {
        (Method::QValue(_), Some(mode)) => Ok(Method::QValue(mode)),
        (_, Some(_)) => Err(Error::UnexpectedPi0Option),
        (_, None) => Ok(base),
    }
}

/// # Safety
///
/// See [`padjust_r_adjust`].
unsafe fn adjust_impl(
    ptr: *mut f64,
    len: usize,
    method_ptr: *const c_char,
    has_n: u8,
    n: usize,
    pi0_kind: u8,
    pi0_arg: f64,
) -> Result<(), Error> {
    if method_ptr.is_null() {
        return Err(Error::NullMethodPointer);
    }
    // SAFETY: Checked non-null; caller guarantees NUL-terminated C string.
    let method_name = unsafe { CStr::from_ptr(method_ptr) }
        .to_str()
        .map_err(|_| Error::InvalidUtf8Method)?;

    let method = resolve_method(method_name, pi0_kind, pi0_arg)?;

    let values: &mut [f64] = if len == 0 {
        &mut []
    } else {
        if ptr.is_null() {
            return Err(Error::NullValuesPointer);
        }
        // SAFETY: Caller guarantees `ptr` is valid for `len` mutable `f64` values.
        unsafe { slice::from_raw_parts_mut(ptr, len) }
    };

    if has_n != 0 {
        method.adjust_with_n(values, n)?;
    } else {
        method.adjust(values)?;
    }
    Ok(())
}

/// Adjusts a mutable array of `f64` p-values in place via the C ABI.
///
/// Returns `0` on success. On failure, writes a NUL-terminated UTF-8 message
/// into `err_buf` (if non-null and non-empty) and returns a non-zero code.
///
/// Avoids Rust native TLS (`thread_local!`, `catch_unwind`) on the call path
/// so Windows DLLs linked with GNU `ld` never hit `IMAGE_REL_AMD64_SECREL`
/// relocation bugs.
///
/// # Safety
///
/// - If `len > 0`, `ptr` must be non-null, properly aligned for `f64`, and
///   valid for reads and writes of `len` elements without aliasing.
/// - `method_ptr` must be a valid NUL-terminated C string.
/// - If `err_buf` is non-null and `err_buf_len > 0`, `err_buf` must be valid
///   for writes of `err_buf_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn padjust_r_adjust(
    ptr: *mut f64,
    len: usize,
    method_ptr: *const c_char,
    has_n: u8,
    n: usize,
    pi0_kind: u8,
    pi0_arg: f64,
    err_buf: *mut c_char,
    err_buf_len: usize,
) -> c_int {
    // SAFETY: Caller upholds the safety contract of `padjust_r_adjust`.
    match unsafe { adjust_impl(ptr, len, method_ptr, has_n, n, pi0_kind, pi0_arg) } {
        Ok(()) => 0,
        Err(err) => {
            write_error(&err.to_string(), err_buf, err_buf_len);
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use std::ffi::CString;

    use super::*;

    fn call_adjust(
        values: &mut [f64],
        method: &str,
        n: Option<usize>,
        pi0_kind: u8,
        pi0_arg: f64,
    ) -> Result<(), String> {
        let method_c = CString::new(method).expect("method without NUL");
        let mut err_buf = [0_u8; 256];
        let ptr = if values.is_empty() {
            core::ptr::null_mut()
        } else {
            values.as_mut_ptr()
        };
        let status = unsafe {
            padjust_r_adjust(
                ptr,
                values.len(),
                method_c.as_ptr(),
                u8::from(n.is_some()),
                n.unwrap_or(0),
                pi0_kind,
                pi0_arg,
                err_buf.as_mut_ptr().cast::<c_char>(),
                err_buf.len(),
            )
        };
        if status == 0 {
            Ok(())
        } else {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr().cast::<c_char>()) }
                .to_string_lossy()
                .into_owned();
            Err(msg)
        }
    }

    #[test]
    fn adjusts_bonferroni_and_preserves_r_na_real_payload() {
        // R's NA_REAL IEEE 754 bit payload on little-endian platforms (1954 in low word).
        let na_real = f64::from_bits(0x7ff0_0000_0000_07a2);
        let nan = f64::NAN;
        let mut values = [0.01, na_real, 0.04, nan];

        call_adjust(&mut values, "bonferroni", None, PI0_DEFAULT, 0.0).expect("valid");
        assert_eq!(values[0].to_bits(), 0.02_f64.to_bits());
        assert_eq!(values[1].to_bits(), na_real.to_bits());
        assert_eq!(values[2].to_bits(), 0.08_f64.to_bits());
        assert_eq!(values[3].to_bits(), nan.to_bits());
    }

    #[test]
    fn handles_empty_slice_with_null_pointer() {
        let mut empty: [f64; 0] = [];
        call_adjust(&mut empty, "BH", None, PI0_DEFAULT, 0.0).expect("empty");
    }

    #[test]
    fn reports_error_without_mutating_slice() {
        let mut values = [0.01, 1.5, 0.04];
        let err = call_adjust(&mut values, "holm", None, PI0_DEFAULT, 0.0).unwrap_err();
        assert!(err.contains("index 1"), "unexpected error: {err}");
        assert_eq!(
            values.map(f64::to_bits),
            [0.01_f64, 1.5, 0.04].map(f64::to_bits)
        );
    }

    #[test]
    fn rejects_pi0_override_for_non_qvalue_method() {
        let mut values = [0.01, 0.04];
        let err = call_adjust(&mut values, "BH", None, PI0_FIXED, 0.5).unwrap_err();
        assert!(err.contains("qvalue"), "unexpected error: {err}");
    }

    #[test]
    fn supports_qvalue_lambda_and_fixed_pi0() {
        let mut by_lambda = [0.001, 0.01, 0.03, 0.8];
        let mut by_fixed = by_lambda;
        let expected = [0.002_f64, 0.01, 0.02, 0.4];

        call_adjust(&mut by_lambda, "qvalue", None, PI0_LAMBDA, 0.5).expect("lambda");
        call_adjust(&mut by_fixed, "qvalue", None, PI0_FIXED, 0.5).expect("fixed");
        assert_eq!(by_lambda.map(f64::to_bits), expected.map(f64::to_bits));
        assert_eq!(by_fixed.map(f64::to_bits), expected.map(f64::to_bits));
    }

    #[test]
    fn rejects_invalid_pi0_kind_tag() {
        let mut values = [0.01, 0.04];
        let err = call_adjust(&mut values, "qvalue", None, 99, 0.0).unwrap_err();
        assert!(err.contains("invalid `pi0` kind tag"), "unexpected: {err}");
    }
}
