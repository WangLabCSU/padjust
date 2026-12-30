//! Run with `cargo test --test python -- --ignored` after installing
//! `statsmodels` and `py-qvalue`. Set `PYTHON` to select an interpreter.

use std::collections::BTreeSet;
use std::process::Command;

use padjust::{Method, Pi0};

fn reference_method(label: &str) -> (Method, Option<f64>) {
    let (name, parameter) = label
        .split_once('@')
        .map_or((label, None), |(name, value)| {
            (name, Some(value.parse().expect("numeric parameter")))
        });
    let method = match name {
        "fixed" => Method::QValue(Pi0::fixed(0.6).unwrap()),
        "lambda" => Method::QValue(Pi0::lambda(0.5).unwrap()),
        // py-qvalue uses a different bootstrap target and spline fit.
        // Compare the q-values conditional on the same estimated pi0.
        "bootstrap" | "smoother" => {
            Method::QValue(Pi0::fixed(parameter.expect("estimated pi0")).unwrap())
        }
        "fdr_tsbh" | "fdr_tsbky" => {
            return (
                name.parse().unwrap(),
                Some(parameter.expect("two-stage alpha")),
            );
        }
        _ => name.parse().unwrap(),
    };
    (method, None)
}

fn values(csv: &str) -> Vec<f64> {
    csv.split(',')
        .map(|x| x.parse().expect("Python float"))
        .collect()
}

fn check_reference(package: &str, methods_per_case: usize) {
    let default = if cfg!(windows) { "python" } else { "python3" };
    let python = std::env::var_os("PYTHON").unwrap_or_else(|| default.into());
    let output = Command::new(python)
        .args(["-c", include_str!("python/reference.py"), package])
        .output()
        .expect("failed to execute Python");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "{package} reference failed: {stderr}"
    );
    eprint!("{stderr}");

    let stdout = String::from_utf8(output.stdout).expect("UTF-8 Python output");
    let mut checked = BTreeSet::new();
    for line in stdout.lines() {
        let [name, label, n, input, expected] = line
            .split('|')
            .collect::<Vec<_>>()
            .try_into()
            .expect("expected case|method|n|input|output");
        let (method, alpha) = reference_method(label);
        let mut actual = values(input);
        let expected = values(expected);
        assert_eq!(actual.len(), expected.len(), "{name}/{label}");
        method
            .adjust_with_n(&mut actual, n.parse().unwrap())
            .unwrap();
        for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
            let matches = if want.is_nan() {
                got.is_nan()
            } else if let Some(level) = alpha {
                // statsmodels returns alpha-specific two-stage results.
                got.is_finite() && (got <= level) == (want > 0.0)
            } else {
                // NumPy rounds intermediate products and ratios. A relative
                // or absolute tolerance could hide errors near underflow.
                let max_ulps = if want.is_subnormal() { 1 } else { 4 };
                (0.0..=1.0).contains(&got) && got.to_bits().abs_diff(want.to_bits()) <= max_ulps
            };
            assert!(
                matches,
                "{package}/{name}/{label}[{i}]: got {got:e}, expected {want:e}"
            );
        }
        assert!(checked.insert((name, label)), "duplicate {name}/{label}");
    }
    assert_eq!(
        checked.len(),
        6 * methods_per_case,
        "{package} reference count"
    );
}

#[test]
#[ignore = "requires Python with statsmodels"]
fn statsmodels() {
    check_reference("statsmodels", 8 + 2 * 3);
}

#[test]
#[ignore = "requires Python with py-qvalue"]
fn py_qvalue() {
    check_reference("py-qvalue", 4);
}
