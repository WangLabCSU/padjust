//! Live differential integration test against a locally installed `Rscript`
//! using `stats::p.adjust` and the Bioconductor packages `multtest` and `qvalue`.

use std::process::Command;

use padjust::{Method, Pi0};

fn parse_r_float(s: &str) -> f64 {
    match s.trim() {
        "NA" | "NaN" => f64::NAN,
        other => other
            .parse::<f64>()
            .unwrap_or_else(|e| panic!("unexpected R float {other:?}: {e}")),
    }
}

fn parse_test_method(label: &str) -> Method {
    match label {
        "sidak" => Method::Sidak,
        "holm-sidak" => Method::HolmSidak,
        "qvalue-bootstrap" => Method::QValue(Pi0::bootstrap()),
        "qvalue-smoother" => Method::QValue(Pi0::smoother()),
        "qvalue-lambda05" => Method::QValue(Pi0::lambda(0.5).expect("valid lambda")),
        "qvalue-fixed06" => Method::QValue(Pi0::fixed(0.6).expect("valid pi0")),
        other => other
            .parse::<Method>()
            .unwrap_or_else(|e| panic!("unexpected test method {other:?}: {e}")),
    }
}

/// Live differential test against a locally installed `Rscript` (with the
/// Bioconductor `multtest` and `qvalue` packages).
///
/// Ignored by default so `cargo test` has no external runtime dependency.
/// Run explicitly with: `cargo test --test r -- --ignored`
#[test]
#[ignore = "requires Rscript and Bioconductor multtest and qvalue"]
fn live_differential_parity_with_r() {
    let output = Command::new("Rscript")
        .args(["-e", include_str!("r/reference.R")])
        .output()
        .expect("failed to execute Rscript");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "Rscript failed: {stderr}");
    eprint!("{stderr}");

    let stdout = String::from_utf8(output.stdout).expect("Rscript stdout is valid UTF-8");
    let mut checked_cases = 0_usize;
    let mut grid_cases = 0_usize;

    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("CASE|") else {
            continue;
        };
        let parts: Vec<&str> = rest.split('|').collect();
        assert_eq!(parts.len(), 5, "malformed R output line: {line:?}");
        let name = parts[0];
        let (label, level) = match parts[1].split_once('@') {
            Some((method, alpha)) => (method, Some(alpha.parse::<f64>().expect("valid alpha"))),
            None => (parts[1], None),
        };
        let method = parse_test_method(label);
        let n: usize = parts[2].parse().expect("valid n");
        let mut input: Vec<f64> = parts[3].split(',').map(parse_r_float).collect();
        let expected: Vec<f64> = parts[4].split(',').map(parse_r_float).collect();

        method.adjust_with_n(&mut input, n).expect("valid R input");
        assert_eq!(input.len(), expected.len(), "{name}/{label}");

        for (i, (&got, &want)) in input.iter().zip(expected.iter()).enumerate() {
            if want.is_nan() {
                assert!(got.is_nan(), "{name}/{label}[{i}]: expected NaN, got {got}");
            } else if let Some(alpha) = level {
                assert!(
                    got.is_finite() && (got <= alpha) == (want > 0.0),
                    "{name}/{label}[{i}] at {alpha}: got {got:?}, expected rejection {want}"
                );
            } else if method == Method::Hommel {
                // R multiplies and divides the largest p-value by the same
                // group size. Rounding can make `want` and `got` adjacent f64 values.
                assert!(
                    got.to_bits().abs_diff(want.to_bits()) <= 1,
                    "{name}/{label}[{i}]: got {got:?}, want {want:?}"
                );
            } else {
                let diff = (got - want).abs();
                let tol = 1e-13_f64.max(want.abs() * 1e-13);
                assert!(
                    diff <= tol,
                    "{name}/{label}[{i}]: got {got:.17e}, want {want:.17e}, diff {diff:.3e}"
                );
            }
        }
        if matches!(
            label,
            "qvalue-lambda05" | "qvalue-bootstrap" | "qvalue-smoother"
        ) {
            grid_cases += 1;
        }
        checked_cases += 1;
    }

    // Six stats methods, two Sidak methods, one fixed qvalue setting and six
    // two-stage decisions per input, plus optional qvalue estimators whenever
    // Bioconductor qvalue accepts the draw.
    let per_case = 6 + 2 + 1 + 6;
    assert!(
        grid_cases >= 20,
        "expected at least 20 optional qvalue checks, got {grid_cases}"
    );
    assert_eq!(
        checked_cases,
        12 * per_case + grid_cases,
        "unexpected case count"
    );
}
