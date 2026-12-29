//! Python extension module wrapping the `padjust` crate via `PyO3` and `NumPy`.

mod error;

use core::str::FromStr;

use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods, npyffi::NPY_ORDER};
use padjust::{Float, Method, Pi0 as CorePi0};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyInt, PyString, PyTuple};

use crate::error::Error;

/// Validated estimator for the proportion of true null hypotheses `pi0` used
/// by `Method.QValue(...)`.
#[pyclass(frozen, eq, hash, name = "Pi0")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PyPi0 {
    inner: CorePi0,
}

#[pymethods]
impl PyPi0 {
    /// Returns the default `Pi0` estimator (`Pi0.bootstrap()`).
    #[new]
    #[must_use]
    fn new() -> Self {
        Self {
            inner: CorePi0::default(),
        }
    }

    /// Choose the `pi0` estimate minimizing bootstrap MSE over
    /// `lambda = 0.05, 0.10, ..., 0.95`.
    #[staticmethod]
    #[must_use]
    const fn bootstrap() -> Self {
        Self {
            inner: CorePi0::bootstrap(),
        }
    }

    /// Estimate `pi0` via a natural cubic smoothing spline (`df = 3`) over
    /// `lambda = 0.05, 0.10, ..., 0.95` evaluated at `0.95`.
    #[staticmethod]
    #[must_use]
    const fn smoother() -> Self {
        Self {
            inner: CorePi0::smoother(),
        }
    }

    /// Estimate `pi0` from a single threshold `lambda` in `[0.0, 1.0)`.
    #[staticmethod]
    fn from_lambda(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let lambda = extract_non_bool_float(value, "lambda")?;
        let inner = CorePi0::lambda(lambda).map_err(Error::from)?;
        Ok(Self { inner })
    }

    /// Use a user-supplied fixed `pi0` value in `(0.0, 1.0]`.
    #[staticmethod]
    fn fixed(value: &Bound<'_, PyAny>) -> PyResult<Self> {
        let pi0 = extract_non_bool_float(value, "pi0")?;
        let inner = CorePi0::fixed(pi0).map_err(Error::from)?;
        Ok(Self { inner })
    }

    fn __repr__(&self) -> String {
        format!("{:?}", self.inner)
    }
}

/// Multiple-testing p-value adjustment method, mirroring Rust's `padjust::Method`.
#[pyclass(frozen, eq, hash, name = "Method")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PyMethod {
    inner: Method,
}

#[pymethods]
impl PyMethod {
    #[classattr]
    #[pyo3(name = "Bonferroni")]
    const BONFERRONI: Self = Self {
        inner: Method::Bonferroni,
    };

    #[classattr]
    #[pyo3(name = "Sidak")]
    const SIDAK: Self = Self {
        inner: Method::Sidak,
    };

    #[classattr]
    #[pyo3(name = "Holm")]
    const HOLM: Self = Self {
        inner: Method::Holm,
    };

    #[classattr]
    #[pyo3(name = "HolmSidak")]
    const HOLM_SIDAK: Self = Self {
        inner: Method::HolmSidak,
    };

    #[classattr]
    #[pyo3(name = "Hochberg")]
    const HOCHBERG: Self = Self {
        inner: Method::Hochberg,
    };

    #[classattr]
    #[pyo3(name = "Hommel")]
    const HOMMEL: Self = Self {
        inner: Method::Hommel,
    };

    #[classattr]
    #[pyo3(name = "BenjaminiHochberg")]
    const BENJAMINI_HOCHBERG: Self = Self {
        inner: Method::BenjaminiHochberg,
    };

    #[classattr]
    #[pyo3(name = "BH")]
    const BH: Self = Self { inner: Method::BH };

    #[classattr]
    #[pyo3(name = "FDR")]
    const FDR: Self = Self { inner: Method::FDR };

    #[classattr]
    #[pyo3(name = "BenjaminiYekutieli")]
    const BENJAMINI_YEKUTIELI: Self = Self {
        inner: Method::BenjaminiYekutieli,
    };

    #[classattr]
    #[pyo3(name = "BY")]
    const BY: Self = Self { inner: Method::BY };

    #[classattr]
    #[pyo3(name = "TwoStageBH")]
    const TWO_STAGE_BH: Self = Self {
        inner: Method::TwoStageBH,
    };

    #[classattr]
    #[pyo3(name = "TwoStageBKY")]
    const TWO_STAGE_BKY: Self = Self {
        inner: Method::TwoStageBKY,
    };

    /// All supported adjustment methods, with the default `Pi0` for `Method.QValue`.
    #[classattr]
    #[pyo3(name = "ALL")]
    fn all(py: Python<'_>) -> PyResult<Py<PyTuple>> {
        let items: Vec<Py<Self>> = Method::ALL
            .iter()
            .map(|&inner| Py::new(py, Self { inner }))
            .collect::<PyResult<_>>()?;
        Ok(PyTuple::new(py, items)?.unbind())
    }

    /// Construct Storey's q-value method with the given `Pi0` estimator
    /// (defaults to `Pi0.bootstrap()`).
    #[staticmethod]
    #[pyo3(name = "QValue", signature = (pi0=None))]
    fn qvalue(pi0: Option<PyRef<'_, PyPi0>>) -> Self {
        Self {
            inner: Method::QValue(pi0.map_or_else(CorePi0::default, |p| p.inner)),
        }
    }

    /// Parse a method name or alias case-insensitively.
    #[staticmethod]
    fn parse(name: &str) -> PyResult<Self> {
        let inner = Method::from_str(name).map_err(Error::from)?;
        Ok(Self { inner })
    }

    /// Return the canonical method name.
    #[must_use]
    const fn as_str(&self) -> &'static str {
        self.inner.as_str()
    }

    /// Adjust p-values for multiple testing using this method.
    #[pyo3(signature = (pvalues, *, n=None, inplace=false))]
    fn adjust<'py>(
        &self,
        py: Python<'py>,
        pvalues: &Bound<'py, PyAny>,
        n: Option<&Bound<'py, PyAny>>,
        inplace: bool,
    ) -> PyResult<Py<PyAny>> {
        Ok(adjust_with_method(py, pvalues, self.inner, n, inplace)?)
    }

    const fn __str__(&self) -> &'static str {
        self.inner.as_str()
    }

    fn __repr__(&self) -> String {
        format!("Method.{:?}", self.inner)
    }
}

fn extract_non_bool_float(obj: &Bound<'_, PyAny>, name: &'static str) -> Result<f64, Error> {
    if obj.is_instance_of::<PyBool>() {
        return Err(Error::BoolNotFloat { name });
    }
    obj.extract::<f64>()
        .map_err(|_| Error::ExpectedFloat { name })
}

fn parse_n(n: Option<&Bound<'_, PyAny>>) -> Result<Option<usize>, Error> {
    let Some(obj) = n else {
        return Ok(None);
    };
    if obj.is_instance_of::<PyBool>() || !obj.is_instance_of::<PyInt>() {
        return Err(Error::InvalidNType);
    }
    let Ok(signed) = obj.extract::<i128>() else {
        return Err(Error::NOverflow);
    };
    if signed < 0 {
        return Err(Error::NegativeN);
    }
    let value = usize::try_from(signed).map_err(|_| Error::NOverflow)?;
    Ok(Some(value))
}

fn resolve_method(method: Option<&Bound<'_, PyAny>>) -> Result<Method, Error> {
    let Some(obj) = method else {
        return Ok(Method::BH);
    };
    if let Ok(m) = obj.extract::<PyRef<'_, PyMethod>>() {
        return Ok(m.inner);
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Method::from_str(s.to_str()?)?);
    }
    Err(Error::InvalidMethodType)
}

fn run_slice<T: Float>(
    method: Method,
    slice: &mut [T],
    n: Option<usize>,
) -> Result<(), padjust::Error> {
    match n {
        Some(total) => method.adjust_with_n(slice, total),
        None => method.adjust(slice),
    }
}

fn adjust_array_inplace<T>(
    arr: &Bound<'_, PyArrayDyn<T>>,
    method: Method,
    n: Option<usize>,
) -> Result<(), Error>
where
    T: Float + numpy::Element,
{
    let mut rw = arr.try_readwrite()?;
    if let Ok(slice) = rw.as_slice_mut() {
        run_slice(method, slice, n)?;
    } else {
        let mut view = rw.as_array_mut();
        match n {
            Some(total) => method.adjust_iter_with_n(view.iter_mut(), total)?,
            None => method.adjust_iter(view.iter_mut())?,
        }
    }
    Ok(())
}

fn adjust_array_copy<'py, T>(
    py: Python<'py>,
    arr: &Bound<'py, PyArrayDyn<T>>,
    method: Method,
    n: Option<usize>,
) -> Result<Bound<'py, PyArrayDyn<T>>, Error>
where
    T: Float + numpy::Element,
{
    let shape = arr.shape().to_vec();
    let (mut data, order) = {
        let ro = arr.try_readonly()?;
        match (
            arr.is_c_contiguous(),
            arr.is_fortran_contiguous(),
            ro.as_slice(),
        ) {
            (true, _, Ok(slice)) => (slice.to_vec(), NPY_ORDER::NPY_CORDER),
            (false, true, Ok(slice)) => (slice.to_vec(), NPY_ORDER::NPY_FORTRANORDER),
            _ => (
                ro.as_array().iter().copied().collect(),
                NPY_ORDER::NPY_CORDER,
            ),
        }
    };

    py.detach(|| run_slice(method, &mut data, n))?;

    Ok(PyArray1::from_vec(py, data).reshape_with_order(shape, order)?)
}

fn adjust_with_method<'py>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    method: Method,
    n: Option<&Bound<'py, PyAny>>,
    inplace: bool,
) -> Result<Py<PyAny>, Error> {
    let parsed_n = parse_n(n)?;

    if inplace {
        if let Ok(arr) = pvalues.cast::<PyArrayDyn<f64>>() {
            adjust_array_inplace(arr, method, parsed_n)?;
            return Ok(pvalues.clone().unbind());
        }
        if let Ok(arr) = pvalues.cast::<PyArrayDyn<f32>>() {
            adjust_array_inplace(arr, method, parsed_n)?;
            return Ok(pvalues.clone().unbind());
        }
        return Err(Error::InplaceUnsupportedInput);
    }

    if let Ok(arr) = pvalues.cast::<PyArrayDyn<f64>>() {
        let out = adjust_array_copy(py, arr, method, parsed_n)?;
        return Ok(out.into_any().unbind());
    }
    if let Ok(arr) = pvalues.cast::<PyArrayDyn<f32>>() {
        let out = adjust_array_copy(py, arr, method, parsed_n)?;
        return Ok(out.into_any().unbind());
    }

    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np.getattr("float64")?)?;
    let coerced = np.getattr("asarray")?.call((pvalues,), Some(&kwargs))?;
    let arr = coerced
        .cast::<PyArrayDyn<f64>>()
        .map_err(|_| Error::ExpectedFloatArray)?;
    let out = adjust_array_copy(py, arr, method, parsed_n)?;
    Ok(out.into_any().unbind())
}

/// Adjust p-values for multiple testing.
///
/// `method` may be a `Method` instance (such as `Method.BH` or
/// `Method.QValue(Pi0.from_lambda(0.5))`) or a method name string.
#[pyfunction]
#[pyo3(name = "padjust", signature = (pvalues, method=None, *, n=None, inplace=false))]
fn py_padjust<'py>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    method: Option<&Bound<'py, PyAny>>,
    n: Option<&Bound<'py, PyAny>>,
    inplace: bool,
) -> PyResult<Py<PyAny>> {
    let resolved = resolve_method(method)?;
    Ok(adjust_with_method(py, pvalues, resolved, n, inplace)?)
}

#[pymodule(name = "_padjust")]
fn padjust_module(py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyPi0>()?;
    m.add_class::<PyMethod>()?;
    m.add_function(wrap_pyfunction!(py_padjust, m)?)?;
    let methods = PyTuple::new(py, Method::ALL.iter().map(|method| method.as_str()))?;
    m.add("METHODS", methods)?;
    Ok(())
}
