//! Python extension module wrapping the `padjust` crate via `PyO3` and `NumPy`.

mod error;

use core::str::FromStr;
use std::collections::HashMap;

use numpy::npyffi::{self, NPY_ORDER};
use numpy::{
    PyArray1, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyUntypedArray,
    PyUntypedArrayMethods,
};
use padjust::{Float, Method, Pi0 as CorePi0};
use pyo3::exceptions::{PyOverflowError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{
    PyBool, PyByteArray, PyBytes, PyDict, PyFloat, PyInt, PyMemoryView, PyString, PyTuple,
};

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

fn reject_masked_array(py: Python<'_>, obj: &Bound<'_, PyAny>) -> Result<(), Error> {
    // Fast path: an exact `numpy.ndarray` is never a `MaskedArray` subclass.
    // SAFETY: `obj.as_ptr()` is a valid Python object pointer owned by `obj`.
    if unsafe { npyffi::PyArray_CheckExact(py, obj.as_ptr()) } != 0 {
        return Ok(());
    }
    if obj.is_instance_of::<PyUntypedArray>() {
        let masked_cls = py.import("numpy.ma")?.getattr("MaskedArray")?;
        if obj.is_instance(&masked_cls)? {
            return Err(Error::MaskedArrayUnsupported);
        }
    }
    Ok(())
}

fn scan_container<'py, I>(
    py: Python<'py>,
    ptr: usize,
    items: I,
    states: &mut HashMap<usize, bool>,
) -> Result<(), Error>
where
    I: IntoIterator<Item = PyResult<Bound<'py, PyAny>>>,
{
    match states.get(&ptr) {
        Some(false) => return Err(Error::ExpectedFloatArray),
        Some(true) => return Ok(()),
        None => {}
    }
    states.insert(ptr, false);
    for item in items {
        reject_masked_input(py, &item?, states)?;
    }
    states.insert(ptr, true);
    Ok(())
}

fn supports_buffer(obj: &Bound<'_, PyAny>) -> bool {
    // PyPy exposes PyObject_CheckBuffer only as a macro. Check the same slots
    // without invoking the exporter or requiring PyType_GetSlot on Python 3.9.
    // SAFETY: obj keeps its type and any non-null buffer table alive.
    unsafe {
        let buffer = (*obj.get_type_ptr()).tp_as_buffer;
        !buffer.is_null() && (*buffer).bf_getbuffer.is_some()
    }
}

fn reject_masked_input(
    py: Python<'_>,
    obj: &Bound<'_, PyAny>,
    states: &mut HashMap<usize, bool>,
) -> Result<(), Error> {
    if obj.is_none()
        || obj.is_instance_of::<PyFloat>()
        || obj.is_instance_of::<PyInt>()
        || obj.is_instance_of::<PyString>()
        || obj.is_instance_of::<PyBytes>()
        || obj.is_instance_of::<PyByteArray>()
    {
        return Ok(());
    }
    // SAFETY: `obj.as_ptr()` is a valid Python object pointer owned by `obj`.
    if unsafe { pyo3::ffi::Py_TYPE(obj.as_ptr()) == &raw mut pyo3::ffi::PyRange_Type } {
        return Ok(());
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        reject_masked_array(py, obj)?;
        if arr.dtype().kind() == b'O' {
            let iter = arr.call_method0("ravel")?.try_iter()?;
            scan_container(py, obj.as_ptr() as usize, iter, states)?;
        }
        return Ok(());
    }
    // Typed C buffers (e.g. `array.array`, NumPy scalars, numeric `memoryview`)
    // cannot hold `MaskedArray` objects; skip O(n) Python iteration.
    if supports_buffer(obj) {
        if obj.is_instance_of::<PyMemoryView>()
            && obj
                .getattr("format")?
                .extract::<String>()
                .is_ok_and(|fmt| fmt == "O")
        {
            let items = obj.call_method0("tolist")?.try_iter()?;
            scan_container(py, obj.as_ptr() as usize, items, states)?;
        }
        return Ok(());
    }
    if obj.hasattr("__array__")? {
        let ptr = obj.as_ptr() as usize;
        match states.get(&ptr) {
            Some(false) => return Err(Error::ExpectedFloatArray),
            Some(true) => return Ok(()),
            None => {}
        }
        states.insert(ptr, false);
        let converted = py.import("numpy")?.getattr("asanyarray")?.call1((obj,))?;
        reject_masked_input(py, &converted, states)?;
        states.insert(ptr, true);
        return Ok(());
    }
    // Match NumPy's sequence coercion (`PySequence_Check` + `__len__`): covers
    // `list`, `tuple`, `UserList`, `deque`, and custom `Sequence` types while
    // skipping non-sized `__getitem__` objects that NumPy treats as 0-D scalars.
    // SAFETY: `obj.as_ptr()` is a valid Python object pointer owned by `obj`.
    if unsafe { pyo3::ffi::PySequence_Check(obj.as_ptr()) } != 0 {
        match obj.len() {
            Ok(_) => scan_container(py, obj.as_ptr() as usize, obj.try_iter()?, states)?,
            Err(err) if err.is_instance_of::<PyTypeError>(py) => {}
            Err(err) => return Err(err.into()),
        }
    }
    Ok(())
}

fn extract_float_preserving_errors(
    obj: &Bound<'_, PyAny>,
    name: &'static str,
) -> Result<f64, Error> {
    let py = obj.py();
    obj.extract::<f64>().map_err(|err| {
        if err.is_instance_of::<PyTypeError>(py) {
            Error::ExpectedFloat { name }
        } else {
            Error::Py(err)
        }
    })
}

fn extract_non_bool_float(obj: &Bound<'_, PyAny>, name: &'static str) -> Result<f64, Error> {
    if obj.is_instance_of::<PyBool>() {
        return Err(Error::BoolNotFloat { name });
    }
    if obj.is_instance_of::<PyFloat>() || obj.is_instance_of::<PyInt>() {
        return extract_float_preserving_errors(obj, name);
    }
    if let Ok(arr) = obj.cast::<PyUntypedArray>() {
        reject_masked_array(obj.py(), obj)?;
        if arr.ndim() != 0 {
            return Err(Error::ExpectedFloat { name });
        }
        return match arr.dtype().kind() {
            b'b' => Err(Error::BoolNotFloat { name }),
            b'f' | b'i' | b'u' => extract_float_preserving_errors(obj, name),
            _ => Err(Error::ExpectedFloat { name }),
        };
    }
    let np = obj.py().import("numpy")?;
    if obj.is_instance(&np.getattr("bool_")?)? {
        return Err(Error::BoolNotFloat { name });
    }
    if obj.is_instance(&np.getattr("complexfloating")?)? {
        return Err(Error::ExpectedFloat { name });
    }
    extract_float_preserving_errors(obj, name)
}

fn parse_n(n: Option<&Bound<'_, PyAny>>) -> Result<Option<usize>, Error> {
    let Some(obj) = n else {
        return Ok(None);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(Error::InvalidNType);
    }
    let py = obj.py();
    let int_obj = if obj.is_instance_of::<PyInt>() {
        obj.clone()
    } else {
        reject_masked_array(py, obj)?;
        if let Ok(arr) = obj.cast::<PyUntypedArray>() {
            if arr.dtype().kind() == b'b' {
                return Err(Error::InvalidNType);
            }
        } else if obj.is_instance(&py.import("numpy")?.getattr("bool_")?)? {
            return Err(Error::InvalidNType);
        }
        py.import("operator")?
            .getattr("index")?
            .call1((obj,))
            .map_err(|err| {
                if err.is_instance_of::<PyTypeError>(py) {
                    Error::InvalidNType
                } else {
                    Error::Py(err)
                }
            })?
    };
    if int_obj.lt(0)? {
        return Err(Error::NegativeN);
    }
    let value = int_obj.extract::<usize>().map_err(|err| {
        if err.is_instance_of::<PyOverflowError>(py) {
            Error::NOverflow
        } else {
            Error::Py(err)
        }
    })?;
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

/// Maximum dimensionality supported by `rust-numpy`'s `as_array_mut`
/// (`as_view` tracks negative-stride axes in a `u32` mask and asserts `ndim <= 32`).
const MAX_NDARRAY_VIEW_DIMS: usize = 32;

/// Returns `true` if `arr` is an aligned, strictly non-overlapping strided view
/// that `rust-numpy`'s `as_array_mut` can safely expose without aliasing or
/// triggering `ndarray`'s debug stride assertions.
fn is_simple_strided_view<T>(arr: &Bound<'_, PyArrayDyn<T>>) -> bool
where
    T: numpy::Element,
{
    let align = core::mem::align_of::<T>();
    let itemsize = core::mem::size_of::<T>();
    let Ok(itemsize_isize) = isize::try_from(itemsize) else {
        return false;
    };
    let shape = arr.shape();
    let strides = arr.strides();

    if arr.is_empty()
        || shape.len() > MAX_NDARRAY_VIEW_DIMS
        || !arr.is_aligned()
        || (arr.data() as usize) % align != 0
        || strides
            .iter()
            .any(|&stride| stride == isize::MIN || stride % itemsize_isize != 0)
    {
        return false;
    }

    let mut active = [(0_usize, 0_usize); MAX_NDARRAY_VIEW_DIMS];
    let mut count = 0;
    for (&dim, &stride) in shape.iter().zip(strides) {
        if dim > 1 {
            active[count] = (dim, stride.unsigned_abs());
            count += 1;
        }
    }

    let active = &mut active[..count];
    active.sort_unstable_by_key(|&(_, abs_stride)| abs_stride);

    let mut max_span = 0_usize;
    for &(dim, abs_stride) in active.iter() {
        let Some(min_stride) = max_span.checked_add(itemsize) else {
            return false;
        };
        if abs_stride < min_stride {
            return false;
        }
        let Some(axis_span) = (dim - 1).checked_mul(abs_stride) else {
            return false;
        };
        let Some(next_span) = max_span.checked_add(axis_span) else {
            return false;
        };
        max_span = next_span;
    }

    true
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
        return Ok(());
    }
    if !is_simple_strided_view(arr) {
        return Err(Error::UnsupportedInplaceLayout);
    }

    let mut view = rw.as_array_mut();
    match n {
        Some(total) => method.adjust_iter_with_n(view.iter_mut(), total)?,
        None => method.adjust_iter(view.iter_mut())?,
    }
    Ok(())
}

fn try_adjust_contiguous_copy<'py, T>(
    py: Python<'py>,
    arr: &Bound<'py, PyArrayDyn<T>>,
    method: Method,
    n: Option<usize>,
) -> Result<Option<Bound<'py, PyArrayDyn<T>>>, Error>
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
            _ => return Ok(None),
        }
    };

    py.detach(|| run_slice(method, &mut data, n))?;

    Ok(Some(
        PyArray1::from_vec(py, data).reshape_with_order(shape, order)?,
    ))
}

fn adjust_coerced_copy<'py, T>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    dtype_name: &str,
    method: Method,
    n: Option<usize>,
) -> Result<Bound<'py, PyArrayDyn<T>>, Error>
where
    T: Float + numpy::Element,
{
    let np = py.import("numpy")?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dtype", np.getattr(dtype_name)?)?;
    kwargs.set_item("requirements", ["C", "A", "W", "E"])?;
    let coerced = np.getattr("require")?.call((pvalues,), Some(&kwargs))?;
    let arr = coerced
        .cast_into::<PyArrayDyn<T>>()
        .map_err(|_| Error::ExpectedFloatArray)?;

    // Mutate `arr` directly when `np.require` created a uniquely owned buffer
    // (avoiding a second full-size allocation); otherwise copy into our own
    // `Vec` so caller-owned buffers returned by custom `__array__` stay intact.
    // SAFETY: `arr.as_ptr()` is a valid Python object pointer owned by `arr`.
    let uniquely_owned =
        unsafe { pyo3::ffi::Py_REFCNT(arr.as_ptr()) == 1 } && arr.getattr("base")?.is_none();
    if uniquely_owned {
        let mut rw = arr.try_readwrite()?;
        if let Ok(slice) = rw.as_slice_mut() {
            run_slice(method, slice, n)?;
            drop(rw);
            return Ok(arr);
        }
    }

    let shape = arr.shape().to_vec();
    let mut data = {
        let ro = arr.try_readonly()?;
        ro.as_slice()
            .map_err(|_| Error::ExpectedFloatArray)?
            .to_vec()
    };

    py.detach(|| run_slice(method, &mut data, n))?;

    Ok(PyArray1::from_vec(py, data).reshape_with_order(shape, NPY_ORDER::NPY_CORDER)?)
}

fn is_float32_ndarray(obj: &Bound<'_, PyAny>) -> bool {
    obj.cast::<PyUntypedArray>().is_ok_and(|arr| {
        let dtype = arr.dtype();
        dtype.kind() == b'f' && dtype.itemsize() == 4
    })
}

fn adjust_typed_copy<'py, T>(
    py: Python<'py>,
    arr: &Bound<'py, PyArrayDyn<T>>,
    dtype_name: &str,
    method: Method,
    n: Option<usize>,
) -> Result<Py<PyAny>, Error>
where
    T: Float + numpy::Element,
{
    let out = match try_adjust_contiguous_copy(py, arr, method, n)? {
        Some(out) => out,
        None => adjust_coerced_copy(py, arr.as_any(), dtype_name, method, n)?,
    };
    Ok(out.into_any().unbind())
}

fn adjust_with_method<'py>(
    py: Python<'py>,
    pvalues: &Bound<'py, PyAny>,
    method: Method,
    n: Option<&Bound<'py, PyAny>>,
    inplace: bool,
) -> Result<Py<PyAny>, Error> {
    if inplace {
        reject_masked_array(py, pvalues)?;
        let parsed_n = parse_n(n)?;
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

    // Resolve top-level `__array__` providers once via `np.asanyarray` so
    // `MaskedArray` subclasses stay visible and `__array__` is not invoked twice.
    let converted;
    let input = if !pvalues.is_instance_of::<PyUntypedArray>()
        && !supports_buffer(pvalues)
        && pvalues.hasattr("__array__")?
    {
        converted = py
            .import("numpy")?
            .getattr("asanyarray")?
            .call1((pvalues,))?;
        &converted
    } else {
        pvalues
    };

    let mut states = HashMap::new();
    reject_masked_input(py, input, &mut states)?;
    let parsed_n = parse_n(n)?;

    if let Ok(arr) = input.cast::<PyArrayDyn<f64>>() {
        return adjust_typed_copy(py, arr, "float64", method, parsed_n);
    }
    if let Ok(arr) = input.cast::<PyArrayDyn<f32>>() {
        return adjust_typed_copy(py, arr, "float32", method, parsed_n);
    }
    if is_float32_ndarray(input) {
        let out = adjust_coerced_copy::<f32>(py, input, "float32", method, parsed_n)?;
        return Ok(out.into_any().unbind());
    }

    let out = adjust_coerced_copy::<f64>(py, input, "float64", method, parsed_n)?;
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
