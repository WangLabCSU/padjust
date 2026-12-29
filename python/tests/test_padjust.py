import numpy as np
import pytest

import padjust
from padjust import Method, Pi0


def test_methods_constant_and_method_all_match_rust_order():
    expected = (
        "holm",
        "hochberg",
        "hommel",
        "bonferroni",
        "BH",
        "BY",
        "sidak",
        "holm-sidak",
        "qvalue",
        "tsbh",
        "tsbky",
    )
    assert padjust.METHODS == expected
    assert tuple(m.as_str() for m in Method.ALL) == expected
    assert tuple(str(m) for m in Method.ALL) == expected


def test_method_aliases_and_equality():
    assert Method.BH == Method.BenjaminiHochberg
    assert Method.FDR == Method.BenjaminiHochberg
    assert Method.BY == Method.BenjaminiYekutieli
    assert Method.QValue() == Method.QValue(Pi0.bootstrap())
    assert Method.QValue(Pi0()) == Method.QValue(Pi0.bootstrap())
    assert Method.QValue(Pi0.smoother()) != Method.QValue(Pi0.bootstrap())
    assert hash(Method.BH) == hash(Method.BenjaminiHochberg)
    assert hash(Method.QValue(Pi0.fixed(0.5))) == hash(Method.QValue(Pi0.fixed(0.5)))


def test_method_parse_aliases_and_case_insensitivity():
    assert Method.parse("BH") == Method.BH
    assert Method.parse("Benjamini_Hochberg") == Method.BH
    assert Method.parse("fdr_by") == Method.BY
    assert Method.parse("HOLM_SIDAK") == Method.HolmSidak
    assert Method.parse("storey") == Method.QValue()
    with pytest.raises(ValueError, match="unknown p-value adjustment method"):
        Method.parse("nope")


def test_method_adjust_bh_from_python_list():
    raw = [0.2, 0.001, 0.045, 0.01]
    got = Method.BH.adjust(raw)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, np.array([0.2, 0.004, 0.06, 0.02]))


def test_method_adjust_bh_correctly_rounded_f64():
    got = Method.BH.adjust(np.full(5, 0.75, dtype=np.float64), n=6)
    assert got[4] == 0.9


def test_method_adjust_preserves_f32_dtype():
    raw = np.array([0.01, 0.04], dtype=np.float32)
    got = Method.BY.adjust(raw)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.array([0.03, 0.06], dtype=np.float32))
    np.testing.assert_array_equal(raw, np.array([0.01, 0.04], dtype=np.float32))


def test_method_adjust_preserves_multidimensional_shape():
    raw = np.array([[0.01, 0.04], [0.25, np.nan]], dtype=np.float64)
    got = Method.Bonferroni.adjust(raw)
    assert got.shape == (2, 2)
    assert got[0, 0] == 0.03
    assert got[0, 1] == 0.12
    assert got[1, 0] == 0.75
    assert np.isnan(got[1, 1])


def test_method_adjust_inplace_mutates_contiguous_f64():
    arr = np.array([0.2, 0.001, 0.045, 0.01], dtype=np.float64)
    ret = Method.BH.adjust(arr, inplace=True)
    assert ret is arr
    np.testing.assert_array_equal(arr, np.array([0.2, 0.004, 0.06, 0.02]))


def test_method_adjust_inplace_mutates_strided_view():
    backing = np.array([0.01, 0.99, 0.04, 0.99], dtype=np.float64)
    view = backing[::2]
    ret = Method.Bonferroni.adjust(view, inplace=True)
    assert ret is view
    np.testing.assert_array_equal(backing, np.array([0.02, 0.99, 0.08, 0.99]))


def test_method_adjust_inplace_mutates_f32():
    arr = np.array([0.01, 0.04], dtype=np.float32)
    ret = Method.Bonferroni.adjust(arr, inplace=True)
    assert ret is arr
    np.testing.assert_array_equal(arr, np.array([0.02, 0.08], dtype=np.float32))


def test_method_adjust_inplace_rejects_readonly_array():
    arr = np.array([0.01, 0.04], dtype=np.float64)
    arr.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        Method.BH.adjust(arr, inplace=True)


def test_method_adjust_inplace_rejects_invalid_pvalues_atomically():
    arr = np.array([0.01, 1.5, 0.04], dtype=np.float64)
    with pytest.raises(ValueError, match="index 1"):
        Method.Holm.adjust(arr, inplace=True)
    np.testing.assert_array_equal(arr, np.array([0.01, 1.5, 0.04]))


def test_method_adjust_inplace_rejects_non_float_or_list():
    with pytest.raises(TypeError, match="inplace=True"):
        Method.BH.adjust([0.01, 0.04], inplace=True)
    with pytest.raises(TypeError, match="inplace=True"):
        Method.BH.adjust(np.array([0, 1], dtype=np.int64), inplace=True)


def test_method_adjust_with_explicit_n_and_nans():
    subset = np.array([0.01, np.nan, 0.05], dtype=np.float64)
    got = Method.Bonferroni.adjust(subset, n=10)
    assert got[0] == 0.1
    assert np.isnan(got[1])
    assert got[2] == 0.5


def test_method_qvalue_pi0_modes():
    raw = np.array([0.001, 0.01, 0.03, 0.8], dtype=np.float64)
    by_fixed = Method.QValue(Pi0.fixed(0.5)).adjust(raw)
    by_lambda = Method.QValue(Pi0.from_lambda(0.5)).adjust(raw)
    by_boot = Method.QValue(Pi0.bootstrap()).adjust(raw)
    by_smooth = Method.QValue(Pi0.smoother()).adjust(raw)

    expected = np.array([0.002, 0.01, 0.02, 0.4])
    np.testing.assert_array_equal(by_fixed, expected)
    np.testing.assert_array_equal(by_lambda, expected)
    assert by_boot.shape == raw.shape
    assert by_smooth.shape == raw.shape


def test_padjust_function_accepts_method_or_str():
    raw = [0.2, 0.001, 0.045, 0.01]
    expected = np.array([0.2, 0.004, 0.06, 0.02])
    np.testing.assert_array_equal(padjust.padjust(raw), expected)
    np.testing.assert_array_equal(padjust.padjust(raw, Method.BH), expected)
    np.testing.assert_array_equal(padjust.padjust(raw, "fdr"), expected)

    from padjust import padjust as adjust_fn

    np.testing.assert_array_equal(
        adjust_fn([0.001, 0.01, 0.03, 0.8], Method.QValue(Pi0.from_lambda(0.5))),
        np.array([0.002, 0.01, 0.02, 0.4]),
    )


def test_validation_errors():
    with pytest.raises(ValueError, match="unknown p-value adjustment method"):
        padjust.padjust([0.01], "nope")
    with pytest.raises(TypeError, match="Method or str"):
        padjust.padjust([0.01], 123)
    with pytest.raises(ValueError, match="at least the number of non-NaN"):
        Method.BH.adjust([0.01, 0.05], n=1)
    with pytest.raises(ValueError, match="non-negative"):
        Method.BH.adjust([0.01], n=-1)
    with pytest.raises(TypeError, match="non-negative integer"):
        Method.BH.adjust([0.01], n=True)
    with pytest.raises(ValueError, match="q-value pi0"):
        Pi0.fixed(0.0)
    with pytest.raises(ValueError, match="q-value lambda"):
        Pi0.from_lambda(1.0)
    with pytest.raises(TypeError, match="not bool"):
        Pi0.fixed(True)


def test_pi0_class_equality_and_hash():
    assert Pi0() == Pi0.bootstrap()
    assert Pi0.bootstrap() == Pi0.bootstrap()
    assert Pi0.smoother() != Pi0.bootstrap()
    assert Pi0.from_lambda(0.5) == Pi0.from_lambda(0.5)
    assert Pi0.fixed(0.5) == Pi0.fixed(0.5)
    assert hash(Pi0.fixed(0.5)) == hash(Pi0.fixed(0.5))


def test_empty_and_all_nan_inputs():
    empty = Method.BH.adjust([])
    assert empty.shape == (0,)
    assert empty.dtype == np.float64

    nans = Method.Hommel.adjust([np.nan, np.nan])
    assert np.all(np.isnan(nans))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_fortran_contiguous_2d(dtype):
    c_raw = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]], dtype=dtype)
    f_raw = np.asfortranarray(c_raw)
    assert f_raw.flags.f_contiguous
    assert not f_raw.flags.c_contiguous

    got = Method.Bonferroni.adjust(f_raw)
    expected = Method.Bonferroni.adjust(c_raw)

    assert got.dtype == dtype
    assert got.shape == f_raw.shape
    assert got.flags.f_contiguous
    np.testing.assert_array_equal(got, expected)
    assert np.isclose(got[0, 1], dtype(0.12))
    assert np.isclose(got[1, 0], dtype(0.24))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_transposed_strided_and_3d_fortran(dtype):
    c_2d = np.array(
        [[0.001, 0.02, 0.15, 0.4], [0.005, 0.03, 0.25, 0.8]],
        dtype=dtype,
    )
    f_2d = np.asfortranarray(c_2d)
    c_3d = np.linspace(0.01, 0.24, 24, dtype=dtype).reshape(2, 3, 4)

    views = [
        c_2d.T,
        f_2d[:, ::2],
        f_2d[::2, :],
        c_2d[::-1, ::-1],
        np.asfortranarray(c_3d),
        c_3d.transpose(1, 0, 2),
    ]
    for view in views:
        got = Method.BH.adjust(view)
        expected = Method.BH.adjust(np.ascontiguousarray(view))
        assert got.dtype == dtype
        assert got.shape == view.shape
        np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_fortran_and_transposed(dtype):
    c_raw = np.array([[0.01, 0.02, 0.03], [0.04, 0.05, 0.06]], dtype=dtype)
    expected = Method.Bonferroni.adjust(c_raw)

    f_arr = np.asfortranarray(c_raw)
    ret = Method.Bonferroni.adjust(f_arr, inplace=True)
    assert ret is f_arr
    assert f_arr.flags.f_contiguous
    np.testing.assert_array_equal(f_arr, expected)

    backing = c_raw.copy()
    transposed = backing.T
    ret_t = Method.Bonferroni.adjust(transposed, inplace=True)
    assert ret_t is transposed
    np.testing.assert_array_equal(transposed, expected.T)


def test_method_adjust_copy_0d_and_empty_fortran():
    scalar = np.array(0.05, dtype=np.float64)
    got_scalar = Method.Bonferroni.adjust(scalar)
    assert got_scalar.shape == ()
    assert got_scalar.dtype == np.float64
    assert got_scalar.item() == 0.05

    empty_f = np.empty((2, 0, 3), dtype=np.float64, order="F")
    got_empty = Method.BH.adjust(empty_f)
    assert got_empty.shape == (2, 0, 3)
    assert got_empty.dtype == np.float64
