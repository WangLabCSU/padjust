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


def test_method_aliases_equal_canonical_variants():
    assert Method.BH == Method.BenjaminiHochberg
    assert Method.FDR == Method.BenjaminiHochberg
    assert Method.BY == Method.BenjaminiYekutieli
    assert hash(Method.BH) == hash(Method.BenjaminiHochberg)


def test_method_qvalue_defaults_to_bootstrap_pi0():
    assert Method.QValue() == Method.QValue(Pi0.bootstrap())
    assert Method.QValue(Pi0()) == Method.QValue(Pi0.bootstrap())
    assert Method.QValue(Pi0.smoother()) != Method.QValue(Pi0.bootstrap())
    assert hash(Method.QValue(Pi0.fixed(0.5))) == hash(Method.QValue(Pi0.fixed(0.5)))


def test_method_parse_accepts_case_insensitive_aliases():
    assert Method.parse("BH") == Method.BH
    assert Method.parse("Benjamini_Hochberg") == Method.BH
    assert Method.parse("fdr_by") == Method.BY
    assert Method.parse("HOLM_SIDAK") == Method.HolmSidak
    assert Method.parse("storey") == Method.QValue()


def test_method_parse_rejects_unknown_name():
    with pytest.raises(ValueError, match="unknown p-value adjustment method"):
        Method.parse("nope")


def test_pi0_equality_and_hash():
    assert Pi0() == Pi0.bootstrap()
    assert Pi0.bootstrap() == Pi0.bootstrap()
    assert Pi0.smoother() != Pi0.bootstrap()
    assert Pi0.from_lambda(0.5) == Pi0.from_lambda(0.5)
    assert Pi0.fixed(0.5) == Pi0.fixed(0.5)
    assert hash(Pi0.fixed(0.5)) == hash(Pi0.fixed(0.5))


def test_method_adjust_bh_from_python_list():
    raw = [0.2, 0.001, 0.045, 0.01]
    got = Method.BH.adjust(raw)
    assert isinstance(got, np.ndarray)
    assert got.dtype == np.float64
    np.testing.assert_array_equal(got, np.array([0.2, 0.004, 0.06, 0.02]))


def test_method_adjust_bh_correctly_rounded_f64():
    got = Method.BH.adjust(np.full(5, 0.75, dtype=np.float64), n=6)
    assert got[4] == 0.9


def test_method_adjust_preserves_f32_dtype_without_mutating_input():
    raw = np.array([0.01, 0.04], dtype=np.float32)
    got = Method.BY.adjust(raw)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.array([0.03, 0.06], dtype=np.float32))
    np.testing.assert_array_equal(raw, np.array([0.01, 0.04], dtype=np.float32))


def test_method_adjust_preserves_multidimensional_shape_and_nans():
    raw = np.array([[0.01, 0.04], [0.25, np.nan]], dtype=np.float64)
    got = Method.Bonferroni.adjust(raw)
    assert got.shape == (2, 2)
    assert got[0, 0] == 0.03
    assert got[0, 1] == 0.12
    assert got[1, 0] == 0.75
    assert np.isnan(got[1, 1])


def test_method_adjust_with_explicit_n_and_nans():
    subset = np.array([0.01, np.nan, 0.05], dtype=np.float64)
    got = Method.Bonferroni.adjust(subset, n=10)
    assert got[0] == 0.1
    assert np.isnan(got[1])
    assert got[2] == 0.5


def test_method_adjust_empty_input_returns_empty_float64_array():
    empty = Method.BH.adjust([])
    assert empty.shape == (0,)
    assert empty.dtype == np.float64


def test_method_adjust_all_nan_input_preserves_nans():
    nans = Method.Hommel.adjust([np.nan, np.nan])
    assert nans.shape == (2,)
    assert np.all(np.isnan(nans))


def test_method_adjust_copy_0d_scalar_array():
    scalar = np.array(0.05, dtype=np.float64)
    got = Method.Bonferroni.adjust(scalar)
    assert got.shape == ()
    assert got.dtype == np.float64
    assert got.item() == 0.05


def test_method_adjust_copy_empty_fortran_array():
    empty_f = np.empty((2, 0, 3), dtype=np.float64, order="F")
    got = Method.BH.adjust(empty_f)
    assert got.shape == (2, 0, 3)
    assert got.dtype == np.float64


def test_method_adjust_qvalue_fixed_pi0():
    raw = np.array([0.001, 0.01, 0.03, 0.8], dtype=np.float64)
    got = Method.QValue(Pi0.fixed(0.5)).adjust(raw)
    np.testing.assert_array_equal(got, np.array([0.002, 0.01, 0.02, 0.4]))


def test_method_adjust_qvalue_from_lambda():
    raw = np.array([0.001, 0.01, 0.03, 0.8], dtype=np.float64)
    got = Method.QValue(Pi0.from_lambda(0.5)).adjust(raw)
    np.testing.assert_array_equal(got, np.array([0.002, 0.01, 0.02, 0.4]))


def test_method_adjust_qvalue_bootstrap_falls_back_to_bh_when_max_below_grid():
    raw = np.array([0.001, 0.01, 0.03, 0.8], dtype=np.float64)
    got = Method.QValue(Pi0.bootstrap()).adjust(raw)
    np.testing.assert_array_equal(got, np.array([0.004, 0.02, 0.04, 0.8]))


def test_method_adjust_qvalue_smoother_falls_back_to_bh_when_max_below_grid():
    raw = np.array([0.001, 0.01, 0.03, 0.8], dtype=np.float64)
    got = Method.QValue(Pi0.smoother()).adjust(raw)
    np.testing.assert_array_equal(got, np.array([0.004, 0.02, 0.04, 0.8]))


def test_padjust_defaults_to_bh():
    got = padjust.padjust([0.2, 0.001, 0.045, 0.01])
    np.testing.assert_array_equal(got, np.array([0.2, 0.004, 0.06, 0.02]))


def test_padjust_accepts_method_instance():
    from padjust import padjust as adjust_fn

    got = adjust_fn([0.001, 0.01, 0.03, 0.8], Method.QValue(Pi0.from_lambda(0.5)))
    np.testing.assert_array_equal(got, np.array([0.002, 0.01, 0.02, 0.4]))


def test_padjust_accepts_method_name_string():
    got = padjust.padjust([0.2, 0.001, 0.045, 0.01], "fdr")
    np.testing.assert_array_equal(got, np.array([0.2, 0.004, 0.06, 0.02]))


def test_padjust_rejects_unknown_method_name():
    with pytest.raises(ValueError, match="unknown p-value adjustment method"):
        padjust.padjust([0.01], "nope")


def test_padjust_rejects_non_method_or_str():
    with pytest.raises(TypeError, match="Method or str"):
        padjust.padjust([0.01], 123)


def test_method_adjust_rejects_n_smaller_than_non_nan_count():
    with pytest.raises(ValueError, match="at least the number of non-NaN"):
        Method.BH.adjust([0.01, 0.05], n=1)


def test_method_adjust_accepts_numpy_integer_n():
    got = Method.Bonferroni.adjust([0.01, 0.05], n=np.int64(10))
    np.testing.assert_array_equal(got, np.array([0.1, 0.5]))


def test_method_adjust_rejects_negative_n():
    with pytest.raises(ValueError, match="non-negative"):
        Method.BH.adjust([0.01], n=-1)


def test_method_adjust_rejects_huge_negative_n():
    with pytest.raises(ValueError, match="non-negative"):
        Method.BH.adjust([0.01], n=-(10**40))


def test_method_adjust_rejects_bool_n():
    with pytest.raises(TypeError, match="non-negative integer"):
        Method.BH.adjust([0.01], n=True)


def test_method_adjust_rejects_numpy_bool_n():
    with pytest.raises(TypeError, match="non-negative integer"):
        Method.BH.adjust([0.01], n=np.bool_(True))


def test_method_adjust_rejects_0d_bool_ndarray_n():
    with pytest.raises(TypeError, match="non-negative integer"):
        Method.BH.adjust([0.01], n=np.array(True))


def test_method_adjust_rejects_masked_integer_n():
    masked_n = np.ma.masked_array(5, mask=True)
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.BH.adjust([0.01], n=masked_n)


def test_method_adjust_rejects_masked_constant_n():
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.BH.adjust([0.01], n=np.ma.masked)


def test_method_adjust_propagates_non_type_error_from_n_index():
    class InterruptedIndex:
        def __index__(self):
            raise KeyboardInterrupt("stop")

    with pytest.raises(KeyboardInterrupt, match="stop"):
        Method.BH.adjust([0.01], n=InterruptedIndex())


def test_pi0_fixed_propagates_non_type_error_from_float():
    class InterruptedFloat:
        def __float__(self):
            raise KeyboardInterrupt("stop")

    with pytest.raises(KeyboardInterrupt, match="stop"):
        Pi0.fixed(InterruptedFloat())


def test_pi0_fixed_rejects_out_of_range_value():
    with pytest.raises(ValueError, match="q-value pi0"):
        Pi0.fixed(0.0)


def test_pi0_fixed_rejects_bool():
    with pytest.raises(TypeError, match="not bool"):
        Pi0.fixed(True)


def test_pi0_fixed_rejects_numpy_bool():
    with pytest.raises(TypeError, match="not bool"):
        Pi0.fixed(np.bool_(True))


def test_pi0_fixed_rejects_0d_bool_ndarray():
    with pytest.raises(TypeError, match="not bool"):
        Pi0.fixed(np.array(True))


def test_pi0_fixed_rejects_numpy_complex_without_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="real number"):
            Pi0.fixed(np.complex128(0.5 + 1j))


def test_pi0_fixed_rejects_0d_complex_ndarray_without_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="real number"):
            Pi0.fixed(np.array(0.5 + 1j))


def test_pi0_from_lambda_rejects_out_of_range_value():
    with pytest.raises(ValueError, match="q-value lambda"):
        Pi0.from_lambda(1.0)


def test_pi0_from_lambda_rejects_numpy_bool():
    with pytest.raises(TypeError, match="not bool"):
        Pi0.from_lambda(np.bool_(False))


def test_pi0_from_lambda_rejects_numpy_complex_without_warning():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(TypeError, match="real number"):
            Pi0.from_lambda(np.complex64(0.5 + 0j))


def test_method_adjust_inplace_mutates_contiguous_f64():
    arr = np.array([0.2, 0.001, 0.045, 0.01], dtype=np.float64)
    ret = Method.BH.adjust(arr, inplace=True)
    assert ret is arr
    np.testing.assert_array_equal(arr, np.array([0.2, 0.004, 0.06, 0.02]))


def test_method_adjust_inplace_mutates_contiguous_f32():
    arr = np.array([0.01, 0.04], dtype=np.float32)
    ret = Method.Bonferroni.adjust(arr, inplace=True)
    assert ret is arr
    np.testing.assert_array_equal(arr, np.array([0.02, 0.08], dtype=np.float32))


def test_method_adjust_inplace_mutates_1d_strided_view():
    backing = np.array([0.01, 0.99, 0.04, 0.99], dtype=np.float64)
    view = backing[::2]
    ret = Method.Bonferroni.adjust(view, inplace=True)
    assert ret is view
    np.testing.assert_array_equal(backing, np.array([0.02, 0.99, 0.08, 0.99]))


def test_method_adjust_inplace_rejects_readonly_array():
    arr = np.array([0.01, 0.04], dtype=np.float64)
    arr.flags.writeable = False
    with pytest.raises(ValueError, match="read-only"):
        Method.BH.adjust(arr, inplace=True)


def test_method_adjust_inplace_rejects_invalid_pvalue_atomically():
    arr = np.array([0.01, 1.5, 0.04], dtype=np.float64)
    with pytest.raises(ValueError, match="index 1"):
        Method.Holm.adjust(arr, inplace=True)
    np.testing.assert_array_equal(arr, np.array([0.01, 1.5, 0.04]))


def test_method_adjust_inplace_rejects_python_list():
    with pytest.raises(TypeError, match="inplace=True"):
        Method.BH.adjust([0.01, 0.04], inplace=True)


def test_method_adjust_inplace_rejects_non_float_array():
    with pytest.raises(TypeError, match="inplace=True"):
        Method.BH.adjust(np.array([0, 1], dtype=np.int64), inplace=True)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_fortran_contiguous_2d(dtype):
    raw = np.asfortranarray(
        [[0.015625, 0.03125, 0.046875], [0.0625, 0.078125, 0.09375]],
        dtype=dtype,
    )
    assert raw.flags.f_contiguous
    assert not raw.flags.c_contiguous

    got = Method.Bonferroni.adjust(raw)
    expected = np.array(
        [[0.09375, 0.1875, 0.28125], [0.375, 0.46875, 0.5625]],
        dtype=dtype,
    )
    assert got.dtype == dtype
    assert got.shape == (2, 3)
    assert got.flags.f_contiguous
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_transposed_2d_view(dtype):
    backing = np.array([[0.375, 0.75], [0.0625, 0.125]], dtype=dtype)
    view = backing.T
    assert view.flags.f_contiguous
    assert not view.flags.c_contiguous

    got = Method.BH.adjust(view)
    expected = np.array([[0.5, 0.25], [0.75, 0.25]], dtype=dtype)
    assert got.dtype == dtype
    assert got.shape == (2, 2)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_strided_fortran_2d_view(dtype):
    backing = np.asfortranarray(
        [[0.375, 0.99, 0.0625, 0.99], [0.75, 0.99, 0.125, 0.99]],
        dtype=dtype,
    )
    view = backing[:, ::2]
    assert not view.flags.c_contiguous
    assert not view.flags.f_contiguous

    got = Method.BH.adjust(view)
    expected = np.array([[0.5, 0.25], [0.75, 0.25]], dtype=dtype)
    assert got.dtype == dtype
    assert got.shape == (2, 2)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_reversed_2d_view(dtype):
    backing = np.array([[0.125, 0.75], [0.0625, 0.375]], dtype=dtype)
    view = backing[::-1, ::-1]
    assert not view.flags.c_contiguous
    assert not view.flags.f_contiguous

    got = Method.BH.adjust(view)
    expected = np.array([[0.5, 0.25], [0.75, 0.25]], dtype=dtype)
    assert got.dtype == dtype
    assert got.shape == (2, 2)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_fortran_contiguous_3d(dtype):
    raw = np.asfortranarray(
        [
            [[0.015625, 0.03125], [0.046875, 0.0625]],
            [[0.078125, 0.09375], [0.109375, 0.125]],
        ],
        dtype=dtype,
    )
    assert raw.flags.f_contiguous
    assert not raw.flags.c_contiguous

    got = Method.Bonferroni.adjust(raw)
    expected = np.array(
        [
            [[0.125, 0.25], [0.375, 0.5]],
            [[0.625, 0.75], [0.875, 1.0]],
        ],
        dtype=dtype,
    )
    assert got.dtype == dtype
    assert got.shape == (2, 2, 2)
    assert got.flags.f_contiguous
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_permuted_3d_view(dtype):
    backing = np.array(
        [
            [[0.015625, 0.03125], [0.046875, 0.0625]],
            [[0.078125, 0.09375], [0.109375, 0.125]],
        ],
        dtype=dtype,
    )
    view = backing.transpose(1, 0, 2)
    assert not view.flags.c_contiguous
    assert not view.flags.f_contiguous

    got = Method.Bonferroni.adjust(view)
    expected = np.array(
        [
            [[0.125, 0.25], [0.625, 0.75]],
            [[0.375, 0.5], [0.875, 1.0]],
        ],
        dtype=dtype,
    )
    assert got.dtype == dtype
    assert got.shape == (2, 2, 2)
    np.testing.assert_array_equal(got, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_fortran_contiguous_2d(dtype):
    arr = np.asfortranarray(
        [[0.015625, 0.03125, 0.046875], [0.0625, 0.078125, 0.09375]],
        dtype=dtype,
    )
    ret = Method.Bonferroni.adjust(arr, inplace=True)
    expected = np.array(
        [[0.09375, 0.1875, 0.28125], [0.375, 0.46875, 0.5625]],
        dtype=dtype,
    )
    assert ret is arr
    assert arr.flags.f_contiguous
    np.testing.assert_array_equal(arr, expected)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_transposed_2d_view(dtype):
    backing = np.array([[0.375, 0.75], [0.0625, 0.125]], dtype=dtype)
    view = backing.T

    ret = Method.BH.adjust(view, inplace=True)
    assert ret is view
    np.testing.assert_array_equal(view, np.array([[0.5, 0.25], [0.75, 0.25]], dtype=dtype))
    np.testing.assert_array_equal(
        backing, np.array([[0.5, 0.75], [0.25, 0.25]], dtype=dtype)
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_unaligned_packed_struct_field(dtype):
    dt = np.dtype([("pad", "u1"), ("p", dtype), ("tail", "u1")], align=False)
    buf = np.zeros((2, 2), dtype=dt)
    buf["pad"] = 0xAA
    buf["tail"] = 0x55
    values = np.array([[0.375, 0.0625], [0.75, 0.125]], dtype=dtype)
    buf["p"] = values

    field = buf["p"]
    assert not field.flags.aligned

    got = Method.BH.adjust(field)
    assert got.dtype == dtype
    assert got.shape == (2, 2)
    np.testing.assert_array_equal(got, np.array([[0.5, 0.25], [0.75, 0.25]], dtype=dtype))
    np.testing.assert_array_equal(buf["p"], values)
    np.testing.assert_array_equal(buf["pad"], np.full((2, 2), 0xAA, dtype=np.uint8))
    np.testing.assert_array_equal(buf["tail"], np.full((2, 2), 0x55, dtype=np.uint8))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_unaligned_packed_struct_field(dtype):
    dt = np.dtype([("pad", "u1"), ("p", dtype), ("tail", "u1")], align=False)
    buf = np.zeros((2, 3), dtype=dt)
    buf["pad"] = 0xAA
    buf["tail"] = 0x55
    values = np.array(
        [[0.015625, 0.03125, 0.046875], [0.0625, 0.078125, 0.09375]],
        dtype=dtype,
    )
    buf["p"] = values

    field = buf["p"]
    assert not field.flags.aligned

    with pytest.raises(ValueError, match="aligned, non-overlapping"):
        Method.Bonferroni.adjust(field, inplace=True)
    np.testing.assert_array_equal(buf["p"], values)
    np.testing.assert_array_equal(buf["pad"], np.full((2, 3), 0xAA, dtype=np.uint8))
    np.testing.assert_array_equal(buf["tail"], np.full((2, 3), 0x55, dtype=np.uint8))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_unaligned_byte_offset_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    raw = np.full(1 + 3 * itemsize + 1, 0xA5, dtype=np.uint8)
    view = raw[1:-1].view(dtype)
    assert not view.flags.aligned

    values = np.array([0.125, 0.03125, 0.5], dtype=dtype)
    view[:] = values

    got = Method.BH.adjust(view)
    np.testing.assert_array_equal(got, np.array([0.1875, 0.09375, 0.5], dtype=dtype))
    np.testing.assert_array_equal(view, values)
    assert raw[0] == 0xA5
    assert raw[-1] == 0xA5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_unaligned_byte_offset_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    raw = np.full(1 + 3 * itemsize + 1, 0xA5, dtype=np.uint8)
    view = raw[1:-1].view(dtype)
    assert not view.flags.aligned

    values = np.array([0.125, 0.03125, 0.5], dtype=dtype)
    view[:] = values

    with pytest.raises(ValueError, match="aligned, non-overlapping"):
        Method.BH.adjust(view, inplace=True)
    np.testing.assert_array_equal(view, values)
    assert raw[0] == 0xA5
    assert raw[-1] == 0xA5


def test_method_adjust_inplace_unaligned_readonly_rejected():
    dt = np.dtype([("pad", "u1"), ("p", np.float64)], align=False)
    buf = np.zeros(2, dtype=dt)
    buf["p"] = [0.01, 0.04]
    buf.flags.writeable = False

    with pytest.raises(ValueError, match="read-only"):
        Method.BH.adjust(buf["p"], inplace=True)


def _supports_ndim(ndim: int) -> bool:
    try:
        np.empty((1,) * ndim, dtype=np.float64)
    except ValueError:
        return False
    return True


@pytest.mark.skipif(
    not _supports_ndim(33),
    reason="requires NumPy with >32 dimensions (NumPy 2.0+)",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_33d_non_contiguous_view(dtype):
    backing = np.array([0.0625, 0.99, 0.125, 0.99], dtype=dtype).reshape((1,) * 32 + (4,))
    view = backing[..., ::2]
    assert view.ndim == 33
    assert not view.flags.c_contiguous
    assert not view.flags.f_contiguous

    got = Method.Bonferroni.adjust(view)
    expected = np.array([0.125, 0.25], dtype=dtype).reshape(view.shape)
    assert got.dtype == dtype
    assert got.shape == view.shape
    np.testing.assert_array_equal(got, expected)
    np.testing.assert_array_equal(
        backing.ravel(), np.array([0.0625, 0.99, 0.125, 0.99], dtype=dtype)
    )


@pytest.mark.skipif(
    not _supports_ndim(33),
    reason="requires NumPy with >32 dimensions (NumPy 2.0+)",
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_33d_non_contiguous_view(dtype):
    backing = np.array([0.0625, 0.99, 0.125, 0.99], dtype=dtype).reshape((1,) * 32 + (4,))
    original = backing.copy()
    view = backing[..., ::2]
    assert view.ndim == 33

    with pytest.raises(ValueError, match="up to 32 dimensions"):
        Method.Bonferroni.adjust(view, inplace=True)
    np.testing.assert_array_equal(backing, original)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_broadcast_overlapping_view(dtype):
    base = np.array([0.125], dtype=dtype)
    view = np.lib.stride_tricks.as_strided(base, shape=(3,), strides=(0,), writeable=True)

    got = Method.Bonferroni.adjust(view)
    np.testing.assert_array_equal(got, np.array([0.375, 0.375, 0.375], dtype=dtype))
    np.testing.assert_array_equal(base, np.array([0.125], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_broadcast_overlapping_view(dtype):
    base = np.array([0.125], dtype=dtype)
    view = np.lib.stride_tricks.as_strided(base, shape=(3,), strides=(0,), writeable=True)

    with pytest.raises(ValueError, match="non-overlapping"):
        Method.Bonferroni.adjust(view, inplace=True)
    np.testing.assert_array_equal(base, np.array([0.125], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_sliding_window_overlapping_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    base = np.array([0.0625, 0.125, 0.25], dtype=dtype)
    window = np.lib.stride_tricks.as_strided(
        base, shape=(2, 2), strides=(itemsize, itemsize), writeable=True
    )

    got = Method.Bonferroni.adjust(window)
    np.testing.assert_array_equal(
        got, np.array([[0.25, 0.5], [0.5, 1.0]], dtype=dtype)
    )
    np.testing.assert_array_equal(base, np.array([0.0625, 0.125, 0.25], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_sliding_window_overlapping_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    base = np.array([0.0625, 0.125, 0.25], dtype=dtype)
    window = np.lib.stride_tricks.as_strided(
        base, shape=(2, 2), strides=(itemsize, itemsize), writeable=True
    )

    with pytest.raises(ValueError, match="non-overlapping"):
        Method.Bonferroni.adjust(window, inplace=True)
    np.testing.assert_array_equal(base, np.array([0.0625, 0.125, 0.25], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_partially_overlapping_byte_stride_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    stride = itemsize - 1
    # Both end bytes of this subnormal are 0x00 regardless of CPU endianness.
    val = np.ldexp(dtype(1.0), -134 if dtype is np.float32 else -1030)
    raw = np.zeros(stride + itemsize, dtype=np.uint8)
    raw[stride:] = np.array([val], dtype=dtype).view(np.uint8)
    view = np.ndarray((2,), dtype=dtype, buffer=raw, strides=(stride,))
    assert view[0] == dtype(0.0)
    assert view[1] == val

    got = Method.Bonferroni.adjust(view)
    np.testing.assert_array_equal(got, np.array([0.0, np.ldexp(val, 1)], dtype=dtype))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_partially_overlapping_byte_stride_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    stride = itemsize - 1
    val = np.ldexp(dtype(1.0), -134 if dtype is np.float32 else -1030)
    raw = np.zeros(stride + itemsize, dtype=np.uint8)
    raw[:itemsize] = np.array([val], dtype=dtype).view(np.uint8)
    original_bytes = raw.copy()
    view = np.ndarray((2,), dtype=dtype, buffer=raw, strides=(stride,))
    assert view[0] == val
    assert view[1] == dtype(0.0)

    with pytest.raises(ValueError, match="aligned, non-overlapping"):
        Method.Bonferroni.adjust(view, inplace=True)
    np.testing.assert_array_equal(raw, original_bytes)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_interleaved_non_overlapping_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    backing = np.array(
        [0.015625, 0.99, 0.03125, 0.046875, 0.0625, 0.078125, 0.99, 0.09375],
        dtype=dtype,
    )
    view = np.ndarray((3, 2), dtype=dtype, buffer=backing, strides=(2 * itemsize, 3 * itemsize))

    got = Method.Bonferroni.adjust(view)
    np.testing.assert_array_equal(
        got,
        np.array([[0.09375, 0.28125], [0.1875, 0.46875], [0.375, 0.5625]], dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_interleaved_strided_view(dtype):
    itemsize = np.dtype(dtype).itemsize
    backing = np.array(
        [0.015625, 0.99, 0.03125, 0.046875, 0.0625, 0.078125, 0.99, 0.09375],
        dtype=dtype,
    )
    original = backing.copy()
    view = np.ndarray((3, 2), dtype=dtype, buffer=backing, strides=(2 * itemsize, 3 * itemsize))

    with pytest.raises(ValueError, match="standard strided layout"):
        Method.Bonferroni.adjust(view, inplace=True)
    np.testing.assert_array_equal(backing, original)


def test_method_adjust_copy_rejects_masked_array():
    masked = np.ma.masked_array([0.01, 0.5, 0.04], mask=[False, True, False])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(masked)


def test_method_adjust_inplace_rejects_masked_array():
    masked = np.ma.masked_array([0.01, 0.5, 0.04], mask=[False, True, False])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(masked, inplace=True)


def test_method_adjust_copy_rejects_masked_array_nested_in_list():
    masked = np.ma.masked_array([0.01, 0.5], mask=[False, True])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust([masked])


def test_method_adjust_copy_rejects_masked_constant_nested_in_tuple():
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust((0.01, np.ma.masked))


def test_method_adjust_copy_rejects_masked_array_in_user_list():
    from collections import UserList

    masked = np.ma.array([0.03, 0.009], mask=[False, True])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(UserList([masked]))


def test_method_adjust_copy_rejects_masked_array_in_deque():
    from collections import deque

    masked = np.ma.array([0.03, 0.009], mask=[False, True])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(deque([masked]))


def test_method_adjust_copy_rejects_masked_array_in_custom_sequence():
    class CustomSeq:
        def __init__(self, items):
            self._items = items

        def __len__(self):
            return len(self._items)

        def __getitem__(self, idx):
            return self._items[idx]

    masked = np.ma.array([0.03, 0.009], mask=[False, True])
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(CustomSeq([masked]))


def test_method_adjust_copy_rejects_custom_array_protocol_returning_masked_array():
    class MaskProvider:
        def __array__(self, dtype=None, copy=None):
            return np.ma.array([0.03, 0.009], mask=[False, True])

    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust(MaskProvider())
    with pytest.raises(TypeError, match="MaskedArray"):
        Method.Bonferroni.adjust([MaskProvider()])


def test_method_adjust_copy_cyclic_user_list_terminates_without_hanging():
    from collections import UserList

    cyclic = UserList()
    cyclic.append(cyclic)
    with pytest.raises((TypeError, ValueError)):
        Method.Bonferroni.adjust(cyclic)


def test_method_adjust_copy_accepts_array_module_buffer():
    import array

    got = Method.Bonferroni.adjust(array.array("d", [0.0625, 0.125]))
    np.testing.assert_array_equal(got, np.array([0.125, 0.25], dtype=np.float64))


def test_method_adjust_copy_unsized_getitem_does_not_hang():
    class UnsizedGetitem:
        def __getitem__(self, idx):
            return 0.5

    with pytest.raises((TypeError, ValueError)):
        Method.Bonferroni.adjust(UnsizedGetitem())


def test_method_adjust_copy_cyclic_list_terminates_without_hanging():
    cyclic: list[object] = []
    cyclic.extend([cyclic, cyclic])
    with pytest.raises((TypeError, ValueError)):
        Method.Bonferroni.adjust(cyclic)


def test_method_adjust_copy_shared_non_cyclic_sublists():
    row = [0.0625, 0.125]
    got = Method.Bonferroni.adjust([row, row])
    np.testing.assert_array_equal(got, np.array([[0.25, 0.5], [0.25, 0.5]]))


def test_method_adjust_copy_custom_array_protocol_returning_owned_buffer_does_not_mutate():
    class OwnedArrayLike:
        def __init__(self):
            self.arr = np.array([0.0625, 0.125], dtype=np.float64)

        def __array__(self, dtype=None, copy=None):
            return self.arr

    obj = OwnedArrayLike()
    got = Method.Bonferroni.adjust(obj)
    np.testing.assert_array_equal(got, np.array([0.125, 0.25], dtype=np.float64))
    np.testing.assert_array_equal(obj.arr, np.array([0.0625, 0.125], dtype=np.float64))


def test_method_adjust_copy_custom_array_protocol_returning_unaligned_view():
    class UnalignedArrayLike:
        def __init__(self):
            self.raw = np.full(1 + 2 * 8 + 1, 0xA5, dtype=np.uint8)
            self.view = self.raw[1:-1].view(np.float64)
            self.view[:] = [0.0625, 0.125]

        def __array__(self, dtype=None, copy=None):
            return self.view

    obj = UnalignedArrayLike()
    assert obj.view.flags.c_contiguous
    assert not obj.view.flags.aligned

    got = Method.Bonferroni.adjust(obj)
    np.testing.assert_array_equal(got, np.array([0.125, 0.25], dtype=np.float64))
    np.testing.assert_array_equal(obj.view, np.array([0.0625, 0.125], dtype=np.float64))
    assert obj.raw[0] == 0xA5
    assert obj.raw[-1] == 0xA5


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_copy_non_native_byte_order_preserves_precision(dtype):
    swapped = np.dtype(dtype).newbyteorder()
    raw = np.array([0.0625, 0.125], dtype=swapped)

    got = Method.Bonferroni.adjust(raw)
    assert got.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(got, np.array([0.125, 0.25], dtype=dtype))
    np.testing.assert_array_equal(raw, np.array([0.0625, 0.125], dtype=swapped))


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_method_adjust_inplace_rejects_non_native_byte_order(dtype):
    swapped = np.dtype(dtype).newbyteorder()
    arr = np.array([0.0625, 0.125], dtype=swapped)
    original = arr.copy()

    with pytest.raises(TypeError, match="native-endian"):
        Method.Bonferroni.adjust(arr, inplace=True)
    np.testing.assert_array_equal(arr, original)
