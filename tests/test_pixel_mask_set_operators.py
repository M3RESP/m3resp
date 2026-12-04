"""Set operators of `PixelMask`: union, intersection, symmetric difference."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from m3resp.data import PixelMask

N = np.nan


def _mask(name: str, values: list[list[float]]) -> PixelMask:
    return PixelMask(name=name, values=np.array(values, dtype=float), keep_zeros=True)


@pytest.fixture
def left() -> PixelMask:
    return _mask("left", [[1, 1, N], [1, N, N]])


@pytest.fixture
def top() -> PixelMask:
    return _mask("top", [[1, 1, 1], [N, N, N]])


def _assert_values(mask: PixelMask, expected: list[list[float]]) -> None:
    np.testing.assert_array_equal(mask.values, np.array(expected, dtype=float))


class TestMasksOfOneAndNaN:
    def test_union_holds_the_pixels_of_either_mask(self, left, top):
        _assert_values(left | top, [[1, 1, 1], [1, N, N]])

    def test_intersection_holds_the_pixels_of_both_masks(self, left, top):
        _assert_values(left & top, [[1, 1, N], [N, N, N]])

    def test_symmetric_difference_holds_the_pixels_of_one_mask(self, left, top):
        _assert_values(left ^ top, [[N, N, 1], [1, N, N]])

    def test_union_and_intersection_equal_sum_and_product(self, left, top):
        assert (left | top) == (left + top)
        assert (left & top) == (left * top)

    def test_names(self, left, top):
        assert (left | top).name == "left or top"
        assert (left & top).name == "left and top"
        assert (left ^ top).name == "left xor top"
        assert left.difference(top).name == "left without top"


class TestWeightedMasks:
    @pytest.fixture
    def weighted(self) -> PixelMask:
        return _mask("weighted", [[0.2, 0.8, N], [0.5, N, 0.0]])

    @pytest.fixture
    def other(self) -> PixelMask:
        return _mask("other", [[0.6, 0.4, 0.3], [N, N, 0.7]])

    def test_union_keeps_the_larger_weight(self, weighted, other):
        _assert_values(weighted | other, [[0.6, 0.8, 0.3], [0.5, N, 0.7]])

    def test_intersection_keeps_the_smaller_weight(self, weighted, other):
        _assert_values(weighted & other, [[0.2, 0.4, N], [N, N, 0.0]])

    def test_symmetric_difference_keeps_the_weight_of_its_mask(self, weighted, other):
        _assert_values(weighted ^ other, [[N, N, 0.3], [0.5, N, N]])

    def test_a_pixel_of_weight_zero_is_in_the_mask(self, weighted, other):
        # Pixel (1, 2) has weight 0 in `weighted` and 0.7 in `other`.
        assert (weighted & other).values[1, 2] == 0.0
        assert np.isnan((weighted ^ other).values[1, 2])

    def test_difference_equals_subtraction(self, weighted, other):
        assert weighted.difference(other) == weighted - other


class TestMethodsAndChecks:
    def test_methods_give_the_operator_results(self, left, top):
        assert left.union(top) == (left | top)
        assert left.intersection(top) == (left & top)
        assert left.symmetric_difference(top) == (left ^ top)

    def test_the_methods_work_in_a_loop(self, left, top):
        masks = [left, top, _mask("corner", [[N, N, N], [N, N, 1]])]

        combined = masks[0]
        for mask in masks[1:]:
            combined = combined.union(mask)

        _assert_values(combined, [[1, 1, 1], [1, N, 1]])

    def test_results_keep_the_modality_of_the_first_mask(self, left, top):
        assert (left | top).modality == left.modality

    @pytest.mark.parametrize(
        "method", ["union", "intersection", "symmetric_difference", "difference"]
    )
    def test_another_type_raises(self, left, method):
        with pytest.raises(TypeError, match=f"PixelMask.{method} needs a PixelMask"):
            getattr(left, method)(np.ones((2, 3)))

    def test_an_operator_with_another_type_raises(self, left):
        with pytest.raises(TypeError):
            left | object()

    def test_masks_of_another_shape_raise(self, left):
        with pytest.raises(ValueError, match="must have the same shape"):
            left | _mask("small", [[1, 1]])

    def test_an_empty_result_warns(self, left):
        right = _mask("right", [[N, N, 1], [N, 1, 1]])

        with pytest.warns(UserWarning, match="NaN everywhere"):
            result = left & right

        assert result.included_pixel_count == 0

    def test_a_result_with_pixels_gives_no_warning(self, left, top):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            left | top
            left & top
            left ^ top
