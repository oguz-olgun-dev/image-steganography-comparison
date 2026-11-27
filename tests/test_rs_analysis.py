import numpy as np
import pytest

from src.steganalysis.rs_analysis import (
    create_pixel_groups,
    discrimination_function,
    positive_flip,
    negative_flip,
    apply_mask,
    classify_groups,
    calculate_rs_score,
    estimate_payload,
    analyze_rs,
)


# ==========================================
# 1. PIXEL GROUP TESTS
# ==========================================

def test_create_pixel_groups():

    image = np.array(
        [
            [10, 20, 30, 40, 50, 60, 70, 80],
            [11, 21, 31, 41, 51, 61, 71, 81],
        ],
        dtype=np.uint8
    )

    groups = create_pixel_groups(image)

    expected = np.array([
        [10, 20, 30, 40],
        [50, 60, 70, 80],
        [11, 21, 31, 41],
        [51, 61, 71, 81],
    ])

    assert groups.shape == (4, 4)

    assert np.array_equal(
        groups,
        expected
    )


def test_group_count_for_512_image():

    image = np.zeros(
        (512, 512),
        dtype=np.uint8
    )

    groups = create_pixel_groups(image)

    assert groups.shape == (65536, 4)


def test_pixel_groups_do_not_cross_rows():

    image = np.array(
        [
            [1, 2, 3, 4, 5],
            [6, 7, 8, 9, 10],
        ],
        dtype=np.uint8
    )

    groups = create_pixel_groups(image)

    expected = np.array([
        [1, 2, 3, 4],
        [6, 7, 8, 9],
    ])

    assert np.array_equal(
        groups,
        expected
    )


def test_group_dtype():

    image = np.zeros(
        (8, 8),
        dtype=np.uint8
    )

    groups = create_pixel_groups(image)

    assert groups.dtype == np.int32


# ==========================================
# 2. DISCRIMINATION FUNCTION TESTS
# ==========================================

def test_discrimination_known_result():

    groups = np.array([
        [100, 102, 103, 105],
        [10, 20, 15, 25],
    ])

    result = discrimination_function(
        groups
    )

    expected = np.array([5, 25])

    assert np.array_equal(
        result,
        expected
    )


def test_discrimination_constant_group():

    groups = np.array([
        [100, 100, 100, 100]
    ])

    result = discrimination_function(
        groups
    )

    assert result[0] == 0


def test_discrimination_no_uint8_overflow():

    groups = np.array(
        [[255, 0, 255, 0]],
        dtype=np.uint8
    )

    result = discrimination_function(
        groups
    )

    assert result[0] == 765


# ==========================================
# 3. POSITIVE FLIPPING TESTS
# ==========================================

def test_positive_flip():

    values = np.array([
        0, 1, 100, 101, 254, 255
    ])

    expected = np.array([
        1, 0, 101, 100, 255, 254
    ])

    assert np.array_equal(
        positive_flip(values),
        expected
    )


def test_positive_flip_is_reversible():

    values = np.arange(
        256,
        dtype=np.int32
    )

    result = positive_flip(
        positive_flip(values)
    )

    assert np.array_equal(
        values,
        result
    )


# ==========================================
# 4. NEGATIVE FLIPPING TESTS
# ==========================================

def test_negative_flip():

    values = np.array([
        0, 1, 100, 101, 254, 255
    ])

    expected = np.array([
        -1, 2, 99, 102, 253, 256
    ])

    assert np.array_equal(
        negative_flip(values),
        expected
    )


def test_negative_flip_boundary_values():

    values = np.array(
        [0, 255],
        dtype=np.uint8
    )

    result = negative_flip(values)

    assert result[0] == -1

    assert result[1] == 256


def test_negative_flip_is_reversible():

    values = np.arange(
        256,
        dtype=np.int32
    )

    result = negative_flip(
        negative_flip(values)
    )

    assert np.array_equal(
        values,
        result
    )


# ==========================================
# 5. MASK TESTS
# ==========================================

def test_apply_positive_mask():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    result = apply_mask(
        groups,
        [0, 1, 1, 0]
    )

    expected = np.array([
        [100, 103, 102, 105]
    ])

    assert np.array_equal(
        result,
        expected
    )


def test_apply_negative_mask():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    result = apply_mask(
        groups,
        [0, -1, -1, 0]
    )

    expected = np.array([
        [100, 101, 104, 105]
    ])

    assert np.array_equal(
        result,
        expected
    )


def test_apply_mixed_mask():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    result = apply_mask(
        groups,
        [0, 1, -1, 0]
    )

    expected = np.array([
        [100, 103, 104, 105]
    ])

    assert np.array_equal(
        result,
        expected
    )


def test_invalid_mask_length():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    with pytest.raises(ValueError):

        apply_mask(
            groups,
            [0, 1]
        )


def test_invalid_mask_value():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    with pytest.raises(ValueError):

        apply_mask(
            groups,
            [0, 2, 1, 0]
        )


# ==========================================
# 6. REGULAR / SINGULAR / UNUSABLE
# ==========================================

def test_regular_group():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    result = classify_groups(
        groups,
        [0, 1, 1, 0]
    )

    assert result["regular_count"] == 1

    assert result["singular_count"] == 0

    assert result["unusable_count"] == 0


def test_singular_group():

    groups = np.array([
        [100, 103, 102, 105]
    ])

    result = classify_groups(
        groups,
        [0, 1, 1, 0]
    )

    assert result["regular_count"] == 0

    assert result["singular_count"] == 1

    assert result["unusable_count"] == 0


def test_unusable_group():

    groups = np.array([
        [100, 102, 103, 105]
    ])

    result = classify_groups(
        groups,
        [0, -1, -1, 0]
    )

    assert result["unusable_count"] == 1


def test_mixed_group_classification():

    groups = np.array([
        [100, 102, 103, 105],
        [100, 103, 102, 105],
        [100, 102, 102, 104],
    ])

    result = classify_groups(
        groups,
        [0, 1, 1, 0]
    )

    assert result["regular_count"] == 1

    assert result["singular_count"] == 1

    assert result["unusable_count"] == 1

    assert result["regular_ratio"] == (
        pytest.approx(1 / 3)
    )

    assert result["singular_ratio"] == (
        pytest.approx(1 / 3)
    )

    assert result["unusable_ratio"] == (
        pytest.approx(1 / 3)
    )


# ==========================================
# 7. RS DETECTION SCORE TESTS
# ==========================================

def test_rs_score_equal_ratios():

    positive_result = {
        "regular_ratio": 0.5,
        "singular_ratio": 0.3,
    }

    negative_result = {
        "regular_ratio": 0.5,
        "singular_ratio": 0.3,
    }

    score = calculate_rs_score(
        positive_result,
        negative_result
    )

    assert score == 0.0


def test_rs_score_known_result():

    positive_result = {
        "regular_ratio": 0.5,
        "singular_ratio": 0.2,
    }

    negative_result = {
        "regular_ratio": 0.7,
        "singular_ratio": 0.1,
    }

    score = calculate_rs_score(
        positive_result,
        negative_result
    )

    assert score == pytest.approx(0.15)


def test_rs_score_maximum_difference():

    positive_result = {
        "regular_ratio": 1.0,
        "singular_ratio": 0.0,
    }

    negative_result = {
        "regular_ratio": 0.0,
        "singular_ratio": 1.0,
    }

    score = calculate_rs_score(
        positive_result,
        negative_result
    )

    assert score == 1.0


# ==========================================
# 8. PAYLOAD ESTIMATION TESTS
# ==========================================

def test_estimate_zero_payload():

    payload = estimate_payload(
        d0=0.4,
        d1=-0.2,
        d_minus0=0.4,
        d_minus1=0.6,
    )

    assert payload == pytest.approx(0.0)


def test_estimate_payload_known_result():

    payload = estimate_payload(
        d0=0.25,
        d1=-0.25,
        d_minus0=0.5,
        d_minus1=2 / 3,
    )

    # Dogrusal denklem:
    # x = -3/8
    # Payload = 3/7

    assert payload == pytest.approx(3 / 7)


def test_estimate_payload_quadratic():

    payload = estimate_payload(
        d0=0.2,
        d1=0.1,
        d_minus0=0.35,
        d_minus1=0.85,
    )

    # Denklemin kokleri:
    # x1 = -0.11803398875
    # x2 =  2.11803398875
    #
    # Mutlak degeri kucuk olan kok secilir.

    assert payload == pytest.approx(
        0.19098300562505258
    )


def test_estimate_payload_no_unique_solution():

    payload = estimate_payload(
        d0=0.0,
        d1=0.0,
        d_minus0=0.0,
        d_minus1=0.0,
    )

    assert payload is None


def test_estimate_payload_complex_roots():

    payload = estimate_payload(
        d0=0.2,
        d1=0.3,
        d_minus0=0.0,
        d_minus1=-0.9,
    )

    assert payload is None


def test_estimate_payload_zero_denominator():

    payload = estimate_payload(
        d0=0.25,
        d1=-0.25,
        d_minus0=0.0,
        d_minus1=0.0,
    )

    assert payload is None


# ==========================================
# 9. FULL RS ANALYSIS TESTS
# ==========================================

def test_full_rs_analysis():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    result = analyze_rs(image)

    assert result["total_groups"] == 1024

    assert result["analyzed_pixels"] == 4096

    positive_sum = (
        result["r_m"]
        + result["s_m"]
        + result["u_m"]
    )

    negative_sum = (
        result["r_minus_m"]
        + result["s_minus_m"]
        + result["u_minus_m"]
    )

    assert positive_sum == pytest.approx(1.0)

    assert negative_sum == pytest.approx(1.0)

    assert (
        0 <= result["detection_score"] <= 1
    )


def test_full_rs_known_result():

    image = np.array(
        [[100, 102, 103, 105]],
        dtype=np.uint8
    )

    result = analyze_rs(image)

    assert result["total_groups"] == 1

    assert result["r_m"] == 1.0

    assert result["s_m"] == 0.0

    assert result["u_m"] == 0.0

    assert result["r_minus_m"] == 0.0

    assert result["s_minus_m"] == 0.0

    assert result["u_minus_m"] == 1.0

    assert result["detection_score"] == 0.5


def test_original_image_is_not_modified():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    original = image.copy()

    analyze_rs(image)

    assert np.array_equal(
        original,
        image
    )


# ==========================================
# 10. INVALID INPUT TESTS
# ==========================================

def test_rgb_image_raises_error():

    image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_rs(image)


def test_invalid_dtype_raises_error():

    image = np.zeros(
        (64, 64),
        dtype=np.float64
    )

    with pytest.raises(ValueError):

        analyze_rs(image)


def test_empty_image_raises_error():

    image = np.empty(
        (0, 0),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_rs(image)


def test_image_too_narrow():

    image = np.zeros(
        (10, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_rs(image)


def test_zero_mask_raises_error():

    image = np.zeros(
        (64, 64),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_rs(
            image,
            mask=[0, 0, 0, 0]
        )