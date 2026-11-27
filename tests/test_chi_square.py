import numpy as np
import pytest

from scipy.stats import chi2

from src.steganalysis.chi_square import (
    calculate_histogram,
    calculate_pair_frequencies,
    calculate_chi_square,
    calculate_p_value,
    analyze_chi_square,
)


# ==========================================
# 1. HISTOGRAM DOGRULAMA
# ==========================================

def test_calculate_histogram():

    image = np.array(
        [
            [100, 100, 101],
            [102, 102, 103],
        ],
        dtype=np.uint8
    )

    histogram = calculate_histogram(
        image
    )

    assert len(histogram) == 256

    assert histogram[100] == 2
    assert histogram[101] == 1
    assert histogram[102] == 2
    assert histogram[103] == 1

    assert histogram.sum() == image.size


# ==========================================
# 2. OBSERVED VE EXPECTED DOGRULAMA
# ==========================================

def test_pair_frequencies():

    histogram = np.zeros(
        256,
        dtype=np.int64
    )

    histogram[100] = 80
    histogram[101] = 20

    histogram[102] = 60
    histogram[103] = 40

    observed, expected = (
        calculate_pair_frequencies(
            histogram
        )
    )

    assert len(observed) == 128
    assert len(expected) == 128

    assert observed[50] == 80
    assert observed[51] == 60

    assert expected[50] == 50
    assert expected[51] == 50


# ==========================================
# 3. MATEMATIKSEL CHI-SQUARE DOGRULAMA
# ==========================================

def test_chi_square_known_result():

    observed = np.array(
        [80, 60]
    )

    expected = np.array(
        [50, 50]
    )

    statistic, df, valid_pairs = (
        calculate_chi_square(
            observed,
            expected
        )
    )

    assert statistic == pytest.approx(20.0)

    assert df == 1

    assert valid_pairs == 2


# ==========================================
# 4. ESIT FREKANSLAR
# ==========================================

def test_equal_frequencies():

    observed = np.array(
        [50, 100, 150]
    )

    expected = np.array(
        [50, 100, 150]
    )

    statistic, df, valid_pairs = (
        calculate_chi_square(
            observed,
            expected
        )
    )

    assert statistic == 0.0

    assert df == 2

    assert valid_pairs == 3


# ==========================================
# 5. DUSUK FREKANSLI CIFTLERI ELEME
# ==========================================

def test_low_frequency_pairs_are_excluded():

    observed = np.array(
        [80, 60, 2, 0]
    )

    expected = np.array(
        [50, 50, 2, 0]
    )

    statistic, df, valid_pairs = (
        calculate_chi_square(
            observed,
            expected
        )
    )

    assert statistic == pytest.approx(20.0)

    assert valid_pairs == 2

    assert df == 1


# ==========================================
# 6. YETERSIZ PIXEL CIFTI
# ==========================================

def test_insufficient_valid_pairs():

    observed = np.array(
        [50, 2, 0]
    )

    expected = np.array(
        [50, 2, 0]
    )

    with pytest.raises(ValueError):

        calculate_chi_square(
            observed,
            expected
        )


# ==========================================
# 7. P-VALUE MATEMATIKSEL DOGRULAMA
# ==========================================

def test_p_value_known_result():

    p_value = calculate_p_value(
        chi_square_value=20.0,
        degrees_of_freedom=1
    )

    expected = chi2.sf(
        20.0,
        1
    )

    assert p_value == pytest.approx(
        expected
    )

    assert p_value == pytest.approx(
        0.000007744216
    )


# ==========================================
# 8. SIFIR CHI-SQUARE
# ==========================================

def test_zero_chi_square_returns_one():

    p_value = calculate_p_value(
        chi_square_value=0.0,
        degrees_of_freedom=2
    )

    assert p_value == pytest.approx(1.0)


# ==========================================
# 9. P-VALUE MONOTONIC KONTROLU
# ==========================================

def test_higher_chi_square_gives_lower_p_value():

    low_statistic = calculate_p_value(
        chi_square_value=2.0,
        degrees_of_freedom=5
    )

    high_statistic = calculate_p_value(
        chi_square_value=20.0,
        degrees_of_freedom=5
    )

    assert low_statistic > high_statistic


# ==========================================
# 10. DENGELI HISTOGRAM ANALIZI
# ==========================================

def test_balanced_histogram_analysis():

    image = np.tile(
        np.arange(
            256,
            dtype=np.uint8
        ),
        16
    ).reshape(64, 64)

    result = analyze_chi_square(
        image
    )

    assert result["chi_square"] == 0.0

    assert result["p_value"] == 1.0

    assert result["valid_pairs"] == 128

    assert result["degrees_of_freedom"] == 127

    assert result["analyzed_pixels"] == 4096


# ==========================================
# 11. DENGESIZ HISTOGRAM ANALIZI
# ==========================================

def test_unbalanced_histogram_analysis():

    image = np.tile(
        np.arange(
            0,
            256,
            2,
            dtype=np.uint8
        ),
        32
    ).reshape(64, 64)

    result = analyze_chi_square(
        image
    )

    assert result["chi_square"] > 0

    assert result["p_value"] < 0.001

    assert result["valid_pairs"] == 128


# ==========================================
# 12. HISTOGRAM ESITLENMESI KONTROLU
# ==========================================

def test_equalization_increases_p_value():

    balanced_image = np.tile(
        np.arange(
            256,
            dtype=np.uint8
        ),
        16
    ).reshape(64, 64)

    unbalanced_image = np.tile(
        np.arange(
            0,
            256,
            2,
            dtype=np.uint8
        ),
        32
    ).reshape(64, 64)

    balanced_result = analyze_chi_square(
        balanced_image
    )

    unbalanced_result = analyze_chi_square(
        unbalanced_image
    )

    assert (
        balanced_result["chi_square"]
        < unbalanced_result["chi_square"]
    )

    assert (
        balanced_result["p_value"]
        > unbalanced_result["p_value"]
    )


# ==========================================
# 13. PIXEL LIMIT KONTROLU
# ==========================================

def test_pixel_limit():

    image = np.tile(
        np.arange(
            256,
            dtype=np.uint8
        ),
        16
    ).reshape(64, 64)

    result = analyze_chi_square(
        image,
        pixel_limit=2048
    )

    assert result["analyzed_pixels"] == 2048

    assert result["chi_square"] == 0.0


# ==========================================
# 14. GECERSIZ PIXEL LIMIT
# ==========================================

@pytest.mark.parametrize(
    "pixel_limit",
    [0, -1, 4097, 2.5]
)
def test_invalid_pixel_limit(pixel_limit):

    image = np.zeros(
        (64, 64),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_chi_square(
            image,
            pixel_limit=pixel_limit
        )


# ==========================================
# 15. RGB GORUNTU KONTROLU
# ==========================================

def test_rgb_image_raises_error():

    image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_chi_square(image)


# ==========================================
# 16. GECERSIZ VERI TIPI
# ==========================================

def test_invalid_dtype_raises_error():

    image = np.zeros(
        (64, 64),
        dtype=np.float64
    )

    with pytest.raises(ValueError):

        analyze_chi_square(image)


# ==========================================
# 17. BOS GORUNTU
# ==========================================

def test_empty_image_raises_error():

    image = np.empty(
        (0, 0),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        analyze_chi_square(image)


# ==========================================
# 18. ORIJINAL GORUNTU KORUNMALI
# ==========================================

def test_original_image_is_not_modified():

    image = np.tile(
        np.arange(
            256,
            dtype=np.uint8
        ),
        16
    ).reshape(64, 64)

    original = image.copy()

    analyze_chi_square(image)

    assert np.array_equal(
        image,
        original
    )