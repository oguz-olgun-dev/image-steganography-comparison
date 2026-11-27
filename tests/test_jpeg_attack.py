import numpy as np
import pytest

from src.robustness.jpeg_attack import (
    apply_jpeg_attack,
)


# ==========================================
# 1. TEMEL CALISMA TESTI
# ==========================================

def test_jpeg_attack_returns_uint8_image():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    attacked = apply_jpeg_attack(
        image,
        quality=90
    )

    assert isinstance(
        attacked,
        np.ndarray
    )

    assert attacked.dtype == np.uint8

    assert attacked.shape == image.shape


# ==========================================
# 2. JPEG GORUNTUYU DEGISTIRIYOR MU
# ==========================================

def test_jpeg_attack_changes_image():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    attacked = apply_jpeg_attack(
        image,
        quality=50
    )

    assert not np.array_equal(
        image,
        attacked
    )


# ==========================================
# 3. QUALITY SEVIYESI ETKISI
# ==========================================

def test_lower_quality_causes_more_distortion():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(128, 128),
        dtype=np.uint8
    )

    attacked_q90 = apply_jpeg_attack(
        image,
        quality=90
    )

    attacked_q50 = apply_jpeg_attack(
        image,
        quality=50
    )

    mse_q90 = np.mean(
        (
            image.astype(np.float64)
            - attacked_q90.astype(np.float64)
        ) ** 2
    )

    mse_q50 = np.mean(
        (
            image.astype(np.float64)
            - attacked_q50.astype(np.float64)
        ) ** 2
    )

    assert mse_q50 > mse_q90


# ==========================================
# 4. GECERSIZ QUALITY
# ==========================================

@pytest.mark.parametrize(
    "quality",
    [
        0,
        -1,
        101,
        150,
    ]
)
def test_invalid_quality_raises_error(
    quality
):

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    with pytest.raises(
        ValueError
    ):

        apply_jpeg_attack(
            image,
            quality=quality
        )


# ==========================================
# 5. RGB GORUNTU REDDEDILMELI
# ==========================================

def test_rgb_image_raises_error():

    image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

    with pytest.raises(
        ValueError
    ):

        apply_jpeg_attack(
            image,
            quality=90
        )


# ==========================================
# 6. FLOAT GORUNTU UINT8'E DONUSTURULUYOR MU
# ==========================================

def test_float_image_is_converted_to_uint8():

    image = np.full(
        (64, 64),
        128.5,
        dtype=np.float64
    )

    attacked = apply_jpeg_attack(
        image,
        quality=90
    )

    assert attacked.dtype == np.uint8

    assert attacked.shape == image.shape