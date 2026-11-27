import numpy as np
import pytest

from src.robustness.noise_attack import (
    apply_gaussian_noise,
)


# ==========================================
# 1. GORUNTU BOYUTU VE VERI TIPI
# ==========================================

def test_gaussian_noise_returns_uint8_image():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    attacked = apply_gaussian_noise(
        image,
        sigma=5
    )

    assert isinstance(attacked, np.ndarray)
    assert attacked.dtype == np.uint8
    assert attacked.shape == image.shape


# ==========================================
# 2. SIGMA SIFIR
# ==========================================

def test_zero_sigma_preserves_image():

    rng = np.random.default_rng(42)

    image = rng.integers(
        0,
        256,
        size=(64, 64),
        dtype=np.uint8
    )

    attacked = apply_gaussian_noise(
        image,
        sigma=0
    )

    assert np.array_equal(
        image,
        attacked
    )


# ==========================================
# 3. GURULTU GORUNTUYU DEGISTIRMELI
# ==========================================

def test_gaussian_noise_changes_image():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    attacked = apply_gaussian_noise(
        image,
        sigma=5
    )

    assert not np.array_equal(
        image,
        attacked
    )


# ==========================================
# 4. AYNI SEED AYNI SONUCU URETMELI
# ==========================================

def test_same_seed_produces_same_result():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    attacked_1 = apply_gaussian_noise(
        image,
        sigma=5,
        seed=42
    )

    attacked_2 = apply_gaussian_noise(
        image,
        sigma=5,
        seed=42
    )

    assert np.array_equal(
        attacked_1,
        attacked_2
    )


# ==========================================
# 5. FARKLI SEED FARKLI SONUC URETMELI
# ==========================================

def test_different_seeds_produce_different_results():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    attacked_1 = apply_gaussian_noise(
        image,
        sigma=5,
        seed=42
    )

    attacked_2 = apply_gaussian_noise(
        image,
        sigma=5,
        seed=43
    )

    assert not np.array_equal(
        attacked_1,
        attacked_2
    )


# ==========================================
# 6. SIGMA ARTTIKCA MSE ARTMALI
# ==========================================

def test_higher_sigma_causes_more_distortion():

    image = np.full(
        (128, 128),
        128,
        dtype=np.uint8
    )

    attacked_sigma_1 = apply_gaussian_noise(
        image,
        sigma=1,
        seed=42
    )

    attacked_sigma_5 = apply_gaussian_noise(
        image,
        sigma=5,
        seed=42
    )

    attacked_sigma_10 = apply_gaussian_noise(
        image,
        sigma=10,
        seed=42
    )

    original = image.astype(np.float64)

    mse_1 = np.mean(
        (
            original
            - attacked_sigma_1.astype(np.float64)
        ) ** 2
    )

    mse_5 = np.mean(
        (
            original
            - attacked_sigma_5.astype(np.float64)
        ) ** 2
    )

    mse_10 = np.mean(
        (
            original
            - attacked_sigma_10.astype(np.float64)
        ) ** 2
    )

    assert mse_1 < mse_5 < mse_10


# ==========================================
# 7. PIKSEL SINIRLARI VE CLIPPING
# ==========================================

def test_gaussian_noise_clips_pixel_values():

    image = np.zeros(
        (64, 64),
        dtype=np.uint8
    )

    image[:, 32:] = 255

    seed = 42
    sigma = 50

    rng = np.random.default_rng(seed)

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    )

    expected = np.clip(
        np.rint(
            image.astype(np.float64) + noise
        ),
        0,
        255
    ).astype(np.uint8)

    attacked = apply_gaussian_noise(
        image,
        sigma=sigma,
        seed=seed
    )

    assert attacked.dtype == np.uint8

    assert np.array_equal(
        attacked,
        expected
    )


# ==========================================
# 8. GECERSIZ SIGMA DEGERLERI
# ==========================================

@pytest.mark.parametrize(
    "sigma",
    [-1, -5, -10, np.nan, np.inf, -np.inf]
)
def test_invalid_sigma_raises_error(sigma):

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        apply_gaussian_noise(
            image,
            sigma=sigma
        )


# ==========================================
# 9. RGB GORUNTU KONTROLU
# ==========================================

def test_rgb_image_raises_error():

    image = np.zeros(
        (64, 64, 3),
        dtype=np.uint8
    )

    with pytest.raises(ValueError):

        apply_gaussian_noise(
            image,
            sigma=5
        )


# ==========================================
# 10. FLOAT GORUNTU DONUSUMU
# ==========================================

def test_float_image_is_converted_to_uint8():

    image = np.full(
        (64, 64),
        128.5,
        dtype=np.float64
    )

    attacked = apply_gaussian_noise(
        image,
        sigma=5
    )

    assert attacked.dtype == np.uint8
    assert attacked.shape == image.shape


# ==========================================
# 11. ORIJINAL GORUNTU KORUNMALI
# ==========================================

def test_original_image_is_not_modified():

    image = np.full(
        (64, 64),
        128,
        dtype=np.uint8
    )

    original_copy = image.copy()

    apply_gaussian_noise(
        image,
        sigma=10
    )

    assert np.array_equal(
        image,
        original_copy
    )


# ==========================================
# 12. GAUSSIAN DAGILIM KONTROLU
# ==========================================

def test_gaussian_noise_distribution():

    image = np.full(
        (512, 512),
        128,
        dtype=np.uint8
    )

    sigma = 10

    attacked = apply_gaussian_noise(
        image,
        sigma=sigma,
        seed=42
    )

    actual_noise = (
        attacked.astype(np.float64)
        - image.astype(np.float64)
    )

    noise_mean = np.mean(actual_noise)
    noise_std = np.std(actual_noise)

    assert abs(noise_mean) < 0.1

    assert np.isclose(
        noise_std,
        sigma,
        atol=0.2,
        rtol=0
    )