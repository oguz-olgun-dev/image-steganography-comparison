import numpy as np


def apply_gaussian_noise(
    image,
    sigma,
    seed=42
):
    """
    Gri seviye goruntuye Gaussian Noise uygular.

    Parameters
    ----------
    image : np.ndarray
        Saldiri uygulanacak gri seviye goruntu.

    sigma : float
        Gaussian gurultusunun standart sapmasi.

    seed : int
        Tekrarlanabilir rastgele gurultu
        uretimi icin kullanilan seed.

    Returns
    -------
    np.ndarray
        Gaussian gurultusu uygulanmis
        uint8 formatindaki goruntu.
    """

    # ======================================
    # 1. GIRDI KONTROLLERI
    # ======================================

    image = np.asarray(image)

    if image.ndim != 2:
        raise ValueError(
            "Gaussian Noise yalnizca "
            "gri seviye goruntuler "
            "icin uygulanabilir."
        )

    if not np.isfinite(sigma) or sigma < 0:
        raise ValueError(
            "Sigma sonlu ve negatif olmayan "
            "bir deger olmalidir."
        )

    if image.dtype != np.uint8:
        image = np.clip(
            image,
            0,
            255
        ).astype(np.uint8)

    # ======================================
    # 2. RANDOM NUMBER GENERATOR
    # ======================================

    rng = np.random.default_rng(
        seed
    )

    # ======================================
    # 3. GAUSSIAN NOISE URET
    # ======================================

    noise = rng.normal(
        loc=0.0,
        scale=sigma,
        size=image.shape
    )

    # ======================================
    # 4. GORUNTUYE GURULTU EKLE
    # ======================================

    noisy_image = (
        image.astype(np.float64)
        + noise
    )

    # ======================================
    # 5. PIKSEL DEGERLERINI YUVARLA
    # ======================================

    noisy_image = np.rint(
        noisy_image
    )

    # ======================================
    # 6. PIKSEL SINIRLARINI KORU
    # ======================================

    noisy_image = np.clip(
        noisy_image,
        0,
        255
    )

    # ======================================
    # 7. UINT8 FORMATINA DONUSTUR
    # ======================================

    return noisy_image.astype(
        np.uint8
    )