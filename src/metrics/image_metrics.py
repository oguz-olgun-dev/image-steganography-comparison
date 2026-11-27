import numpy as np

from skimage.metrics import structural_similarity


def calculate_mse(original, stego):
    """
    Mean Squared Error (MSE) hesaplar.
    """

    original = original.astype(np.float64)
    stego = stego.astype(np.float64)

    return np.mean(
        (original - stego) ** 2
    )


def calculate_psnr(original, stego):
    """
    Peak Signal-to-Noise Ratio (PSNR) hesaplar.
    """

    mse = calculate_mse(
        original,
        stego
    )

    if mse == 0:
        return float("inf")

    max_pixel = 255.0

    return 10 * np.log10(
        (max_pixel ** 2) / mse
    )


def calculate_ssim(original, stego):
    """
    Structural Similarity Index (SSIM) hesaplar.
    """

    return structural_similarity(
        original,
        stego,
        data_range=255
    )