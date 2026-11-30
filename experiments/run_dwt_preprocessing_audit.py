"""Measure DWT boundary preprocessing separately from embedding."""
import numpy as np
from src.steganography.dwt import BOUNDARY_MARGIN
from src.utils.dataset import get_bossbase_images
from src.utils.image_io import load_grayscale_image
from src.utils.paths import get_results_dir
from src.utils.file_handler import save_results
from src.metrics.image_metrics import calculate_mse, calculate_psnr, calculate_ssim


def main():
    images = get_bossbase_images(limit=100)
    if len(images) != 100:
        raise ValueError("100 BOSSbase images are required.")
    rows = []
    for path in images:
        original = load_grayscale_image(path)
        clipped = np.clip(original, BOUNDARY_MARGIN, 255 - BOUNDARY_MARGIN).astype(np.uint8)
        rows.append({
            "image": path.name, "boundary_margin": BOUNDARY_MARGIN,
            "changed_pixels": int(np.count_nonzero(original != clipped)),
            "preprocessing_mse": calculate_mse(original, clipped),
            "preprocessing_psnr": calculate_psnr(original, clipped),
            "preprocessing_ssim": calculate_ssim(original, clipped),
        })
    destination = get_results_dir("DWT_PREPROCESSING") / "preprocessing_metrics.csv"
    save_results(rows, destination)
    print(f"Saved {len(rows)} rows: {destination}")


if __name__ == "__main__":
    main()
