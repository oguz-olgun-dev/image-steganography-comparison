"""
DWT sınır ön işleminin görüntü kalitesine etkisini ölçer.

Mesaj gömme işlemi yapılmaz. Orijinal görüntü ile yalnızca
clipping uygulanmış görüntü karşılaştırılır.
"""

import numpy as np

from src.steganography.dwt import (
    BOUNDARY_MARGIN,
)

from src.utils.dataset import (
    get_bossbase_images,
)

from src.utils.image_io import (
    load_grayscale_image,
)

from src.utils.paths import (
    get_results_dir,
)

from src.utils.file_handler import (
    save_results,
)

from src.metrics.image_metrics import (
    calculate_mse,
    calculate_psnr,
    calculate_ssim,
)


# ==========================================
# 1. DENEY AYARLARI
# ==========================================

IMAGE_LIMIT = 100


# ==========================================
# 2. DWT ÖN İŞLEMİNİ UYGULA
# ==========================================

def apply_boundary_preprocessing(image):
    """DWT encoder ile aynı sınır güvenlik payını uygular."""

    # BOUNDARY_MARGIN = 2 olduğunda piksel değerleri
    # 2 ile 253 arasına çekilir.
    lower_bound = BOUNDARY_MARGIN
    upper_bound = 255 - BOUNDARY_MARGIN

    clipped = np.clip(
        image,
        lower_bound,
        upper_bound
    ).astype(np.uint8)

    return clipped


# ==========================================
# 3. ÖN İŞLEM METRİKLERİNİ HESAPLA
# ==========================================

def measure_preprocessing(image_path):
    """Tek bir görüntüde ön işlem kaynaklı bozulmayı ölçer."""

    original = load_grayscale_image(
        image_path
    )

    clipped = apply_boundary_preprocessing(
        original
    )

    # Orijinal ve ön işlem uygulanmış görüntülerde
    # farklı olan piksellerin sayısını hesapla.
    changed_pixels = int(
        np.count_nonzero(original != clipped)
    )

    # Mesaj gömülmediği için bu metrikler yalnızca
    # sınır ön işleminin oluşturduğu bozulmayı gösterir.
    mse = calculate_mse(
        original,
        clipped
    )

    psnr = calculate_psnr(
        original,
        clipped
    )

    ssim = calculate_ssim(
        original,
        clipped
    )

    # Görüntü hiç değişmediyse MSE sıfır,
    # PSNR sonsuz ve SSIM 1 olur.
    row = {
        "image": image_path.name,
        "boundary_margin": BOUNDARY_MARGIN,
        "changed_pixels": changed_pixels,
        "preprocessing_mse": mse,
        "preprocessing_psnr": psnr,
        "preprocessing_ssim": ssim,
    }

    return row


# ==========================================
# 4. ANA DENEY
# ==========================================

def main():

    # İlk 100 BOSSbase görüntüsünü yükle.
    images = get_bossbase_images(
        limit=IMAGE_LIMIT
    )

    # Deneyin eksik veri setiyle çalışmasını önle.
    if len(images) != IMAGE_LIMIT:
        raise ValueError(
            f"{IMAGE_LIMIT} BOSSbase images are required."
        )

    rows = []

    # Her görüntüde ön işlem etkisini ayrı ayrı ölç.
    for image_path in images:

        row = measure_preprocessing(
            image_path
        )

        rows.append(row)

    # Sonuç klasörünü ve CSV dosya yolunu belirle.
    results_dir = get_results_dir(
        "DWT_PREPROCESSING"
    )

    destination = (
        results_dir / "preprocessing_metrics.csv"
    )

    # Her görüntünün metriklerini CSV dosyasına kaydet.
    save_results(
        rows,
        destination
    )

    print(
        f"Saved {len(rows)} rows: {destination}"
    )


if __name__ == "__main__":
    main()
