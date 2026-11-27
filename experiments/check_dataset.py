from collections import Counter

import numpy as np

from PIL import Image

from src.utils.dataset import (
    get_bossbase_images,
)


# ==========================================
# DATASET DOGRULAMA
# ==========================================

def check_dataset():
    """
    BOSSbase veri setindeki goruntulerin
    boyutlarini, modlarini, piksel araliklarini
    ve dosya butunlugunu kontrol eder.
    """

    image_files = get_bossbase_images()

    dimensions = Counter()

    modes = Counter()

    corrupted_images = []

    pixel_min_values = []

    pixel_max_values = []

    print("=" * 60)
    print("BOSSBASE DATASET ANALYSIS")
    print("=" * 60)

    print(
        "Total images:",
        len(image_files)
    )


    # ======================================
    # GORUNTU KONTROLLERI
    # ======================================

    for image_path in image_files:

        try:

            with Image.open(image_path) as image:

                image.verify()

            with Image.open(image_path) as image:

                dimensions[image.size] += 1

                modes[image.mode] += 1

                pixel_array = np.array(
                    image.convert("L"),
                    dtype=np.uint8
                )

                pixel_min_values.append(
                    int(pixel_array.min())
                )

                pixel_max_values.append(
                    int(pixel_array.max())
                )

        except Exception as exc:

            corrupted_images.append(
                image_path.name
            )

            print(
                f"Corrupted image: "
                f"{image_path.name} | {exc}"
            )


    # ======================================
    # GORUNTU BOYUTLARI
    # ======================================

    print("\n--- IMAGE DIMENSIONS ---")

    for dimension, count in dimensions.items():

        print(
            f"{dimension}: {count} images"
        )


    # ======================================
    # GORUNTU MODLARI
    # ======================================

    print("\n--- IMAGE MODES ---")

    for mode, count in modes.items():

        print(
            f"{mode}: {count} images"
        )


    # ======================================
    # PIKSEL DEGERLERI
    # ======================================

    print("\n--- PIXEL VALUES ---")

    if pixel_min_values:

        print(
            "Minimum pixel:",
            min(pixel_min_values)
        )

        print(
            "Maximum pixel:",
            max(pixel_max_values)
        )


    # ======================================
    # HATA KONTROLU
    # ======================================

    print("\n--- INTEGRITY CHECK ---")

    print(
        "Corrupted images:",
        len(corrupted_images)
    )

    print(
        "Valid images:",
        len(image_files) - len(corrupted_images)
    )

    print("\nDataset analysis completed.")


# ==========================================
# MAIN
# ==========================================

if __name__ == "__main__":
    check_dataset()