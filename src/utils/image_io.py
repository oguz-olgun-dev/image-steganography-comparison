from pathlib import Path

import numpy as np
from PIL import Image


# ==========================================
# GRI SEVIYE GORUNTU YUKLEME
# ==========================================

def load_grayscale_image(
    image_path
):
    """
    Goruntuyu gri seviye uint8 NumPy array
    olarak yukler.
    """

    image_path = Path(
        image_path
    )

    if not image_path.exists():
        raise FileNotFoundError(
            f"Goruntu bulunamadi: "
            f"{image_path}"
        )

    with Image.open(image_path) as source_image:

        image = np.array(
            source_image.convert("L"),
            dtype=np.uint8
        )

    return image


# ==========================================
# GRI SEVIYE GORUNTU KAYDETME
# ==========================================

def save_grayscale_image(
    image,
    output_path
):
    """
    Gri seviye NumPy array goruntusunu kaydeder.
    """

    output_path = Path(
        output_path
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if image.ndim != 2:
        raise ValueError(
            "Kaydedilecek goruntu "
            "2 boyutlu gri seviye olmalidir."
        )

    if image.dtype != np.uint8:

        image = np.clip(
            image,
            0,
            255
        ).astype(
            np.uint8
        )

    Image.fromarray(
        image
    ).save(
        output_path
    )

    return output_path